// Host launch/ownership only; all pixel arithmetic lives in rpu_ops/preprocess.
#include "rpu_wall_qwen35_preprocess.h"
#include "rpu_ops.h"
#include "rpu_source_ops.h"
#include <ATen/record_function.h>
#include <cstdlib>
#include <limits>
#include <string_view>
#if defined(RPU_HAS_SOURCE_OPS) && __has_include(<rpu_ops/preprocess_abi.hpp>)
#include <rpu_ops/preprocess_abi.hpp>
#define RPU_HAS_WALL_PREPROCESS 1
#endif

namespace {
bool diagnostic_enabled() {
    const char* value = std::getenv("RPU_WALL_QWEN35_PREPROCESS_DIAGNOSTIC");
    return value && std::string_view(value) == "1";
}
}

bool rpu_wall_qwen35_preprocess_available() {
#ifdef RPU_HAS_WALL_PREPROCESS
    // Kernel presence is not a correctness/support claim. These programs have
    // known device failures and are quarantined from normal policy execution.
    return diagnostic_enabled() && rpu_source_ops::configuration().vision &&
        rpu_ops::has_kernel("wall_preprocess_resize_h") &&
        rpu_ops::has_kernel("wall_preprocess_resize_v_pack");
#else
    return false;
#endif
}

void rpu_wall_qwen35_preprocess(at::TensorList raw, at::TensorList intermediate,
    at::TensorList horizontal, at::TensorList vertical, const at::Tensor& lut,
    const at::Tensor& output, at::IntArrayRef geometry) {
    RECORD_FUNCTION("rpu::wall_qwen35_preprocess", {});
    TORCH_CHECK(diagnostic_enabled(),
                "Wall RPU preprocessing is a known-failing diagnostic; explicit "
                "RPU_WALL_QWEN35_PREPROCESS_DIAGNOSTIC=1 is required");
    TORCH_CHECK(rpu_wall_qwen35_preprocess_available(), "Wall source preprocess is unavailable");
    TORCH_CHECK(RpuKernelGraph::has_active(), "Wall preprocessing requires its own Graph scope");
    TORCH_CHECK(raw.size()==3 && intermediate.size()==3 && horizontal.size()==3 &&
                vertical.size()==3 && geometry.size()==12, "Wall preprocessing requires three images");
#ifdef RPU_HAS_WALL_PREPROCESS
    struct TensorSpan {
        at::Tensor tensor;
        uint64_t address, bytes;
        bool writable;
    };
    std::vector<TensorSpan> spans;
    spans.reserve(14);
    auto check = [&](const at::Tensor& tensor, at::ScalarType type, bool writable) {
        TORCH_CHECK(tensor.defined() && tensor.layout()==c10::kStrided &&
                    tensor.device().type()==at::kPrivateUse1 && tensor.scalar_type()==type &&
                    tensor.is_contiguous() && !tensor.requires_grad() && tensor.numel()>0,
                    "invalid Wall preprocessing tensor dtype/layout/device");
        TORCH_CHECK(tensor.device()==output.device(),
                    "Wall preprocessing tensors must use the same RPU device");
        const auto address = ::rhino_lkn::RpuGetDevAddr(tensor.data_ptr());
        const auto bytes = static_cast<uint64_t>(tensor.nbytes());
        rpu_ops::abi::detail::ddr_span(address, bytes);
        spans.push_back({tensor,address,bytes,writable});
        return address;
    };
    const uint64_t dst = check(output,at::kHalf,true), lookup = check(lut,at::kHalf,false);
    TORCH_CHECK(lut.dim()==1 && lut.numel()==256 && output.dim()==2 && output.size(1)==1536,
                "invalid Wall preprocessing LUT/output shape");
    const auto* lookup_values = lut.data_ptr<c10::Half>();
    for (int index=0; index<256; ++index) {
        const c10::Half expected((static_cast<float>(index)-127.5f)/127.5f);
        TORCH_CHECK(lookup_values[index].x==expected.x,
                    "Wall preprocessing requires the exact FP16 byte normalization LUT");
    }
    int64_t rows = 0;
    std::vector<rpu_ops::abi::LaunchPlan> plans;
    for(int i=0;i<3;++i) {
        const auto h=geometry[4*i], w=geometry[4*i+1], oh=geometry[4*i+2], ow=geometry[4*i+3];
        TORCH_CHECK(h>=1 && h<=4096 && w>=1 && w<=4096 && oh>=32 && oh<=224 &&
                    ow>=32 && ow<=224 && oh%32==0 && ow%32==0, "invalid Wall image geometry");
        const auto source=check(raw[i],at::kByte,false), mid=check(intermediate[i],at::kShort,true);
        const auto hc=check(horizontal[i],at::kInt,false), vc=check(vertical[i],at::kInt,false);
        // The horizontal kernel loads a full 32-byte vector even for its
        // last RGB pixel; retain padding beyond the logical image payload.
        TORCH_CHECK(raw[i].dim()==1 && raw[i].numel()>=3*h*w+32 &&
                    raw[i].numel()<=3*h*w+256 &&
                    intermediate[i].dim()==3 && intermediate[i].size(0)==3 &&
                    intermediate[i].size(1)==h && intermediate[i].size(2)==ow &&
                    horizontal[i].dim()==2 && horizontal[i].size(0)==ow &&
                    vertical[i].dim()==2 && vertical[i].size(0)==oh,
                    "Wall preprocessing buffers do not match image geometry");
        for (const auto& pair : {std::make_pair(horizontal[i], w),
                                 std::make_pair(vertical[i], h)}) {
            const auto& table = pair.first;
            const int64_t stride = table.size(1);
            TORCH_CHECK(stride >= 8 && stride <= 528 && stride % 8 == 0,
                        "invalid Wall sampling coefficient stride");
            const auto* values = table.data_ptr<int32_t>();
            for (int64_t row = 0; row < table.size(0); ++row) {
                const int64_t first = values[row * stride];
                const int64_t count = values[row * stride + 1];
                TORCH_CHECK(first >= 0 && count > 0 && count <= stride - 2 &&
                            first + count <= pair.second,
                            "Wall sampling coefficients exceed source bounds");
                int64_t sum = 0, absolute_sum = 0;
                for (int64_t column=0; column<count; ++column) {
                    const int64_t coefficient = values[row*stride+2+column];
                    sum += coefficient;
                    absolute_sum += std::abs(coefficient);
                }
                TORCH_CHECK(std::abs(sum-(1LL<<22)) <= (count+1)/2 &&
                            absolute_sum*255+(1LL<<21) <= std::numeric_limits<int32_t>::max(),
                            "Wall sampling coefficients violate Q22 normalization/accumulator bounds");
            }
        }
        // Coefficient/LUT allocations were uploaded by the geometry owner.
        // Raw inputs are refreshed on every request. Output registers below
        // are rebound even on REPLAY; no address is assumed fixed by the op.
        plans.push_back(rpu_ops::abi::wall_preprocess({source,hc,lookup,mid,
            unsigned(h),unsigned(w),unsigned(oh),unsigned(ow),unsigned(horizontal[i].size(1))},false));
        plans.push_back(rpu_ops::abi::wall_preprocess({mid,vc,lookup,dst+rows*1536*2,
            unsigned(h),unsigned(w),unsigned(oh),unsigned(ow),unsigned(vertical[i].size(1))},true));
        rows += oh*ow/256;
    }
    TORCH_CHECK(output.size(0)==rows,"Wall preprocessing output row count mismatch");
    for (const auto& plan:plans)
        TORCH_CHECK(plan.cores==8,"Wall preprocessing requires eight-core launch plans");
    for (std::size_t first=0; first<spans.size(); ++first) {
        for (std::size_t second=first+1; second<spans.size(); ++second) {
            const auto& a=spans[first];
            const auto& b=spans[second];
            TORCH_CHECK(!(a.writable || b.writable) ||
                        !rpu_ops::abi::detail::ddr_overlap(a.address,a.bytes,b.address,b.bytes),
                        "Wall preprocessing writable buffer overlaps another tensor");
        }
    }
    auto& graph = RpuKernelGraph::active();
    // Only after all three images, every span and all aliases are admitted may
    // capture retain tensors or publish/invalidate host cache lines. Keep both
    // fresh outputs and current inputs alive through this traversal's end().
    for (const auto& span:spans) {
        graph.keep_alive(span.tensor);
        rpu_ddr_flush_force_sized(span.tensor.data_ptr(),span.bytes);
    }
    // Admit the complete request before emitting its first device operation.
    for(const auto& plan:plans) {
        auto* kernel=GET_KERNEL(std::string(rpu_ops::abi::name(plan.entry)));
        TORCH_CHECK(kernel && rpu_ops::abi::apply(*kernel,plan)==0,"preprocess parameter binding failed");
        for (unsigned axis = 0; axis < plan.grid.size(); ++axis) {
            TORCH_CHECK(kernel->set_regs(64 + axis, plan.grid[axis]) == 0,
                        "preprocess grid binding failed");
        }
        auto* queue=GET_QUEUE(8);
        queue->set_broadcast_mode(true);
        // This independent Graph is rebuilt when image geometry changes and
        // may reuse a prior batch's instruction allocation. Match the source
        // Launch verifier's instruction-cache visibility at that boundary.
        queue->set_flush_icache(true);
        queue->enqueu_kernel(*kernel,{plan.grid[0],plan.grid[1],plan.grid[2]}, {0,1,2,3,4,5,6,7});
    }
#endif
}
