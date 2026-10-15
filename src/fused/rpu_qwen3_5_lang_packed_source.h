#pragma once

// ABI-7 planar language GEMM bridge for the exact Wall Qwen3.5 base-prefill
// profile. Selection is process-immutable and owned by rpu_source_ops.
#include "rpu_source_ops.h"
#include "rpu_ops.h"

#if defined(RPU_HAS_SOURCE_LANG_PLANAR) || \
    defined(RPU_HAS_SOURCE_LANG_COMPACT_QKV)
#include <rpu_ops/kernel_abi.hpp>
#endif

#include <array>
#include <cstdint>
#include <string>

namespace qwen35_lang_packed_source {

inline bool selected(rpu_source_ops::LangOp op) {
    return rpu_source_ops::configuration().lang_ops.selected(op);
}

#if defined(RPU_HAS_SOURCE_LANG_PLANAR) || \
    defined(RPU_HAS_SOURCE_LANG_COMPACT_QKV)
namespace abi = rpu_ops::abi;

inline std::uint32_t offset(std::uint32_t address) {
    return abi::local_spm_offset(address);
}

inline std::uint64_t ddr(const at::Tensor& tensor) {
    TORCH_CHECK(tensor.defined() && tensor.numel() > 0
                    && tensor.device().type() == at::kPrivateUse1
                    && tensor.scalar_type() == at::kHalf
                    && tensor.is_contiguous(),
                "Wall language source GEMM requires a contiguous FP16 RPU weight");
    const auto address =
        ::rhino_lkn::RpuGetDevAddr(tensor.data_ptr<c10::Half>());
    TORCH_CHECK((address & 0xFFU) == 0,
                "Wall language source GEMM weight must be 256-byte aligned");
    return address;
}

inline void launch(abi::LaunchPlan plan, bool initialize_core_counter = false) {
    TORCH_CHECK(abi::version == 10 || abi::version == 11,
                "Wall packed language source GEMM requires rpu_ops ABI 10 or 11");
    auto* kernel = GET_KERNEL(std::string(abi::name(plan.entry)));
    TORCH_CHECK(kernel, "Wall language source program is unavailable: ",
                abi::name(plan.entry));
    TORCH_CHECK(abi::apply(*kernel, plan) == 0,
                "Wall language source parameter binding failed: ",
                abi::name(plan.entry));
    if (initialize_core_counter) {
        TORCH_CHECK(kernel->set_regs(128, std::uint32_t{0}) == 0,
                    "Wall compact QKV expansion failed to initialize "
                    "launch register 128");
    }
    auto* queue = GET_QUEUE(8);
    queue->set_broadcast_mode(true);
    queue->enqueu_kernel(*kernel, {plan.grid[0], plan.grid[1], plan.grid[2]},
                         {0, 1, 2, 3, 4, 5, 6, 7});
}

inline void gemm(abi::Entry entry, std::uint32_t input,
                 const std::array<std::uint32_t, 6>& outputs,
                 std::uint32_t rows, const at::Tensor& weight) {
    std::array<std::uint32_t, 6> local_outputs{};
    const auto shape = abi::lang_gemm_shape(entry);
    for (unsigned i = 0; i < shape.output_count; ++i)
        local_outputs[i] = offset(outputs[i]);
    launch(abi::lang_gemm(
        {entry, local_outputs, offset(input), rows, ddr(weight)}));
}

inline void expand_compact_qkv(std::uint32_t compact,
                               std::uint32_t expanded,
                               std::uint32_t rows) {
    // qkv_expand_kv_f16 performs remote-SPM stores and fences them before the
    // kernel completes. The following slices are recorded on the same Graph
    // compute stream; repeated device replay remains a separate admission gate.
    launch(abi::qkv_expand_kv(
               {offset(expanded), offset(compact), rows}),
           /*initialize_core_counter=*/true);
}
#endif

}  // namespace qwen35_lang_packed_source
