#pragma once

// ABI-7 planar language GEMM bridge for the exact Wall Qwen3.5 base-prefill
// profile. Selection is process-immutable and owned by rpu_source_ops.
#include "rpu_source_ops.h"
#include "rpu_ops.h"

#if defined(RPU_HAS_SOURCE_LANG_PLANAR) || \
    defined(RPU_HAS_SOURCE_LANG_COMPACT_QKV)
#include <rpu_ops/kernel_abi.hpp>
#endif
#ifdef RPU_HAS_SOURCE_LANG_MXINT8
#include <rpu_ops/mxint8_abi.hpp>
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

#ifdef RPU_HAS_SOURCE_LANG_MXINT8
namespace mx = rpu_ops::mxint8;

inline bool mxint8_available() { return true; }

inline std::uint64_t mx_ddr(const at::Tensor& tensor, std::uint64_t bytes,
                            const char* role) {
    TORCH_CHECK(tensor.defined() && tensor.device().type() == at::kPrivateUse1 &&
                    tensor.scalar_type() == at::kByte &&
                    tensor.is_contiguous() &&
                    static_cast<std::uint64_t>(tensor.nbytes()) == bytes,
                role, " must be a contiguous ", bytes, "-byte uint8 RPU tensor");
    const auto address = ::rhino_lkn::RpuGetDevAddr(tensor.data_ptr());
    TORCH_CHECK((address & 0xffU) == 0,
                role, " requires a 256-byte aligned DDR address");
    return address;
}

// E8M0 tensor bytes of the MXINT8 language GEMM entries: the padded row
// strides of the fixed-K quantizers (column K2048 64 B, row K2048 16 B,
// row K6144 64 B).
inline std::uint64_t mxint8_scale_bytes(abi::Entry entry) {
    const auto s = abi::lang_gemm_shape(entry);
    switch (entry) {
        case abi::Entry::LangQkvMxint8:
        case abi::Entry::LangQkvZbaMxint8:
        case abi::Entry::LangGateUpMxint8:
            return 8ULL * s.columns * 64;
        case abi::Entry::LangOMxint8:
            return 4ULL * s.columns * 16;
        case abi::Entry::LangDownMxint8:
            return 4ULL * s.columns * 64;
        default:
            TORCH_CHECK(false, "not a Wall language MXINT8 GEMM entry");
            return 0;
    }
}

inline void launch_quant(const rpu_ops::mxint8::Plan& plan) {
    auto* kernel = GET_KERNEL(plan.name);
    TORCH_CHECK(kernel, "Missing Wall language MXINT8 weight quantizer: ",
                plan.name);
    TORCH_CHECK(kernel->reset_regs() == 0,
                "Wall language MXINT8 quantizer reset_regs failed: ",
                plan.name);
    for (unsigned i = 0; i < plan.register_count; ++i)
        TORCH_CHECK(kernel->set_regs(i, plan.regs[i]) == 0,
                    "Wall language MXINT8 quantizer parameter binding failed: ",
                    plan.name);
    auto* queue = GET_QUEUE(8);
    queue->set_broadcast_mode(true);
    queue->enqueu_kernel(*kernel, {plan.grid[0], plan.grid[1], plan.grid[2]},
                         {0, 1, 2, 3, 4, 5, 6, 7});
}

// Install-time weight quantization, DDR to DDR: production FP16 TP8 tiles of
// a column-parallel (K = 2048, blocks = rows/128) or row-parallel (K = 2048
// or 6144, blocks = rows/32) language weight into the MXINT8 tiles and E8M0
// scales.
inline void quant_col_weight_k2048(const at::Tensor& src, const at::Tensor& q,
                                    const at::Tensor& e8m0,
                                    std::uint32_t blocks) {
    const std::uint64_t rows = 128ULL * blocks;
    TORCH_CHECK(static_cast<std::uint64_t>(src.numel()) == rows * 2048,
                "Wall language MXINT8 column weight quantizer source size "
                "mismatch");
    launch_quant(mx::quant_col_weight_k2048({
        ddr(src),
        mx_ddr(q, rows * 2048, "Wall language MXINT8 weight"),
        mx_ddr(e8m0, rows * 64, "Wall language MXINT8 weight scale"),
        blocks}));
}

inline void quant_row_weight_k2048(const at::Tensor& src, const at::Tensor& q,
                                   const at::Tensor& e8m0,
                                   std::uint32_t blocks) {
    const std::uint64_t rows = 32ULL * blocks;
    TORCH_CHECK(static_cast<std::uint64_t>(src.numel()) == rows * 2048,
                "Wall language MXINT8 row weight quantizer source size "
                "mismatch");
    launch_quant(mx::quant_row_weight({
        ddr(src),
        mx_ddr(q, rows * 2048, "Wall language MXINT8 weight"),
        mx_ddr(e8m0, 32ULL * blocks * 64, "Wall language MXINT8 weight scale"),
        blocks}));
}

inline void quant_row_weight_k6144(const at::Tensor& src, const at::Tensor& q,
                                   const at::Tensor& e8m0,
                                   std::uint32_t blocks) {
    const std::uint64_t rows = 32ULL * blocks;
    TORCH_CHECK(static_cast<std::uint64_t>(src.numel()) == rows * 6144,
                "Wall language MXINT8 row weight quantizer source size "
                "mismatch");
    launch_quant(mx::quant_row_weight_k6144({
        ddr(src),
        mx_ddr(q, rows * 6144, "Wall language MXINT8 weight"),
        mx_ddr(e8m0, 32ULL * blocks * 256, "Wall language MXINT8 weight scale"),
        blocks}));
}

// MXINT8 W8A16 language GEMM: FP16 activations in SPM exactly as the FP16
// programs see them, INT8 weight tiles with E8M0 scales in DDR.
inline void gemm_mxint8(abi::Entry entry, std::uint32_t input,
                        const std::array<std::uint32_t, 6>& outputs,
                        std::uint32_t rows, const at::Tensor& weight,
                        const at::Tensor& scales) {
    std::array<std::uint32_t, 6> local_outputs{};
    const auto shape = abi::lang_gemm_shape(entry);
    for (unsigned i = 0; i < shape.output_count; ++i)
        local_outputs[i] = offset(outputs[i]);
    launch(abi::lang_gemm(
        {entry, local_outputs, offset(input), rows,
         mx_ddr(weight, 8ULL * shape.columns * shape.k,
                "Wall language MXINT8 weight"),
         mx_ddr(scales, mxint8_scale_bytes(entry),
                "Wall language MXINT8 weight scale")}));
}
#else
[[noreturn]] inline void lang_mxint8_unavailable() {
    TORCH_CHECK(false, "Wall language MXINT8 requires an rpu_ops SDK with the "
                       "language MXINT8 GEMMs and a rebuilt RhinoForge");
}
inline bool mxint8_available() { return false; }
inline void quant_col_weight_k2048(const at::Tensor&, const at::Tensor&,
                                    const at::Tensor&, std::uint32_t) {
    lang_mxint8_unavailable();
}
inline void quant_row_weight_k2048(const at::Tensor&, const at::Tensor&,
                                   const at::Tensor&, std::uint32_t) {
    lang_mxint8_unavailable();
}
inline void quant_row_weight_k6144(const at::Tensor&, const at::Tensor&,
                                   const at::Tensor&, std::uint32_t) {
    lang_mxint8_unavailable();
}
inline void gemm_mxint8(abi::Entry, std::uint32_t,
                        const std::array<std::uint32_t, 6>&, std::uint32_t,
                        const at::Tensor&, const at::Tensor&) {
    lang_mxint8_unavailable();
}
#endif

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
