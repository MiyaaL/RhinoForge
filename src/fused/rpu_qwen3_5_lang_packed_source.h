#pragma once

// ABI-7 planar language GEMM bridge for the exact Wall Qwen3.5 base-prefill
// profile. Selection is process-immutable and owned by rpu_source_ops.
#include "rpu_source_ops.h"
#include "rpu_ops.h"

#if defined(RPU_HAS_SOURCE_LANG_PLANAR) || \
    defined(RPU_HAS_SOURCE_LANG_COMPACT_QKV) || \
    defined(RPU_HAS_SOURCE_FP8_W8A8)
#include <rpu_ops/kernel_abi.hpp>
#endif
#ifdef RPU_HAS_SOURCE_FP8_W8A8
#include <rpu_ops/fp8_w8a8_abi.hpp>
#include <rpu_ops/library.hpp>
#endif

#include <array>
#include <cstdint>
#include <string>

namespace qwen35_lang_packed_source {

inline bool selected(rpu_source_ops::LangOp op) {
    return rpu_source_ops::configuration().lang_ops.selected(op);
}

#if defined(RPU_HAS_SOURCE_LANG_PLANAR) || \
    defined(RPU_HAS_SOURCE_LANG_COMPACT_QKV) || \
    defined(RPU_HAS_SOURCE_FP8_W8A8)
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

#ifdef RPU_HAS_SOURCE_FP8_W8A8
namespace fp8 = rpu_ops::fp8_w8a8;

inline bool fp8_w8a8_available() {
    return rpu_ops::has_kernel("fp8_quant_rows_f16") &&
           rpu_ops::has_kernel("fp8_quant_col_weight_k2048_f16") &&
           rpu_ops::has_kernel("fp8_quant_row_weight_k2048_f16") &&
           rpu_ops::has_kernel("fp8_quant_row_weight_k6144_f16") &&
           rpu_ops::has_kernel("lang_qkv_fp8_w8a8") &&
           rpu_ops::has_kernel("lang_qkv_zba_fp8_w8a8") &&
           rpu_ops::has_kernel("lang_gateup_fp8_w8a8") &&
           rpu_ops::has_kernel("lang_o_fp8_w8a8") &&
           rpu_ops::has_kernel("lang_down_fp8_w8a8");
}

inline bool fp8_ar_rmsnorm_available() {
    return rpu_ops::has_kernel("lang_all_reduce_rmsnorm_fp8");
}

inline bool fp8_silu_mul_k768_available() {
    return rpu_ops::has_kernel("lang_silu_mul_fp8_k768");
}

inline void launch_fp8(const fp8::Plan& plan) {
    auto* kernel = GET_KERNEL(plan.name);
    TORCH_CHECK(kernel, "Language FP8 W8A8 program is unavailable: ", plan.name);
    TORCH_CHECK(fp8::apply(*kernel, plan) == 0,
                "Language FP8 W8A8 parameter binding failed: ", plan.name);
    auto* queue = GET_QUEUE(8);
    queue->set_broadcast_mode(true);
    queue->enqueu_kernel(*kernel, {plan.grid[0], plan.grid[1], plan.grid[2]},
                         {0, 1, 2, 3, 4, 5, 6, 7});
}

inline std::uint64_t fp8_ddr(const at::Tensor& tensor, std::uint64_t bytes,
                             const char* what) {
    TORCH_CHECK(tensor.defined() &&
                    tensor.device().type() == at::kPrivateUse1 &&
                    tensor.scalar_type() == at::kByte &&
                    tensor.is_contiguous() &&
                    static_cast<std::uint64_t>(tensor.numel()) == bytes,
                what, " byte tensor mismatch");
    const auto address = ::rhino_lkn::RpuGetDevAddr(tensor.data_ptr());
    TORCH_CHECK((address & 0xFFU) == 0, what, " must be 256-byte aligned");
    return address;
}

inline void fp8_quant_col_weight_k2048(const at::Tensor& src, const at::Tensor& q,
                                       const at::Tensor& ws, std::uint32_t blocks) {
    launch_fp8(fp8::quant_col_weight_k2048({
        ddr(src),
        fp8_ddr(q, static_cast<std::uint64_t>(blocks) * 128ULL * 2048ULL, "lang col fp8 W"),
        fp8_ddr(ws, fp8::col_weight_scale_bytes(blocks * 128u), "lang col fp8 Ws"),
        blocks}));
}

inline void fp8_quant_row_weight_k2048(const at::Tensor& src, const at::Tensor& q,
                                       const at::Tensor& ws, std::uint32_t blocks) {
    launch_fp8(fp8::quant_row_weight_k2048({
        ddr(src),
        fp8_ddr(q, static_cast<std::uint64_t>(blocks) * 16ULL * 2048ULL, "lang row fp8 W"),
        fp8_ddr(ws, fp8::row_weight_scale_bytes(blocks * 16u), "lang row fp8 Ws"),
        blocks}));
}

inline void fp8_quant_row_weight_k6144(const at::Tensor& src, const at::Tensor& q,
                                       const at::Tensor& ws, std::uint32_t blocks) {
    launch_fp8(fp8::quant_row_weight_k6144({
        ddr(src),
        fp8_ddr(q, static_cast<std::uint64_t>(blocks) * 16ULL * 6144ULL, "lang down fp8 W"),
        fp8_ddr(ws, fp8::row_weight_scale_bytes(blocks * 16u), "lang down fp8 Ws"),
        blocks}));
}

inline void all_reduce_rmsnorm_fp8(
    std::uint32_t x, std::uint32_t partial, std::uint32_t residual,
    std::uint32_t q, std::uint32_t sa, std::uint32_t gamma,
    std::uint32_t rows, float eps, unsigned sync_epoch) {
    launch_fp8(fp8::lang_all_reduce_rmsnorm_fp8({
        offset(x), offset(partial), offset(residual),
        offset(q), offset(sa), offset(gamma), rows, eps, sync_epoch}));
}

inline void silu_mul_fp8_k768(
    std::uint32_t gate, std::uint32_t up,
    std::uint32_t q_out, std::uint32_t sa_out, std::uint32_t rows) {
    launch_fp8(fp8::lang_silu_mul_fp8_k768({
        offset(gate), offset(up), offset(q_out), offset(sa_out), rows}));
}

inline void lang_qkv_fp8(const at::Tensor& w, const at::Tensor& ws,
                         std::uint32_t src_f16, std::uint32_t act_q,
                         std::uint32_t act_sa, std::uint32_t q_out,
                         std::uint32_t qgate_out, std::uint32_t k_out,
                         std::uint32_t v_out, std::uint32_t rows,
                         bool prequantized = false) {
    if (!prequantized) {
        launch_fp8(fp8::quant_rows({offset(src_f16), offset(act_q), offset(act_sa), rows, 2048}));
    }
    launch_fp8(fp8::lang_qkv({
        offset(act_q), offset(act_sa),
        fp8_ddr(w, 8192ULL * 2048ULL, "lang qkv fp8 W"),
        fp8_ddr(ws, fp8::col_weight_scale_bytes(8192), "lang qkv fp8 Ws"),
        offset(q_out), offset(qgate_out), offset(k_out), offset(v_out), rows}));
}

inline void lang_qkv_zba_fp8(const at::Tensor& w, const at::Tensor& ws,
                             std::uint32_t src_f16, std::uint32_t act_q,
                             std::uint32_t act_sa, std::uint32_t q_out,
                             std::uint32_t k_out, std::uint32_t v_out,
                             std::uint32_t z_out, std::uint32_t b_out,
                             std::uint32_t a_out, std::uint32_t rows,
                             bool prequantized = false) {
    if (!prequantized) {
        launch_fp8(fp8::quant_rows({offset(src_f16), offset(act_q), offset(act_sa), rows, 2048}));
    }
    launch_fp8(fp8::lang_qkv_zba({
        offset(act_q), offset(act_sa),
        fp8_ddr(w, 8448ULL * 2048ULL, "lang zba fp8 W"),
        fp8_ddr(ws, fp8::col_weight_scale_bytes(8448), "lang zba fp8 Ws"),
        offset(q_out), offset(k_out), offset(v_out),
        offset(z_out), offset(b_out), offset(a_out), rows}));
}

inline void lang_gateup_fp8(const at::Tensor& w, const at::Tensor& ws,
                            std::uint32_t src_f16, std::uint32_t act_q,
                            std::uint32_t act_sa, std::uint32_t gate_out,
                            std::uint32_t up_out, std::uint32_t rows,
                            bool prequantized = false) {
    if (!prequantized) {
        launch_fp8(fp8::quant_rows({offset(src_f16), offset(act_q), offset(act_sa), rows, 2048}));
    }
    launch_fp8(fp8::lang_gateup({
        offset(act_q), offset(act_sa),
        fp8_ddr(w, 12288ULL * 2048ULL, "lang gateup fp8 W"),
        fp8_ddr(ws, fp8::col_weight_scale_bytes(12288), "lang gateup fp8 Ws"),
        offset(gate_out), offset(up_out), rows}));
}

inline void lang_o_fp8(const at::Tensor& w, const at::Tensor& ws,
                       std::uint32_t src_f16, std::uint32_t act_q,
                       std::uint32_t act_sa, std::uint32_t out,
                       std::uint32_t rows) {
    launch_fp8(fp8::quant_rows({offset(src_f16), offset(act_q), offset(act_sa), rows, 256}));
    launch_fp8(fp8::lang_o({
        offset(act_q), offset(act_sa),
        fp8_ddr(w, 2048ULL * 2048ULL, "lang o fp8 W"),
        fp8_ddr(ws, fp8::row_weight_scale_bytes(2048), "lang o fp8 Ws"),
        offset(out), rows}));
}

inline void lang_down_fp8(const at::Tensor& w, const at::Tensor& ws,
                          std::uint32_t src_f16, std::uint32_t act_q,
                          std::uint32_t act_sa, std::uint32_t out,
                          std::uint32_t rows, bool prequantized = false) {
    if (!prequantized) {
        launch_fp8(fp8::quant_rows({offset(src_f16), offset(act_q), offset(act_sa), rows, 768}));
    }
    launch_fp8(fp8::lang_down({
        offset(act_q), offset(act_sa),
        fp8_ddr(w, 2048ULL * 6144ULL, "lang down fp8 W"),
        fp8_ddr(ws, fp8::row_weight_scale_bytes(2048), "lang down fp8 Ws"),
        offset(out), rows}));
}
#else
inline bool fp8_w8a8_available() { return false; }
inline bool fp8_ar_rmsnorm_available() { return false; }
inline bool fp8_silu_mul_k768_available() { return false; }
inline void all_reduce_rmsnorm_fp8(std::uint32_t, std::uint32_t, std::uint32_t,
                                   std::uint32_t, std::uint32_t, std::uint32_t,
                                   std::uint32_t, float, unsigned) {
    TORCH_CHECK(false, "Language FP8 AR+RMSNorm requires rpu_ops/fp8_w8a8_abi.hpp");
}
inline void silu_mul_fp8_k768(std::uint32_t, std::uint32_t, std::uint32_t,
                              std::uint32_t, std::uint32_t) {
    TORCH_CHECK(false, "Language FP8 SiLU-Mul requires rpu_ops/fp8_w8a8_abi.hpp");
}
inline void fp8_quant_col_weight_k2048(const at::Tensor&, const at::Tensor&, const at::Tensor&, std::uint32_t) {
    TORCH_CHECK(false, "Language FP8 W8A8 requires rpu_ops/fp8_w8a8_abi.hpp");
}
inline void fp8_quant_row_weight_k2048(const at::Tensor&, const at::Tensor&, const at::Tensor&, std::uint32_t) {
    TORCH_CHECK(false, "Language FP8 W8A8 requires rpu_ops/fp8_w8a8_abi.hpp");
}
inline void fp8_quant_row_weight_k6144(const at::Tensor&, const at::Tensor&, const at::Tensor&, std::uint32_t) {
    TORCH_CHECK(false, "Language FP8 W8A8 requires rpu_ops/fp8_w8a8_abi.hpp");
}
inline void lang_qkv_fp8(const at::Tensor&, const at::Tensor&, std::uint32_t, std::uint32_t,
                         std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
                         std::uint32_t, std::uint32_t, bool = false) {
    TORCH_CHECK(false, "Language FP8 W8A8 requires rpu_ops/fp8_w8a8_abi.hpp");
}
inline void lang_qkv_zba_fp8(const at::Tensor&, const at::Tensor&, std::uint32_t, std::uint32_t,
                             std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
                             std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, bool = false) {
    TORCH_CHECK(false, "Language FP8 W8A8 requires rpu_ops/fp8_w8a8_abi.hpp");
}
inline void lang_gateup_fp8(const at::Tensor&, const at::Tensor&, std::uint32_t, std::uint32_t,
                            std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, bool = false) {
    TORCH_CHECK(false, "Language FP8 W8A8 requires rpu_ops/fp8_w8a8_abi.hpp");
}
inline void lang_o_fp8(const at::Tensor&, const at::Tensor&, std::uint32_t, std::uint32_t,
                       std::uint32_t, std::uint32_t, std::uint32_t) {
    TORCH_CHECK(false, "Language FP8 W8A8 requires rpu_ops/fp8_w8a8_abi.hpp");
}
inline void lang_down_fp8(const at::Tensor&, const at::Tensor&, std::uint32_t, std::uint32_t,
                          std::uint32_t, std::uint32_t, std::uint32_t, bool = false) {
    TORCH_CHECK(false, "Language FP8 W8A8 requires rpu_ops/fp8_w8a8_abi.hpp");
}
#endif

}  // namespace qwen35_lang_packed_source
