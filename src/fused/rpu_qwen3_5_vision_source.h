#pragma once

// Host-only selection and launch adapters for the bounded TP8 Wall Vision path.
// The process selection is immutable; an unsupported source call fails closed.
#include "rpu_source_ops.h"
#include "rpu_ops.h"
#include "rpu_eltwise.h"

#ifdef RPU_HAS_SOURCE_VISION
#include <rpu_ops/attention_abi.hpp>
#include <rpu_ops/vision_aux_abi.hpp>
#include <rpu_ops/vision_projection.hpp>
#endif
#ifdef RPU_HAS_SOURCE_VISION_FUSION
#include <rpu_ops/vision_fusion_abi.hpp>
#endif
#ifdef RPU_HAS_SOURCE_VISION_MXINT8
#include <rpu_ops/mxint8_abi.hpp>
#endif
#ifdef RPU_HAS_SOURCE_FP8_W8A8
#include <rpu_ops/fp8_w8a8_abi.hpp>
#endif

namespace qwen35_vision_source {
inline bool enabled() { return rpu_source_ops::configuration().vision; }
// Fused Q/K/V+RoPE, in-place SPM attention and fc1+GELU (bit-identical).
inline bool fusion() { return enabled() && rpu_source_ops::vision_fusion_enabled(); }
inline int64_t sdk_max_rows() {
#ifdef RPU_HAS_SOURCE_VISION
    return rpu_ops::abi::version >= 11 ? 868 : 588;
#else
    return 588;
#endif
}
// all_reduce_residual + LayerNorm in one sequence-parallel program: each core
// keeps only its own shard of the residual stream and receives the
// replicated LayerNorm output. Its envelope is the packed Vision one.
inline bool fused_reduce_norm(int64_t rows) {
    return fusion() && rows >= 128 && rows <= sdk_max_rows() && rows % 4 == 0;
}

#ifdef RPU_HAS_SOURCE_VISION
namespace abi = rpu_ops::abi;
inline std::uint32_t offset(std::uint32_t address) {
    return abi::local_spm_offset(address);
}
inline void launch(abi::LaunchPlan plan) {
    TORCH_CHECK(abi::version >= 6, "Vision source integration requires ABI 6 or newer");
    TORCH_CHECK(rpu_ops::library_abi_version() == abi::version,
                "Vision source integration requires matching feature-probed "
                "rpu_ops headers and host library");
    // LN, GELU and RoPE are core-local programs. Every core uses identical
    // local offsets, with its own activation/bias shard and a broadcast grid.
    plan.cores = 8;
    auto* kernel = GET_KERNEL(std::string(abi::name(plan.entry)));
    TORCH_CHECK(kernel, "Vision source program is unavailable: ", abi::name(plan.entry));
    TORCH_CHECK(abi::apply(*kernel, plan) == 0, "Vision source parameter binding failed");
    auto* queue = GET_QUEUE(8);
    queue->set_broadcast_mode(true);
    queue->enqueu_kernel(*kernel, {plan.grid[0], plan.grid[1], plan.grid[2]},
                        {0, 1, 2, 3, 4, 5, 6, 7});
}
inline std::uint64_t ddr(const at::Tensor& tensor) {
    TORCH_CHECK(tensor.device().type() == at::kPrivateUse1 &&
                tensor.scalar_type() == at::kHalf && tensor.is_contiguous(),
                "Vision source requires contiguous FP16 RPU weights/cache");
    return ::rhino_lkn::RpuGetDevAddr(tensor.data_ptr<c10::Half>());
}
inline void reduce(std::uint32_t input, std::uint32_t residual,
                   std::uint32_t output, unsigned rows, unsigned cols,
                   bool with_residual = true) {
    launch(abi::all_reduce_residual({offset(output), offset(input),
        with_residual ? offset(residual) : 0, rows, 0, cols, with_residual}));
}
#endif

inline void layernorm(std::uint32_t input, std::uint32_t output,
                      std::uint32_t weight, std::uint32_t bias,
                      int64_t rows, int64_t cols, double eps,
                      bool skip, std::uint32_t skip_address, int cores) {
#ifdef RPU_HAS_SOURCE_VISION
    if (enabled()) {
        TORCH_CHECK(cores == 8 && !skip && rows > 0 && rows <= sdk_max_rows() && cols == 1024,
                    "unsupported Vision source LayerNorm profile");
        launch(abi::layernorm({offset(output), offset(input), offset(weight), offset(bias),
            static_cast<unsigned>(rows), static_cast<unsigned>(cols), true, static_cast<float>(eps)}));
        return;
    }
#endif
    rpu_launch_layernorm_spm_kernel(input, output, weight, bias, rows, cols, eps,
                                   skip, skip_address, cores);
}

inline void linear(std::uint32_t input, const at::Tensor& weight,
                   std::uint32_t output, int64_t rows, int64_t n, int64_t k,
                   int partition, int cores, std::uint32_t bias) {
#ifdef RPU_HAS_SOURCE_VISION
    if (enabled()) {
        TORCH_CHECK(cores == 8 && rows > 0 && rows <= sdk_max_rows(),
                    "unsupported Vision source linear core/row geometry");
        abi::Entry entry;
        if (partition == 1 && n == 1024 && k == 1536) entry = abi::Entry::PatchEmbedding;
        else if (partition == 1 && n == 4096 && k == 4096) entry = abi::Entry::MergerFc1;
        else if (partition == 0 && n == 2048 && k == 4096) entry = abi::Entry::MergerFc2;
        else if (partition == 0 && n == 1024 && k == 1024) entry = abi::Entry::VisionO;
        else if (partition == 1 && n == 4096 && k == 1024) entry = abi::Entry::VisionUp;
        else if (partition == 0 && n == 1024 && k == 4096) entry = abi::Entry::VisionDown;
        else TORCH_CHECK(false, "unsupported Vision source linear N/K/partition: ", n, "/", k, "/", partition);
        if (entry == abi::Entry::PatchEmbedding || entry == abi::Entry::MergerFc1 || entry == abi::Entry::MergerFc2)
            launch(abi::vision_projection({entry, offset(output), offset(input), offset(bias),
                static_cast<unsigned>(rows), ddr(weight)}));
        else
            launch(abi::vision_gemm({entry, offset(output), offset(input), offset(bias),
                static_cast<unsigned>(rows), ddr(weight)}));
        return;
    }
#endif
    rpu_launch_linear_spm_to_spm_acc16_kernel(input, weight, output, rows, n, k,
                                             partition, cores, bias);
}

#ifdef RPU_HAS_SOURCE_VISION_MXINT8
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

inline void launch_quant(const rpu_ops::mxint8::Plan& plan) {
    auto* kernel = GET_KERNEL(plan.name);
    TORCH_CHECK(kernel, "Missing Wall vision MXINT8 weight quantizer: ",
                plan.name);
    TORCH_CHECK(kernel->reset_regs() == 0,
                "Wall vision MXINT8 quantizer reset_regs failed: ",
                plan.name);
    for (unsigned i = 0; i < plan.register_count; ++i)
        TORCH_CHECK(kernel->set_regs(i, plan.regs[i]) == 0,
                    "Wall vision MXINT8 quantizer parameter binding failed: ",
                    plan.name);
    auto* queue = GET_QUEUE(8);
    queue->set_broadcast_mode(true);
    queue->enqueu_kernel(*kernel, {plan.grid[0], plan.grid[1], plan.grid[2]},
                         {0, 1, 2, 3, 4, 5, 6, 7});
}

// Install-time weight quantization, DDR to DDR: production FP16 TP8 tiles of
// a vision column weight (K = 1024 or 4096, blocks = rows/128) or row weight
// (K = 1024 or 4096, blocks = rows/32) into the MXINT8 tiles and E8M0
// scales. The tower q/k/v concat, up and merger fc1 are column weights; the
// tower o/down and merger fc2 are row weights.
inline void quant_col_weight_k1024(const at::Tensor& src, const at::Tensor& q,
                                    const at::Tensor& e8m0,
                                    std::uint32_t blocks) {
    const std::uint64_t rows = 128ULL * blocks;
    TORCH_CHECK(static_cast<std::uint64_t>(src.numel()) == rows * 1024,
                "Wall vision MXINT8 column weight quantizer source size "
                "mismatch");
    launch_quant(mx::quant_col_weight({
        ddr(src),
        mx_ddr(q, rows * 1024, "Wall vision MXINT8 weight"),
        mx_ddr(e8m0, rows * 32, "Wall vision MXINT8 weight scale"),
        blocks}));
}

inline void quant_col_weight_k4096(const at::Tensor& src, const at::Tensor& q,
                                    const at::Tensor& e8m0,
                                    std::uint32_t blocks) {
    const std::uint64_t rows = 128ULL * blocks;
    TORCH_CHECK(static_cast<std::uint64_t>(src.numel()) == rows * 4096,
                "Wall vision MXINT8 column weight quantizer source size "
                "mismatch");
    launch_quant(mx::quant_col_weight_k4096({
        ddr(src),
        mx_ddr(q, rows * 4096, "Wall vision MXINT8 weight"),
        mx_ddr(e8m0, rows * 128, "Wall vision MXINT8 weight scale"),
        blocks}));
}

inline void quant_row_weight_k1024(const at::Tensor& src, const at::Tensor& q,
                                   const at::Tensor& e8m0,
                                   std::uint32_t blocks) {
    const std::uint64_t rows = 32ULL * blocks;
    TORCH_CHECK(static_cast<std::uint64_t>(src.numel()) == rows * 1024,
                "Wall vision MXINT8 row weight quantizer source size "
                "mismatch");
    launch_quant(mx::quant_row_weight_k1024({
        ddr(src),
        mx_ddr(q, rows * 1024, "Wall vision MXINT8 weight"),
        mx_ddr(e8m0, 32ULL * blocks * 64, "Wall vision MXINT8 weight scale"),
        blocks}));
}

inline void quant_row_weight_k4096(const at::Tensor& src, const at::Tensor& q,
                                   const at::Tensor& e8m0,
                                   std::uint32_t blocks) {
    const std::uint64_t rows = 32ULL * blocks;
    TORCH_CHECK(static_cast<std::uint64_t>(src.numel()) == rows * 4096,
                "Wall vision MXINT8 row weight quantizer source size "
                "mismatch");
    launch_quant(mx::quant_row_weight_k4096({
        ddr(src),
        mx_ddr(q, rows * 4096, "Wall vision MXINT8 weight"),
        mx_ddr(e8m0, 32ULL * blocks * 128, "Wall vision MXINT8 weight scale"),
        blocks}));
}

// MXINT8 W8A16 vision row-parallel GEMMs (tower O/down, merger fc2): FP16
// activations in SPM exactly as the FP16 programs see them, INT8 weight
// tiles with E8M0 scales in DDR. Returns false when this exact site is not
// an admitted MXINT8 profile, so the caller falls back to the FP16 path.
inline bool linear_mxint8(const at::Tensor& weight, const at::Tensor& scales,
                          std::uint32_t input, std::uint32_t output,
                          int64_t rows, int64_t n, int64_t k, int partition,
                          std::uint32_t bias) {
    if (!enabled() || rows <= 0 || rows > sdk_max_rows()) return false;
    abi::Entry entry;
    std::uint64_t weight_bytes = 0, scale_bytes = 0;
    const char* operation = nullptr;
    if (partition == 0 && n == 1024 && k == 1024) {
        entry = abi::Entry::VisionOMxint8;
        weight_bytes = 1024ULL * 1024;
        scale_bytes = 1024ULL * 64;
        operation = "O projection";
    } else if (partition == 0 && n == 1024 && k == 4096) {
        entry = abi::Entry::VisionDownMxint8;
        weight_bytes = 1024ULL * 4096;
        scale_bytes = 1024ULL * 128;
        operation = "down projection";
    } else if (partition == 0 && n == 2048 && k == 4096) {
        entry = abi::Entry::MergerFc2Mxint8;
        weight_bytes = 2048ULL * 4096;
        scale_bytes = 2048ULL * 128;
        operation = "merger fc2";
    } else {
        return false;
    }
    if (entry == abi::Entry::MergerFc2Mxint8) {
        launch(abi::vision_projection({
            entry, offset(output), offset(input), offset(bias),
            static_cast<unsigned>(rows),
            mx_ddr(weight, weight_bytes, "Wall vision MXINT8 weight"),
            mx_ddr(scales, scale_bytes, "Wall vision MXINT8 weight scale")}));
    } else {
        launch(abi::vision_gemm({
            entry, offset(output), offset(input), offset(bias),
            static_cast<unsigned>(rows),
            mx_ddr(weight, weight_bytes, "Wall vision MXINT8 weight"),
            0, 0,
            mx_ddr(scales, scale_bytes, "Wall vision MXINT8 weight scale")}));
    }
    return true;
}

// MXINT8 twins of the fused Wall Vision programs. Address conventions are
// identical to the FP16 launches at the same sites (the callers pass local
// SPM offsets / pre-offset biases exactly as they do today). Each returns
// false on a build without the MXINT8 programs so the FP16 twin launches.
inline bool qkv_rope_mxint8(const at::Tensor& weight, const at::Tensor& scales,
                             std::uint32_t q, std::uint32_t src,
                             std::uint32_t bias, std::uint32_t rows,
                             std::uint32_t k, std::uint32_t v,
                             std::uint32_t cosine, std::uint32_t sine,
                             std::uint32_t table_rows) {
    launch(abi::vision_qkv_rope_mxint8({
        q, src, bias, rows,
        mx_ddr(weight, 3072ULL * 1024, "Wall vision MXINT8 weight"),
        mx_ddr(scales, 3072ULL * 32, "Wall vision MXINT8 weight scale"),
        k, v, cosine, sine, table_rows}));
    return true;
}

inline bool up_gelu_mxint8(const at::Tensor& weight, const at::Tensor& scales,
                           std::uint32_t out, std::uint32_t src,
                           std::uint32_t bias, std::uint32_t rows) {
    launch(abi::vision_up_gelu_mxint8(
        out, src, bias, rows,
        mx_ddr(weight, 4096ULL * 1024, "Wall vision MXINT8 weight"),
        mx_ddr(scales, 4096ULL * 32, "Wall vision MXINT8 weight scale")));
    return true;
}

inline bool merger_fc1_gelu_mxint8(const at::Tensor& weight,
                                   const at::Tensor& scales,
                                   std::uint32_t out, std::uint32_t src,
                                   std::uint32_t bias, std::uint32_t rows) {
    launch(abi::merger_fc1_gelu_mxint8(
        out, src, bias, rows,
        mx_ddr(weight, 4096ULL * 4096, "Wall vision MXINT8 weight"),
        mx_ddr(scales, 4096ULL * 128, "Wall vision MXINT8 weight scale")));
    return true;
}
#else
[[noreturn]] inline void vision_mxint8_unavailable() {
    TORCH_CHECK(false, "Wall vision MXINT8 requires an rpu_ops SDK with the "
                       "vision MXINT8 GEMMs and a rebuilt RhinoForge");
}
inline bool mxint8_available() { return false; }
inline void quant_col_weight_k1024(const at::Tensor&, const at::Tensor&,
                                    const at::Tensor&, std::uint32_t) {
    vision_mxint8_unavailable();
}
inline void quant_col_weight_k4096(const at::Tensor&, const at::Tensor&,
                                    const at::Tensor&, std::uint32_t) {
    vision_mxint8_unavailable();
}
inline void quant_row_weight_k1024(const at::Tensor&, const at::Tensor&,
                                    const at::Tensor&, std::uint32_t) {
    vision_mxint8_unavailable();
}
inline void quant_row_weight_k4096(const at::Tensor&, const at::Tensor&,
                                    const at::Tensor&, std::uint32_t) {
    vision_mxint8_unavailable();
}
inline bool linear_mxint8(const at::Tensor&, const at::Tensor&,
                          std::uint32_t, std::uint32_t, int64_t, int64_t,
                          int64_t, int, std::uint32_t) {
    vision_mxint8_unavailable();
}
inline bool qkv_rope_mxint8(const at::Tensor&, const at::Tensor&,
                            std::uint32_t, std::uint32_t, std::uint32_t,
                            std::uint32_t, std::uint32_t, std::uint32_t,
                            std::uint32_t, std::uint32_t, std::uint32_t) {
    return false;
}
inline bool up_gelu_mxint8(const at::Tensor&, const at::Tensor&,
                           std::uint32_t, std::uint32_t, std::uint32_t,
                           std::uint32_t) {
    return false;
}
inline bool merger_fc1_gelu_mxint8(const at::Tensor&, const at::Tensor&,
                                   std::uint32_t, std::uint32_t, std::uint32_t,
                                   std::uint32_t) {
    return false;
}
#endif

#ifdef RPU_HAS_SOURCE_FP8_W8A8
namespace fp8 = rpu_ops::fp8_w8a8;

inline bool fp8_w8a8_available() {
    return rpu_ops::has_kernel("fp8_quant_rows_f16") &&
           rpu_ops::has_kernel("fp8_quant_col_weight_k1024_f16") &&
           rpu_ops::has_kernel("fp8_quant_col_weight_k4096_f16") &&
           rpu_ops::has_kernel("fp8_quant_row_weight_k1024_f16") &&
           rpu_ops::has_kernel("fp8_quant_row_weight_k4096_f16") &&
           rpu_ops::has_kernel("vision_qkv_rope_fp8_w8a8") &&
           rpu_ops::has_kernel("vision_up_gelu_fp8_w8a8") &&
           rpu_ops::has_kernel("vision_o_fp8_w8a8") &&
           rpu_ops::has_kernel("vision_down_fp8_w8a8") &&
           rpu_ops::has_kernel("merger_fc1_gelu_fp8_w8a8") &&
           rpu_ops::has_kernel("merger_fc2_fp8_w8a8");
}

inline void launch_fp8(const fp8::Plan& plan) {
    auto* kernel = GET_KERNEL(plan.name);
    TORCH_CHECK(kernel, "Vision FP8 W8A8 program is unavailable: ", plan.name);
    TORCH_CHECK(fp8::apply(*kernel, plan) == 0,
                "Vision FP8 W8A8 parameter binding failed: ", plan.name);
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

inline void fp8_quant_col_weight_k1024(const at::Tensor& src, const at::Tensor& q,
                                       const at::Tensor& ws, std::uint32_t blocks) {
    launch_fp8(fp8::quant_col_weight_k1024({
        ddr(src), fp8_ddr(q, static_cast<std::uint64_t>(blocks) * 128ULL * 1024ULL, "vision fp8 W"),
        fp8_ddr(ws, fp8::col_weight_scale_bytes(blocks * 128u), "vision fp8 Ws"), blocks}));
}
inline void fp8_quant_col_weight_k4096(const at::Tensor& src, const at::Tensor& q,
                                       const at::Tensor& ws, std::uint32_t blocks) {
    launch_fp8(fp8::quant_col_weight_k4096({
        ddr(src), fp8_ddr(q, static_cast<std::uint64_t>(blocks) * 128ULL * 4096ULL, "merger fp8 W"),
        fp8_ddr(ws, fp8::col_weight_scale_bytes(blocks * 128u), "merger fp8 Ws"), blocks}));
}
inline void fp8_quant_row_weight_k1024(const at::Tensor& src, const at::Tensor& q,
                                       const at::Tensor& ws, std::uint32_t blocks) {
    launch_fp8(fp8::quant_row_weight_k1024({
        ddr(src), fp8_ddr(q, static_cast<std::uint64_t>(blocks) * 16ULL * 1024ULL, "vision fp8 W"),
        fp8_ddr(ws, fp8::row_weight_scale_bytes(blocks * 16u), "vision fp8 Ws"), blocks}));
}
inline void fp8_quant_row_weight_k4096(const at::Tensor& src, const at::Tensor& q,
                                       const at::Tensor& ws, std::uint32_t blocks) {
    launch_fp8(fp8::quant_row_weight_k4096({
        ddr(src), fp8_ddr(q, static_cast<std::uint64_t>(blocks) * 16ULL * 4096ULL, "vision fp8 W"),
        fp8_ddr(ws, fp8::row_weight_scale_bytes(blocks * 16u), "vision fp8 Ws"), blocks}));
}

inline bool fp8_ar_ln_available() {
    return rpu_ops::has_kernel("vision_all_reduce_layernorm_fp8");
}

inline void all_reduce_layernorm_fp8(
    std::uint32_t x, std::uint32_t partial, std::uint32_t residual,
    std::uint32_t q, std::uint32_t sa, std::uint32_t gamma, std::uint32_t beta,
    std::uint32_t rows, float eps, unsigned sync_epoch = 0) {
    launch_fp8(fp8::vision_all_reduce_layernorm_fp8(
        {x, partial, residual, q, sa, gamma, beta, rows, eps, sync_epoch}));
}

inline bool qkv_rope_fp8(const at::Tensor& weight, const at::Tensor& scales,
                         std::uint32_t q_out, std::uint32_t src_f16,
                         std::uint32_t act_q, std::uint32_t act_sa,
                         std::uint32_t bias, std::uint32_t rows,
                         std::uint32_t k_out, std::uint32_t v_out,
                         std::uint32_t cos_t, std::uint32_t sin_t,
                         bool prequantized = false) {
    if (!prequantized) {
        launch_fp8(fp8::quant_rows({src_f16, act_q, act_sa, rows, 1024}));
    }
    launch_fp8(fp8::vision_qkv_rope({
        act_q, act_sa,
        fp8_ddr(weight, 3072ULL * 1024ULL, "vision qkv fp8 W"),
        fp8_ddr(scales, fp8::col_weight_scale_bytes(3072), "vision qkv fp8 Ws"),
        q_out, bias, k_out, v_out, cos_t, sin_t, rows}));
    return true;
}

inline bool up_gelu_fp8(const at::Tensor& weight, const at::Tensor& scales,
                        std::uint32_t out, std::uint32_t src_f16,
                        std::uint32_t act_q, std::uint32_t act_sa,
                        std::uint32_t bias, std::uint32_t rows,
                        bool prequantized = false) {
    if (!prequantized) {
        launch_fp8(fp8::quant_rows({src_f16, act_q, act_sa, rows, 1024}));
    }
    launch_fp8(fp8::vision_up_gelu({
        act_q, act_sa,
        fp8_ddr(weight, 4096ULL * 1024ULL, "vision up fp8 W"),
        fp8_ddr(scales, fp8::col_weight_scale_bytes(4096), "vision up fp8 Ws"),
        out, bias, rows}));
    return true;
}

inline bool merger_fc1_gelu_fp8(const at::Tensor& weight, const at::Tensor& scales,
                                std::uint32_t out, std::uint32_t src_f16,
                                std::uint32_t act_q, std::uint32_t act_sa,
                                std::uint32_t bias, std::uint32_t rows) {
    launch_fp8(fp8::quant_rows({src_f16, act_q, act_sa, rows, 4096}));
    launch_fp8(fp8::merger_fc1_gelu({
        act_q, act_sa,
        fp8_ddr(weight, 4096ULL * 4096ULL, "merger fc1 fp8 W"),
        fp8_ddr(scales, fp8::col_weight_scale_bytes(4096), "merger fc1 fp8 Ws"),
        out, bias, rows}));
    return true;
}

inline bool linear_fp8(const at::Tensor& weight, const at::Tensor& scales,
                       std::uint32_t src_f16, std::uint32_t act_q,
                       std::uint32_t act_sa, std::uint32_t out,
                       int64_t rows, int64_t n, int64_t k, int partition,
                       std::uint32_t bias) {
    TORCH_CHECK(partition == 0, "vision linear_fp8 handles row-parallel o/down/fc2");
    const std::uint32_t r = static_cast<std::uint32_t>(rows);
    const std::uint32_t k_local = static_cast<std::uint32_t>(k / 8);
    launch_fp8(fp8::quant_rows({offset(src_f16), offset(act_q), offset(act_sa), r, k_local}));
    const auto w_ddr = fp8_ddr(weight, static_cast<std::uint64_t>(n) * k, "vision row fp8 W");
    const auto ws_ddr = fp8_ddr(scales, fp8::row_weight_scale_bytes(static_cast<std::uint32_t>(n)),
                                "vision row fp8 Ws");
    if (n == 1024 && k == 1024) {
        launch_fp8(fp8::vision_o({offset(act_q), offset(act_sa), w_ddr, ws_ddr,
                                  offset(out), offset(bias), r}));
        return true;
    }
    if (n == 1024 && k == 4096) {
        launch_fp8(fp8::vision_down({offset(act_q), offset(act_sa), w_ddr, ws_ddr,
                                     offset(out), offset(bias), r}));
        return true;
    }
    if (n == 2048 && k == 4096) {
        launch_fp8(fp8::merger_fc2({offset(act_q), offset(act_sa), w_ddr, ws_ddr,
                                    offset(out), offset(bias), r}));
        return true;
    }
    TORCH_CHECK(false, "unsupported vision linear_fp8 shape (", n, ", ", k, ")");
}
#else
inline bool fp8_w8a8_available() { return false; }
inline void fp8_quant_col_weight_k1024(const at::Tensor&, const at::Tensor&, const at::Tensor&, std::uint32_t) {
    TORCH_CHECK(false, "Vision FP8 W8A8 requires rpu_ops/fp8_w8a8_abi.hpp");
}
inline void fp8_quant_col_weight_k4096(const at::Tensor&, const at::Tensor&, const at::Tensor&, std::uint32_t) {
    TORCH_CHECK(false, "Vision FP8 W8A8 requires rpu_ops/fp8_w8a8_abi.hpp");
}
inline void fp8_quant_row_weight_k1024(const at::Tensor&, const at::Tensor&, const at::Tensor&, std::uint32_t) {
    TORCH_CHECK(false, "Vision FP8 W8A8 requires rpu_ops/fp8_w8a8_abi.hpp");
}
inline void fp8_quant_row_weight_k4096(const at::Tensor&, const at::Tensor&, const at::Tensor&, std::uint32_t) {
    TORCH_CHECK(false, "Vision FP8 W8A8 requires rpu_ops/fp8_w8a8_abi.hpp");
}
inline bool fp8_ar_ln_available() { return false; }
inline void all_reduce_layernorm_fp8(std::uint32_t, std::uint32_t, std::uint32_t,
    std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
    float, unsigned = 0) {
    TORCH_CHECK(false, "Vision FP8 AR+LN requires rpu_ops/fp8_w8a8_abi.hpp");
}
inline bool qkv_rope_fp8(const at::Tensor&, const at::Tensor&, std::uint32_t, std::uint32_t,
                         std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
                         std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
                         bool = false) { return false; }
inline bool up_gelu_fp8(const at::Tensor&, const at::Tensor&, std::uint32_t, std::uint32_t,
                        std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
                        bool = false) { return false; }
inline bool merger_fc1_gelu_fp8(const at::Tensor&, const at::Tensor&, std::uint32_t, std::uint32_t,
                                std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t) { return false; }
inline bool linear_fp8(const at::Tensor&, const at::Tensor&, std::uint32_t, std::uint32_t,
                       std::uint32_t, std::uint32_t, int64_t, int64_t, int64_t, int, std::uint32_t) { return false; }
#endif

inline void gelu(std::uint32_t input, std::uint32_t output, int64_t elements,
                 ValuOpType op, GeluMode mode, int cores) {
#ifdef RPU_HAS_SOURCE_VISION
    if (enabled()) {
        TORCH_CHECK(cores == 8 && elements > 0 && elements <= sdk_max_rows() * 512 &&
                    (mode == GeluMode::TANH || mode == GeluMode::ERF),
                    "unsupported Vision source GELU profile");
        launch(abi::gelu({offset(output), offset(input), static_cast<unsigned>(elements),
            mode == GeluMode::TANH ? abi::GeluMode::Tanh : abi::GeluMode::Erf}));
        return;
    }
#endif
    rpu_launch_eltwise_unary_spm_kernel(input, output, elements, op, mode, cores);
}

inline void fill(std::uint32_t output, int64_t elements, c10::Half value, int cores) {
#ifdef RPU_HAS_SOURCE_VISION
    if (enabled()) {
        TORCH_CHECK(cores == 8 && elements > 0 && elements <= UINT32_MAX,
                    "unsupported Vision source fill profile");
        launch(abi::fill({offset(output), static_cast<unsigned>(elements), value.x}));
        return;
    }
#endif
    rpu_launch_fill_spm_kernel(output, elements, value, cores);
}

inline void add(std::uint32_t x, std::uint32_t position, std::uint32_t output,
                int64_t elements, ValuOpType op, c10::Half alpha, int cores) {
#ifdef RPU_HAS_SOURCE_VISION
    if (enabled()) {
        TORCH_CHECK(cores == 8 && op == ValuOpType::ADD && float(alpha) == 1.0F &&
                    elements > 0 && elements <= sdk_max_rows() * 1024,
                    "unsupported Vision source ADD profile");
        launch(abi::vision_add({offset(output), offset(x), offset(position), static_cast<unsigned>(elements)}));
        return;
    }
#endif
    rpu_launch_eltwise_binary_spm_kernel(x, position, output, elements, op, alpha, cores);
}

inline void gather(std::uint32_t input, std::uint32_t output, int64_t rows,
                   int64_t cols, int dwidth, int cores) {
#ifdef RPU_HAS_SOURCE_VISION
    if (enabled()) {
        TORCH_CHECK(cores == 8 && cols == 128 && dwidth == 2 && rows > 0 && rows <= sdk_max_rows(),
                    "unsupported Vision source all-gather profile");
        launch(abi::all_gather({offset(output), offset(input), static_cast<unsigned>(rows)}));
        return;
    }
#endif
    rpu_launch_all_gather_spm_kernel(input, output, rows, cols, dwidth, cores);
}
} // namespace qwen35_vision_source
