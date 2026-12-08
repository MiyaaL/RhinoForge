#pragma once

// Source-operator adapters for the exact Wall Qwen3.5 Action profile.  The
// model owns SPM/DDR storage and Graph lifetime; this file only validates the
// fixed geometry, binds the public rpu_ops ABI, and enqueues named programs.
#include "rpu_source_ops.h"
#include "rpu_ops.h"

#ifdef RPU_HAS_SOURCE_ACTION
#include <rpu_ops/causal_attention_abi.hpp>
#include <rpu_ops/kernel_abi.hpp>
#endif
#ifdef RPU_HAS_SOURCE_ACTION_FUSION
#include <rpu_ops/action_fusion_abi.hpp>
#endif
#ifdef RPU_HAS_SOURCE_ACTION_MXINT8
#include <rpu_ops/mxint8_abi.hpp>
#endif

namespace qwen35_action_source {

inline bool enabled() { return rpu_source_ops::configuration().action; }
// The fused programs replace whole Action chains; see rpu_source_ops.h.
inline bool fusion_enabled() {
    return enabled() && rpu_source_ops::action_fusion_enabled();
}

#ifdef RPU_HAS_SOURCE_ACTION
namespace abi = rpu_ops::abi;

inline std::uint32_t offset(std::uint32_t address) {
    return abi::local_spm_offset(address);
}

inline void launch(const abi::LaunchPlan& plan) {
    static_assert(abi::version >= 10,
                  "Wall Action source integration requires rpu_ops ABI 10");
    TORCH_CHECK(plan.cores == 1 || plan.cores == 8,
                "Wall Action source program requires one or eight cores");
    auto* kernel = GET_KERNEL(std::string(abi::name(plan.entry)));
    TORCH_CHECK(kernel != nullptr, "Wall Action source program is unavailable: ",
                abi::name(plan.entry));
    const auto rc = abi::apply(*kernel, plan);
    TORCH_CHECK(rc == 0, "Wall Action source parameter binding failed for ",
                abi::name(plan.entry), ": rc=", rc);
    auto* queue = GET_QUEUE(plan.cores);
    queue->set_broadcast_mode(true);
    if (plan.cores == 1) {
        queue->enqueu_kernel(*kernel,
                            {plan.grid[0], plan.grid[1], plan.grid[2]}, {0});
    } else {
        queue->enqueu_kernel(*kernel,
                            {plan.grid[0], plan.grid[1], plan.grid[2]},
                            {0, 1, 2, 3, 4, 5, 6, 7});
    }
}

inline std::uint64_t ddr(const at::Tensor& tensor, const char* role) {
    TORCH_CHECK(tensor.defined() && tensor.device().type() == at::kPrivateUse1 &&
                    tensor.scalar_type() == at::kHalf && tensor.is_contiguous(),
                role, " must be a contiguous FP16 RPU tensor");
    const auto address =
        ::rhino_lkn::RpuGetDevAddr(tensor.data_ptr<c10::Half>());
    TORCH_CHECK((address & 0xffU) == 0,
                role, " requires a 256-byte aligned DDR address");
    return address;
}

template <typename Args>
inline Args with_rows(Args args, std::uint32_t rows) {
    TORCH_CHECK(rows == 16 || rows == 32, "Wall Action rows must be 16 or 32");
#ifdef RPU_OPS_HAS_ACTION_ROWS
    args.rows = rows;
#else
    TORCH_CHECK(rows == 32, "Wall Action M16 requires a rows-capable rpu_ops SDK");
#endif
    return args;
}

template <typename Args>
inline Args with_normalization_scale(Args args, float scale) {
#ifdef RPU_OPS_HAS_ACTION_NORMALIZATION_SCALE
    args.normalization_scale = scale;
#else
    TORCH_CHECK(scale == 1.0f,
                "Wall Action residual scaling requires a range-capable rpu_ops SDK");
#endif
    return args;
}

inline void linear(std::uint32_t input, const at::Tensor& weight,
                   std::uint32_t output, std::int64_t m, std::int64_t n,
                   std::int64_t k, int partition, int cores,
                   std::uint32_t bias, bool scale_input_projection = false) {
    TORCH_CHECK(m == 16 || m == 32, "Wall Action source GEMM requires M=16 or M=32");
    abi::ActionGemmKind kind;
    if (partition == 1 && cores == 8 && n == 2048 && k == 1024 && bias == 0) {
        kind = abi::ActionGemmKind::ColumnParallel;
    } else if (partition == 0 && cores == 8 && n == 1024 && k == 2048 &&
               bias == 0) {
        kind = abi::ActionGemmKind::RowParallel;
    } else if (partition == 1 && cores == 1 && n == 1024 && k == 64 &&
               bias != 0) {
        kind = scale_input_projection
            ? abi::ActionGemmKind::InputProjectionScaled
            : abi::ActionGemmKind::InputProjection;
    } else if (partition == 1 && cores == 1 && n == 64 && k == 1024 &&
               bias != 0 && !scale_input_projection) {
        kind = abi::ActionGemmKind::OutputProjection;
    } else {
        TORCH_CHECK(false, "unsupported Wall Action source GEMM M/N/K/partition/cores: ",
                    m, "/", n, "/", k, "/", partition, "/", cores);
    }
    launch(abi::action_gemm(with_rows(abi::ActionGemmArgs{kind, offset(output), offset(input),
                             ddr(weight, "Wall Action GEMM weight"),
                             bias == 0 ? 0U : offset(bias)}, static_cast<std::uint32_t>(m))));
}

inline void adaptive_rmsnorm(std::uint32_t input, std::uint32_t output,
                             std::uint32_t modulation, float epsilon,
                             std::uint32_t rows = 32, float normalization_scale = 1.0f) {
    launch(abi::action_adaptive_rmsnorm(with_normalization_scale(with_rows(
        abi::ActionAdaptiveRmsnormArgs{offset(output), offset(input), offset(modulation), epsilon},
        rows), normalization_scale)));
}

inline void residual_gate(std::uint32_t branch, std::uint32_t residual,
                          std::uint32_t gate, std::uint32_t output, std::uint32_t rows = 32) {
    launch(abi::action_residual_gate(with_rows(abi::ActionResidualGateArgs{offset(output), offset(branch), offset(residual), offset(gate)}, rows)));
}

inline void silu_mul(std::uint32_t gate, std::uint32_t up,
                     std::uint32_t output, std::uint32_t rows = 32) {
    launch(abi::silu_mul(
        {offset(output), offset(gate), offset(up), rows * 256U, 8}));
}

inline void reduce(std::uint32_t input, std::uint32_t output, std::uint32_t rows = 32) {
    launch(abi::all_reduce_residual(
        {offset(output), offset(input), 0, rows, 0, 1024, false}));
}

inline void qk_rmsnorm_mrope(std::uint32_t input, std::uint32_t output,
                             std::uint32_t weight, const at::Tensor& cosine,
                             const at::Tensor& sine, std::uint32_t position,
                             float epsilon, std::uint32_t rows = 32) {
    TORCH_CHECK(cosine.dim() == 2 && cosine.size(1) == 32 &&
                    cosine.sizes() == sine.sizes(),
                "Wall Action source M-RoPE tables must match [rows,32]");
    launch(abi::action_qk_rmsnorm_mrope(with_rows(abi::ActionQkRmsnormMropeArgs{offset(output), offset(input), offset(weight),
         ddr(cosine, "Wall Action M-RoPE cosine"),
         ddr(sine, "Wall Action M-RoPE sine"),
         static_cast<std::uint32_t>(cosine.size(0)), position, epsilon}, rows)));
}

inline void cache_insert(std::uint32_t input, const at::Tensor& cache,
                         std::uint32_t position, bool value, std::uint32_t rows = 32) {
    launch(abi::causal_cache_insert(
        {offset(input), rows, position,
         ddr(cache, value ? "Wall Action value cache"
                          : "Wall Action key cache"), value}));
}

inline void masked_sdpa(std::uint32_t query, std::uint32_t output,
                        std::uint32_t mask, const at::Tensor& key_cache,
                        const at::Tensor& value_cache,
                        std::uint32_t kv_length, std::uint32_t rows = 32) {
    launch(abi::action_masked_sdpa(with_rows(abi::ActionMaskedSdpaArgs{offset(output), offset(query), offset(mask),
         ddr(key_cache, "Wall Action key cache"),
         ddr(value_cache, "Wall Action value cache"), kv_length}, rows)));
}

inline void sigmoid_mul(std::uint32_t gate, std::uint32_t value,
                        std::uint32_t output, std::uint32_t rows = 32) {
    launch(abi::action_sigmoid_mul(with_rows(abi::ActionSigmoidMulArgs{offset(output), offset(gate), offset(value)}, rows)));
}

inline void euler_update(std::uint32_t action, std::uint32_t velocity,
                         std::uint32_t keep_mask,
                         std::uint32_t padding_velocity, float delta_t, std::uint32_t rows = 32) {
    launch(abi::action_euler_update(with_rows(abi::ActionEulerUpdateArgs{offset(action), offset(velocity), offset(keep_mask),
         offset(padding_velocity), delta_t}, rows)));
}
#endif

#ifdef RPU_HAS_SOURCE_ACTION_FUSION
namespace fusion = rpu_ops::action_fusion;

// Bind a fused plan (named program, all registers, per-launch counter resets)
// and enqueue it on all eight cores with eight resident warps.
inline void launch_fusion(const fusion::Plan& plan) {
    TORCH_CHECK(plan.cores == 8, "Wall Action fused program requires eight cores");
    auto* kernel = GET_KERNEL(plan.name);
    TORCH_CHECK(kernel != nullptr, "Wall Action fused program is unavailable: ",
                plan.name);
    const auto rc = fusion::apply(*kernel, plan);
    TORCH_CHECK(rc == 0, "Wall Action fused parameter binding failed for ",
                plan.name, ": rc=", rc);
    auto* queue = GET_QUEUE(8);
    queue->set_broadcast_mode(true);
    queue->enqueu_kernel(*kernel, {plan.grid[0], plan.grid[1], plan.grid[2]},
                        {0, 1, 2, 3, 4, 5, 6, 7});
}

// output = silu(input x gate_w^T) * (input x up_w^T).
inline void gate_up_silu(std::uint32_t input, const at::Tensor& gate_w,
                         const at::Tensor& up_w, std::uint32_t output, std::uint32_t rows = 32) {
    launch_fusion(fusion::gate_up_silu(with_rows(fusion::GateUpSiluArgs{offset(input), offset(output), ddr(gate_w, "Wall Action gate weight"),
         ddr(up_w, "Wall Action up weight")}, rows)));
}

// planes = [q|k|v|gate] projections of input; q/k get QK RMSNorm + M-RoPE.
inline void qkv_rope(std::uint32_t input, const at::Tensor& qkvg_w,
                     std::uint32_t planes, std::uint32_t qk_norm_w,
                     const at::Tensor& cosine, const at::Tensor& sine,
                     std::uint32_t position, float epsilon, std::uint32_t rows = 32) {
    TORCH_CHECK(cosine.dim() == 2 && cosine.size(1) == 32 &&
                    cosine.sizes() == sine.sizes(),
                "Wall Action fused M-RoPE tables must match [rows,32]");
    launch_fusion(fusion::qkv_rope(with_rows(fusion::QkvRopeArgs{offset(input), offset(planes), offset(qk_norm_w),
         ddr(qkvg_w, "Wall Action packed q/k/v/gate weight"),
         ddr(cosine, "Wall Action M-RoPE cosine"),
         ddr(sine, "Wall Action M-RoPE sine"),
         static_cast<std::uint32_t>(cosine.size(0)), position, epsilon}, rows)));
}

// Whether the fused down program can split clean RTC rows (M16 only).
inline bool fusion_rtc_available(std::int64_t rows) {
#ifdef RPU_OPS_HAS_ACTION_FUSION_RTC
    return rows == 16;
#else
    (void)rows;
    return false;
#endif
}

// Row GEMM + TP8 all-reduce + residual gate (gate_row) + next adaptive
// RMSNorm (next_row). With next2_row, also the following identity layer's
// residual gate (Z -> norm_out) and adaptive RMSNorm (W -> w_out).
// Modulation rows are 256-byte aligned DDR addresses. With rtc_rows > 0 they
// address clean rows of the [..,2,3072] pair layout and rows [0, rtc_rows)
// use them; the program reads every other row's step-condition pair entry.
inline void down_allreduce_rmsnorm(
    std::uint32_t input, const at::Tensor& weight, std::uint32_t partial,
    std::uint32_t residual, std::uint32_t stream, std::uint32_t norm_out,
    std::uint64_t gate_row, std::uint64_t next_row, float epsilon,
    unsigned global_counter, std::uint64_t next2_row = 0,
    std::uint32_t w_out = 0, std::uint32_t rows = 32,
    float normalization_scale = 1.0f, std::uint32_t rtc_rows = 0) {
    fusion::DownAllReduceNormArgs args{
        offset(input), offset(partial), offset(residual), offset(stream),
        offset(norm_out), ddr(weight, "Wall Action row weight"), gate_row,
        next_row, epsilon, global_counter};
    if (next2_row != 0) {
        args.next2_row = next2_row;
        args.w_out = offset(w_out);
    }
    if (rtc_rows != 0) {
        TORCH_CHECK(fusion_rtc_available(rows),
                    "Wall RTC Action fusion requires M16 and an rpu_ops SDK "
                    "with RPU_OPS_HAS_ACTION_FUSION_RTC");
#ifdef RPU_OPS_HAS_ACTION_FUSION_RTC
        args.rtc_rows = rtc_rows;
#endif
    }
    launch_fusion(fusion::down_allreduce_rmsnorm(
        with_normalization_scale(with_rows(args, rows), normalization_scale)));
}
#else
[[noreturn]] inline void fusion_unavailable() {
    TORCH_CHECK(false, "Wall Action fused operators require an rpu_ops SDK "
                       "with rpu_ops/action_fusion_abi.hpp");
}
inline void gate_up_silu(std::uint32_t, const at::Tensor&, const at::Tensor&,
                         std::uint32_t, std::uint32_t rows = 32) { fusion_unavailable(); }
inline void qkv_rope(std::uint32_t, const at::Tensor&, std::uint32_t,
                     std::uint32_t, const at::Tensor&, const at::Tensor&,
                     std::uint32_t, float, std::uint32_t rows = 32) { fusion_unavailable(); }
inline bool fusion_rtc_available(std::int64_t) { return false; }
inline void down_allreduce_rmsnorm(
    std::uint32_t, const at::Tensor&, std::uint32_t, std::uint32_t,
    std::uint32_t, std::uint32_t, std::uint64_t, std::uint64_t, float,
    unsigned, std::uint64_t = 0, std::uint32_t = 0, std::uint32_t rows = 32,
    float normalization_scale = 1.0f, std::uint32_t rtc_rows = 0) { fusion_unavailable(); }
#endif

// MXINT8 W8A16 Action programs (rpu_ops kernels/fusion/mxint8 and the
// kernels/quant quantizers): FP16 activations in SPM exactly as the fusion/fp16
// programs see them, INT8 weight tiles with E8M0 scales in DDR, quantized on
// the device from the installed FP16 weights. No activation quantization.
inline bool mxint8_available() {
#ifdef RPU_HAS_SOURCE_ACTION_MXINT8
    return true;
#else
    return false;
#endif
}

#ifdef RPU_HAS_SOURCE_ACTION_MXINT8
namespace mx = rpu_ops::mxint8;

inline std::uint64_t mx_ddr(const at::Tensor& tensor, std::uint64_t bytes,
                            const char* role) {
    TORCH_CHECK(tensor.defined() && tensor.device().type() == at::kPrivateUse1 &&
                    tensor.scalar_type() == at::kByte && tensor.is_contiguous() &&
                    static_cast<std::uint64_t>(tensor.nbytes()) == bytes,
                role, " must be a contiguous ", bytes, "-byte uint8 RPU tensor");
    const auto address = ::rhino_lkn::RpuGetDevAddr(tensor.data_ptr());
    TORCH_CHECK((address & 0xffU) == 0,
                role, " requires a 256-byte aligned DDR address");
    return address;
}

// Install-time weight quantization, DDR to DDR: FP16 production tiles of a
// column-parallel (K = 1024, blocks = N/128) or row-parallel (K = 2048,
// blocks = N/32) weight into the MXINT8 tiles and E8M0 scales.
inline void quant_weight(const at::Tensor& src, const at::Tensor& q,
                         const at::Tensor& e8m0, std::uint32_t blocks, bool column) {
    const std::uint64_t rows = (column ? 128ULL : 32ULL) * blocks;
    const std::uint64_t k = column ? 1024 : 2048;
    TORCH_CHECK(static_cast<std::uint64_t>(src.numel()) == rows * k,
                "Wall Action MXINT8 weight quantizer source size mismatch");
    const mx::QuantWeightArgs args{ddr(src, "Wall Action FP16 weight"),
        mx_ddr(q, rows * k, "Wall Action MXINT8 weight"),
        mx_ddr(e8m0, rows * k / mx::kBlock, "Wall Action MXINT8 weight scale"), blocks};
    launch_fusion(column ? mx::quant_col_weight(args) : mx::quant_row_weight(args));
}

// FP16 [rows,k] -> INT8 q, FP16 2^e slots and (e + 133) slots.
inline void quant_rows(std::uint32_t x, std::uint32_t q, std::uint32_t scale,
                       std::uint32_t e8m0, std::uint32_t rows, std::uint32_t k) {
    launch_fusion(mx::quant_rows({offset(x), offset(q), offset(scale),
                                  offset(e8m0), rows, k}));
}

// h = silu(A Wg^T) * (A Wu^T): FP16 A and h, MXINT8 weights.
inline void gate_up_silu_mxint8(
    std::uint32_t a, const at::Tensor& gate, const at::Tensor& gate_scale,
    const at::Tensor& up, const at::Tensor& up_scale, std::uint32_t out) {
    launch_fusion(mx::gate_up_silu({offset(a),
        mx_ddr(gate, mx::kWeight, "Wall Action MXINT8 gate weight"),
        mx_ddr(up, mx::kWeight, "Wall Action MXINT8 up weight"),
        mx_ddr(gate_scale, mx::kWeightScales, "Wall Action MXINT8 gate scale"),
        mx_ddr(up_scale, mx::kWeightScales, "Wall Action MXINT8 up scale"),
        offset(out)}));
}

// FP16 [q|k|v|gate] planes of FP16 A; q/k get QK RMSNorm + M-RoPE.
inline void qkv_rope_mxint8(
    std::uint32_t a, const at::Tensor& qkvg, const at::Tensor& qkvg_scale,
    std::uint32_t planes, std::uint32_t qk_norm_w, const at::Tensor& cosine,
    const at::Tensor& sine, std::uint32_t position, float epsilon) {
    TORCH_CHECK(cosine.dim() == 2 && cosine.size(1) == 32 &&
                    cosine.sizes() == sine.sizes(),
                "Wall Action fused M-RoPE tables must match [rows,32]");
    mx::QkvRopeArgs args{offset(a), offset(planes), offset(qk_norm_w),
        mx_ddr(qkvg, 4 * mx::kWeight, "Wall Action MXINT8 q/k/v/gate weight"),
        mx_ddr(qkvg_scale, 4 * mx::kWeightScales, "Wall Action MXINT8 q/k/v/gate scale"),
        ddr(cosine, "Wall Action M-RoPE cosine"),
        ddr(sine, "Wall Action M-RoPE sine"),
        static_cast<std::uint32_t>(cosine.size(0)), position, epsilon};
    launch_fusion(mx::qkv_rope(args));
}

// down_allreduce_rmsnorm (M16) with MXINT8 weights; every SPM operand and
// output is the FP16 program's.
inline void down_allreduce_rmsnorm_mxint8(
    std::uint32_t a, const at::Tensor& weight, const at::Tensor& weight_scale,
    std::uint32_t partial, std::uint32_t residual, std::uint32_t stream,
    std::uint32_t norm_out, std::uint64_t gate_row, std::uint64_t next_row,
    float epsilon, unsigned global_counter, std::uint64_t next2_row,
    std::uint32_t w_out, float normalization_scale, std::uint32_t rtc_rows) {
    mx::DownAllReduceNormArgs args{};
    args.a = offset(a);
    args.partial = offset(partial); args.residual = offset(residual);
    args.stream = offset(stream); args.norm_out = offset(norm_out);
    args.weight = mx_ddr(weight, mx::kWeight, "Wall Action MXINT8 row weight");
    args.weight_scale = mx_ddr(weight_scale, mx::kWeightScales,
                               "Wall Action MXINT8 row weight scale");
    args.gate_row = gate_row; args.next_row = next_row;
    args.epsilon = epsilon; args.global_counter = global_counter;
    if (next2_row != 0) {
        args.next2_row = next2_row;
        args.w_out = offset(w_out);
    }
    args.normalization_scale = normalization_scale;
    args.rtc_rows = rtc_rows;
    launch_fusion(mx::down_allreduce_rmsnorm(args));
}
#ifdef RPU_HAS_SOURCE_ACTION_MXINT8_SPM
inline bool mxint8_spm_available() { return true; }

inline void gate_up_silu_mxint8_spm(
    std::uint32_t a, std::uint32_t gate_w, std::uint32_t gate_scale,
    std::uint32_t up_w, std::uint32_t up_scale, std::uint32_t out) {
    launch_fusion(mx::gate_up_silu_spm({offset(a),
        offset(gate_w), offset(up_w), offset(gate_scale), offset(up_scale),
        offset(out)}));
}

inline void qkv_rope_mxint8_spm(
    std::uint32_t a, std::uint32_t qkvg, std::uint32_t qkvg_scale,
    std::uint32_t planes, std::uint32_t qk_norm_w, const at::Tensor& cosine,
    const at::Tensor& sine, std::uint32_t position, float epsilon) {
    TORCH_CHECK(cosine.dim() == 2 && cosine.size(1) == 32 &&
                    cosine.sizes() == sine.sizes(),
                "Wall Action fused M-RoPE tables must match [rows,32]");
    launch_fusion(mx::qkv_rope_spm({offset(a), offset(planes),
        offset(qk_norm_w), offset(qkvg), offset(qkvg_scale),
        ddr(cosine, "Wall Action M-RoPE cosine"),
        ddr(sine, "Wall Action M-RoPE sine"),
        static_cast<std::uint32_t>(cosine.size(0)), position, epsilon}));
}

inline void down_allreduce_rmsnorm_mxint8_spm(
    std::uint32_t a, std::uint32_t weight, std::uint32_t weight_scale,
    std::uint32_t partial, std::uint32_t residual, std::uint32_t stream,
    std::uint32_t norm_out, std::uint64_t gate_row, std::uint64_t next_row,
    float epsilon, unsigned global_counter, std::uint64_t next2_row,
    std::uint32_t w_out, float normalization_scale, std::uint32_t rtc_rows) {
    mx::DownAllReduceNormSpmArgs args{};
    args.a = offset(a);
    args.partial = offset(partial); args.residual = offset(residual);
    args.stream = offset(stream); args.norm_out = offset(norm_out);
    args.weight = offset(weight);
    args.weight_scale = offset(weight_scale);
    args.gate_row = gate_row; args.next_row = next_row;
    args.epsilon = epsilon; args.global_counter = global_counter;
    if (next2_row != 0) {
        args.next2_row = next2_row;
        args.w_out = offset(w_out);
    }
    args.normalization_scale = normalization_scale;
    args.rtc_rows = rtc_rows;
    launch_fusion(mx::down_allreduce_rmsnorm_spm(args));
}
#else
inline bool mxint8_spm_available() { return false; }
[[noreturn]] inline void mxint8_spm_unavailable() {
    TORCH_CHECK(false, "Wall Action MXINT8 SPM staging requires an rpu_ops "
                       "SDK with the _spm MXINT8 plans and a rebuilt RhinoForge");
}
inline void gate_up_silu_mxint8_spm(
    std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
    std::uint32_t, std::uint32_t) { mxint8_spm_unavailable(); }
inline void qkv_rope_mxint8_spm(
    std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
    std::uint32_t, const at::Tensor&, const at::Tensor&, std::uint32_t,
    float) { mxint8_spm_unavailable(); }
inline void down_allreduce_rmsnorm_mxint8_spm(
    std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
    std::uint32_t, std::uint32_t, std::uint32_t, std::uint64_t,
    std::uint64_t, float, unsigned, std::uint64_t, std::uint32_t, float,
    std::uint32_t) { mxint8_spm_unavailable(); }
#endif
#else
[[noreturn]] inline void mxint8_unavailable() {
    TORCH_CHECK(false, "Wall Action MXINT8 requires an rpu_ops SDK with "
                       "rpu_ops/mxint8_abi.hpp and a rebuilt RhinoForge");
}
inline bool mxint8_spm_available() { return false; }
inline void gate_up_silu_mxint8_spm(
    std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
    std::uint32_t, std::uint32_t) { mxint8_unavailable(); }
inline void qkv_rope_mxint8_spm(
    std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
    std::uint32_t, const at::Tensor&, const at::Tensor&, std::uint32_t,
    float) { mxint8_unavailable(); }
inline void down_allreduce_rmsnorm_mxint8_spm(
    std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
    std::uint32_t, std::uint32_t, std::uint32_t, std::uint64_t,
    std::uint64_t, float, unsigned, std::uint64_t, std::uint32_t, float,
    std::uint32_t) { mxint8_unavailable(); }
inline void quant_weight(const at::Tensor&, const at::Tensor&, const at::Tensor&,
                         std::uint32_t, bool) { mxint8_unavailable(); }
inline void quant_rows(std::uint32_t, std::uint32_t, std::uint32_t,
                       std::uint32_t, std::uint32_t, std::uint32_t) { mxint8_unavailable(); }
inline void gate_up_silu_mxint8(std::uint32_t, const at::Tensor&,
                               const at::Tensor&, const at::Tensor&,
                               const at::Tensor&, std::uint32_t) { mxint8_unavailable(); }
inline void qkv_rope_mxint8(std::uint32_t, const at::Tensor&, const at::Tensor&,
                           std::uint32_t, std::uint32_t, const at::Tensor&,
                           const at::Tensor&, std::uint32_t,
                           float) { mxint8_unavailable(); }
inline void down_allreduce_rmsnorm_mxint8(
    std::uint32_t, const at::Tensor&, const at::Tensor&, std::uint32_t,
    std::uint32_t, std::uint32_t, std::uint32_t, std::uint64_t,
    std::uint64_t, float, unsigned, std::uint64_t, std::uint32_t, float,
    std::uint32_t) { mxint8_unavailable(); }
#endif

#ifndef RPU_HAS_SOURCE_ACTION
[[noreturn]] inline void unavailable() {
    TORCH_CHECK(false,
                "Wall Action source operators require the ABI 10 rpu_ops SDK");
}
inline void linear(std::uint32_t, const at::Tensor&, std::uint32_t,
                   std::int64_t, std::int64_t, std::int64_t, int, int,
                   std::uint32_t, bool = false) { unavailable(); }
inline void adaptive_rmsnorm(std::uint32_t, std::uint32_t, std::uint32_t,
                             float, std::uint32_t rows = 32,
                             float normalization_scale = 1.0f) { unavailable(); }
inline void residual_gate(std::uint32_t, std::uint32_t, std::uint32_t,
                          std::uint32_t, std::uint32_t rows = 32) { unavailable(); }
inline void silu_mul(std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t rows = 32) {
    unavailable();
}
inline void reduce(std::uint32_t, std::uint32_t, std::uint32_t rows = 32) { unavailable(); }
inline void qk_rmsnorm_mrope(std::uint32_t, std::uint32_t, std::uint32_t,
                             const at::Tensor&, const at::Tensor&,
                             std::uint32_t, float, std::uint32_t rows = 32) { unavailable(); }
inline void cache_insert(std::uint32_t, const at::Tensor&, std::uint32_t,
                         bool, std::uint32_t rows = 32) { unavailable(); }
inline void masked_sdpa(std::uint32_t, std::uint32_t, std::uint32_t,
                        const at::Tensor&, const at::Tensor&,
                        std::uint32_t, std::uint32_t rows = 32) { unavailable(); }
inline void sigmoid_mul(std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t rows = 32) {
    unavailable();
}
inline void euler_update(std::uint32_t, std::uint32_t, std::uint32_t,
                         std::uint32_t, float, std::uint32_t rows = 32) { unavailable(); }
#endif

}  // namespace qwen35_action_source
