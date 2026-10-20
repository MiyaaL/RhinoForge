#pragma once

// Model-local source dispatch for the bounded Wall Qwen3.5 language prefill.
//
// This seam deliberately contains only operators whose source ABI consumes the
// buffers and weight layouts already owned by Qwen3_5Model.  Packed projection,
// RoPE-table, KV-cache, and Attention candidates belong to later integration
// stages and must not be added here without their storage/lifecycle bridges.
#include "rpu_source_ops.h"
#include "rpu_ops.h"
#include "rpu_eltwise.h"

#ifdef RPU_HAS_SOURCE_LANG
#include <rpu_ops/conv_abi.hpp>
#include <rpu_ops/kernel_abi.hpp>
#include <rpu_ops/vision_aux_abi.hpp>
#endif
#ifdef RPU_HAS_SOURCE_LANG_FUSION
#include <rpu_ops/lang_conv_silu_prefill_abi.hpp>
#include <rpu_ops/lang_gdr_prefill_abi.hpp>
#endif

#include <array>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace qwen35_lang_source {

inline bool base_enabled(bool action_mode) {
#ifdef RPU_HAS_SOURCE_LANG
    return !action_mode && rpu_source_ops::configuration().lang;
#else
    (void)action_mode;
    return false;
#endif
}

// Bounded host dispatch scope belongs to one native handle's forward. It does
// not change process source selection or another policy's admitted envelope.
inline thread_local bool v1010_prefill_scope = false;
class PrefillEnvelopeScope {
    bool previous_;
public:
    explicit PrefillEnvelopeScope(bool enabled) : previous_(v1010_prefill_scope) {
        v1010_prefill_scope = enabled;
    }
    ~PrefillEnvelopeScope() { v1010_prefill_scope = previous_; }
};
inline int64_t max_prefill_rows() { return v1010_prefill_scope ? 512 : 384; }
inline bool prefill_rows(int64_t rows) {
    return rows >= 64 && rows <= max_prefill_rows() && rows % 64 == 0;
}

inline bool fusion_enabled(bool action_mode) {
    return !action_mode && rpu_source_ops::lang_fusion_enabled();
}

#ifdef RPU_HAS_SOURCE_LANG_FUSION
inline std::uint64_t fusion_scratch_bytes(int64_t maximum_rows = 384) {
#ifdef RPU_HAS_SOURCE_LANG_DYNAMIC_SCRATCH
    return rpu_ops::fusion::gdr_scratch_bytes_for_rows(static_cast<unsigned>(maximum_rows));
#else
    (void)maximum_rows;
    return rpu_ops::fusion::gdr_scratch_bytes;
#endif
}
template <class Kernel>
inline void reset_fusion_counters(Kernel&,
        const rpu_ops::fusion::ConvPrefillPlan&) {}
template <class Kernel>
inline void reset_fusion_counters(Kernel& kernel,
        const rpu_ops::fusion::GdrPrefillPlan& plan) {
    for (unsigned id : plan.zero_counters)
        TORCH_CHECK(kernel.set_regs(128 + 2 * id, std::uint32_t{0}) == 0,
                    "Fusion counter reset failed");
}
template <class Plan>
inline void launch_fusion(const Plan& plan) {
    auto* kernel = GET_KERNEL(plan.name);
    TORCH_CHECK(kernel, "Missing Wall prefill fusion program: ", plan.name);
    TORCH_CHECK(kernel->reset_regs() == 0, "Fusion reset_regs failed");
    for (unsigned i = 0; i < plan.register_count; ++i)
        TORCH_CHECK(kernel->set_regs(i, plan.regs[i]) == 0,
                    "Fusion parameter binding failed: ", plan.name);
    reset_fusion_counters(*kernel, plan);
    auto* queue = GET_QUEUE(8);
    // The release Launch queue fixes the documented default of eight active
    // warps. GDR's grid has exactly eight resident blocks, including owners.
    queue->set_broadcast_mode(true);
    queue->enqueu_kernel(*kernel,
        {plan.grid[0], plan.grid[1], plan.grid[2]}, {0, 1, 2, 3, 4, 5, 6, 7});
}
#else
inline std::uint64_t fusion_scratch_bytes(int64_t maximum_rows = 384) { (void)maximum_rows; return 0; }
#endif

#ifdef RPU_HAS_SOURCE_LANG
inline thread_local bool diagnostic_input_rmsnorm_allow = false;

inline bool selected(rpu_source_ops::LangOp op, bool action_mode) {
    const auto& source = rpu_source_ops::configuration();
    if (op == rpu_source_ops::LangOp::RmsNorm &&
        std::getenv("RPU_QWEN35_DIAG_RMSNORM_GDN_ONLY") != nullptr &&
        !diagnostic_input_rmsnorm_allow) return false;
    return !action_mode && source.lang && source.lang_ops.selected(op);
}
#endif

#ifdef RPU_HAS_SOURCE_LANG
namespace abi = rpu_ops::abi;

inline std::uint32_t offset(std::uint32_t address) {
    return abi::local_spm_offset(address);
}

inline std::uint64_t ddr(const at::Tensor& tensor, const char* operation) {
    TORCH_CHECK(tensor.defined() &&
                    tensor.device().type() == at::kPrivateUse1 &&
                    tensor.scalar_type() == at::kHalf &&
                    tensor.is_contiguous(),
                "Wall language source ", operation,
                " requires a contiguous FP16 RPU weight");
    const auto address =
        ::rhino_lkn::RpuGetDevAddr(tensor.data_ptr<c10::Half>());
    TORCH_CHECK(address != 0 && address % 256 == 0,
                "Wall language source ", operation,
                " requires a nonzero 256-byte-aligned DDR weight");
    return address;
}

inline void launch(abi::LaunchPlan plan, const char* operation) {
    TORCH_CHECK(abi::version == 10 || abi::version == 11,
                "Wall language source integration requires rpu_ops ABI 10 or 11");
    TORCH_CHECK(plan.cores == 8,
                "Wall language source ", operation,
                " requires an eight-core launch plan");
    const std::string kernel_name = abi::name(plan.entry);
    auto* kernel = GET_KERNEL(kernel_name);
    TORCH_CHECK(kernel != nullptr,
                "Wall language source program is unavailable for ",
                operation, ": ", kernel_name);
    TORCH_CHECK(abi::apply(*kernel, plan) == 0,
                "Wall language source parameter binding failed for ",
                operation);
    auto* queue = GET_QUEUE(8);
    queue->set_broadcast_mode(true);
    queue->enqueu_kernel(
        *kernel, {plan.grid[0], plan.grid[1], plan.grid[2]},
        {0, 1, 2, 3, 4, 5, 6, 7});
}
#endif

// Transpose only the bounded Wall GDN [64,2,1/128] and [2,64,128]
// local-SPM layouts. Each physical core owns its own storage at this offset.
inline bool transpose_nbc_gdn(std::uint32_t input, std::uint32_t output,
                              int64_t b, int64_t n, int64_t c,
                              bool action_mode) {
#ifdef RPU_HAS_SOURCE_LANG
    if (!selected(rpu_source_ops::LangOp::Transpose, action_mode)) return false;
    if (!((b == 64 && n == 2 && (c == 1 || c == 128)) ||
          (b == 2 && n == 64 && c == 128))) return false;
    launch(abi::lang_transpose_nbc_f16({
               offset(output), offset(input),
               static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(n),
               static_cast<std::uint32_t>(c)}),
           "GDN N/B transpose");
    return true;
#else
    (void)input; (void)output; (void)b; (void)n; (void)c;
    (void)action_mode;
    return false;
#endif
}

// Copy the exact Wall GDN last-axis slices in one TP8 broadcast launch.
// The release helper emits eight per-core launches for the same operation.
inline bool slice_last_gdn(std::uint32_t input, std::uint32_t output,
                           const std::vector<int64_t>& input_shape,
                           const std::vector<int64_t>& output_shape,
                           const std::vector<int64_t>& start,
                           bool action_mode) {
#ifdef RPU_HAS_SOURCE_LANG
    if (!selected(rpu_source_ops::LangOp::Slice, action_mode)) return false;
    const bool padded_gate =
        input_shape.size() == 2 && output_shape.size() == 2 &&
        start.size() == 2 && start[0] == 0 && start[1] == 0 &&
        input_shape[0] == output_shape[0] &&
        input_shape[0] >= 64 && input_shape[0] <= max_prefill_rows() &&
        input_shape[0] % 64 == 0 && input_shape[1] == 16 &&
        output_shape[1] == 2;
    const bool chunk_last =
        input_shape.size() == 2 && output_shape.size() == 2 &&
        start.size() == 2 && start[0] == 0 && start[1] == 63 &&
        input_shape[0] == 2 && output_shape[0] == 2 &&
        input_shape[1] == 64 && output_shape[1] == 1;
    if (!padded_gate && !chunk_last) return false;
    launch(abi::lang_slice_last_f16({
               offset(output), offset(input),
               static_cast<std::uint32_t>(input_shape[0]),
               static_cast<std::uint32_t>(input_shape[1]),
               static_cast<std::uint32_t>(output_shape[1]),
               static_cast<std::uint32_t>(start[1])}),
           "GDN last-dimension slice");
    return true;
#else
    (void)input; (void)output; (void)input_shape; (void)output_shape;
    (void)start; (void)action_mode;
    return false;
#endif
}

// Return true only when this exact linear was emitted through the source ABI.
// Gate/up and every packed projection intentionally fall through.
inline bool linear(const at::Tensor& weight, std::uint32_t input,
                   std::uint32_t output, int64_t rows, int64_t n, int64_t k,
                   int partition, int cores, std::uint32_t bias,
                   bool action_mode) {
#ifdef RPU_HAS_SOURCE_LANG
    if (!base_enabled(action_mode) || !prefill_rows(rows)) {
        return false;
    }
    abi::Entry entry;
    std::uint64_t expected_elements = 0;
    const char* operation = nullptr;
    if (selected(rpu_source_ops::LangOp::O, action_mode) &&
        partition == 0 && n == 2048 && k == 2048) {
        entry = abi::Entry::LangO;
        expected_elements = 2048ULL * 2048ULL;
        operation = "O projection";
    } else if (selected(rpu_source_ops::LangOp::Down, action_mode) &&
               partition == 0 && n == 2048 && k == 6144) {
        entry = abi::Entry::LangDown;
        expected_elements = 2048ULL * 6144ULL;
        operation = "down projection";
    } else {
        return false;
    }
    TORCH_CHECK(cores == 8 && bias == 0,
                "selected Wall language ", operation,
                " requires eight cores and no bias");
    TORCH_CHECK(static_cast<std::uint64_t>(weight.numel()) == expected_elements,
                "Wall language source ", operation,
                " weight element count mismatch: expected ",
                expected_elements, ", got ", weight.numel());
    launch(abi::lang_gemm({
               entry,
               std::array<std::uint32_t, 6>{offset(output), 0, 0, 0, 0, 0},
               offset(input), static_cast<std::uint32_t>(rows),
               ddr(weight, operation)}),
           operation);
    return true;
#else
    (void)weight; (void)input; (void)output; (void)rows; (void)n; (void)k;
    (void)partition; (void)cores; (void)bias; (void)action_mode;
    return false;
#endif
}

#ifdef RPU_HAS_SOURCE_LANG_MXINT8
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

// MXINT8 W8A16 row-parallel O/down GEMMs: FP16 activations in SPM exactly as
// the FP16 programs see them, INT8 weight tiles with E8M0 scales in DDR.
// The row-parallel INT8 tiles are a permutation of the full [n, k] weight
// (each core holds its k/8 column slice), so the tensor is n*k bytes — unlike
// the column entries, whose per-core [n, k] slices only cover k/8 columns each
// and whose ABI shape.k is the full K.
// Returns false (like linear) when this exact site is not an admitted
// MXINT8 profile, so the caller falls back to the FP16 source path.
inline bool linear_mxint8(const at::Tensor& weight, const at::Tensor& scales,
                          std::uint32_t input, std::uint32_t output,
                          int64_t rows, int64_t n, int64_t k, int partition,
                          int cores, bool action_mode) {
    if (!base_enabled(action_mode) || !prefill_rows(rows)) {
        return false;
    }
    abi::Entry entry;
    std::uint64_t expected_bytes = 0, scale_bytes = 0;
    const char* operation = nullptr;
    if (selected(rpu_source_ops::LangOp::O, action_mode) &&
        partition == 0 && n == 2048 && k == 2048) {
        entry = abi::Entry::LangOMxint8;
        expected_bytes = 2048ULL * 2048;
        scale_bytes = 4ULL * 2048 * 16;
        operation = "O projection";
    } else if (selected(rpu_source_ops::LangOp::Down, action_mode) &&
               partition == 0 && n == 2048 && k == 6144) {
        entry = abi::Entry::LangDownMxint8;
        expected_bytes = 2048ULL * 6144;
        scale_bytes = 4ULL * 2048 * 64;
        operation = "down projection";
    } else {
        return false;
    }
    TORCH_CHECK(cores == 8,
                "selected Wall language MXINT8 ", operation,
                " requires eight cores");
    launch(abi::lang_gemm({
               entry,
               std::array<std::uint32_t, 6>{offset(output), 0, 0, 0, 0, 0},
               offset(input), static_cast<std::uint32_t>(rows),
               mx_ddr(weight, expected_bytes, "Wall language MXINT8 weight"),
               mx_ddr(scales, scale_bytes,
                      "Wall language MXINT8 weight scale")}),
           operation);
    return true;
}
#else
[[noreturn]] inline void lang_mxint8_unavailable() {
    TORCH_CHECK(false, "Wall language MXINT8 requires an rpu_ops SDK with the "
                       "language MXINT8 GEMMs and a rebuilt RhinoForge");
}
inline bool linear_mxint8(const at::Tensor&, const at::Tensor&,
                          std::uint32_t, std::uint32_t, int64_t, int64_t,
                          int64_t, int, int, bool) {
    lang_mxint8_unavailable();
}
#endif

inline void rmsnorm(std::uint32_t input, std::uint32_t output,
                    std::uint32_t weight, int64_t rows, int64_t cols,
                    double epsilon, bool action_mode) {
    try {
#ifdef RPU_HAS_SOURCE_LANG
    const bool exact_shape =
        (cols == 2048 && prefill_rows(rows)) ||
        (cols == 256 && prefill_rows(rows)) ||
        (cols == 128 && rows >= 128 && rows <= 2 * max_prefill_rows() && rows % 128 == 0) ||
        ((rows == 1 || rows == 2) &&
         (cols == 128 || cols == 256 || cols == 2048));
    if (selected(rpu_source_ops::LangOp::RmsNorm, action_mode) && exact_shape) {
        launch(abi::rmsnorm_f16({
                   offset(output), offset(input), offset(weight),
                   static_cast<std::uint32_t>(rows),
                   static_cast<std::uint32_t>(cols),
                   static_cast<float>(epsilon)}),
               "RMSNorm");
        return;
    }
#endif
    rpu_launch_rmsnorm_spm_kernel(
        input, output, weight, rows, cols, epsilon);
    } catch (const std::invalid_argument& error) {
        TORCH_CHECK(false, "Wall language RMSNorm rows=", rows,
                    " cols=", cols, " epsilon=", epsilon,
                    " action_mode=", action_mode, ": ", error.what());
    }
}

// Only the Wall GDN prefill site uses the bounded small-activation kernel.
// All other RMSNorm sites retain the generic source/release selector above.
inline void gdn_rmsnorm(std::uint32_t input, std::uint32_t output,
                        std::uint32_t weight, int64_t rows, int64_t cols,
                        double epsilon, bool action_mode) {
#ifdef RPU_HAS_SOURCE_LANG
    // Decode has only a few GDN rows and retains the existing release path.
    if (selected(rpu_source_ops::LangOp::RmsNorm, action_mode) &&
        cols == 128 && rows >= 128 && rows <= 2 * max_prefill_rows() &&
        rows % 128 == 0 && epsilon == 1.0e-6) {
        try {
        launch(abi::rmsnorm_gdn_f16({
                   offset(output), offset(input), offset(weight),
                   static_cast<std::uint32_t>(rows),
                   static_cast<std::uint32_t>(cols),
                   static_cast<float>(epsilon)}),
               "GDN RMSNorm");
        } catch (const std::invalid_argument& error) {
            TORCH_CHECK(false, "Wall language GDN RMSNorm rows=", rows,
                        " cols=", cols, " epsilon=", epsilon,
                        ": ", error.what());
        }
        return;
    }
#endif
    rmsnorm(input, output, weight, rows, cols, epsilon, action_mode);
}

inline void all_reduce(std::uint32_t input, std::uint32_t residual,
                       std::uint32_t output, int64_t rows, int64_t cols,
                       int input_cores, int output_cores,
                       unsigned sync_epoch, bool action_mode) {
#ifdef RPU_HAS_SOURCE_LANG
    if (selected(rpu_source_ops::LangOp::AllReduce, action_mode) &&
        prefill_rows(rows) && cols == 2048) {
        TORCH_CHECK(input_cores == 8 && output_cores == 8,
                    "selected Wall language all-reduce requires TP8 input "
                    "and output");
        launch(abi::all_reduce_residual({
                   offset(output), offset(input), offset(residual),
                   static_cast<std::uint32_t>(rows), 0,
                   static_cast<unsigned>(cols), true, sync_epoch}),
               "all-reduce residual");
        return;
    }
#endif
    rpu_launch_all_reduce_sum_residual_kernel(
        input, residual, output, rows, cols, input_cores, output_cores);
}

inline void conv_prefill(std::uint32_t pad, std::uint32_t carry,
                         std::uint32_t halo, const at::Tensor& weight,
                         int64_t batch, int64_t local_dim,
                         int64_t kernel_size, int64_t rows, int cores,
                         bool action_mode) {
#ifdef RPU_HAS_SOURCE_LANG
    // Convolution consumes the real-token length (Lv), not the padded physical
    // prefix bucket. Lv may be any value in this interval; Lv==1 uses step.
    const bool exact_shape = batch == 1 && local_dim == 256 &&
        kernel_size == 4 && rows >= 2 && rows <= max_prefill_rows();
    if (selected(rpu_source_ops::LangOp::Conv, action_mode) && exact_shape) {
        TORCH_CHECK(cores == 8,
                    "selected Wall language prefill convolution requires TP8");
        TORCH_CHECK(weight.numel() == 8 * 4 * 256,
                    "Wall language source prefill convolution weight shape "
                    "must contain 8*4*256 elements");
        launch(abi::causal_depthwise_conv1d_prefill({
                   offset(pad), offset(carry), offset(halo),
                   ddr(weight, "causal depthwise prefill"),
                   static_cast<unsigned>(rows)}),
               "causal depthwise prefill");
        return;
    }
#endif
    rpu_launch_fla_conv1d_prefill_spm_kernel(
        pad, carry, halo, weight.data_ptr<c10::Half>(), batch, local_dim,
        kernel_size, rows, cores);
}

inline void conv_step(std::uint32_t state, std::uint32_t input,
                      const at::Tensor& weight, int64_t batch,
                      int64_t local_dim, int64_t kernel_size, int cores,
                      bool action_mode) {
#ifdef RPU_HAS_SOURCE_LANG
    const bool exact_shape = batch == 1 && local_dim == 256 &&
        kernel_size == 4;
    if (selected(rpu_source_ops::LangOp::Conv, action_mode) && exact_shape) {
        TORCH_CHECK(cores == 8,
                    "selected Wall language step convolution requires TP8");
        TORCH_CHECK(weight.numel() == 8 * 4 * 256,
                    "Wall language source step convolution weight shape "
                    "must contain 8*4*256 elements");
        launch(abi::causal_depthwise_conv1d_step({
                   offset(state), offset(input),
                   ddr(weight, "causal depthwise step")}),
               "causal depthwise step");
        return;
    }
#endif
    rpu_launch_fla_conv1d_spm_kernel(
        state, input, weight.data_ptr<c10::Half>(), batch, local_dim,
        kernel_size, cores);
}

inline void cumsum(std::uint32_t input, std::uint32_t output,
                   std::uint32_t workspace, int64_t rows, int64_t cols,
                   int cores, bool action_mode) {
#ifdef RPU_HAS_SOURCE_LANG
    const bool exact_shape = rows >= 2 && rows <= max_prefill_rows() / 32 && rows % 2 == 0 &&
        cols == 64;
    if (selected(rpu_source_ops::LangOp::Scan, action_mode) && exact_shape) {
        TORCH_CHECK(cores == 8,
                    "selected Wall language prefix scan requires TP8");
        launch(abi::cumsum_fp16({offset(output), offset(input),
                                 static_cast<std::uint32_t>(rows)}),
               "GDN prefix scan");
        return;
    }
#endif
    rpu_launch_cumsum_spm_kernel(
        input, output, workspace, rows, cols, cores);
}

inline void unit_tril(std::uint32_t input, std::uint32_t output,
                      int64_t blocks, int cores, bool action_mode) {
#ifdef RPU_HAS_SOURCE_LANG
    const bool exact_shape = blocks >= 2 && blocks <= max_prefill_rows() / 32 &&
        blocks % 2 == 0;
    if (selected(rpu_source_ops::LangOp::Tril, action_mode) && exact_shape) {
        TORCH_CHECK(cores == 8,
                    "selected Wall language triangular inverse requires TP8");
        launch(abi::unit_tril_inv_fp16({
                   offset(output), offset(input),
                   static_cast<std::uint32_t>(blocks)}),
               "GDN unit triangular inverse");
        return;
    }
#endif
    rpu_launch_unit_tril_inv_spm_kernel(input, output, blocks, cores);
}

inline void bmm(std::uint32_t a, std::uint32_t b, std::uint32_t output,
                int64_t m, int64_t n, int64_t k, int64_t batch,
                int cores, BmmMode mode, bool action_mode) {
#ifdef RPU_HAS_SOURCE_LANG
    if (selected(rpu_source_ops::LangOp::Bmm, action_mode) &&
        batch >= 2 && batch <= max_prefill_rows() / 32 && batch % 2 == 0) {
        const auto orientation =
            static_cast<abi::BmmOrientation>(static_cast<unsigned>(mode));
        abi::BmmArgs args{
            offset(output), offset(a), offset(b),
            static_cast<std::uint32_t>(m), static_cast<std::uint32_t>(n),
            static_cast<std::uint32_t>(k),
            static_cast<std::uint32_t>(batch), orientation};
        if (m == 64 && n == 64 && k == 128 &&
            mode == BmmMode::RowByRow) {
            TORCH_CHECK(cores == 8,
                        "selected Wall language fixed BMM requires TP8");
            launch(abi::bmm_fp16_spm_rowrow64(args), "GDN BMM row/row");
            return;
        }
        if (m == 64 && n == 128 && k == 64 &&
            mode == BmmMode::RowByCol) {
            TORCH_CHECK(cores == 8,
                        "selected Wall language fixed BMM requires TP8");
            launch(abi::bmm_fp16_spm_rowcol64k64(args),
                   "GDN BMM row/column K64");
            return;
        }
        if (m == 64 && n == 128 && k == 128 && batch == 2 &&
            mode == BmmMode::RowByCol) {
            TORCH_CHECK(cores == 8,
                        "selected Wall language fixed BMM requires TP8");
            launch(abi::bmm_fp16_spm_rowcol64k128(args),
                   "GDN BMM row/column K128");
            return;
        }
        if (m == 128 && n == 128 && k == 64 && batch == 2 &&
            mode == BmmMode::ColByCol) {
            TORCH_CHECK(cores == 8,
                        "selected Wall language fixed BMM requires TP8");
            launch(abi::bmm_fp16_spm_colcol128(args),
                   "GDN BMM column/column");
            return;
        }
    }
#endif
    rpu_launch_bmm_spm_kernel(
        a, b, output, m, n, k, batch, cores, mode);
}

inline bool silu_selected(int64_t rows, bool action_mode) {
#ifdef RPU_HAS_SOURCE_LANG
    return selected(rpu_source_ops::LangOp::Silu, action_mode) &&
        prefill_rows(rows);
#else
    (void)rows; (void)action_mode;
    return false;
#endif
}

inline bool silu_mul(std::uint32_t x, std::uint32_t y,
                     std::uint32_t output, int64_t elements,
                     int64_t rows, int cores, bool action_mode) {
#ifdef RPU_HAS_SOURCE_LANG
    if (silu_selected(rows, action_mode)) {
        TORCH_CHECK(elements > 0 && elements <= UINT32_MAX &&
                        elements % 256 == 0 && cores == 8,
                    "selected Wall language SiLU-mul requires TP8 and a "
                    "positive 256-aligned element count");
        launch(abi::silu_mul({
                   offset(output), offset(x), offset(y),
                   static_cast<std::uint32_t>(elements),
                   static_cast<unsigned>(cores)}),
               "SiLU multiply");
        return true;
    }
#endif
    (void)x; (void)y; (void)output; (void)elements; (void)rows;
    (void)cores; (void)action_mode;
    return false;
}

inline void fill(std::uint32_t output, int64_t elements, c10::Half value,
                 int cores, bool prefill, bool action_mode) {
#ifdef RPU_HAS_SOURCE_LANG
    if (selected(rpu_source_ops::LangOp::Fill, action_mode) && prefill) {
        TORCH_CHECK(cores == 8 && elements > 0 && elements <= UINT32_MAX,
                    "selected Wall language fill requires TP8 and a positive "
                    "32-bit element count");
        launch(abi::fill({offset(output),
                          static_cast<std::uint32_t>(elements), value.x}),
               "GDN fill");
        return;
    }
#endif
    rpu_launch_fill_spm_kernel(output, elements, value, cores);
}

}  // namespace qwen35_lang_source
