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
