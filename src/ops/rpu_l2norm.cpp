// Row-wise FP16 L2 normalization over [M, D] tensors in SPM.
// Kernel launch ABI:
#include <ATen/ATen.h>
#include <c10/util/Half.h>
#include <cstdint>
#include <vector>

#include "rpu_ops.h"
#include "rpu_spm_allocator.h"
#ifdef RPU_HAS_SOURCE_LANG
#include "rpu_source_ops.h"
#include <rpu_ops/kernel_abi.hpp>
#endif

using namespace ::rhino_lkn;

void rpu_launch_l2norm_spm_kernel(uint32_t in_spm_addr, uint32_t out_spm_addr,
                                  int64_t M, int64_t D, double eps, int num_cores) {
    TORCH_CHECK(M > 0 && D > 0, "rpu_launch_l2norm_spm_kernel: M/D must be positive");
    TORCH_CHECK(num_cores >= 1, "rpu_launch_l2norm_spm_kernel: num_cores must be >= 1");
#ifdef RPU_HAS_SOURCE_LANG
    const auto& source = rpu_source_ops::configuration();
    if (rpu_source_ops::language_graph_build_active && source.lang &&
        source.lang_ops.selected(rpu_source_ops::LangOp::L2norm)) {
        TORCH_CHECK(num_cores == 8 && M <= 65535 && D == 128 && eps == 1e-6,
                    "selected Wall language L2Norm requires TP8 C128 rows "
                    "with epsilon=1e-6, got M=", M, " D=", D);
        const auto plan = rpu_ops::abi::lang_l2norm_f16({
            rpu_ops::abi::local_spm_offset(out_spm_addr),
            rpu_ops::abi::local_spm_offset(in_spm_addr),
            static_cast<std::uint32_t>(M), static_cast<std::uint32_t>(D),
            1.0e-6F});
        auto* source_kernel = GET_KERNEL(rpu_ops::abi::name(plan.entry));
        TORCH_CHECK(source_kernel != nullptr,
                    "selected Wall language L2Norm program is unavailable");
        TORCH_CHECK(rpu_ops::abi::apply(*source_kernel, plan) == 0,
                    "selected Wall language L2Norm ABI application failed");
        auto* source_queue = GET_QUEUE(8);
        source_queue->set_broadcast_mode(true);
        source_queue->enqueu_kernel(*source_kernel,
            {plan.grid[0], plan.grid[1], plan.grid[2]},
            {0, 1, 2, 3, 4, 5, 6, 7});
        return;
    }
#endif
    Kernel_t* kernel = GET_KERNEL(KernelId::L2NORM);
    TORCH_CHECK(kernel != nullptr,
                "Failed to get l2norm kernel from the combined operator asset");

    const c10::Half eps_h = static_cast<c10::Half>(static_cast<float>(eps));
    kernel->reset_regs();
    kernel->set_regs(0, (uint16_t)(in_spm_addr & 0xFFFF));
    kernel->set_regs(1, (uint16_t)(in_spm_addr >> 16));
    kernel->set_regs(2, (uint16_t)(out_spm_addr & 0xFFFF));
    kernel->set_regs(3, (uint16_t)(out_spm_addr >> 16));
    kernel->set_regs(4, (uint16_t)M);
    kernel->set_regs(5, (uint16_t)D);
    kernel->set_regs(6, eps_h.x);

    // num_cores>1: SPMD — every core l2norms its own M rows at the SAME SPM
    // offset (per-core data, e.g. 2 GDN heads/core). broadcast_mode replicates
    // the register params to all cores.
    const uint16_t grid_x = (uint16_t)((M + 15) / 16);
    auto* wq = GET_QUEUE(num_cores);
    wq->set_broadcast_mode(num_cores > 1);
    std::vector<uint8_t> cores;
    for (int i = 0; i < num_cores; ++i) cores.push_back((uint8_t)i);
    wq->enqueu_kernel(*kernel, {grid_x, (uint16_t)1, (uint16_t)1}, cores);
}
