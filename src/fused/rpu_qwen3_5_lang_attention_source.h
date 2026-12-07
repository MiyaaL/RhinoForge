#pragma once

// Source dispatch for the bounded Wall Qwen3.5 language RoPE/cache/attention
// profile. Selection is immutable for the process. Exact source profiles fail
// closed; calls outside those profiles remain on the existing reference path.
#include "rpu_source_ops.h"
#include "rpu_ops.h"
#include "rpu_profile.h"

#ifdef RPU_HAS_SOURCE_LANG
#include <rpu_ops/causal_attention_abi.hpp>
#include <rpu_ops/kernel_abi.hpp>
#include <rpu_ops/library.hpp>
#endif

#include <ATen/ATen.h>
#include <c10/util/Half.h>

#include <cstdint>
#include <string>
#include <vector>

namespace qwen35_lang_attention_source {

inline bool selected(rpu_source_ops::LangOp op, bool action_mode) {
#ifdef RPU_HAS_SOURCE_LANG
    const auto& source = rpu_source_ops::configuration();
    return !action_mode && source.lang && source.lang_ops.selected(op);
#else
    (void)op;
    (void)action_mode;
    return false;
#endif
}

inline bool physical_prefill_bucket(int64_t rows, int64_t maximum_rows = 384) {
    return rows >= 64 && rows <= maximum_rows &&
           (rows % 64 == 0 || (maximum_rows >= 512 && rows == 464));
}

inline bool rope_exact_profile(
        bool action_mode, int64_t position, int64_t physical_rows,
        int64_t chunk_offset, int64_t chunk_rows, int64_t q_heads,
        int64_t kv_heads, int64_t head_dim, int64_t rotary_dim,
        int64_t tensor_parallel, int64_t maximum_rows = 384) {
    return selected(rpu_source_ops::LangOp::Rope, action_mode) &&
        position == 0 && physical_prefill_bucket(physical_rows, maximum_rows) &&
        chunk_offset == 0 && chunk_rows == physical_rows &&
        q_heads == 8 && kv_heads == 8 && head_dim == 256 &&
        rotary_dim == 64 && tensor_parallel == 8;
}

inline bool resident_attention_exact_profile(
        bool action_mode, int64_t position, int64_t physical_rows,
        int64_t chunk_offset, int64_t chunk_rows, int64_t kv_rows,
        int64_t q_heads, int64_t kv_heads, int64_t head_dim,
        int64_t tensor_parallel, bool causal, int64_t maximum_rows = 384) {
    return selected(rpu_source_ops::LangOp::ResidentAttention, action_mode) &&
        selected(rpu_source_ops::LangOp::Cache, action_mode) && causal &&
        position == 0 && physical_prefill_bucket(physical_rows, maximum_rows) &&
        chunk_offset == 0 && chunk_rows == physical_rows &&
        kv_rows == physical_rows && q_heads == 8 &&
        kv_heads == 8 && head_dim == 256 && tensor_parallel == 8;
}

#ifdef RPU_HAS_SOURCE_LANG
namespace abi = rpu_ops::abi;

inline std::uint32_t offset(std::uint32_t address) {
    return abi::local_spm_offset(address);
}

inline void validate_runtime_abi(const char* operation) {
    TORCH_CHECK(
        rpu_ops::library_abi_version() == abi::version,
        "Wall language source ", operation,
        " requires matching feature-probed rpu_ops headers and host library");
}

inline void enqueue(abi::LaunchPlan plan, const char* operation) {
    validate_runtime_abi(operation);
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

inline void partial_rope(
        std::uint32_t tensor, std::uint32_t cosine, std::uint32_t sine,
        int64_t tokens, int64_t table_rows, int64_t position_offset) {
    TORCH_CHECK(tokens > 0 && tokens <= UINT32_MAX &&
                    table_rows > 0 && table_rows <= UINT32_MAX &&
                    position_offset >= 0 && position_offset <= UINT32_MAX,
                "Wall language source partial RoPE dimensions overflow ABI");
    enqueue(
        abi::partial_rope_tp8({
            offset(tensor), offset(tensor), offset(cosine), offset(sine),
            static_cast<std::uint32_t>(tokens), 1, 256, 64,
            static_cast<std::uint32_t>(table_rows),
            static_cast<std::uint32_t>(position_offset)}),
        "partial RoPE");
}

inline void validate_cache_operand(
        const at::Tensor& cache, const char* operation) {
    constexpr int64_t kCapacityBlocks = 49;  // ceil(780 / 16)
    TORCH_CHECK(
        cache.defined() &&
            cache.device().type() == c10::DeviceType::PrivateUse1 &&
            cache.dim() == 7 && cache.size(0) == 1 &&
            cache.size(1) >= kCapacityBlocks && cache.size(2) == 1 &&
            cache.size(3) == 16 && cache.size(4) == 8 &&
            cache.size(5) == 16 && cache.size(6) == 16 &&
            cache.scalar_type() == at::kHalf && cache.is_contiguous(),
        "Wall language source ", operation,
        " requires a contiguous FP16 RPU cache with physical shape "
        "[1,blocks>=49,1,16,8,16,16]");
}

inline void staged_value_cache_insert(
        const at::Tensor& value_cache, std::uint32_t value,
        std::uint32_t resident_value, int64_t rows, int64_t position) {
    validate_runtime_abi("resident staged V-cache insert");
    validate_cache_operand(value_cache, "resident staged V-cache insert");
    TORCH_CHECK(rows > 0 && rows <= UINT32_MAX && position >= 0 &&
                    position <= UINT32_MAX,
                "Wall language source staged V-cache dimensions overflow ABI");
    const auto cache_address = ::rhino_lkn::RpuGetDevAddr(
        value_cache.data_ptr<c10::Half>());
    const auto plan = abi::causal_value_cache_insert_staged({
        offset(value), offset(resident_value), cache_address,
        static_cast<std::uint32_t>(rows),
        static_cast<std::uint32_t>(position)});

    const std::string kernel_name = abi::name(plan.entry);
    auto register_writer =
        RpuKernelGraph::active().stage_kernel_ddr_registers(
            kernel_name,
            std::vector<GraphDdrRegisterOperandSpec>{
                GraphDdrRegisterOperandSpec{
                    GraphDdrRegisterAbi{
                        GraphDdrRegisterRole::ValueCache,
                        GraphDdrRegisterAccess::Write,
                        GraphDdrRegisterEncoding::DevAddrShift8LoHi,
                        4, 5},
                    value_cache}});
    rpu_ddr_flush(value_cache.data_ptr<c10::Half>());
    auto* kernel = GET_KERNEL(kernel_name);
    TORCH_CHECK(kernel != nullptr,
                "Wall language source resident staged V-cache program is "
                "unavailable: ", kernel_name);
    TORCH_CHECK(abi::apply(*kernel, plan) == 0,
                "Wall language source resident staged V-cache parameter "
                "binding failed");
    register_writer.write(*kernel);
    auto* queue = GET_QUEUE(8);
    queue->set_broadcast_mode(true);
    queue->enqueu_kernel(
        *kernel, {plan.grid[0], plan.grid[1], plan.grid[2]},
        {0, 1, 2, 3, 4, 5, 6, 7});
    rpu_ddr_flush(value_cache.data_ptr<c10::Half>());
}

inline void resident_attention(
        std::uint32_t output, std::uint32_t query,
        std::uint32_t key, std::uint32_t resident_value,
        int64_t query_rows, int64_t kv_rows) {
    TORCH_CHECK(query_rows > 0 && query_rows <= UINT32_MAX &&
                    kv_rows > 0 && kv_rows <= UINT32_MAX,
                "Wall language source resident attention dimensions overflow ABI");
    enqueue(
        abi::causal_sdpa_prefix_spm({
            offset(output), offset(query), offset(key),
            offset(resident_value),
            static_cast<std::uint32_t>(query_rows),
            static_cast<std::uint32_t>(kv_rows)}),
        "resident attention");
}
#endif

}  // namespace qwen35_lang_attention_source
