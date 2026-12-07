#include "rpu_ops.h"
#include "rpu_source_ops.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>

#ifdef RPU_HAS_SOURCE_ACTION_PREFIX
#include <rpu_ops/kernel_abi.hpp>
#endif

namespace {

#ifdef RPU_HAS_SOURCE_ACTION_PREFIX
constexpr std::size_t kWallActionFullLayers = 6;
constexpr int64_t kPhysicalRank = 7;

void validate_physical_cache(const at::Tensor& tensor, const char* role,
                             std::size_t layer, int64_t required_blocks,
                             int64_t required_tokens) {
  TORCH_CHECK(tensor.device().type() == at::kPrivateUse1,
              role, " layer ", layer, " must be an RPU tensor");
  TORCH_CHECK(tensor.scalar_type() == at::kHalf,
              role, " layer ", layer, " must be FP16");
  TORCH_CHECK(tensor.is_contiguous(),
              role, " layer ", layer, " must be contiguous");
  TORCH_CHECK(tensor.dim() == kPhysicalRank && tensor.size(0) == 1 &&
                  tensor.size(2) == 1 && tensor.size(3) == 16 &&
                  tensor.size(4) == 8 && tensor.size(5) == 16 &&
                  tensor.size(6) == 16,
              role, " layer ", layer,
              " must have physical shape [1,blocks,1,16,8,16,16]");
  TORCH_CHECK(tensor.size(1) >= required_blocks,
              role, " layer ", layer, " has ", tensor.size(1) * 16,
              " tokens of capacity but requires ", required_tokens);
}

std::uint64_t device_address(const at::Tensor& tensor) {
  return ::rhino_lkn::RpuGetDevAddr(tensor.data_ptr<c10::Half>());
}
#endif

}  // namespace

void rpu_qwen3_5_copy_physical_prefix(
    at::TensorList source_k, at::TensorList source_v,
    at::TensorList destination_k, at::TensorList destination_v,
    int64_t prefix_len, int64_t bucket_len) {
#ifdef RPU_HAS_SOURCE_ACTION_PREFIX
  TORCH_CHECK(rpu_source_ops::configuration().action_prefix,
              "qwen3_5_copy_physical_prefix requires "
              "RPU_SOURCE_OPS=action_prefix before process initialization");
  TORCH_CHECK(source_k.size() == kWallActionFullLayers &&
                  source_v.size() == kWallActionFullLayers &&
                  destination_k.size() == kWallActionFullLayers &&
                  destination_v.size() == kWallActionFullLayers,
              "qwen3_5_copy_physical_prefix requires exactly six K/V pairs");
  // ABI 11 (CES v1010 448/512 buckets) admits 512 rows; older SDKs keep 384.
  constexpr int64_t kMaxPrefix = rpu_ops::abi::version >= 11 ? 512 : 384;
  TORCH_CHECK(prefix_len >= 1 && prefix_len <= kMaxPrefix,
              "qwen3_5_copy_physical_prefix prefix_len must be in [1,", kMaxPrefix, "]");
  const int64_t rounded_bucket = ((prefix_len + 63) / 64) * 64;
  TORCH_CHECK((bucket_len == prefix_len || bucket_len == rounded_bucket || (bucket_len == 464 && prefix_len > 448 && prefix_len <= 464)),
              "qwen3_5_copy_physical_prefix bucket must be exact or ceil64(prefix)");

  const int64_t source_blocks = (prefix_len + 15) / 16;
  const int64_t destination_blocks = (bucket_len + 15) / 16;
  int64_t capacity_tokens = 0;
  rpu_ops::abi::CopyPhysicalPrefixF16Args args{};
  for (std::size_t layer = 0; layer < kWallActionFullLayers; ++layer) {
    validate_physical_cache(source_k[layer], "source K", layer,
                            source_blocks, prefix_len);
    validate_physical_cache(source_v[layer], "source V", layer,
                            source_blocks, prefix_len);
    validate_physical_cache(destination_k[layer], "destination K", layer,
                            destination_blocks + 2, bucket_len + 32);
    validate_physical_cache(destination_v[layer], "destination V", layer,
                            destination_blocks + 2, bucket_len + 32);
    const int64_t layer_capacity =
        std::min(destination_k[layer].size(1), destination_v[layer].size(1)) * 16;
    capacity_tokens = layer == 0 ? layer_capacity
                                 : std::min(capacity_tokens, layer_capacity);
    args.layers[layer] = {
        device_address(source_k[layer]), device_address(source_v[layer]),
        device_address(destination_k[layer]),
        device_address(destination_v[layer])};
  }
  args.prefix_len = static_cast<std::uint32_t>(prefix_len);
  args.bucket_len = static_cast<std::uint32_t>(bucket_len);
  args.capacity_tokens = static_cast<std::uint32_t>(capacity_tokens);

  const auto plan = rpu_ops::abi::copy_physical_prefix_f16(args);
  TORCH_CHECK(plan.cores == 8,
              "copy_physical_prefix_f16 launch contract requires eight cores");

  // The source path is also the first node of the retained one-Graph Action
  // path. Device addresses are mutable replay registers, while tensor
  // ownership must extend through graph.end() after the Python op returns.
  auto& graph = RpuKernelGraph::active();
  for (std::size_t layer = 0; layer < kWallActionFullLayers; ++layer) {
    graph.keep_alive(source_k[layer]);
    graph.keep_alive(source_v[layer]);
    graph.keep_alive(destination_k[layer]);
    graph.keep_alive(destination_v[layer]);
  }
  auto* kernel = GET_KERNEL(std::string(rpu_ops::abi::name(plan.entry)));
  TORCH_CHECK(kernel != nullptr,
              "copy_physical_prefix_f16 source program is unavailable");
  const auto bind_rc = rpu_ops::abi::apply(*kernel, plan);
  TORCH_CHECK(bind_rc == 0,
              "copy_physical_prefix_f16 parameter binding failed: rc=", bind_rc);

  auto* queue = GET_QUEUE(/*core_num=*/8);
  queue->set_broadcast_mode(true);
  queue->enqueu_kernel(
      *kernel, {plan.grid[0], plan.grid[1], plan.grid[2]},
      {0, 1, 2, 3, 4, 5, 6, 7});
#else
  (void)source_k;
  (void)source_v;
  (void)destination_k;
  (void)destination_v;
  (void)prefix_len;
  (void)bucket_len;
  TORCH_CHECK(false,
              "qwen3_5_copy_physical_prefix requires the Action Prefix ABI 6 "
              "rpu_ops SDK and a rebuilt RhinoForge");
#endif
}
