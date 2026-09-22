// Test-only board hook for the Wall Action Prefix retained-Graph contract.
#include "rpu_ops.h"

#include <rpu_ops/action_reference.hpp>

#include <c10/util/ScopeExit.h>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

constexpr int64_t kLayers = 6;
constexpr int64_t kBlocks = 22;
constexpr int64_t kBlockElements = 16 * 8 * 16 * 16;
constexpr int64_t kElements = kBlocks * kBlockElements;

using Bits = std::vector<std::uint16_t>;

Bits pattern(int variant, int layer, int kind) {
  Bits value(kElements);
  for (int64_t i = 0; i < kElements; ++i) {
    value[static_cast<std::size_t>(i)] = static_cast<std::uint16_t>(
        (i * 17 + variant * 1009 + layer * 131 + kind * 43) & 0xffff);
  }
  return value;
}

at::Tensor cpu_tensor(const Bits& value) {
  auto tensor = at::empty(
      {1, kBlocks, 1, 16, 8, 16, 16},
      at::TensorOptions().dtype(at::kHalf).device(at::kCPU));
  std::memcpy(tensor.data_ptr(), value.data(), value.size() * sizeof(value[0]));
  return tensor;
}

at::Tensor rpu_tensor(const Bits& value) {
  return cpu_tensor(value).to(at::kPrivateUse1).contiguous();
}

void require_bits(const at::Tensor& actual, const Bits& expected,
                  const char* role, int iteration, int layer) {
  auto cpu = actual.to(at::kCPU).contiguous();
  TORCH_CHECK(
      std::memcmp(cpu.data_ptr(), expected.data(),
                  expected.size() * sizeof(expected[0])) == 0,
      "Action Prefix Graph ", role, " mismatch at iteration ", iteration,
      " layer ", layer);
}

}  // namespace

extern "C" __attribute__((visibility("default"))) int
rpu_test_action_prefix_graph() {
  try {
#ifndef RPU_HAS_SOURCE_ACTION_PREFIX
    TORCH_CHECK(false,
                "Action Prefix Graph test requires the ABI-6 source SDK");
#else
    KernelCache::instance().initialize();
    RpuGraphCache cache(1, true);
    GraphSignature signature;
    signature.op_id = 0x41504658;
    signature.shapes = {1, 320};
    signature.dtypes = {5};
    signature.op_id_str = "action_prefix_graph_test";

    std::vector<at::Tensor> source_k, source_v;
    std::vector<at::Tensor> retained_sources;
    std::vector<at::Tensor> retained_destinations;
    source_k.reserve(kLayers);
    source_v.reserve(kLayers);
    for (int layer = 0; layer < kLayers; ++layer) {
      source_k.push_back(rpu_tensor(pattern(0, layer, 0)));
      source_v.push_back(rpu_tensor(pattern(0, layer, 1)));
    }

    for (int iteration = 0; iteration < 3; ++iteration) {
      const int variant = iteration == 1 ? 1 : 0;
      const int prefix = iteration == 1 ? 313 : 299;
      if (iteration == 1) {
        // Same DDR addresses, different contents and scalar length.
        for (int layer = 0; layer < kLayers; ++layer) {
          source_k[layer].copy_(cpu_tensor(pattern(variant, layer, 0)));
          source_v[layer].copy_(cpu_tensor(pattern(variant, layer, 1)));
        }
      } else if (iteration == 2) {
        // Preserve the old allocations and force address migration back to A.
        retained_sources.insert(
            retained_sources.end(), source_k.begin(), source_k.end());
        retained_sources.insert(
            retained_sources.end(), source_v.begin(), source_v.end());
        source_k.clear();
        source_v.clear();
        for (int layer = 0; layer < kLayers; ++layer) {
          source_k.push_back(rpu_tensor(pattern(variant, layer, 0)));
          source_v.push_back(rpu_tensor(pattern(variant, layer, 1)));
        }
      }

      const std::uint16_t canary =
          static_cast<std::uint16_t>(0xa55aU + iteration);
      Bits initial(kElements, canary);
      std::vector<at::Tensor> destination_k, destination_v;
      for (int layer = 0; layer < kLayers; ++layer) {
        destination_k.push_back(rpu_tensor(initial));
        destination_v.push_back(rpu_tensor(initial));
      }

      auto& graph = cache.get_or_create(signature);
      bool graph_open = false;
      auto abort_graph = c10::make_scope_exit([&] {
        if (graph_open) {
          graph.abort();
        }
      });
      graph.begin(signature);
      graph_open = true;
      const bool replay =
          graph.state() == RpuKernelGraph::State::REPLAYING;
      TORCH_CHECK(replay == (iteration > 0),
                  "unexpected Action Prefix Graph recapture");
      rpu_qwen3_5_copy_physical_prefix(
          source_k, source_v, destination_k, destination_v,
          prefix, /*bucket_len=*/320);
      if (replay) {
        // Model fast replay skips the remaining op stream after this prefix
        // node. RPU_FASTREPLAY_SKIP_SYNC=1 must not suppress its new regs.
        graph.skip_op_stream_for_fast_replay();
      }
      graph.end();
      graph_open = false;
      cache.touch_entry(signature, replay);

      for (int layer = 0; layer < kLayers; ++layer) {
        Bits expected_k = initial;
        Bits expected_v = initial;
        const Bits source_k_bits = pattern(variant, layer, 0);
        const Bits source_v_bits = pattern(variant, layer, 1);
        rpu_ops::action::copy_physical_prefix_reference(
            source_k_bits, source_v_bits, expected_k, expected_v,
            prefix, 320);
        require_bits(destination_k[layer], expected_k, "K", iteration, layer);
        require_bits(destination_v[layer], expected_v, "V", iteration, layer);
      }
      retained_destinations.insert(
          retained_destinations.end(), destination_k.begin(), destination_k.end());
      retained_destinations.insert(
          retained_destinations.end(), destination_v.begin(), destination_v.end());

      const auto snapshot = cache.snapshot();
      TORCH_CHECK(
          cache.size() == 1 && cache.cache_invariant_ok() &&
              snapshot.size() == 1 && snapshot[0].recapture_count == 0 &&
              snapshot[0].replay_count == iteration &&
              snapshot[0].kernel_count == 1 &&
              snapshot[0].segment_count == 1,
          "Action Prefix Graph cache/lifecycle invariant failed");
    }
    cache.clear();
    std::cout
        << "PASS: Action Prefix Graph A/B/A, same-address content update, "
           "address migration, one BUILD + two REPLAY\n";
#endif
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
