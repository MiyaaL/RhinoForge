// Board-only lifecycle hook for the exact source D256/M384 K/V cache insert.
// Built only with RPU_BUILD_SOURCE_OPS_GRAPH_TEST=ON.
#include "rpu_ops.h"
#include "rpu_source_ops.h"
#include "rpu_spm_allocator.h"
#include "rpu_tensor_ops.h"

#include <rpu_ops/causal_attention_reference.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr std::uint16_t kSpmGuard = 0xa55a;
constexpr std::uint16_t kCacheGuard = 0x7e55;
constexpr std::uint16_t kDdrGuard = 0x5aa5;
constexpr std::size_t kGuardBytes = 256;
constexpr std::size_t kRows = 384;
constexpr std::size_t kDim = 256;
constexpr std::size_t kInputBytes = kRows * kDim * sizeof(std::uint16_t);
constexpr std::size_t kGapBytes = 256;
constexpr std::size_t kKBegin = kGuardBytes;
constexpr std::size_t kVBegin = kKBegin + kInputBytes + kGapBytes;
constexpr std::size_t kRegionBytes = kVBegin + kInputBytes + kGuardBytes;
constexpr std::size_t kDdrGuardElements = kGuardBytes / sizeof(std::uint16_t);

static_assert(kRegionBytes % sizeof(std::uint64_t) == 0);

void write_mapped(void* destination, const void* source, std::size_t bytes) {
  TORCH_CHECK(reinterpret_cast<std::uintptr_t>(destination) % alignof(std::uint64_t) == 0 &&
                  bytes % sizeof(std::uint64_t) == 0,
              "mapped write must be uint64 aligned");
  auto* output = static_cast<volatile std::uint64_t*>(destination);
  auto* input = static_cast<const unsigned char*>(source);
  for (std::size_t i = 0; i < bytes / sizeof(std::uint64_t); ++i) {
    std::uint64_t word = 0;
    std::memcpy(&word, input + i * sizeof(word), sizeof(word));
    output[i] = word;
  }
  asm volatile("dsb sy" ::: "memory");
}

void read_mapped(void* source, void* destination, std::size_t bytes) {
  TORCH_CHECK(reinterpret_cast<std::uintptr_t>(source) % alignof(std::uint64_t) == 0 &&
                  bytes % sizeof(std::uint64_t) == 0,
              "mapped read must be uint64 aligned");
  auto* input = static_cast<const volatile std::uint64_t*>(source);
  auto* output = static_cast<unsigned char*>(destination);
  asm volatile("dsb sy" ::: "memory");
  for (std::size_t i = 0; i < bytes / sizeof(std::uint64_t); ++i) {
    const std::uint64_t word = input[i];
    std::memcpy(output + i * sizeof(word), &word, sizeof(word));
  }
}

rpu_ops::causal_attention::CoreInputs make_inputs(
    unsigned salt, unsigned multiplier) {
  rpu_ops::causal_attention::CoreInputs values;
  for (unsigned core = 0; core < values.size(); ++core) {
    values[core].resize(kRows * kDim);
    for (std::size_t i = 0; i < values[core].size(); ++i) {
      // Raw FP16 bits are intentional: cache insert is a bit-exact copy.
      values[core][i] = static_cast<std::uint16_t>(
          0x0400U + ((i * multiplier + core * 977U + salt) % 0x7800U));
    }
  }
  return values;
}

void stage_spm(const rpu_ops::causal_attention::CoreInputs& keys,
               const rpu_ops::causal_attention::CoreInputs& values,
               std::uint32_t region_offset) {
  std::vector<std::uint16_t> expected(kRegionBytes / sizeof(std::uint16_t),
                                      kSpmGuard);
  for (unsigned core = 0; core < 8; ++core) {
    std::copy(keys[core].begin(), keys[core].end(),
              expected.begin() + kKBegin / sizeof(std::uint16_t));
    std::copy(values[core].begin(), values[core].end(),
              expected.begin() + kVBegin / sizeof(std::uint16_t));
    write_mapped(SPM_ALLOC.cpu_ptr(core, region_offset), expected.data(),
                 kRegionBytes);
  }
}

void verify_spm(const rpu_ops::causal_attention::CoreInputs& keys,
                const rpu_ops::causal_attention::CoreInputs& values,
                std::uint32_t region_offset) {
  std::vector<std::uint16_t> expected(kRegionBytes / sizeof(std::uint16_t),
                                      kSpmGuard);
  std::vector<std::uint16_t> actual(expected.size());
  for (unsigned core = 0; core < 8; ++core) {
    std::copy(keys[core].begin(), keys[core].end(),
              expected.begin() + kKBegin / sizeof(std::uint16_t));
    std::copy(values[core].begin(), values[core].end(),
              expected.begin() + kVBegin / sizeof(std::uint16_t));
    read_mapped(SPM_ALLOC.cpu_ptr(core, region_offset), actual.data(),
                kRegionBytes);
    TORCH_CHECK(actual == expected,
                "source cache Graph mutated SPM input/guard on core ", core);
  }
}

struct CacheTensor {
  at::Tensor backing;
  at::Tensor payload;
};

CacheTensor make_cache() {
  constexpr auto elements = rpu_ops::causal_attention::cache_elements();
  const std::vector<int64_t> backing_shape{
      static_cast<int64_t>(elements + 2 * kDdrGuardElements)};
  auto backing = rpu_empty(
      backing_shape, c10::ScalarType::Half, c10::Layout::Strided,
      c10::Device(c10::DeviceType::PrivateUse1), false,
      c10::MemoryFormat::Contiguous);
  const std::vector<int64_t> payload_shape{1, 49, 1, 16, 8, 16, 16};
  auto payload = rpu_as_strided(
      backing, payload_shape, compute_contiguous_strides(payload_shape),
      static_cast<int64_t>(kDdrGuardElements));
  TORCH_CHECK(payload.is_contiguous() &&
                  reinterpret_cast<std::uintptr_t>(payload.data_ptr()) % 256 == 0,
              "source cache test did not obtain an aligned contiguous payload");
  return {std::move(backing), std::move(payload)};
}

void reset_cache(CacheTensor& cache) {
  constexpr auto elements = rpu_ops::causal_attention::cache_elements();
  std::vector<std::uint16_t> host(elements + 2 * kDdrGuardElements,
                                  kDdrGuard);
  std::fill(host.begin() + kDdrGuardElements,
            host.begin() + kDdrGuardElements + elements, kCacheGuard);
  write_mapped(cache.backing.data_ptr(), host.data(), host.size() * 2);
  rpu_ddr_flush_force_sized(cache.backing.data_ptr(), cache.backing.nbytes());
}

std::vector<std::uint16_t> read_cache(CacheTensor& cache) {
  constexpr auto elements = rpu_ops::causal_attention::cache_elements();
  std::vector<std::uint16_t> host(elements + 2 * kDdrGuardElements);
  rpu_ddr_flush_force_sized(cache.backing.data_ptr(), cache.backing.nbytes());
  read_mapped(cache.backing.data_ptr(), host.data(), host.size() * 2);
  for (std::size_t i = 0; i < kDdrGuardElements; ++i) {
    TORCH_CHECK(host[i] == kDdrGuard &&
                    host[kDdrGuardElements + elements + i] == kDdrGuard,
                "source cache Graph modified a DDR allocation guard");
  }
  return {host.begin() + kDdrGuardElements,
          host.begin() + kDdrGuardElements + elements};
}

}  // namespace

extern "C" __attribute__((visibility("default")))
int rpu_test_source_causal_cache_graph() {
  try {
    using namespace rhino_lkn;
    TORCH_CHECK(rpu_source_ops::configuration().causal_cache,
                "causal-cache Graph hook requires RPU_SOURCE_OPS=causal_cache");
    initialize_rpu_tensor_runtime();
    KernelCache::instance().initialize();
    if (!SPM_ALLOC.is_initialized()) process_guarded_spm_alloc_init();
    const auto allocator_generation = SPM_ALLOC.generation();
    SpmAllocator::ScopedTemporary temporary_scope;
    const std::uint32_t region_offset = SPM_ALLOC.alloc_temporary(kRegionBytes);
    const std::uint32_t key_offset = region_offset + kKBegin;
    const std::uint32_t value_offset = region_offset + kVBegin;
    const auto key_address = SPM_ALLOC.addr(0, key_offset);
    const auto value_address = SPM_ALLOC.addr(0, value_offset);

    CacheTensor key_cache = make_cache();
    CacheTensor value_cache = make_cache();
    const auto* key_impl = key_cache.payload.unsafeGetTensorImpl();
    const auto* value_impl = value_cache.payload.unsafeGetTensorImpl();
    const auto* key_storage = key_cache.payload.storage().unsafeGetStorageImpl();
    const auto* value_storage = value_cache.payload.storage().unsafeGetStorageImpl();
    const void* key_pointer = key_cache.payload.const_data_ptr();
    const void* value_pointer = value_cache.payload.const_data_ptr();
    const auto key_device_address = RpuGetDevAddr(
        key_cache.payload.data_ptr<c10::Half>());
    const auto value_device_address = RpuGetDevAddr(
        value_cache.payload.data_ptr<c10::Half>());

    RpuGraphCache cache(2, true);
    GraphSignature signature;
    signature.op_id = 0x52505503;
    signature.op_id_str = "source_causal_cache_d256_m384";
    signature.shapes = {384, 0, 8, 256, 1, 49, 1, 16, 8, 16, 16};
    signature.dtypes = {1, 1};
    signature.flags = 0x3;  // K and V source insert, fixed SPM/DDR addresses.

    std::vector<std::uint16_t> retained_key, retained_value;
    for (unsigned iteration = 0; iteration < 21; ++iteration) {
      const unsigned perturbation = iteration == 1 ? 193U : 0U;
      const auto keys = make_inputs(17U + perturbation, 13U);
      const auto values = make_inputs(91U + perturbation, 29U);
      stage_spm(keys, values, region_offset);
      reset_cache(key_cache);
      reset_cache(value_cache);

      TORCH_CHECK(SPM_ALLOC.generation() == allocator_generation &&
                      SPM_ALLOC.addr(0, key_offset) == key_address &&
                      SPM_ALLOC.addr(0, value_offset) == value_address,
                  "source cache Graph SPM address/generation drifted");
      TORCH_CHECK(key_cache.payload.unsafeGetTensorImpl() == key_impl &&
                      value_cache.payload.unsafeGetTensorImpl() == value_impl &&
                      key_cache.payload.storage().unsafeGetStorageImpl() == key_storage &&
                      value_cache.payload.storage().unsafeGetStorageImpl() == value_storage &&
                      key_cache.payload.const_data_ptr() == key_pointer &&
                      value_cache.payload.const_data_ptr() == value_pointer &&
                      RpuGetDevAddr(key_cache.payload.data_ptr<c10::Half>()) ==
                          key_device_address &&
                      RpuGetDevAddr(value_cache.payload.data_ptr<c10::Half>()) ==
                          value_device_address,
                  "source cache Graph DDR owner/address drifted");

      auto& graph = cache.get_or_create(signature);
      graph.begin(signature);
      const bool replay = graph.state() == RpuKernelGraph::State::REPLAYING;
      TORCH_CHECK(replay == (iteration > 0),
                  "source cache Graph unexpectedly recaptured");
      rpu_launch_insert_kcache_spm_unified(
          key_cache.payload, 0, key_offset, 384, 8, 256, 8,
          0, false, false, 384);
      rpu_launch_insert_vcache_spm_unified(
          value_cache.payload, 0, value_offset, 384, 8, 256, 8,
          0, false, false, 384);
      graph.end();
      cache.touch_entry(signature, replay);

      verify_spm(keys, values, region_offset);
      auto actual_key = read_cache(key_cache);
      auto actual_value = read_cache(value_cache);
      std::vector<std::uint16_t> expected_key(actual_key.size(), kCacheGuard);
      std::vector<std::uint16_t> expected_value(actual_value.size(), kCacheGuard);
      rpu_ops::causal_attention::cache_insert(
          expected_key, keys, 384, 0, false);
      rpu_ops::causal_attention::cache_insert(
          expected_value, values, 384, 0, true);
      TORCH_CHECK(actual_key == expected_key && actual_value == expected_value,
                  "source cache Graph full payload/tail bit-exact mismatch");
      if (iteration == 0) {
        retained_key = actual_key;
        retained_value = actual_value;
      } else if (iteration == 1) {
        TORCH_CHECK(actual_key != retained_key && actual_value != retained_value,
                    "source cache Graph ignored changed values at fixed addresses");
      } else {
        TORCH_CHECK(actual_key == retained_key && actual_value == retained_value,
                    "source cache Graph A/B/A repeatability failed");
      }

      const auto snapshot = cache.snapshot();
      TORCH_CHECK(cache.size() == 1 && cache.cache_invariant_ok() &&
                      snapshot.size() == 1 &&
                      snapshot[0].recapture_count == 0 &&
                      snapshot[0].replay_count == iteration &&
                      snapshot[0].kernel_count == 2 &&
                      snapshot[0].segment_count == 1,
                  "source cache Graph lifecycle/cache invariant failed");
      const auto plan = graph.dump_replay_plan();
      TORCH_CHECK(plan.find("kcache_insert_d256_f16") != std::string::npos &&
                      plan.find("vcache_insert_d256_f16") != std::string::npos,
                  "source cache Graph retained the wrong implementation");
    }
    cache.clear();
    std::cout << "PASS: source D256/M384 K/V cache, one BUILD + 20 REPLAY, "
                 "fixed addresses, A/B/A full-cache bits, SPM/DDR guards\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
