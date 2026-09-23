// Board-only Graph isolation hook for the source Wall Qwen3.5 TP8 AllReduce.
// Built only with RPU_BUILD_SOURCE_OPS_GRAPH_TEST=ON.
#include "rpu_ops.h"
#include "rpu_qwen3_5_lang_source.h"
#include "rpu_source_ops.h"
#include "rpu_spm_allocator.h"
#include "rpu_tensor_ops.h"

#include <rpu_ops/all_reduce_residual_reference.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using rpu_ops::comm::cores;

constexpr std::uint16_t kGuard = 0xa55a;
constexpr std::uint16_t kPoison = 0x7e00;
constexpr std::size_t kGuardBytes = 256;
constexpr unsigned kCols = 2048;
constexpr unsigned kOccurrences = 48;
constexpr std::size_t kProbeElements = 256;
constexpr std::array<unsigned, 6> kRows{64, 128, 192, 256, 320, 384};
constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

static_assert(cores == 8);

void publish_mapped_memory() {
#if defined(__aarch64__)
  asm volatile("dsb sy" ::: "memory");
#else
  __sync_synchronize();
#endif
}

void write_mapped(void* destination, const void* source, std::size_t bytes) {
  TORCH_CHECK(reinterpret_cast<std::uintptr_t>(destination) % alignof(std::uint64_t) == 0 &&
                  bytes % sizeof(std::uint64_t) == 0,
              "AllReduce Graph mapped write must be uint64 aligned");
  auto* output = static_cast<volatile std::uint64_t*>(destination);
  auto* input = static_cast<const unsigned char*>(source);
  for (std::size_t i = 0; i < bytes / sizeof(std::uint64_t); ++i) {
    std::uint64_t word = 0;
    std::memcpy(&word, input + i * sizeof(word), sizeof(word));
    output[i] = word;
  }
  publish_mapped_memory();
}

void read_mapped(void* source, void* destination, std::size_t bytes) {
  TORCH_CHECK(reinterpret_cast<std::uintptr_t>(source) % alignof(std::uint64_t) == 0 &&
                  bytes % sizeof(std::uint64_t) == 0,
              "AllReduce Graph mapped read must be uint64 aligned");
  auto* input = static_cast<const volatile std::uint64_t*>(source);
  auto* output = static_cast<unsigned char*>(destination);
  publish_mapped_memory();
  for (std::size_t i = 0; i < bytes / sizeof(std::uint64_t); ++i) {
    const std::uint64_t word = input[i];
    std::memcpy(output + i * sizeof(word), &word, sizeof(word));
  }
}

std::uint64_t fingerprint_words(const std::uint16_t* values, std::size_t count) {
  std::uint64_t state = kFnvOffset;
  for (std::size_t i = 0; i < count; ++i) {
    state ^= values[i] & 0xffU;
    state *= kFnvPrime;
    state ^= values[i] >> 8U;
    state *= kFnvPrime;
  }
  return state;
}

std::uint64_t fingerprint_bytes(const std::string& value) {
  std::uint64_t state = kFnvOffset;
  for (unsigned char byte : value) {
    state ^= byte;
    state *= kFnvPrime;
  }
  return state;
}

std::string hex64(std::uint64_t value) {
  std::ostringstream output;
  output << std::hex << std::setw(16) << std::setfill('0') << value;
  return output.str();
}

std::size_t count_token(const std::string& text, const std::string& token) {
  std::size_t count = 0;
  std::size_t cursor = 0;
  while ((cursor = text.find(token, cursor)) != std::string::npos) {
    ++count;
    cursor += token.size();
  }
  return count;
}

std::uint64_t replay_plan_node_hash(const std::string& plan) {
  std::uint64_t state = kFnvOffset;
  std::istringstream lines(plan);
  std::string line;
  while (std::getline(lines, line)) {
    if (line.find(" kind=") == std::string::npos) continue;
    for (unsigned char byte : line) {
      state ^= byte;
      state *= kFnvPrime;
    }
    state ^= static_cast<unsigned char>("\n"[0]);
    state *= kFnvPrime;
  }
  return state;
}

std::uint16_t input_bits(unsigned variant, unsigned core, std::size_t index) {
  const int code = static_cast<int>((index * 17U + core * 29U + variant * 43U) % 101U) - 50;
  return rpu_ops::fp32_to_fp16(static_cast<float>(code) / 128.0f);
}

std::uint16_t residual_bits(unsigned variant, std::size_t index) {
  const int code = static_cast<int>((index * 11U + variant * 37U + 7U) % 67U) - 33;
  return rpu_ops::fp32_to_fp16(static_cast<float>(code) / 256.0f);
}

std::uint16_t producer_bits(unsigned occurrence) {
  const int code = static_cast<int>((occurrence * 13U + 5U) % 31U) - 15;
  return rpu_ops::fp32_to_fp16(static_cast<float>(code) / 64.0f);
}

struct Layout {
  std::size_t rows;
  std::size_t tensor_elements;
  std::size_t extent_elements;
  std::size_t input_offset;
  std::size_t residual_offset;
  std::size_t output_offset;
  std::size_t bytes;

  explicit Layout(unsigned row_count)
      : rows(row_count),
        tensor_elements(std::size_t(row_count) * kCols),
        extent_elements(tensor_elements + (kOccurrences - 1) * kProbeElements),
        input_offset(kGuardBytes),
        residual_offset(input_offset + 2 * extent_elements + kGuardBytes),
        output_offset(residual_offset + 2 * extent_elements + kGuardBytes),
        bytes(output_offset + 2 * extent_elements + kGuardBytes) {
    TORCH_CHECK(bytes <= rpu_ops::comm::spm_capacity,
                "AllReduce Graph isolation layout exceeds one core's SPM");
    TORCH_CHECK(bytes % sizeof(std::uint64_t) == 0,
                "AllReduce Graph isolation layout is not uint64 aligned");
  }

  std::size_t shift_elements(unsigned occurrence) const {
    return std::size_t(occurrence) * kProbeElements;
  }

  std::size_t occurrence_elements(unsigned occurrence) const {
    return occurrence + 1 == kOccurrences ? tensor_elements : kProbeElements;
  }
};

struct CaseData {
  std::array<std::vector<std::uint16_t>, cores> input;
  std::vector<std::uint16_t> expected_final_input;
  std::vector<std::uint16_t> residual;
  std::vector<std::uint16_t> expected;
  std::vector<float> fp32_anchor;
  std::vector<std::uint64_t> expected_hashes;
};

CaseData make_case(const Layout& layout, unsigned variant, bool producer) {
  CaseData data;
  for (auto& values : data.input) values.resize(layout.extent_elements);
  data.expected_final_input.resize(layout.extent_elements);
  data.residual.resize(layout.extent_elements);
  data.expected.resize(layout.extent_elements);
  data.fp32_anchor.resize(layout.extent_elements);
  data.expected_hashes.resize(kOccurrences);

  for (std::size_t index = 0; index < layout.extent_elements; ++index) {
    for (unsigned core = 0; core < cores; ++core) {
      data.input[core][index] = producer ? kPoison : input_bits(variant, core, index);
    }
    data.residual[index] = residual_bits(variant, index);
  }

  for (unsigned occurrence = 0; occurrence < kOccurrences; ++occurrence) {
    const std::size_t shift = layout.shift_elements(occurrence);
    const std::size_t count = layout.occurrence_elements(occurrence);
    const std::uint16_t produced = producer_bits(occurrence);
    for (std::size_t local = 0; local < count; ++local) {
      const std::size_t absolute = shift + local;
      std::array<std::uint16_t, cores> operands{};
      float anchor = 0.0f;
      for (unsigned core = 0; core < cores; ++core) {
        operands[core] = producer ? produced : data.input[core][absolute];
        anchor += rpu_ops::fp16_to_fp32(operands[core]);
      }
      anchor += rpu_ops::fp16_to_fp32(data.residual[absolute]);
      data.fp32_anchor[absolute] = anchor;
      data.expected[absolute] = rpu_ops::comm::tree(
          operands, data.residual[absolute],
          rpu_ops::comm::owner_for(local, static_cast<unsigned>(layout.rows), kCols), true);
      data.expected_final_input[absolute] = producer ? produced : data.input[0][absolute];
    }
    data.expected_hashes[occurrence] = fingerprint_words(
        data.expected.data() + shift, count);
  }
  return data;
}

struct IterationEvidence {
  unsigned variant = 0;
  std::size_t checked_elements = 0;
  double fp32_max_abs = 0.0;
  std::uint64_t semantic_inputs_hash = 0;
  std::vector<std::uint64_t> hashes;
};

struct BucketEvidence {
  unsigned rows = 0;
  std::size_t graph_nodes = 0;
  std::size_t segments = 0;
  std::size_t replay_count = 0;
  std::size_t recapture_count = 0;
  std::size_t allreduce_plan_count = 0;
  std::size_t producer_plan_count = 0;
  bool invariant_ok = false;
  std::uint64_t plan_hash = 0;
  std::array<IterationEvidence, 3> iterations;
};

void stage(const Layout& layout, const CaseData& data, std::uint32_t region_offset) {
  std::vector<std::uint16_t> host(layout.bytes / sizeof(std::uint16_t), kGuard);
  std::copy(data.residual.begin(), data.residual.end(),
            host.begin() + layout.residual_offset / sizeof(std::uint16_t));
  std::fill_n(host.begin() + layout.output_offset / sizeof(std::uint16_t),
              layout.extent_elements, kPoison);
  for (unsigned core = 0; core < cores; ++core) {
    std::copy(data.input[core].begin(), data.input[core].end(),
              host.begin() + layout.input_offset / sizeof(std::uint16_t));
    write_mapped(SPM_ALLOC.cpu_ptr(core, region_offset), host.data(), layout.bytes);
  }
}

void check_guard_range(const std::vector<std::uint16_t>& host,
                       std::size_t begin_bytes, std::size_t end_bytes,
                       unsigned row_count, unsigned core) {
  const auto begin = host.begin() + begin_bytes / sizeof(std::uint16_t);
  const auto end = host.begin() + end_bytes / sizeof(std::uint16_t);
  TORCH_CHECK(std::all_of(begin, end, [](std::uint16_t value) { return value == kGuard; }),
              "AllReduce Graph guard mutation M=", row_count, " core=", core,
              " byte_range=[", begin_bytes, ",", end_bytes, ")");
}

IterationEvidence verify(const Layout& layout, const CaseData& data,
                         std::uint32_t region_offset, unsigned variant,
                         bool producer) {
  IterationEvidence evidence;
  evidence.variant = variant;
  evidence.hashes.resize(kOccurrences);
  evidence.semantic_inputs_hash = kFnvOffset;
  const auto mix_semantic_words = [&evidence](
      const std::uint16_t* words, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
      evidence.semantic_inputs_hash ^= words[i] & 0xffU;
      evidence.semantic_inputs_hash *= kFnvPrime;
      evidence.semantic_inputs_hash ^= words[i] >> 8U;
      evidence.semantic_inputs_hash *= kFnvPrime;
    }
  };
  for (unsigned core = 0; core < cores; ++core) {
    mix_semantic_words(data.input[core].data(), data.input[core].size());
  }
  mix_semantic_words(data.residual.data(), data.residual.size());
  std::vector<std::uint16_t> host(layout.bytes / sizeof(std::uint16_t));
  std::vector<std::uint16_t> canonical(layout.extent_elements);
  read_mapped(SPM_ALLOC.cpu_ptr(0, region_offset), host.data(), layout.bytes);
  std::copy_n(host.begin() + layout.output_offset / sizeof(std::uint16_t),
              layout.extent_elements, canonical.begin());

  for (unsigned core = 0; core < cores; ++core) {
    read_mapped(SPM_ALLOC.cpu_ptr(core, region_offset), host.data(), layout.bytes);
    const auto* input = host.data() + layout.input_offset / sizeof(std::uint16_t);
    const auto* residual = host.data() + layout.residual_offset / sizeof(std::uint16_t);
    const auto* output = host.data() + layout.output_offset / sizeof(std::uint16_t);
    if (producer) {
      TORCH_CHECK(std::equal(data.expected_final_input.begin(),
                             data.expected_final_input.end(), input),
                  "AllReduce Graph producer target mismatch M=", layout.rows,
                  " core=", core);
    } else {
      TORCH_CHECK(std::equal(data.input[core].begin(), data.input[core].end(), input),
                  "AllReduce Graph mutated input M=", layout.rows, " core=", core);
    }
    TORCH_CHECK(std::equal(data.residual.begin(), data.residual.end(), residual),
                "AllReduce Graph mutated residual M=", layout.rows, " core=", core);
    TORCH_CHECK(std::equal(canonical.begin(), canonical.end(), output),
                "AllReduce Graph outputs differ across cores M=", layout.rows,
                " core=", core);
    check_guard_range(host, 0, layout.input_offset, layout.rows, core);
    check_guard_range(host,
                      layout.input_offset + 2 * layout.extent_elements,
                      layout.residual_offset, layout.rows, core);
    check_guard_range(host,
                      layout.residual_offset + 2 * layout.extent_elements,
                      layout.output_offset, layout.rows, core);
    check_guard_range(host,
                      layout.output_offset + 2 * layout.extent_elements,
                      layout.bytes, layout.rows, core);

    for (std::size_t index = 0; index < layout.extent_elements; ++index) {
      const float actual = rpu_ops::fp16_to_fp32(output[index]);
      const double difference = std::abs(
          static_cast<double>(actual) - static_cast<double>(data.fp32_anchor[index]));
      const double tolerance = 0.01 + 0.002 * std::abs(data.fp32_anchor[index]);
      evidence.fp32_max_abs = std::max(evidence.fp32_max_abs, difference);
      ++evidence.checked_elements;
      TORCH_CHECK(std::isfinite(actual) && difference <= tolerance &&
                      output[index] == data.expected[index],
                  "AllReduce Graph CPU FP32/tree oracle mismatch M=", layout.rows,
                  " core=", core, " output_index=", index,
                  " actual_bits=", output[index],
                  " expected_bits=", data.expected[index],
                  " fp32_abs=", difference, " tolerance=", tolerance);
    }
  }

  for (unsigned occurrence = 0; occurrence < kOccurrences; ++occurrence) {
    const std::size_t shift = layout.shift_elements(occurrence);
    const std::size_t count = layout.occurrence_elements(occurrence);
    evidence.hashes[occurrence] = fingerprint_words(canonical.data() + shift, count);
    TORCH_CHECK(evidence.hashes[occurrence] == data.expected_hashes[occurrence],
                "AllReduce Graph occurrence hash mismatch M=", layout.rows,
                " occurrence=", occurrence + 1,
                " sync_epoch=", occurrence);
  }
  return evidence;
}

void append_hashes(std::ostream& output, const std::vector<std::uint64_t>& hashes) {
  output << '[';
  for (std::size_t i = 0; i < hashes.size(); ++i) {
    if (i != 0) output << ',';
    output << '"' << hex64(hashes[i]) << '"';
  }
  output << ']';
}

void write_report(const char* path, bool producer,
                  const std::vector<BucketEvidence>& buckets) {
  TORCH_CHECK(path != nullptr && *path != '\0',
              "AllReduce Graph report path is required");
  std::ofstream output(path, std::ios::out | std::ios::trunc);
  TORCH_CHECK(output, "failed to open AllReduce Graph report: ", path);
  output << std::setprecision(17)
         << "{\"schema\":\"rhinoforge_source_allreduce_graph_smoke_v1\""
         << ",\"passed\":true,\"producer_before_allreduce\":"
         << (producer ? "true" : "false")
         << ",\"cols\":2048,\"cores\":8,\"occurrences\":48"
         << ",\"global_schedule\":\"BUILD ascending A1; REPLAY descending B; REPLAY ascending A2\""
         << ",\"final_cache_size\":6"
         << ",\"occurrence_numbers\":[";
  for (unsigned i = 0; i < kOccurrences; ++i) {
    if (i != 0) output << ',';
    output << i + 1;
  }
  output << "],\"sync_epochs\":[";
  for (unsigned i = 0; i < kOccurrences; ++i) {
    if (i != 0) output << ',';
    output << i;
  }
  output << "],\"buckets\":[";
  for (std::size_t bucket = 0; bucket < buckets.size(); ++bucket) {
    if (bucket != 0) output << ',';
    const auto& item = buckets[bucket];
    output << "{\"rows\":" << item.rows
           << ",\"graph_nodes\":" << item.graph_nodes
           << ",\"segments\":" << item.segments
           << ",\"build_count\":1"
           << ",\"replay_count\":" << item.replay_count
           << ",\"recapture_count\":" << item.recapture_count
           << ",\"cache_size\":6"
           << ",\"cache_invariant_ok\":" << (item.invariant_ok ? "true" : "false")
           << ",\"allreduce_plan_count\":" << item.allreduce_plan_count
           << ",\"producer_plan_count\":" << item.producer_plan_count
           << ",\"plan_fnv1a64\":\"" << hex64(item.plan_hash) << "\""
           << ",\"iterations\":[";
    for (std::size_t iteration = 0; iteration < item.iterations.size(); ++iteration) {
      if (iteration != 0) output << ',';
      const auto& run = item.iterations[iteration];
      output << "{\"label\":\"" << (iteration == 1 ? 'B' : 'A') << "\""
             << ",\"variant\":" << run.variant
             << ",\"checked_elements\":" << run.checked_elements
             << ",\"fp32_max_abs\":" << run.fp32_max_abs
             << ",\"semantic_inputs_fnv1a64\":\""
             << hex64(run.semantic_inputs_hash) << "\""
             << ",\"occurrence_hashes_fnv1a64\":";
      append_hashes(output, run.hashes);
      output << '}';
    }
    output << "]}";
  }
  output << "]}\n";
  TORCH_CHECK(output.good(), "failed to write AllReduce Graph report: ", path);
}

void execute_bucket(RpuGraphCache& cache, std::vector<BucketEvidence>& buckets,
                    std::size_t bucket_index, unsigned phase, bool producer,
                    std::uint32_t region_offset,
                    std::uint64_t allocator_generation,
                    const std::array<std::uint32_t, cores>& core_addresses) {
  const unsigned row_count = kRows[bucket_index];
  const Layout layout(row_count);
  const unsigned variant = phase == 1 ? 1U : 0U;
  const CaseData data = make_case(layout, variant, producer);
  if (phase == 1 && row_count == 64) {
    TORCH_CHECK(
        producer ? data.residual[0] != residual_bits(0, 0)
                 : data.input[0][0] != input_bits(0, 0, 0),
        "M64 B semantic input is not distinct from A");
  }
  stage(layout, data, region_offset);
  TORCH_CHECK(SPM_ALLOC.generation() == allocator_generation,
              "AllReduce Graph SPM allocator generation drifted");
  for (unsigned core = 0; core < cores; ++core) {
    TORCH_CHECK(SPM_ALLOC.addr(core, region_offset) == core_addresses[core],
                "AllReduce Graph SPM address drifted on core ", core);
  }

  GraphSignature signature;
  signature.op_id = 0x52505504;
  signature.op_id_str = producer ? "source_allreduce48_h2048_producer" :
                                   "source_allreduce48_h2048";
  signature.shapes = {static_cast<int64_t>(row_count), kCols, kOccurrences};
  signature.dtypes = {1};
  signature.flags = producer ? 1 : 0;

  auto& graph = cache.get_or_create(signature);
  graph.begin(signature);
  const bool replay = graph.state() == RpuKernelGraph::State::REPLAYING;
  TORCH_CHECK(replay == (phase > 0),
              "AllReduce Graph unexpectedly recaptured M=", row_count,
              " phase=", phase);
  for (unsigned occurrence = 0; occurrence < kOccurrences; ++occurrence) {
    const std::uint32_t shift = static_cast<std::uint32_t>(
        layout.shift_elements(occurrence) * sizeof(std::uint16_t));
    const std::uint32_t input = SPM_ALLOC.addr(
        0, region_offset + static_cast<std::uint32_t>(layout.input_offset) + shift);
    const std::uint32_t residual = SPM_ALLOC.addr(
        0, region_offset + static_cast<std::uint32_t>(layout.residual_offset) + shift);
    const std::uint32_t output = SPM_ALLOC.addr(
        0, region_offset + static_cast<std::uint32_t>(layout.output_offset) + shift);
    if (producer) {
      c10::Half value;
      value.x = producer_bits(occurrence);
      qwen35_lang_source::fill(
          input, static_cast<int64_t>(layout.tensor_elements), value,
          cores, true, false);
    }
    // ABI epochs are zero-based [0,47]. The report exposes the corresponding
    // human occurrence numbers [1,48] separately.
    qwen35_lang_source::all_reduce(
        input, residual, output, row_count, kCols, cores, cores,
        occurrence, false);
  }
  graph.end();
  cache.touch_entry(signature, replay);

  auto& evidence = buckets[bucket_index];
  evidence.iterations[phase] = verify(
      layout, data, region_offset, variant, producer);
  const auto snapshot = cache.snapshot();
  const auto entry = std::find_if(
      snapshot.begin(), snapshot.end(), [row_count](const auto& item) {
        return !item.signature.shapes.empty() &&
            item.signature.shapes[0] == static_cast<int64_t>(row_count);
      });
  TORCH_CHECK(entry != snapshot.end(),
              "AllReduce Graph cache entry missing M=", row_count);
  const std::size_t expected_nodes = producer ? 2 * kOccurrences : kOccurrences;
  TORCH_CHECK(cache.cache_invariant_ok() &&
                  entry->recapture_count == 0 &&
                  entry->replay_count == phase &&
                  entry->kernel_count == expected_nodes &&
                  entry->segment_count == 1,
              "AllReduce Graph lifecycle/cache invariant failed M=", row_count,
              " phase=", phase);
  const std::string plan = graph.dump_replay_plan();
  const std::size_t allreduce_count = count_token(
      plan, "kernel=all_reduce_residual ");
  const std::size_t producer_count = count_token(plan, "kernel=fill_f16 ");
  TORCH_CHECK(allreduce_count == kOccurrences &&
                  producer_count == (producer ? kOccurrences : 0),
              "AllReduce Graph replay plan mismatch M=", row_count,
              " allreduce=", allreduce_count,
              " producer=", producer_count);
  if (phase == 0) {
    evidence.graph_nodes = entry->kernel_count;
    evidence.segments = entry->segment_count;
    evidence.allreduce_plan_count = allreduce_count;
    evidence.producer_plan_count = producer_count;
    evidence.plan_hash = replay_plan_node_hash(plan);
  } else {
    TORCH_CHECK(evidence.plan_hash == replay_plan_node_hash(plan),
                "AllReduce Graph replay plan changed M=", row_count);
  }
  evidence.replay_count = entry->replay_count;
  evidence.recapture_count = entry->recapture_count;
  evidence.invariant_ok = cache.cache_invariant_ok();
}

std::vector<BucketEvidence> run_global_schedule(bool producer) {
  const Layout maximum_layout(kRows.back());
  SpmAllocator::ScopedTemporary temporary_scope;
  const std::uint32_t region_offset =
      SPM_ALLOC.alloc_temporary(maximum_layout.bytes);
  const auto allocator_generation = SPM_ALLOC.generation();
  std::array<std::uint32_t, cores> core_addresses{};
  for (unsigned core = 0; core < cores; ++core) {
    core_addresses[core] = SPM_ALLOC.addr(core, region_offset);
  }

  RpuGraphCache cache(kRows.size(), true);
  std::vector<BucketEvidence> buckets(kRows.size());
  for (std::size_t i = 0; i < kRows.size(); ++i) buckets[i].rows = kRows[i];

  // This order mirrors the global Wall cache schedule and specifically catches
  // cross-entry stale replay: six ascending BUILDs, descending B replays, then
  // ascending A replays. Every entry shares the same fixed scratch arena.
  for (std::size_t i = 0; i < kRows.size(); ++i) {
    execute_bucket(cache, buckets, i, 0, producer, region_offset,
                   allocator_generation, core_addresses);
    TORCH_CHECK(cache.size() == i + 1 && cache.cache_invariant_ok(),
                "AllReduce Graph cache growth invariant failed after BUILD M=",
                kRows[i]);
  }
  TORCH_CHECK(cache.size() == kRows.size(),
              "AllReduce Graph did not retain all six bucket entries");
  for (std::size_t reverse = kRows.size(); reverse > 0; --reverse) {
    execute_bucket(cache, buckets, reverse - 1, 1, producer, region_offset,
                   allocator_generation, core_addresses);
    TORCH_CHECK(cache.size() == kRows.size() && cache.cache_invariant_ok(),
                "AllReduce Graph cache changed during descending B replay");
  }
  for (std::size_t i = 0; i < kRows.size(); ++i) {
    execute_bucket(cache, buckets, i, 2, producer, region_offset,
                   allocator_generation, core_addresses);
    TORCH_CHECK(cache.size() == kRows.size() && cache.cache_invariant_ok(),
                "AllReduce Graph cache changed during ascending A replay");
  }

  for (const auto& evidence : buckets) {
    for (unsigned occurrence = 0; occurrence < kOccurrences; ++occurrence) {
      TORCH_CHECK(
          evidence.iterations[0].hashes[occurrence] ==
                  evidence.iterations[2].hashes[occurrence] &&
              evidence.iterations[0].hashes[occurrence] !=
                  evidence.iterations[1].hashes[occurrence],
          "AllReduce Graph A/B/A occurrence hash failure M=", evidence.rows,
          " occurrence=", occurrence + 1);
    }
    TORCH_CHECK(evidence.iterations[0].semantic_inputs_hash ==
                    evidence.iterations[2].semantic_inputs_hash &&
                    evidence.iterations[0].semantic_inputs_hash !=
                    evidence.iterations[1].semantic_inputs_hash,
                "AllReduce Graph A/B/A semantic input hash failure M=",
                evidence.rows);
  }
  cache.clear();
  return buckets;
}

}  // namespace

extern "C" __attribute__((visibility("default")))
int rpu_test_source_allreduce_graph(const char* report_path,
                                    int producer_before_allreduce) {
  try {
    using namespace rhino_lkn;
    const auto& source = rpu_source_ops::configuration();
    TORCH_CHECK(source.lang &&
                    source.lang_ops.selected(rpu_source_ops::LangOp::AllReduce),
                "AllReduce Graph hook requires RPU_SOURCE_OPS=lang and "
                "RPU_QWEN35_LANG_SOURCE_OPS containing allreduce");
    const bool producer = producer_before_allreduce != 0;
    TORCH_CHECK(!producer ||
                    source.lang_ops.selected(rpu_source_ops::LangOp::Fill),
                "producer-before-AllReduce requires "
                "RPU_QWEN35_LANG_SOURCE_OPS containing fill");
    initialize_rpu_tensor_runtime();
    KernelCache::instance().initialize();
    if (!SPM_ALLOC.is_initialized()) process_guarded_spm_alloc_init();

    std::vector<BucketEvidence> buckets = run_global_schedule(producer);
    write_report(report_path, producer, buckets);
    std::cout << "PASS: source AllReduce Graph isolation, six H2048 buckets, "
              << "48 occurrences, one BUILD + two REPLAY, A/B/A, CPU FP32/tree "
              << "oracle, TP8 outputs/inputs/guards"
              << (producer ? ", producer-before-AllReduce" : "") << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
