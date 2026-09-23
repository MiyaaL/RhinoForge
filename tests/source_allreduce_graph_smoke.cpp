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
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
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
constexpr std::size_t kDdrGuardElements = kGuardBytes / sizeof(std::uint16_t);
constexpr std::size_t kReceiptElements =
    kOccurrences * cores * kProbeElements;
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

void fingerprint_mix_words(std::uint64_t& state, const std::uint16_t* values,
                           std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) {
    state ^= values[i] & 0xffU;
    state *= kFnvPrime;
    state ^= values[i] >> 8U;
    state *= kFnvPrime;
  }
}

std::uint64_t fingerprint_epochs(
    const std::array<unsigned, kOccurrences>& epochs) {
  std::uint64_t state = kFnvOffset;
  for (const unsigned epoch : epochs) {
    for (unsigned shift = 0; shift < 32; shift += 8) {
      state ^= (epoch >> shift) & 0xffU;
      state *= kFnvPrime;
    }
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

std::uint16_t producer_bits(unsigned variant, unsigned occurrence) {
  const int code =
      static_cast<int>((variant * 19U + occurrence * 13U + 5U) % 31U) - 15;
  return rpu_ops::fp32_to_fp16(static_cast<float>(code) / 64.0f);
}

std::size_t receipt_index(unsigned occurrence, unsigned owner,
                          std::size_t sample) {
  return (std::size_t(occurrence) * cores + owner) * kProbeElements + sample;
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
  std::vector<std::uint16_t> receipt_expected;
  std::vector<float> receipt_fp32_anchor;
  std::vector<std::uint64_t> expected_spm_hashes;
  std::vector<std::array<std::uint64_t, cores>> expected_receipt_hashes;
};

CaseData make_case(const Layout& layout, unsigned variant, bool producer) {
  CaseData data;
  for (auto& values : data.input) values.resize(layout.extent_elements);
  data.expected_final_input.resize(layout.extent_elements);
  data.residual.resize(layout.extent_elements);
  data.expected.resize(layout.extent_elements);
  data.fp32_anchor.resize(layout.extent_elements);
  data.receipt_expected.resize(kReceiptElements);
  data.receipt_fp32_anchor.resize(kReceiptElements);
  data.expected_spm_hashes.resize(kOccurrences);
  data.expected_receipt_hashes.resize(kOccurrences);

  for (std::size_t index = 0; index < layout.extent_elements; ++index) {
    for (unsigned core = 0; core < cores; ++core) {
      data.input[core][index] = producer ? kPoison : input_bits(variant, core, index);
    }
    data.residual[index] = residual_bits(variant, index);
  }

  for (unsigned occurrence = 0; occurrence < kOccurrences; ++occurrence) {
    const std::size_t shift = layout.shift_elements(occurrence);
    const std::size_t count = layout.occurrence_elements(occurrence);
    const std::uint16_t produced = producer_bits(variant, occurrence);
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
    data.expected_spm_hashes[occurrence] = fingerprint_words(
        data.expected.data() + shift, count);

    // The final SPM arena can retain only the prefix of occurrences 1..47
    // because the 48 shifted full outputs overlap.  Capture one full 256-value
    // vector from every owner shard before the next occurrence overwrites it.
    for (unsigned owner = 0; owner < cores; ++owner) {
      const std::size_t owner_start =
          std::size_t(rpu_ops::comm::shard_start(
              static_cast<unsigned>(layout.rows), kCols, owner)) *
          kProbeElements;
      TORCH_CHECK(rpu_ops::comm::owner_for(
                      owner_start, static_cast<unsigned>(layout.rows), kCols) ==
                      owner,
                  "AllReduce Graph owner sample does not begin in owner shard");
      for (std::size_t sample = 0; sample < kProbeElements; ++sample) {
        const std::size_t local = owner_start + sample;
        const std::size_t absolute = shift + local;
        std::array<std::uint16_t, cores> operands{};
        float anchor = 0.0f;
        for (unsigned core = 0; core < cores; ++core) {
          operands[core] = producer ? produced : data.input[core][absolute];
          anchor += rpu_ops::fp16_to_fp32(operands[core]);
        }
        anchor += rpu_ops::fp16_to_fp32(data.residual[absolute]);
        const std::size_t index = receipt_index(occurrence, owner, sample);
        data.receipt_fp32_anchor[index] = anchor;
        data.receipt_expected[index] = rpu_ops::comm::tree(
            operands, data.residual[absolute], owner, true);
      }
      data.expected_receipt_hashes[occurrence][owner] = fingerprint_words(
          data.receipt_expected.data() + receipt_index(occurrence, owner, 0),
          kProbeElements);
    }
  }
  return data;
}

struct ReceiptTensor {
  at::Tensor backing;
  at::Tensor payload;
  const void* tensor_impl = nullptr;
  const void* storage_impl = nullptr;
  const void* cpu_pointer = nullptr;
  std::uint64_t device_address = 0;
};

ReceiptTensor make_receipt() {
  const std::vector<int64_t> backing_shape{
      static_cast<int64_t>(kReceiptElements + 2 * kDdrGuardElements)};
  auto backing = rpu_empty(
      backing_shape, c10::ScalarType::Half, c10::Layout::Strided,
      c10::Device(c10::DeviceType::PrivateUse1), false,
      c10::MemoryFormat::Contiguous);
  const std::vector<int64_t> payload_shape{
      kOccurrences, cores, static_cast<int64_t>(kProbeElements)};
  auto payload = rpu_as_strided(
      backing, payload_shape, compute_contiguous_strides(payload_shape),
      static_cast<int64_t>(kDdrGuardElements));
  TORCH_CHECK(payload.is_contiguous() && payload.numel() == kReceiptElements &&
                  reinterpret_cast<std::uintptr_t>(payload.data_ptr()) % 256 == 0,
              "AllReduce Graph did not obtain an aligned contiguous receipt");
  ReceiptTensor result{std::move(backing), std::move(payload)};
  result.tensor_impl = result.payload.unsafeGetTensorImpl();
  result.storage_impl = result.payload.storage().unsafeGetStorageImpl();
  result.cpu_pointer = result.payload.const_data_ptr();
  result.device_address =
      rhino_lkn::RpuGetDevAddr(result.payload.data_ptr<c10::Half>());
  TORCH_CHECK(result.device_address != 0 && result.device_address % 256 == 0,
              "AllReduce Graph receipt has an invalid device address");
  return result;
}

void check_receipt_identity(const ReceiptTensor& receipt) {
  TORCH_CHECK(receipt.payload.unsafeGetTensorImpl() == receipt.tensor_impl &&
                  receipt.payload.storage().unsafeGetStorageImpl() ==
                      receipt.storage_impl &&
                  receipt.payload.const_data_ptr() == receipt.cpu_pointer &&
                  rhino_lkn::RpuGetDevAddr(
                      receipt.payload.data_ptr<c10::Half>()) ==
                      receipt.device_address,
              "AllReduce Graph fixed DDR receipt owner/address drifted");
}

void reset_receipt(ReceiptTensor& receipt) {
  std::vector<std::uint16_t> host(
      kReceiptElements + 2 * kDdrGuardElements, kGuard);
  std::fill(host.begin() + kDdrGuardElements,
            host.begin() + kDdrGuardElements + kReceiptElements, kPoison);
  write_mapped(receipt.backing.data_ptr(), host.data(), host.size() * 2);
  rpu_ddr_flush_force_sized(
      receipt.backing.data_ptr(), receipt.backing.nbytes());
}

std::vector<std::uint16_t> read_receipt(ReceiptTensor& receipt) {
  std::vector<std::uint16_t> host(
      kReceiptElements + 2 * kDdrGuardElements);
  rpu_ddr_flush_force_sized(
      receipt.backing.data_ptr(), receipt.backing.nbytes());
  read_mapped(receipt.backing.data_ptr(), host.data(), host.size() * 2);
  for (std::size_t i = 0; i < kDdrGuardElements; ++i) {
    TORCH_CHECK(host[i] == kGuard &&
                    host[kDdrGuardElements + kReceiptElements + i] == kGuard,
                "AllReduce Graph modified a DDR receipt guard at index ", i);
  }
  return {host.begin() + kDdrGuardElements,
          host.begin() + kDdrGuardElements + kReceiptElements};
}

struct IterationEvidence {
  unsigned variant = 0;
  std::size_t spm_checked_elements = 0;
  std::size_t receipt_checked_elements = 0;
  double fp32_max_abs = 0.0;
  std::uint64_t effective_input_hash = 0;
  std::uint64_t residual_hash = 0;
  std::vector<std::uint64_t> surviving_spm_hashes;
  std::vector<std::uint64_t> receipt_occurrence_hashes;
  std::vector<std::array<std::uint64_t, cores>> receipt_owner_hashes;
};

struct BucketEvidence {
  unsigned rows = 0;
  std::size_t graph_nodes = 0;
  std::size_t kernel_nodes = 0;
  std::size_t data_nodes = 0;
  std::size_t segments = 0;
  std::size_t replay_count = 0;
  std::size_t recapture_count = 0;
  std::size_t cache_size = 0;
  std::size_t allreduce_plan_count = 0;
  std::size_t producer_plan_count = 0;
  std::size_t fixed_dma_plan_count = 0;
  bool invariant_ok = false;
  std::uint64_t plan_hash = 0;
  std::array<unsigned, kOccurrences> capture_epoch_intent{};
  std::array<unsigned, kOccurrences> capture_counter_intent{};
  std::uint64_t capture_epoch_intent_hash = 0;
  std::uint64_t capture_counter_intent_hash = 0;
  std::array<IterationEvidence, 3> iterations;
};

struct ArmEvidence {
  std::string name;
  std::string schedule;
  std::string coverage;
  std::string evidence_role;
  bool instrumented = false;
  std::size_t max_cache_entries = 0;
  std::vector<BucketEvidence> buckets;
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
                         bool producer, ReceiptTensor* receipt) {
  IterationEvidence evidence;
  evidence.variant = variant;
  evidence.surviving_spm_hashes.resize(kOccurrences);
  evidence.receipt_occurrence_hashes.resize(kOccurrences);
  evidence.receipt_owner_hashes.resize(kOccurrences);
  evidence.effective_input_hash = kFnvOffset;
  for (unsigned core = 0; core < cores; ++core) {
    const auto& effective = producer ? data.expected_final_input : data.input[core];
    fingerprint_mix_words(
        evidence.effective_input_hash, effective.data(), effective.size());
  }
  evidence.residual_hash = kFnvOffset;
  fingerprint_mix_words(
      evidence.residual_hash, data.residual.data(), data.residual.size());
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
      ++evidence.spm_checked_elements;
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
    evidence.surviving_spm_hashes[occurrence] =
        fingerprint_words(canonical.data() + shift, count);
    TORCH_CHECK(evidence.surviving_spm_hashes[occurrence] ==
                    data.expected_spm_hashes[occurrence],
                "AllReduce Graph surviving SPM hash mismatch M=", layout.rows,
                " occurrence=", occurrence + 1,
                " sync_epoch=", occurrence);
  }

  if (receipt != nullptr) {
    const auto captured = read_receipt(*receipt);
    for (unsigned occurrence = 0; occurrence < kOccurrences; ++occurrence) {
      for (unsigned owner = 0; owner < cores; ++owner) {
        const std::size_t begin = receipt_index(occurrence, owner, 0);
        for (std::size_t sample = 0; sample < kProbeElements; ++sample) {
          const std::size_t index = begin + sample;
          const float actual = rpu_ops::fp16_to_fp32(captured[index]);
          const double difference = std::abs(
              static_cast<double>(actual) -
              static_cast<double>(data.receipt_fp32_anchor[index]));
          const double tolerance =
              0.01 + 0.002 * std::abs(data.receipt_fp32_anchor[index]);
          evidence.fp32_max_abs = std::max(evidence.fp32_max_abs, difference);
          ++evidence.receipt_checked_elements;
          TORCH_CHECK(std::isfinite(actual) && difference <= tolerance &&
                          captured[index] == data.receipt_expected[index],
                      "AllReduce Graph DDR receipt CPU FP32/tree mismatch M=",
                      layout.rows, " occurrence=", occurrence + 1,
                      " sync_epoch=", occurrence, " owner=", owner,
                      " sample=", sample, " actual_bits=", captured[index],
                      " expected_bits=", data.receipt_expected[index],
                      " fp32_abs=", difference, " tolerance=", tolerance);
        }
        evidence.receipt_owner_hashes[occurrence][owner] =
            fingerprint_words(captured.data() + begin, kProbeElements);
        TORCH_CHECK(
            evidence.receipt_owner_hashes[occurrence][owner] ==
                data.expected_receipt_hashes[occurrence][owner],
            "AllReduce Graph DDR receipt owner hash mismatch M=", layout.rows,
            " occurrence=", occurrence + 1, " sync_epoch=", occurrence,
            " owner=", owner);
      }
      evidence.receipt_occurrence_hashes[occurrence] = fingerprint_words(
          captured.data() + receipt_index(occurrence, 0, 0),
          cores * kProbeElements);
    }
  } else {
    evidence.receipt_occurrence_hashes.clear();
    evidence.receipt_owner_hashes.clear();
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

void append_owner_hashes(
    std::ostream& output,
    const std::vector<std::array<std::uint64_t, cores>>& hashes) {
  output << '[';
  for (std::size_t occurrence = 0; occurrence < hashes.size(); ++occurrence) {
    if (occurrence != 0) output << ',';
    output << '[';
    for (unsigned owner = 0; owner < cores; ++owner) {
      if (owner != 0) output << ',';
      output << '"' << hex64(hashes[occurrence][owner]) << '"';
    }
    output << ']';
  }
  output << ']';
}

void write_report(const char* path, const char* run_nonce, bool producer,
                  const std::vector<ArmEvidence>& arms) {
  TORCH_CHECK(path != nullptr && *path != '\0',
              "AllReduce Graph report path is required");
  TORCH_CHECK(run_nonce != nullptr && *run_nonce != '\0',
              "AllReduce Graph run nonce is required");
  TORCH_CHECK(arms.size() == 3 &&
                  std::all_of(arms.begin(), arms.end(), [](const auto& arm) {
                    return arm.buckets.size() == kRows.size();
                  }),
              "AllReduce Graph report requires three complete schedule arms");
  const std::string nonce(run_nonce);
  TORCH_CHECK(nonce.size() >= 16 && nonce.size() <= 128 &&
                  std::all_of(nonce.begin(), nonce.end(), [](unsigned char c) {
                    return std::isalnum(c) || c == '-' || c == '_';
                  }),
              "AllReduce Graph run nonce must be 16..128 safe characters");
  const std::filesystem::path final_path(path);
  const std::filesystem::path temporary_path(
      final_path.string() + ".tmp." + nonce);
  TORCH_CHECK(!std::filesystem::exists(final_path),
              "refusing to replace an existing AllReduce Graph report: ", path);
  TORCH_CHECK(!std::filesystem::exists(temporary_path),
              "AllReduce Graph temporary report already exists: ",
              temporary_path.string());

  std::ostringstream report;
  report << std::setprecision(17)
         << "{\"schema\":\"rhinoforge_source_allreduce_graph_smoke_v2\""
         << ",\"run_nonce\":\"" << nonce << "\""
         << ",\"passed\":true,\"producer_before_allreduce\":"
         << (producer ? "true" : "false")
         << ",\"cols\":2048,\"cores\":8,\"occurrences\":48"
         << ",\"owner_receipt_elements_per_occurrence\":2048"
         << ",\"owner_receipt_elements_per_owner\":256"
         << ",\"arm_count\":3"
         << ",\"spm_core0_base\":\"40000000\""
         << ",\"spm_core_stride_bytes\":16777216"
         << ",\"spm_address_preflight_passed\":true"
         << ",\"epoch_evidence_kind\":\"capture_call_intent_not_node_register_introspection\""
         << ",\"replay_plan_evidence_kind\":\"node_order_and_kernel_counts_only_no_register_values\""
         << ",\"occurrence_numbers\":[";
  for (unsigned i = 0; i < kOccurrences; ++i) {
    if (i != 0) report << ',';
    report << i + 1;
  }
  report << "],\"capture_call_intent_zero_based_sync_epochs\":[";
  for (unsigned i = 0; i < kOccurrences; ++i) {
    if (i != 0) report << ',';
    report << i;
  }
  report << "],\"capture_call_intent_global_counter_ids\":[";
  for (unsigned i = 0; i < kOccurrences; ++i) {
    if (i != 0) report << ',';
    report << 50U - i;
  }
  report << "],\"capture_call_intent_pairs\":[";
  for (unsigned i = 0; i < kOccurrences; ++i) {
    if (i != 0) report << ',';
    report << "{\"occurrence\":" << i + 1
           << ",\"sync_epoch\":" << i
           << ",\"global_counter_id\":" << 50U - i << '}';
  }
  report << "],\"capture_call_epoch_intent_fnv1a64\":\""
         << hex64(arms.front().buckets.front().capture_epoch_intent_hash)
         << "\""
         << ",\"capture_call_counter_intent_fnv1a64\":\""
         << hex64(arms.front().buckets.front().capture_counter_intent_hash)
         << "\""
         << ",\"arms\":[";
  for (std::size_t arm_index = 0; arm_index < arms.size(); ++arm_index) {
    if (arm_index != 0) report << ',';
    const auto& arm = arms[arm_index];
    report << "{\"name\":\"" << arm.name << "\""
           << ",\"schedule\":\"" << arm.schedule << "\""
           << ",\"coverage\":\"" << arm.coverage << "\""
           << ",\"evidence_role\":\"" << arm.evidence_role << "\""
           << ",\"instrumented\":"
           << (arm.instrumented ? "true" : "false")
           << ",\"max_cache_entries\":" << arm.max_cache_entries
           << ",\"buckets\":[";
    for (std::size_t bucket = 0; bucket < arm.buckets.size(); ++bucket) {
      if (bucket != 0) report << ',';
      const auto& item = arm.buckets[bucket];
      report << "{\"rows\":" << item.rows
           << ",\"graph_nodes\":" << item.graph_nodes
           << ",\"kernel_nodes\":" << item.kernel_nodes
           << ",\"data_nodes\":" << item.data_nodes
           << ",\"segments\":" << item.segments
           << ",\"build_count\":1"
           << ",\"replay_count\":" << item.replay_count
           << ",\"recapture_count\":" << item.recapture_count
           << ",\"cache_size\":" << item.cache_size
           << ",\"cache_invariant_ok\":" << (item.invariant_ok ? "true" : "false")
           << ",\"allreduce_plan_count\":" << item.allreduce_plan_count
           << ",\"producer_plan_count\":" << item.producer_plan_count
           << ",\"fixed_dma_plan_count\":" << item.fixed_dma_plan_count
           << ",\"plan_fnv1a64\":\"" << hex64(item.plan_hash) << "\""
           << ",\"capture_call_intent_fnv1a64\":\""
           << hex64(item.capture_epoch_intent_hash) << "\""
           << ",\"capture_counter_intent_fnv1a64\":\""
           << hex64(item.capture_counter_intent_hash) << "\""
           << ",\"iterations\":[";
      for (std::size_t iteration = 0;
           iteration < item.iterations.size(); ++iteration) {
        if (iteration != 0) report << ',';
        const auto& run = item.iterations[iteration];
        report << "{\"label\":\"" << (iteration == 1 ? 'B' : 'A') << "\""
             << ",\"variant\":" << run.variant
             << ",\"spm_checked_elements\":" << run.spm_checked_elements
             << ",\"receipt_checked_elements\":"
             << run.receipt_checked_elements
             << ",\"fp32_max_abs\":" << run.fp32_max_abs
             << ",\"effective_input_fnv1a64\":\""
             << hex64(run.effective_input_hash) << "\""
             << ",\"residual_fnv1a64\":\""
             << hex64(run.residual_hash) << "\""
             << ",\"surviving_spm_hashes_fnv1a64\":";
        append_hashes(report, run.surviving_spm_hashes);
        report << ",\"receipt_occurrence_hashes_fnv1a64\":";
        append_hashes(report, run.receipt_occurrence_hashes);
        report << ",\"receipt_owner_hashes_fnv1a64\":";
        append_owner_hashes(report, run.receipt_owner_hashes);
        report << '}';
      }
      report << "]}";
    }
    report << "]}";
  }
  report << "]}\n";

  std::ofstream output(temporary_path, std::ios::out | std::ios::trunc);
  TORCH_CHECK(output, "failed to open AllReduce Graph temporary report: ",
              temporary_path.string());
  output << report.str();
  output.flush();
  output.close();
  if (!output) {
    std::error_code ignored;
    std::filesystem::remove(temporary_path, ignored);
    TORCH_CHECK(false, "failed to write AllReduce Graph report: ", path);
  }
  std::error_code rename_error;
  std::filesystem::rename(temporary_path, final_path, rename_error);
  if (rename_error) {
    std::error_code ignored;
    std::filesystem::remove(temporary_path, ignored);
    TORCH_CHECK(false, "failed to publish AllReduce Graph report: ",
                rename_error.message());
  }
}

void execute_bucket(RpuGraphCache& cache, std::vector<BucketEvidence>& buckets,
                    std::size_t bucket_index, unsigned phase, bool producer,
                    bool instrumented, unsigned arm_id,
                    const std::string& arm_name, ReceiptTensor* receipt,
                    std::uint32_t region_offset,
                    std::uint64_t allocator_generation,
                    const std::array<std::uint32_t, cores>& core_addresses) {
  TORCH_CHECK(instrumented == (receipt != nullptr),
              "AllReduce Graph receipt/instrumentation mismatch");
  const unsigned row_count = kRows[bucket_index];
  const Layout layout(row_count);
  const unsigned variant = phase == 1 ? 1U : 0U;
  const CaseData data = make_case(layout, variant, producer);
  if (phase == 1 && row_count == 64) {
    TORCH_CHECK(
        producer ? producer_bits(variant, 0) != producer_bits(0, 0)
                 : data.input[0][0] != input_bits(0, 0, 0),
        "M64 B effective producer/input payload is not distinct from A");
  }
  if (receipt != nullptr) {
    check_receipt_identity(*receipt);
    reset_receipt(*receipt);
  }
  stage(layout, data, region_offset);
  TORCH_CHECK(SPM_ALLOC.generation() == allocator_generation,
              "AllReduce Graph SPM allocator generation drifted");
  for (unsigned core = 0; core < cores; ++core) {
    TORCH_CHECK(SPM_ALLOC.addr(core, region_offset) == core_addresses[core],
                "AllReduce Graph SPM address drifted on core ", core);
  }

  GraphSignature signature;
  signature.op_id = 0x52505504 + arm_id;
  signature.op_id_str = arm_name +
      (producer ? "_source_allreduce48_h2048_producer" :
                  "_source_allreduce48_h2048");
  signature.shapes = {static_cast<int64_t>(row_count), kCols, kOccurrences};
  signature.dtypes = {1};
  signature.flags = (producer ? 1 : 0) | (instrumented ? 2 : 0) |
      static_cast<int64_t>(arm_id << 8U);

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
      value.x = producer_bits(variant, occurrence);
      qwen35_lang_source::fill(
          input, static_cast<int64_t>(layout.tensor_elements), value,
          cores, true, false);
    }
    // ABI epochs are zero-based [0,47]. The report exposes the corresponding
    // human occurrence numbers [1,48] separately.
    qwen35_lang_source::all_reduce(
        input, residual, output, row_count, kCols, cores, cores,
        occurrence, false);
    if (phase == 0) {
      buckets[bucket_index].capture_epoch_intent[occurrence] = occurrence;
      buckets[bucket_index].capture_counter_intent[occurrence] =
          50U - occurrence;
    }
    if (receipt != nullptr) {
      for (unsigned owner = 0; owner < cores; ++owner) {
        const std::uint32_t owner_byte_offset = static_cast<std::uint32_t>(
            std::size_t(rpu_ops::comm::shard_start(row_count, kCols, owner)) *
            kProbeElements * sizeof(std::uint16_t));
        rpu_launch_spm_copy_ddr_dma(
            output + owner_byte_offset, receipt->payload,
            static_cast<int64_t>(receipt_index(occurrence, owner, 0)),
            static_cast<int64_t>(kProbeElements));
      }
    }
  }
  graph.end();
  cache.touch_entry(signature, replay);

  auto& evidence = buckets[bucket_index];
  evidence.iterations[phase] = verify(
      layout, data, region_offset, variant, producer, receipt);
  const auto snapshot = cache.snapshot();
  const auto entry = std::find_if(
      snapshot.begin(), snapshot.end(), [row_count](const auto& item) {
        return !item.signature.shapes.empty() &&
            item.signature.shapes[0] == static_cast<int64_t>(row_count);
      });
  TORCH_CHECK(entry != snapshot.end(),
              "AllReduce Graph cache entry missing M=", row_count);
  const std::size_t expected_kernel_nodes =
      producer ? 2 * kOccurrences : kOccurrences;
  TORCH_CHECK(cache.cache_invariant_ok() &&
                  entry->recapture_count == 0 &&
                  entry->replay_count == phase &&
                  entry->kernel_count == expected_kernel_nodes &&
                  entry->data_node_count ==
                      (instrumented ? kOccurrences * cores : 0) &&
                  entry->segment_count == 1,
              "AllReduce Graph lifecycle/cache invariant failed M=", row_count,
              " phase=", phase);
  const std::string plan = graph.dump_replay_plan();
  const std::size_t allreduce_count = count_token(
      plan, "kernel=all_reduce_residual ");
  const std::size_t producer_count = count_token(plan, "kernel=fill_f16 ");
  const std::size_t fixed_dma_count = count_token(plan, " kind=Dma ");
  const std::size_t graph_node_count = count_token(plan, "node[");
  const std::size_t expected_dma_count =
      instrumented ? kOccurrences * cores : 0;
  TORCH_CHECK(allreduce_count == kOccurrences &&
                  producer_count == (producer ? kOccurrences : 0) &&
                  fixed_dma_count == expected_dma_count &&
                  graph_node_count == expected_kernel_nodes + expected_dma_count,
              "AllReduce Graph replay plan mismatch M=", row_count,
              " allreduce=", allreduce_count,
              " producer=", producer_count,
              " fixed_dma=", fixed_dma_count,
              " graph_nodes=", graph_node_count);
  if (phase == 0) {
    evidence.graph_nodes = graph_node_count;
    evidence.kernel_nodes = entry->kernel_count;
    evidence.data_nodes = entry->data_node_count;
    evidence.segments = entry->segment_count;
    evidence.allreduce_plan_count = allreduce_count;
    evidence.producer_plan_count = producer_count;
    evidence.fixed_dma_plan_count = fixed_dma_count;
    evidence.plan_hash = replay_plan_node_hash(plan);
    evidence.capture_epoch_intent_hash =
        fingerprint_epochs(evidence.capture_epoch_intent);
    evidence.capture_counter_intent_hash =
        fingerprint_epochs(evidence.capture_counter_intent);
  } else {
    TORCH_CHECK(evidence.plan_hash == replay_plan_node_hash(plan),
                "AllReduce Graph replay plan changed M=", row_count);
  }
  evidence.replay_count = entry->replay_count;
  evidence.recapture_count = entry->recapture_count;
  evidence.cache_size = cache.size();
  evidence.invariant_ok = cache.cache_invariant_ok();
}

void verify_aba(const ArmEvidence& arm) {
  for (const auto& evidence : arm.buckets) {
    for (unsigned occurrence = 0; occurrence < kOccurrences; ++occurrence) {
      TORCH_CHECK(
          evidence.iterations[0].surviving_spm_hashes[occurrence] ==
                  evidence.iterations[2].surviving_spm_hashes[occurrence] &&
              evidence.iterations[0].surviving_spm_hashes[occurrence] !=
                  evidence.iterations[1].surviving_spm_hashes[occurrence],
          "AllReduce Graph A/B/A surviving SPM hash failure arm=", arm.name,
          " M=", evidence.rows, " occurrence=", occurrence + 1);
      if (arm.instrumented) {
        TORCH_CHECK(
            evidence.iterations[0].receipt_occurrence_hashes[occurrence] ==
                    evidence.iterations[2]
                        .receipt_occurrence_hashes[occurrence] &&
                evidence.iterations[0].receipt_occurrence_hashes[occurrence] !=
                    evidence.iterations[1]
                        .receipt_occurrence_hashes[occurrence],
            "AllReduce Graph A/B/A receipt hash failure arm=", arm.name,
            " M=", evidence.rows, " occurrence=", occurrence + 1);
        for (unsigned owner = 0; owner < cores; ++owner) {
          TORCH_CHECK(
              evidence.iterations[0]
                      .receipt_owner_hashes[occurrence][owner] ==
                      evidence.iterations[2]
                          .receipt_owner_hashes[occurrence][owner] &&
                  evidence.iterations[0]
                          .receipt_owner_hashes[occurrence][owner] !=
                      evidence.iterations[1]
                          .receipt_owner_hashes[occurrence][owner],
              "AllReduce Graph A/B/A owner receipt hash failure arm=",
              arm.name, " M=", evidence.rows,
              " occurrence=", occurrence + 1, " owner=", owner);
        }
      }
    }
    TORCH_CHECK(
        evidence.iterations[0].effective_input_hash ==
                evidence.iterations[2].effective_input_hash &&
            evidence.iterations[0].effective_input_hash !=
                evidence.iterations[1].effective_input_hash,
        "AllReduce Graph A/B/A effective input hash failure arm=", arm.name,
        " M=", evidence.rows);
    TORCH_CHECK(
        evidence.iterations[0].residual_hash ==
                evidence.iterations[2].residual_hash &&
            evidence.iterations[0].residual_hash !=
                evidence.iterations[1].residual_hash,
        "AllReduce Graph A/B/A residual hash failure arm=", arm.name,
        " M=", evidence.rows);
  }
}

ArmEvidence run_global_schedule(
    bool producer, bool instrumented, unsigned arm_id,
    const std::string& name, const std::string& coverage,
    std::uint32_t region_offset, std::uint64_t allocator_generation,
    const std::array<std::uint32_t, cores>& core_addresses) {
  ArmEvidence arm;
  arm.name = name;
  arm.schedule =
      "six ascending BUILDs; six descending B REPLAYs; six ascending A2 REPLAYs";
  arm.coverage = coverage;
  arm.evidence_role = instrumented
      ? "instrumented_diagnostic_only_not_original_topology_evidence"
      : "original_topology_gate";
  arm.instrumented = instrumented;
  arm.max_cache_entries = kRows.size();
  arm.buckets.resize(kRows.size());
  for (std::size_t i = 0; i < kRows.size(); ++i) arm.buckets[i].rows = kRows[i];

  std::vector<ReceiptTensor> receipts;
  if (instrumented) {
    receipts.reserve(kRows.size());
    for (std::size_t i = 0; i < kRows.size(); ++i) {
      receipts.push_back(make_receipt());
    }
  }
  const auto receipt_for = [&receipts, instrumented](std::size_t index) {
    return instrumented ? &receipts[index] : nullptr;
  };
  RpuGraphCache cache(kRows.size(), true);
  for (std::size_t i = 0; i < kRows.size(); ++i) {
    execute_bucket(cache, arm.buckets, i, 0, producer, instrumented, arm_id,
                   name, receipt_for(i), region_offset,
                   allocator_generation, core_addresses);
    TORCH_CHECK(cache.size() == i + 1 && cache.cache_invariant_ok(),
                "AllReduce Graph cache growth invariant failed after BUILD M=",
                kRows[i]);
  }
  TORCH_CHECK(cache.size() == kRows.size(),
              "AllReduce Graph did not retain all six bucket entries");
  for (std::size_t reverse = kRows.size(); reverse > 0; --reverse) {
    execute_bucket(cache, arm.buckets, reverse - 1, 1, producer, instrumented,
                   arm_id, name, receipt_for(reverse - 1), region_offset,
                   allocator_generation, core_addresses);
    TORCH_CHECK(cache.size() == kRows.size() && cache.cache_invariant_ok(),
                "AllReduce Graph cache changed during descending B replay");
  }
  for (std::size_t i = 0; i < kRows.size(); ++i) {
    execute_bucket(cache, arm.buckets, i, 2, producer, instrumented, arm_id,
                   name, receipt_for(i), region_offset,
                   allocator_generation, core_addresses);
    TORCH_CHECK(cache.size() == kRows.size() && cache.cache_invariant_ok(),
                "AllReduce Graph cache changed during ascending A replay");
  }

  verify_aba(arm);
  cache.clear();
  return arm;
}

ArmEvidence run_post_global_single_entry_schedule(
    bool producer, std::uint32_t region_offset,
    std::uint64_t allocator_generation,
    const std::array<std::uint32_t, cores>& core_addresses) {
  ArmEvidence arm;
  arm.name = "post_global_single_entry_uninstrumented";
  arm.schedule =
      "after global arm, each bucket BUILD A1 then REPLAY B then REPLAY A2; "
      "manual eviction before the next bucket because RpuGraphCache requires it";
  arm.coverage =
      "non-invasive: occurrences 1..47 retain owner0 256-element prefixes; "
      "occurrence 48 retains the full tensor on all eight cores";
  arm.evidence_role = "post_global_single_entry_original_topology_gate";
  arm.instrumented = false;
  arm.max_cache_entries = 1;
  arm.buckets.resize(kRows.size());
  for (std::size_t i = 0; i < kRows.size(); ++i) arm.buckets[i].rows = kRows[i];

  RpuGraphCache cache(1, true);
  for (std::size_t i = 0; i < kRows.size(); ++i) {
    if (i != 0) {
      const auto retained = cache.snapshot();
      TORCH_CHECK(retained.size() == 1,
                  "AllReduce single-entry cache lost its retained graph");
      cache.evict(retained.front().signature);
      TORCH_CHECK(cache.size() == 0 && cache.cache_invariant_ok(),
                  "AllReduce single-entry cache eviction failed");
    }
    for (unsigned phase = 0; phase < 3; ++phase) {
      execute_bucket(
          cache, arm.buckets, i, phase, producer, false, 0x10,
          arm.name, nullptr, region_offset, allocator_generation,
          core_addresses);
      TORCH_CHECK(cache.size() == 1 && cache.cache_invariant_ok(),
                  "AllReduce single-entry cache invariant failed M=", kRows[i],
                  " phase=", phase);
    }
  }
  verify_aba(arm);
  cache.clear();
  return arm;
}

std::vector<ArmEvidence> run_all_arms(bool producer) {
  const Layout maximum_layout(kRows.back());
  SpmAllocator::ScopedTemporary temporary_scope;
  const std::uint32_t region_offset =
      SPM_ALLOC.alloc_temporary(maximum_layout.bytes);
  const auto allocator_generation = SPM_ALLOC.generation();

  TORCH_CHECK(SPM_ALLOC.addr(0, 0) == rpu_ops::comm::global_spm_base,
              "AllReduce Graph core0 SPM base mismatch: got ",
              SPM_ALLOC.addr(0, 0), " expected ",
              rpu_ops::comm::global_spm_base);
  std::array<std::uint32_t, cores> core_addresses{};
  for (unsigned core = 0; core < cores; ++core) {
    const std::uint32_t expected_base = rpu_ops::comm::global_spm_base +
        core * rpu_ops::comm::core_stride_bytes;
    TORCH_CHECK(SPM_ALLOC.addr(core, 0) == expected_base,
                "AllReduce Graph SPM 16 MiB stride mismatch core=", core,
                " got=", SPM_ALLOC.addr(core, 0),
                " expected=", expected_base);
    core_addresses[core] = SPM_ALLOC.addr(core, region_offset);
  }

  std::vector<ArmEvidence> arms;
  arms.reserve(3);
  const std::string global_uninstrumented_coverage = producer
      ? "non-invasive (no DMA taps): 48 AllReduce occurrences, each preceded "
        "by its source fill producer; occurrences 1..47 retain owner0 "
        "256-element prefixes and occurrence 48 retains the full tensor on "
        "all eight cores"
      : "non-invasive continuous 48-AllReduce topology: occurrences 1..47 "
        "retain owner0 256-element prefixes; occurrence 48 retains the full "
        "tensor on all eight cores";
  arms.push_back(run_global_schedule(
      producer, false, 0,
      "production_global_uninstrumented",
      global_uninstrumented_coverage,
      region_offset, allocator_generation, core_addresses));
  arms.push_back(run_post_global_single_entry_schedule(
      producer, region_offset, allocator_generation, core_addresses));
  arms.push_back(run_global_schedule(
      producer, true, 0x20,
      "global_instrumented_owner_receipt",
      "diagnostic topology with eight fixed core0-SPM-to-DDR DMA taps after "
      "each occurrence; verifies 256 elements from every owner shard",
      region_offset, allocator_generation, core_addresses));
  return arms;
}

}  // namespace

extern "C" __attribute__((visibility("default")))
int rpu_test_source_allreduce_graph(const char* report_path,
                                    int producer_before_allreduce,
                                    const char* run_nonce) {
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

    std::vector<ArmEvidence> arms = run_all_arms(producer);
    write_report(report_path, run_nonce, producer, arms);
    std::cout << "PASS: source AllReduce Graph isolation, six H2048 buckets, "
              << "48 occurrences, production-global and post-global "
              << "single-entry non-invasive A/B/A plus instrumented owner "
              << "receipt diagnostics, CPU FP32/tree oracle, TP8 "
              << "outputs/inputs/SPM+DDR guards"
              << (producer ? ", producer-before-AllReduce" : "") << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
