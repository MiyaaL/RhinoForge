// rpu_qwen3_5_model.cpp — Qwen3.5 hybrid-attention fused model (v3).
// See rpu_qwen3_5_model.h for scope. Full-attention emission mirrors
// CausalDecoderModel::build_layer_subgraph (rpu_qwen3_model.cpp) for the
// non-M-RoPE, QK-norm path; GDN layers dispatch to build_gdn(decode) by chunk.len.
//
// ── FILE MAP (read order: main flow → mixers → buffers/config → setup → C-API) ──
//   MAIN FLOW
//     forward()               — Python entry's workhorse; drives run_all_layers
//     build_layer_subgraph()  — assembles ONE layer: input DMA → input_layernorm →
//                               token mixer → shared post_norm + MLP + output
//   TOKEN MIXERS (read normed "input_norm"; end with all_reduce that adds h_in residual)
//     build_full_attention()  — QK-norm + (partial M-)RoPE + SDPA + gated o_proj
//     build_gdn()             — unified GDN mixer; if(decode) splits recurrent (seq=1)
//                               vs chunked delta-rule (prefill, L>1); shared setup/proj/tail
//     emit_mlp_and_output()   — shared post-mixer tail (post_norm + MLP + final_norm + out)
//   SPM LAYOUT       declare_buffers() — full-attn + the active GDN decode/prefill set
//   GRAPH-PLAN HOOKS static_config / dynamic_config / subclass_chunk_size_valid
//   SETUP            set_weights() (store swizzled weights)
//   C-API (bottom)   rpu_qwen3_5_* free funcs — Python handle ↔ object bridges
#include "rpu_qwen3_5_model.h"
#include "wall_qwen35_neon_preprocess.h"
#include "rpu_qwen3_5_lang_source.h"
#include "rpu_qwen3_5_lang_packed_source.h"
#include "rpu_qwen3_5_lang_attention_source.h"

#include "model_handle_registry.h"
#include "rpu_ops.h"
#include "rpu_spm_buffers.h"
#include "rpu_helpers.h"
#include "rpu_profile.h"         // rpu_ddr_flush
#include "rpu_runtime_state.h"   // diagnostic-only hidden-state export
#include "rpu_qwen3_5_action_source.h"

#include <c10/util/Half.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>     // std::sqrt (GDN qk_scale)
#include <cstdio>    // std::sscanf (diagnostic tile-search spec)
#include <cstdlib>   // std::getenv (diagnostic Wall decode fusion toggle)
#include <cstring>   // std::strcmp
#include <limits>
#include <utility>

using namespace at;
using namespace ::rhino_lkn;

#define NUM_CORES 8
#define DWIDTH 2

namespace {

// Matches QWEN3_5_TOTAL_PADDING_CAP (63 alignment + 64 optional rows).
constexpr int64_t kGdnPrefillPaddingCap = 127;

constexpr int64_t balanced_conv_segment_first(
    int64_t rows, int64_t segments, int64_t segment) {
    return segment * (rows / segments)
        + std::min<int64_t>(segment, rows % segments);
}

constexpr int64_t front_loaded_conv_segment_first(
    int64_t rows, int64_t segments, int64_t segment) {
    return segment == 0 ? 0
                        : rows % segments + segment * (rows / segments);
}

static_assert(balanced_conv_segment_first(299, 8, 1) == 38);
static_assert(balanced_conv_segment_first(299, 8, 2) == 76);
static_assert(balanced_conv_segment_first(313, 8, 1) == 40);
static_assert(balanced_conv_segment_first(321, 8, 1) == 41);
static_assert(balanced_conv_segment_first(383, 8, 1) == 48);
static_assert(balanced_conv_segment_first(383, 8, 2) == 96);
static_assert(balanced_conv_segment_first(383, 8, 7) == 336);
static_assert(front_loaded_conv_segment_first(299, 8, 1) == 40);
static_assert(front_loaded_conv_segment_first(313, 8, 1) == 40);
static_assert(front_loaded_conv_segment_first(321, 8, 1) == 41);
static_assert(front_loaded_conv_segment_first(383, 8, 1) == 54);
static_assert(front_loaded_conv_segment_first(383, 8, 7) == 336);

constexpr int64_t kWallActionNumLayers = 24;
constexpr int64_t kWallActionHiddenSize = 1024;
constexpr int64_t kWallActionIntermediateSize = 2048;
constexpr int64_t kWallActionNumQHeads = 8;
constexpr int64_t kWallActionEffectiveKvHeads = 8;
constexpr int64_t kWallActionHeadDim = 256;
constexpr int64_t kWallActionFullLayers[] = {3, 7, 11, 15, 19, 23};

// This is intentionally a cold, process-level diagnostic switch.  It is read
// while the action graph is being built, so changing it after BUILD requires a
// fresh process (or an explicit graph invalidation).  The default keeps the
// certified two-launch path; the fused arm reuses the release asset's
// llama_silu_mul operator and must be A/B validated before being enabled by a
// production profile.
bool wall_action_fused_silu_mul_enabled() {
    const char* value = std::getenv("RPU_QWEN35_WALL_FUSED_SILU_MUL");
    return value != nullptr && std::strcmp(value, "1") == 0;
}

bool wall_action_prereduce_residual_gate_enabled() {
    const char* value =
        std::getenv("RPU_QWEN35_WALL_PREREDUCE_RESIDUAL_GATE");
    return value != nullptr && std::strcmp(value, "1") == 0;
}

// Cold, Wall-only tile-search hook. The generated Linear planner remains the
// default; a spec such as ``32x256x1024=128`` selects one release-admitted
// FP16 ACC32 n-tile for exactly that local shape. Multiple entries may be
// separated by ',' or ';'. This is intentionally parsed while graph nodes are
// being built and is never consulted by non-Wall models.
int wall_action_gemm_tile_override(int64_t m, int64_t n, int64_t k) {
    const char* spec = std::getenv("RPU_QWEN35_WALL_GEMM_TILES");
    if (spec == nullptr || *spec == '\0') return 0;
    const char* cursor = spec;
    while (*cursor != '\0') {
        while (*cursor == ' ' || *cursor == '\t' || *cursor == ',' ||
               *cursor == ';') {
            ++cursor;
        }
        if (*cursor == '\0') break;
        long long em = 0, en = 0, ek = 0;
        int et = 0, consumed = 0;
        const int fields = std::sscanf(
            cursor, "%lldx%lldx%lld=%d%n", &em, &en, &ek, &et, &consumed);
        TORCH_CHECK(fields == 4 && consumed > 0,
                    "RPU_QWEN35_WALL_GEMM_TILES expects MxNxK=n entries, got ",
                    spec);
        if (em == m && en == n && ek == k) return et;
        cursor += consumed;
        if (*cursor != '\0' && *cursor != ',' && *cursor != ';' &&
            *cursor != ' ' && *cursor != '\t') {
            TORCH_CHECK(false,
                        "RPU_QWEN35_WALL_GEMM_TILES has an invalid separator in ",
                        spec);
        }
    }
    return 0;
}

// PARTIAL_MROPE encodes DDR bases in 256-byte units (addr >> 8). The caching
// allocator guarantees only 32-byte alignment, so retain an aligned view when
// needed instead of silently truncating address bits in the launcher.
at::Tensor keep_256b_aligned_rpu_copy(const at::Tensor& src,
                                      const char* name) {
    TORCH_CHECK(src.defined() && src.device().type() == at::kPrivateUse1
                && src.scalar_type() == at::kHalf && src.is_contiguous(),
                name, " must be a contiguous FP16 RPU tensor");
    const uint64_t src_addr = RpuGetDevAddr(src.data_ptr<c10::Half>());
    if ((src_addr & 0xFF) == 0)
        return src;

    constexpr int64_t kAlignmentBytes = 256;
    constexpr int64_t kAlignmentElems =
        kAlignmentBytes / static_cast<int64_t>(sizeof(c10::Half));
    auto storage = at::empty({src.numel() + kAlignmentElems}, src.options());
    const uint64_t storage_addr =
        RpuGetDevAddr(storage.data_ptr<c10::Half>());
    const int64_t byte_offset = static_cast<int64_t>(
        (kAlignmentBytes - (storage_addr & (kAlignmentBytes - 1)))
        & (kAlignmentBytes - 1));
    TORCH_CHECK(byte_offset % static_cast<int64_t>(sizeof(c10::Half)) == 0,
                name, " allocator returned an address incompatible with FP16 alignment");
    auto aligned = storage.narrow(
        0, byte_offset / static_cast<int64_t>(sizeof(c10::Half)), src.numel()
    ).view(src.sizes());
    aligned.copy_(src);
    TORCH_CHECK((RpuGetDevAddr(aligned.data_ptr<c10::Half>()) & 0xFF) == 0,
                name, " failed to create a 256-byte aligned RPU copy");
    return aligned;
}

}  // namespace

namespace v3 {

Qwen3_5Model::Qwen3_5Model() = default;
Qwen3_5Model::~Qwen3_5Model() = default;

void Qwen3_5Model::set_chunk_size_cap(int64_t cap) {
    TORCH_CHECK(cap == 0 || cap >= 64,
                "Qwen3.5 text chunk cap must be 0 or at least 64, got ", cap);
    TORCH_CHECK(get_last_resolved_chunk_size() == 0,
                "Qwen3.5 text chunk cap must be set before the first forward");
    chunk_size_cap_ = cap;
    set_chunk_size_override(0);
    invalidate_model_state();
}

void Qwen3_5Model::set_prefill_chunk_size(int64_t chunk_size) {
    TORCH_CHECK(chunk_size == 0
                    || (chunk_size >= 64 && (chunk_size % 64 == 0 || chunk_size == 464)),
                "Qwen3.5 text chunk size must be 0 (auto), a positive "
                "multiple of 64, or 464, got ", chunk_size);
    // Prefill is a bounded raw-Graph one-shot, not a retained GraphCache entry.
    // It is therefore safe for the certification harness to switch this exact
    // request between independent cache-reset legs on one loaded model.  The
    // public execution configuration remains cold/per-instance; this internal
    // setter invalidates the FMB layout before the next one-shot build.
    set_chunk_size_override(chunk_size);
    prefill_chunk_cache_.clear();
    invalidate_model_state();
}

void Qwen3_5Model::set_linear_acc32(bool enabled) {
    TORCH_CHECK(get_last_resolved_chunk_size() == 0,
                "Qwen3.5 linear accumulation mode must be set before the first forward");
    linear_acc32_ = enabled;
    invalidate_model_state();
}

void Qwen3_5Model::set_fast_replay(bool enabled) {
    TORCH_CHECK(get_last_resolved_chunk_size() == 0,
                "Qwen3.5 fast replay must be set before the first forward");
    fast_replay_enabled_ = enabled;
    invalidate_model_state();
}

void Qwen3_5Model::enable_action_mode() {
    TORCH_CHECK(get_last_resolved_chunk_size() == 0,
                "Qwen3.5 action mode must be enabled before the first forward");
    TORCH_CHECK(num_layers() > 0,
                "Qwen3.5 action mode requires set_weights first");
    TORCH_CHECK(!has_gdn_,
                "Qwen3.5 action mode supports all-full-attention experts only");
    TORCH_CHECK(!wall_action_mode_,
                "Qwen3.5 G0.5 action mode and Wall action mode are mutually exclusive");
    action_mode_ = true;
    action_prefix_lens_.assign(num_layers(), 0);
    set_chunk_size_override(0);
    invalidate_model_state();
}

void Qwen3_5Model::enable_wall_action_mode(at::IntArrayRef full_layers) {
    TORCH_CHECK(get_last_resolved_chunk_size() == 0,
                "Qwen3.5 Wall action mode must be enabled before the first forward");
    TORCH_CHECK(num_layers() > 0,
                "Qwen3.5 Wall action mode requires set_weights first");
    TORCH_CHECK(!action_mode_,
                "Qwen3.5 Wall action mode must be selected directly after set_weights");
    TORCH_CHECK(!has_gdn_,
                "Qwen3.5 Wall action mode requires an all-full/no-GDN weight shell");
    TORCH_CHECK(num_layers() == kWallActionNumLayers
                && hidden_size() == kWallActionHiddenSize
                && intermediate_size() == kWallActionIntermediateSize
                && num_q_heads() == kWallActionNumQHeads
                && num_kv_heads() == kWallActionEffectiveKvHeads
                && head_dim() == kWallActionHeadDim,
                "Qwen3.5 Wall action mode supports only layers=24, hidden=1024, "
                "intermediate=2048, q_heads=8, effective_kv_heads=8, head_dim=256; got ",
                "layers=", num_layers(), ", hidden=", hidden_size(),
                ", intermediate=", intermediate_size(),
                ", q_heads=", num_q_heads(),
                ", effective_kv_heads=", num_kv_heads(),
                ", head_dim=", head_dim());
    constexpr int64_t num_full_layers =
        static_cast<int64_t>(sizeof(kWallActionFullLayers)
                             / sizeof(kWallActionFullLayers[0]));
    TORCH_CHECK(static_cast<int64_t>(full_layers.size()) == num_full_layers,
                "Qwen3.5 Wall action full_layers must be exactly "
                "[3, 7, 11, 15, 19, 23]");

    wall_action_full_mask_.assign(num_layers(), 0);
    for (int64_t i = 0; i < num_full_layers; ++i) {
        TORCH_CHECK(full_layers[i] == kWallActionFullLayers[i],
                    "Qwen3.5 Wall action full_layers must be exactly "
                    "[3, 7, 11, 15, 19, 23]");
        wall_action_full_mask_[full_layers[i]] = 1;
    }

    action_mode_ = true;
    wall_action_mode_ = true;
    wall_action_fusion_ = qwen35_action_source::fusion_enabled();
    if (wall_action_fusion_) {
        bool packed = static_cast<int64_t>(action_qkvg_w_.size()) == num_layers();
        for (int64_t i = 0; packed && i < num_layers(); ++i)
            packed = !wall_action_full_mask_[i] || action_qkvg_w_[i].defined();
        TORCH_CHECK(packed || !rpu_source_ops::action_fusion_explicit(),
                    "RPU_QWEN35_ACTION_FUSION=1 requires packed q/k/v/gate "
                    "weights (qwen3_5_set_action_fusion_weights) before "
                    "enable_wall_action_mode");
        if (!packed) {
            TORCH_WARN("Wall Action fused programs disabled: this install did "
                       "not provide packed q/k/v/gate weights");
            wall_action_fusion_ = false;
        }
    }
    wall_action_mxint8_ = !action_mx_.empty();
    if (wall_action_mxint8_) {
        TORCH_CHECK(qwen35_action_source::mxint8_available(),
                    "Wall Action MXINT8 requires an rpu_ops SDK with "
                    "rpu_ops/mxint8_abi.hpp and a rebuilt RhinoForge");
        TORCH_CHECK(wall_action_fusion_,
                    "Wall Action MXINT8 runs only inside the fused Action "
                    "programs; keep RPU_QWEN35_ACTION_FUSION enabled and "
                    "install packed q/k/v/gate weights");
        for (int64_t i = 0; i < num_layers(); ++i) {
            const auto& mx = action_mx_[i];
            TORCH_CHECK(!wall_action_full_mask_[i] ||
                            (mx.o.defined() && mx.qkvg.defined()),
                        "Wall Action MXINT8 full-attention layer ", i,
                        " lacks o or q/k/v/gate weights");
        }
    }
    action_residual_eps_ = eps_ / 16.0;
    action_prefix_lens_.assign(num_layers(), 0);
    action_step_active_ = false;
    action_loop_active_ = false;
    action_num_steps_ = 1;
    set_chunk_size_override(0);
    invalidate_model_state();
}

void Qwen3_5Model::set_action_io_weights(
    const at::Tensor& input_w, const at::Tensor& input_b,
    const at::Tensor& output_w, const at::Tensor& output_b,
    int64_t action_dim, int64_t action_dim_pad, int64_t action_len) {
    TORCH_CHECK(action_mode_,
                "Qwen3.5 action I/O weights require action mode");
    if (wall_action_mode_) {
        if (action_len == 16) {
#if defined(RPU_HAS_SOURCE_ACTION) && defined(RPU_OPS_HAS_ACTION_ROWS)
            TORCH_CHECK(qwen35_action_source::enabled(), "Wall H16 requires source Action");
#else
            TORCH_CHECK(false, "Wall H16 requires a rows-capable source Action SDK");
#endif
        }
        TORCH_CHECK(action_dim == 26 && action_dim_pad == 64 && (action_len == 16 || action_len == 32),
                    "Wall FP16 action I/O requires dim=26, packed dim=64, horizon=16 or 32");
        TORCH_CHECK(!wall_action_mxint8_ || action_len == 16,
                    "Wall Action MXINT8 programs require horizon 16 (M16)");
    }
    TORCH_CHECK(get_last_resolved_chunk_size() == 0,
                "Qwen3.5 action I/O weights must be set before the first forward");
    TORCH_CHECK(action_dim > 0 && action_dim_pad >= action_dim
                && action_dim_pad % 16 == 0,
                "Qwen3.5 action dimensions must satisfy 0 < dim <= padded dim "
                "and padded dim must be a multiple of 16");
    TORCH_CHECK(action_len > 0 && action_len % 16 == 0,
                "Qwen3.5 action length must be a positive multiple of 16");
    auto check_rpu_half = [](const at::Tensor& tensor, const char* name) {
        TORCH_CHECK(tensor.defined()
                    && tensor.device().type() == at::kPrivateUse1
                    && tensor.scalar_type() == at::kHalf
                    && tensor.is_contiguous(),
                    name, " must be contiguous FP16 on RPU");
    };
    check_rpu_half(input_w, "Qwen3.5 action input weight");
    check_rpu_half(input_b, "Qwen3.5 action input bias");
    check_rpu_half(output_w, "Qwen3.5 action output weight");
    check_rpu_half(output_b, "Qwen3.5 action output bias");
    TORCH_CHECK(input_w.numel() == hidden_size() * action_dim_pad
                && input_b.numel() == hidden_size(),
                "Qwen3.5 action input projection shape mismatch");
    TORCH_CHECK(output_w.numel() == action_dim_pad * hidden_size()
                && output_b.numel() == action_dim_pad,
                "Qwen3.5 action output projection shape mismatch");

    action_input_w_ = input_w;
    action_input_b_ = input_b;
    action_output_w_ = output_w;
    action_output_b_ = output_b;
    action_dim_ = action_dim;
    action_dim_pad_ = action_dim_pad;
    action_len_ = action_len;
    action_loop_active_ = false;
    action_num_steps_ = 1;
    action_euler_scale_pinned_ = false;
    auto options = input_w.options();
    action_hidden_stage_ = at::empty(
        {1, action_len_, hidden_size()}, options);
    action_velocity_stage_ = at::empty(
        {1, action_len_, action_dim_pad_}, options);
    invalidate_model_state();
}

void Qwen3_5Model::set_wall_action_residual_scale(double scale) {
    TORCH_CHECK(wall_action_mode_ && action_input_w_.defined()
                && get_last_resolved_chunk_size() == 0,
                "Wall residual scale must be fixed after I/O installation and before the first forward");
    TORCH_CHECK((action_len_ == 32 && scale == 4.0)
                || (action_len_ == 16 && scale == 256.0),
                "Wall residual layout requires H32/S4 or H16/S256");
    if (scale != 4.0) {
#if defined(RPU_HAS_SOURCE_ACTION) && defined(RPU_OPS_HAS_ACTION_NORMALIZATION_SCALE)
        TORCH_CHECK(qwen35_action_source::enabled(),
                    "Wall H16 residual scaling requires source Action");
#else
        TORCH_CHECK(false, "Wall H16 residual scaling requires a range-capable rpu_ops SDK");
#endif
    }
    action_residual_scale_ = scale;
    // Keep epsilon representable in FP16. The source norm applies an FP32
    // mean factor f^2 and a numerator factor f=S/4, exactly reproducing
    // RMSNorm(x/S, eps/S^2) without rounding eps/S^2 to zero.
    invalidate_model_state();
}

int64_t Qwen3_5Model::resolve_prefill_chunk_size(int64_t execution_len) {
    TORCH_CHECK(is_admitted_prefill_bucket(execution_len),
                "Qwen3.5 prefill execution length must be a valid prefill bucket, got ",
                execution_len);
    const uint64_t gen = SPM_ALLOC.persistent_generation();
    if (prefill_chunk_cache_gen_ != gen) {
        prefill_chunk_cache_.clear();
        prefill_chunk_cache_gen_ = gen;
    }
    auto it = prefill_chunk_cache_.find(execution_len);
    if (it != prefill_chunk_cache_.end()) {
        return it->second;
    }
    const int64_t resolved = resolve_chunk_size_for_shape(
        execution_len, /*position=*/0, std::nullopt, /*is_causal=*/true);
    prefill_chunk_cache_[execution_len] = resolved;
    return resolved;
}

at::Tensor Qwen3_5Model::forward_action(
    const at::Tensor& hidden_states,
    const at::Tensor& adaptive_mod,
    std::vector<at::Tensor>& k_caches,
    std::vector<at::Tensor>& v_caches,
    at::IntArrayRef prefix_lens) {
    TORCH_CHECK(action_mode_,
                "Qwen3.5 action forward requires enable_action_mode()");
    TORCH_CHECK(hidden_states.dim() == 3 && hidden_states.size(0) == 1,
                "Qwen3.5 action hidden_states must be [1, action_len, hidden]");
    const int64_t seq_len = hidden_states.size(1);
    if (wall_action_mode_) {
        TORCH_CHECK(action_len_ != 16 || action_residual_scale_ == 256.0,
                    "Wall H16 requires the cold S256 residual layout");
        TORCH_CHECK(seq_len == action_len_
                    && hidden_states.size(2) == kWallActionHiddenSize,
                    "Qwen3.5 Wall action hidden_states must be exactly [1, horizon, 1024], got ",
                    hidden_states.sizes());
    }
    TORCH_CHECK(seq_len > 0 && seq_len % 16 == 0,
                "Qwen3.5 action_len must be a positive multiple of 16, got ",
                seq_len);
    TORCH_CHECK(adaptive_mod.defined() && adaptive_mod.dim() == 2
                && adaptive_mod.size(0) == 2 * num_layers() + 1
                && adaptive_mod.size(1) == 3 * hidden_size(),
                "Qwen3.5 action adaptive_mod must be [",
                2 * num_layers() + 1, ", ", 3 * hidden_size(), "], got ",
                adaptive_mod.sizes());
    TORCH_CHECK(adaptive_mod.device().type() == at::kPrivateUse1
                && adaptive_mod.scalar_type() == at::kHalf
                && adaptive_mod.is_contiguous(),
                "Qwen3.5 action adaptive_mod must be contiguous FP16 on RPU");
    TORCH_CHECK(static_cast<int64_t>(prefix_lens.size()) == num_layers(),
                "Qwen3.5 action prefix_lens must have ", num_layers(),
                " entries, got ", prefix_lens.size());
    TORCH_CHECK(prefill_cos_.defined() && prefill_sin_.defined()
                && prefill_cos_.size(0) >= seq_len,
                "Qwen3.5 action requires set_prefill_rope with at least ",
                seq_len, " rows before forward");

    action_prefix_lens_.assign(prefix_lens.begin(), prefix_lens.end());
    int64_t max_prefix = 0;
    int64_t wall_full_prefix = -1;
    for (int64_t i = 0; i < num_layers(); ++i) {
        const int64_t prefix = action_prefix_lens_[i];
        TORCH_CHECK(prefix >= 0,
                    "Qwen3.5 action prefix_lens[", i, "] must be non-negative");
        if (wall_action_mode_ && !wall_action_full_mask_[i]) {
            TORCH_CHECK(prefix == 0,
                        "Qwen3.5 Wall identity layer ", i,
                        " must have prefix_lens[", i, "] == 0");
            continue;
        }
        if (wall_action_mode_) {
            TORCH_CHECK(prefix <= wall_max_prefix_rows(),
                        "Qwen3.5 Wall full-layer prefix exceeds its cold cap, got ",
                        prefix, " at layer ", i);
            if (wall_full_prefix < 0) {
                wall_full_prefix = prefix;
            } else {
                TORCH_CHECK(prefix == wall_full_prefix,
                            "Qwen3.5 Wall full-layer prefixes must be equal; layer ",
                            i, " has ", prefix, " versus ", wall_full_prefix);
            }
            TORCH_CHECK(i < static_cast<int64_t>(k_caches.size())
                        && i < static_cast<int64_t>(v_caches.size()),
                        "Qwen3.5 Wall cache lists are missing full layer ", i);
            const auto& kc = k_caches[i];
            const auto& vc = v_caches[i];
            TORCH_CHECK(kc.defined() && vc.defined()
                        && kc.dim() == 7 && vc.dim() == 7
                        && kc.sizes() == vc.sizes()
                        && kc.size(0) == 1
                        && kc.size(2) == 1 && kc.size(3) == 16
                        && kc.size(4) == 8 && kc.size(5) == 16
                        && kc.size(6) == 16,
                        "Qwen3.5 Wall cache[", i,
                        "] must use the effective-KV8 7D RPUCache topology "
                        "[1, blocks, 1, 16, 8, 16, 16], got k=",
                        kc.sizes(), " v=", vc.sizes());
            const int64_t k_capacity = kc.size(1) * 16;
            const int64_t v_capacity = vc.size(1) * 16;
            TORCH_CHECK(prefix + seq_len <= k_capacity
                        && prefix + seq_len <= v_capacity,
                        "Qwen3.5 Wall K/V cache capacity exceeded at layer ", i,
                        ": prefix=", prefix, " action_len=", seq_len,
                        " k_capacity=", k_capacity,
                        " v_capacity=", v_capacity);
        } else {
            TORCH_CHECK(i < static_cast<int64_t>(k_caches.size())
                        && k_caches[i].defined() && k_caches[i].dim() == 7,
                        "Qwen3.5 action K cache[", i,
                        "] must be a defined 7D tensor");
            const int64_t capacity = k_caches[i].size(1) * 16;
            TORCH_CHECK(prefix + seq_len <= capacity,
                        "Qwen3.5 action cache capacity exceeded at layer ", i,
                        ": prefix=", prefix, " action_len=", seq_len,
                        " capacity=", capacity);
        }
        max_prefix = std::max(max_prefix, prefix);
    }

    adaptive_mod_ref_ = adaptive_mod;
    adaptive_mod_live_base_ =
        ::rhino_lkn::RpuGetDevAddr(adaptive_mod.data_ptr<c10::Half>());
    {
        const uint32_t mod_ver = adaptive_mod.is_inference() ? 0 : adaptive_mod._version();
        if (adaptive_mod.data_ptr() != last_flushed_mod_ptr_ ||
            adaptive_mod.nbytes() != last_flushed_mod_bytes_ ||
            mod_ver != last_flushed_mod_ver_) {
            rpu_ddr_flush_force_sized(
                adaptive_mod.data_ptr<c10::Half>(), adaptive_mod.nbytes());
            last_flushed_mod_ptr_ = adaptive_mod.data_ptr();
            last_flushed_mod_bytes_ = adaptive_mod.nbytes();
            last_flushed_mod_ver_ = mod_ver;
        }
    }
    if (wall_action_fusion_) refresh_action_mod_fixed(adaptive_mod);
    action_step_active_ = false;
    fast_replay_active_ = fast_replay_enabled_;

    // Bidirectional action self-attention requires the entire suffix to be
    // inserted before SDPA; force one chunk for this fixed-horizon forward.
    set_chunk_size_override(seq_len);
    return run_all_layers(
        hidden_states, k_caches, v_caches, std::nullopt,
        max_prefix, /*is_causal=*/false);
}

at::Tensor Qwen3_5Model::forward_action_step(
    const at::Tensor& action,
    const at::Tensor& action_keep_mask,
    at::Tensor& action_out,
    double delta_t,
    const at::Tensor& adaptive_mod,
    std::vector<at::Tensor>& k_caches,
    std::vector<at::Tensor>& v_caches,
    at::IntArrayRef prefix_lens,
    int64_t num_steps,
    const at::Tensor& padding_velocity,
    const at::Tensor& rtc_prefix, int64_t rtc_delay) {
    TORCH_CHECK(action_mode_ && action_input_w_.defined(),
                "Qwen3.5 action step requires action mode and I/O weights");
    TORCH_CHECK(!wall_action_mode_ || action_len_ != 16 || action_residual_scale_ == 256.0,
                "Wall H16 requires the cold S256 residual layout");
    TORCH_CHECK(rtc_delay == wall_action_rtc_delay_,
                "Wall RTC delay must match the refreshed request mask");
    if (rtc_delay > 0) {
        TORCH_CHECK(wall_action_mode_ && wall_action_rtc_enabled_
                    && rtc_delay <= 8 && num_steps >= 1 && num_steps <= 10,
                    "Wall RTC requires cold admission, D in [1,8], and one..ten steps");
        TORCH_CHECK((!wall_action_fusion_
                     || qwen35_action_source::fusion_rtc_available(action_len_))
                    && !wall_action_prereduce_residual_gate_enabled(),
                    "Wall RTC requires the pre-reduce gate disabled and, with "
                    "Action fusion, the M16 fused RTC program");
        TORCH_CHECK(rtc_prefix.defined()
                    && rtc_prefix.sizes() == action.sizes()
                    && rtc_prefix.device() == action.device()
                    && rtc_prefix.scalar_type() == at::kHalf
                    && rtc_prefix.is_contiguous(),
                    "Wall RTC prefix must be packed contiguous FP16 [1,horizon,64]");
    } else {
        TORCH_CHECK(!rtc_prefix.defined(),
                    "Wall D0 uses the original loop without an RTC prefix");
    }
    TORCH_CHECK(num_steps == 1 || num_steps == 10
                || (wall_action_mode_ && num_steps >= 1 && num_steps <= 10),
                "Qwen3.5 action supports one diagnostic step or the canonical "
                "10-step Euler loop (Wall accepts one..ten), got ", num_steps);
    const bool loop_active = num_steps > 1;
    if (action_loop_active_ != loop_active || action_num_steps_ != num_steps) {
        action_loop_active_ = loop_active;
        action_num_steps_ = num_steps;
        invalidate_model_state();
    }
    TORCH_CHECK(action.dim() == 3 && action.size(0) == 1
                && action.size(1) == action_len_
                && action.size(2) == action_dim_pad_
                && action.device().type() == at::kPrivateUse1
                && action.scalar_type() == at::kHalf
                && action.is_contiguous(),
                "Qwen3.5 action step input must be [1, ", action_len_, ", ",
                action_dim_pad_, "] contiguous FP16 on RPU");
    TORCH_CHECK(action_keep_mask.dim() == 1
                && action_keep_mask.size(0) == action_dim_pad_
                && action_keep_mask.device().type() == at::kPrivateUse1
                && action_keep_mask.scalar_type() == at::kHalf
                && action_keep_mask.is_contiguous(),
                "Qwen3.5 action keep mask must be [", action_dim_pad_,
                "] contiguous FP16 on RPU");
    TORCH_CHECK(action_out.sizes() == action.sizes()
                && action_out.device().type() == at::kPrivateUse1
                && action_out.scalar_type() == at::kHalf
                && action_out.is_contiguous(),
                "Qwen3.5 action step output must match the input shape and be "
                "contiguous FP16 on RPU");
    TORCH_CHECK(action_out.data_ptr() != action.data_ptr(),
                "Qwen3.5 action step requires distinct input/output buffers");
    TORCH_CHECK(std::isfinite(delta_t) && delta_t > 0.0,
                "Qwen3.5 action Euler delta_t must be positive");
    const c10::Half euler_scale =
        c10::Half(static_cast<float>(wall_action_mode_ ? delta_t : -delta_t));
    if (wall_action_mode_) {
        TORCH_CHECK(action_dim_ == 26 && action_dim_pad_ == 64 && (action_len_ == 16 || action_len_ == 32),
                    "Wall FP16 loop requires packed [action26, mask26, zeros12]");
        TORCH_CHECK(padding_velocity.defined()
                    && padding_velocity.sizes() == action.sizes()
                    && padding_velocity.device() == action.device()
                    && padding_velocity.scalar_type() == at::kHalf
                    && padding_velocity.is_contiguous(),
                    "Wall padding velocity must be pre-masked contiguous FP16 [1,horizon,64]");
        const bool admitted_dt =
            euler_scale == c10::Half(0.999f / static_cast<float>(num_steps))
            || (num_steps == 1
                && (euler_scale == c10::Half(0.999f / 8.0f)
                    || euler_scale == c10::Half(0.999f / 10.0f)));
        TORCH_CHECK(admitted_dt,
                    "Wall FP16 Euler dt must match the cold one..ten-step schedule");
        action_padding_velocity_ref_ = padding_velocity;
        action_padding_velocity_live_base_ =
            ::rhino_lkn::RpuGetDevAddr(padding_velocity.data_ptr<c10::Half>());
        rpu_ddr_flush_force_sized(
            padding_velocity.data_ptr<c10::Half>(), padding_velocity.nbytes());
    } else {
        TORCH_CHECK(!padding_velocity.defined(),
                    "G0.5 action does not accept Wall padding velocity");
    }
    if (!action_euler_scale_pinned_) {
        action_euler_scale_ = euler_scale;
        action_euler_scale_pinned_ = true;
    } else {
        TORCH_CHECK(action_euler_scale_ == euler_scale,
                    "Qwen3.5 action Euler delta_t changed after graph build");
    }
    const int64_t modulation_rows = 2 * num_layers() + 1;
    const int64_t modulation_width = 3 * hidden_size();
    const bool modulation_shape_ok = adaptive_mod.defined() &&
        ((rtc_delay > 0 && adaptive_mod.dim() == 4
          && adaptive_mod.size(0) == num_steps
          && adaptive_mod.size(1) == modulation_rows
          && adaptive_mod.size(2) == 2
          && adaptive_mod.size(3) == modulation_width)
         || (rtc_delay == 0 && !loop_active
          && ((adaptive_mod.dim() == 2
               && adaptive_mod.size(0) == modulation_rows
               && adaptive_mod.size(1) == modulation_width)
              || (adaptive_mod.dim() == 3
                  && adaptive_mod.size(0) == 1
                  && adaptive_mod.size(1) == modulation_rows
                  && adaptive_mod.size(2) == modulation_width)))
         || (rtc_delay == 0 && loop_active && adaptive_mod.dim() == 3
             && adaptive_mod.size(0) == num_steps
             && adaptive_mod.size(1) == modulation_rows
             && adaptive_mod.size(2) == modulation_width));
    TORCH_CHECK(modulation_shape_ok
                && adaptive_mod.device().type() == at::kPrivateUse1
                && adaptive_mod.scalar_type() == at::kHalf
                && adaptive_mod.is_contiguous(),
                "Qwen3.5 action modulation must be [", modulation_rows,
                ", ", modulation_width, "] for one step, [", num_steps,
                ", ", modulation_rows, ", ", modulation_width,
                "] for an unrolled loop, or [", num_steps,
                ",49,2,3072] clean/suffix for RTC");
    TORCH_CHECK(static_cast<int64_t>(prefix_lens.size()) == num_layers(),
                "Qwen3.5 action step prefix_lens must have ", num_layers(),
                " entries, got ", prefix_lens.size());
    TORCH_CHECK(prefill_cos_.defined() && prefill_sin_.defined()
                && prefill_cos_.size(0) >= action_len_,
                "Qwen3.5 action step requires prefill RoPE with at least ",
                action_len_, " rows");

    action_prefix_lens_.assign(prefix_lens.begin(), prefix_lens.end());
    int64_t max_prefix = 0;
    int64_t wall_full_prefix = -1;
    for (int64_t i = 0; i < num_layers(); ++i) {
        const int64_t prefix = action_prefix_lens_[i];
        TORCH_CHECK(prefix >= 0,
                    "Qwen3.5 action step prefix_lens[", i,
                    "] must be non-negative");
        if (wall_action_mode_ && !wall_action_full_mask_[i]) {
            TORCH_CHECK(prefix == 0, "Wall identity layers require zero prefix");
            continue;
        }
        TORCH_CHECK(i < static_cast<int64_t>(k_caches.size())
                    && i < static_cast<int64_t>(v_caches.size())
                    && k_caches[i].defined() && k_caches[i].dim() == 7
                    && v_caches[i].defined() && v_caches[i].dim() == 7,
                    "Qwen3.5 action step K/V cache[", i,
                    "] must be defined 7D tensors");
        if (wall_action_mode_) {
            const auto& kc = k_caches[i];
            const auto& vc = v_caches[i];
            TORCH_CHECK(prefix >= 1 && prefix <= wall_max_prefix_rows(),
                        "Wall action loop prefix exceeds its cold envelope");
            if (wall_full_prefix < 0) wall_full_prefix = prefix;
            TORCH_CHECK(prefix == wall_full_prefix,
                        "Wall action full-layer prefixes must be equal");
            TORCH_CHECK(kc.sizes() == vc.sizes() && kc.size(0) == 1
                        && kc.size(2) == 1 && kc.size(3) == 16
                        && kc.size(4) == 8 && kc.size(5) == 16 && kc.size(6) == 16
                        && kc.device() == action.device() && vc.device() == action.device()
                        && kc.scalar_type() == at::kHalf && vc.scalar_type() == at::kHalf
                        && kc.is_contiguous() && vc.is_contiguous(),
                        "Wall loop requires FP16 effective-KV8 cache topology");
        }
        const int64_t capacity = k_caches[i].size(1) * 16;
        TORCH_CHECK(prefix + action_len_ <= capacity,
                    "Qwen3.5 action step cache capacity exceeded at layer ", i,
                    ": prefix=", prefix, " action_len=", action_len_,
                    " capacity=", capacity);
        max_prefix = std::max(max_prefix, prefix);
    }

    adaptive_mod_ref_ = adaptive_mod;
    adaptive_mod_live_base_ =
        ::rhino_lkn::RpuGetDevAddr(adaptive_mod.data_ptr<c10::Half>());
    {
        const uint32_t mod_ver = adaptive_mod.is_inference() ? 0 : adaptive_mod._version();
        if (adaptive_mod.data_ptr() != last_flushed_mod_ptr_ ||
            adaptive_mod.nbytes() != last_flushed_mod_bytes_ ||
            mod_ver != last_flushed_mod_ver_) {
            rpu_ddr_flush_force_sized(
                adaptive_mod.data_ptr<c10::Half>(), adaptive_mod.nbytes());
            last_flushed_mod_ptr_ = adaptive_mod.data_ptr();
            last_flushed_mod_bytes_ = adaptive_mod.nbytes();
            last_flushed_mod_ver_ = mod_ver;
        }
    }
    if (wall_action_fusion_) refresh_action_mod_fixed(adaptive_mod);
    wall_action_rtc_prefix_ref_ = rtc_prefix;
    if (rtc_delay > 0) {
        wall_action_rtc_prefix_live_base_ =
            ::rhino_lkn::RpuGetDevAddr(rtc_prefix.data_ptr<c10::Half>());
        rpu_ddr_flush_force_sized(
            rtc_prefix.data_ptr<c10::Half>(), rtc_prefix.nbytes());
    }
    action_input_ref_ = action;
    action_input_live_base_ =
        ::rhino_lkn::RpuGetDevAddr(action.data_ptr<c10::Half>());
    rpu_ddr_flush_force_sized(
        action.data_ptr<c10::Half>(), action.nbytes());
    action_keep_mask_ref_ = action_keep_mask;
    action_keep_mask_live_base_ =
        ::rhino_lkn::RpuGetDevAddr(action_keep_mask.data_ptr<c10::Half>());
    rpu_ddr_flush_force_sized(
        action_keep_mask.data_ptr<c10::Half>(), action_keep_mask.nbytes());
    action_output_ref_ = action_out;
    action_output_live_base_ =
        ::rhino_lkn::RpuGetDevAddr(action_out.data_ptr<c10::Half>());
    rpu_ddr_flush_force_sized(
        action_out.data_ptr<c10::Half>(), action_out.nbytes());
    if (action_prefix_mask_.defined()) {
        TORCH_CHECK(wall_action_mode_ && num_steps >= 1 && num_steps <= 10
                    && action_prefix_mask_.size(0) == action_len_
                    && action_prefix_mask_.size(1) == max_prefix + action_len_,
                    "Wall Action bucket mask must match the one..ten-step physical prefix");
    }
    action_step_active_ = true;
    fast_replay_active_ = fast_replay_enabled_;
    if (wall_action_mode_ && get_debug_export()) {
        // Allocate before BUILD, never in declare_buffers or a launch hook.
        // One handle has fixed horizon/step count; changing that contract
        // already invalidates its native Graph/layout state above.
        auto ensure_stage = [&](at::Tensor& stage, at::IntArrayRef shape) {
            if (!stage.defined() || stage.sizes() != shape)
                stage = at::empty(shape, action.options());
        };
        ensure_stage(action_input_debug_buf_,
                     {num_steps, 1, action_len_, hidden_size()});
        ensure_stage(action_layer_debug_buf_,
                     {num_steps, num_layers(), 1, action_len_, hidden_size()});
        ensure_stage(action_final_norm_debug_buf_,
                     {num_steps, 1, action_len_, hidden_size()});
        ensure_stage(action_velocity_debug_buf_,
                     {num_steps, 1, action_len_, action_dim_pad_});
        ensure_stage(action_state_debug_buf_,
                     {num_steps, 1, action_len_, action_dim_pad_});
    }
    set_chunk_size_override(action_len_);
    (void) run_all_layers(
        action_hidden_stage_, k_caches, v_caches, std::nullopt,
        max_prefix, /*is_causal=*/false);
    if (wall_action_mode_ && get_debug_export()) {
        g_debug_tensors["wall_action_input_projection"] = action_input_debug_buf_;
        g_debug_tensors["wall_action_layer_output"] = action_layer_debug_buf_;
        g_debug_tensors["wall_action_final_norm"] = action_final_norm_debug_buf_;
        g_debug_tensors["wall_action_velocity"] = action_velocity_debug_buf_;
        g_debug_tensors["wall_action_state"] = action_state_debug_buf_;
    }
    return action_velocity_stage_;
}

// ── forward: stash GDN state for the seam, then all-layers-once ──────────────
at::Tensor Qwen3_5Model::forward(
    const at::Tensor& hidden_states,
    std::vector<at::Tensor>& k_caches,
    std::vector<at::Tensor>& v_caches,
    std::vector<at::Tensor>& gdn_states,
    std::vector<at::Tensor>& conv_states,
    const std::optional<at::Tensor>& attention_mask,
    int64_t position, bool is_causal) {
    return forward_impl(hidden_states, k_caches, v_caches, gdn_states,
                        conv_states, attention_mask, position, is_causal);
}

at::Tensor Qwen3_5Model::forward_impl(
    const at::Tensor& hidden_states,
    std::vector<at::Tensor>& k_caches,
    std::vector<at::Tensor>& v_caches,
    std::vector<at::Tensor>& gdn_states,
    std::vector<at::Tensor>& conv_states,
    const std::optional<at::Tensor>& attention_mask,
    int64_t position, bool is_causal) {
    qwen35_lang_source::PrefillEnvelopeScope source_envelope(wall_v1010_profile_);
    const int64_t seq_len = hidden_states.size(1);
    TORCH_CHECK(seq_len == 1 || is_admitted_prefill_bucket(seq_len),
                "Qwen3.5 text expects decode length 1 or a valid prefill execution "
                "length; use the Python adapter for ragged prefill");
    const auto& lang_ops = rpu_source_ops::configuration().lang_ops;
    const bool packed_source_selected =
        lang_ops.selected(rpu_source_ops::LangOp::Qkv)
        || lang_ops.selected(rpu_source_ops::LangOp::QkvZba)
        || lang_ops.selected(rpu_source_ops::LangOp::CompactQkv)
        || lang_ops.selected(rpu_source_ops::LangOp::GateUp);
    if (!action_mode_ && seq_len > 1 && packed_source_selected) {
        TORCH_CHECK(source_lang_weights_set_,
                    "planar language source operators were selected but "
                    "qwen3_5_set_source_lang_weights was not called before forward");
        require_source_lang_prefill_profile(
            "planar language source forward", seq_len,
            /*require_gdn=*/true);
    }
    gdn_states_  = &gdn_states;
    conv_states_ = &conv_states;
    fast_replay_active_ = fast_replay_enabled_ && seq_len > 1;

    // Diagnostic-only per-layer hidden-state tap. The G0.5 adapter records
    // debug prefill in a cache separate from the production prefill graph, so
    // these fixed-address DMA destinations are present only in a debug BUILD.
    // Keep one physical-length allocation stable across that cache's REPLAY.
    if (get_debug_export() && !action_mode_ && seq_len > 1) {
        const int64_t batch_size = hidden_states.size(0);
        const int64_t h = hidden_size();
        TORCH_CHECK(batch_size == 1,
                    "Qwen3.5 fused prefill debug export requires batch_size=1");
        if (!per_layer_debug_buf_.defined()
            || per_layer_debug_buf_.size(0) != num_layers()
            || per_layer_debug_buf_.size(1) != batch_size
            || per_layer_debug_buf_.size(2) != seq_len
            || per_layer_debug_buf_.size(3) != h) {
            per_layer_debug_buf_ = at::empty(
                {num_layers(), batch_size, seq_len, h},
                at::TensorOptions()
                    .dtype(at::kHalf)
                    .device(at::kPrivateUse1));
        }
        if (!last_layer_decoder_debug_buf_.defined()
            || last_layer_decoder_debug_buf_.size(0) != batch_size
            || last_layer_decoder_debug_buf_.size(1) != seq_len
            || last_layer_decoder_debug_buf_.size(2) != h) {
            last_layer_decoder_debug_buf_ = at::empty(
                {batch_size, seq_len, h},
                at::TensorOptions()
                    .dtype(at::kHalf)
                    .device(at::kPrivateUse1));
        }
        auto ensure_norm_stage = [&](at::Tensor& stage) {
            if (!stage.defined()
                || stage.size(0) != num_layers()
                || stage.size(1) != batch_size
                || stage.size(2) != seq_len
                || stage.size(3) != h) {
                stage = at::empty(
                    {num_layers(), batch_size, seq_len, h},
                    at::TensorOptions()
                        .dtype(at::kHalf)
                        .device(at::kPrivateUse1));
            }
        };
        ensure_norm_stage(per_layer_norm_input_debug_buf_);
        ensure_norm_stage(per_layer_norm_output_debug_buf_);
        ensure_norm_stage(per_layer_post_norm_input_debug_buf_);
        ensure_norm_stage(per_layer_post_norm_output_debug_buf_);
        TORCH_CHECK(h % NUM_CORES == 0,
                    "GDN core-0 debug width requires divisible hidden size");
        auto ensure_gdn_stage = [&](at::Tensor& stage) {
            if (!stage.defined()
                || stage.size(0) != num_layers()
                || stage.size(1) != batch_size
                || stage.size(2) != seq_len
                || stage.size(3) != h / NUM_CORES) {
                stage = at::empty(
                    {num_layers(), batch_size, seq_len, h / NUM_CORES},
                    at::TensorOptions()
                        .dtype(at::kHalf)
                        .device(at::kPrivateUse1));
            }
        };
        ensure_gdn_stage(per_layer_gdn_norm_input_debug_buf_);
        ensure_gdn_stage(per_layer_gdn_norm_output_debug_buf_);
    }

    // Fast replay skips build_gdn(), so refresh every mutable cache base before
    // entering run_all_layers. Decode still walks the layer loop, but shares the
    // same safe prologue.
    for (int64_t layer_idx = 0; layer_idx < num_layers(); ++layer_idx) {
        if (layer_is_full_[layer_idx])
            continue;
        at::Tensor* st = gdn_state_for_layer(layer_idx);
        at::Tensor* cv = conv_state_for_layer(layer_idx);
        TORCH_CHECK(st && cv && st->defined() && cv->defined(),
                    "Qwen3.5 missing recurrent/conv state cache for layer ",
                    layer_idx);
        gdn_state_live_addr_[layer_idx] =
            ::rhino_lkn::RpuGetDevAddr(st->data_ptr<c10::Half>());
        conv_state_live_addr_[layer_idx] =
            ::rhino_lkn::RpuGetDevAddr(cv->data_ptr<c10::Half>());
        // Initial wall cache-only prefill (position == 0) synthesizes zero
        // GDN/conv state inside the kernels and never reads prior DDR state.
        if (!(wall_cache_only_ && !action_mode_ && seq_len > 1
              && position == 0 && !get_debug_export())) {
            const auto state_storage = st->storage();
            const auto conv_storage = cv->storage();
            rpu_ddr_flush_force_sized(
                state_storage.data_ptr().get(), state_storage.nbytes());
            rpu_ddr_flush_force_sized(
                conv_storage.data_ptr().get(), conv_storage.nbytes());
        }
    }

    at::Tensor out = run_all_layers(hidden_states, k_caches, v_caches,
                                    attention_mask, position, is_causal);

    // PREFILL 的 resolved chunk_size 单独留一份。基类的 last_resolved_chunk_size_
    // (fused_model_base.cpp:546) 每次 compute_chunks 都覆写,而 decode 跑在 prefill 之后
    // 且 seq_len=1 → planner 固定挑 cs=16,于是事后从 Python 读回来的永远是 16,
    // 拿不到 prefill 真正用的值。vision 没有 decode 所以不存在这个问题。
    if (seq_len > 1)
        last_prefill_chunk_size_ = get_last_resolved_chunk_size();

    if (get_debug_export() && !action_mode_ && seq_len > 1
        && per_layer_debug_buf_.defined()
        && last_layer_decoder_debug_buf_.defined()) {
        // Publish views of the stable debug staging allocations. The getter is
        // the post-capture synchronization boundary; cloning here would add 24
        // more RPU allocations and can run before a BUILD scope executes.
        for (int64_t layer_idx = 0; layer_idx < num_layers(); ++layer_idx) {
            const std::string key =
                "L" + std::to_string(layer_idx) + "_layer_output";
            g_debug_tensors[key] = per_layer_debug_buf_[layer_idx];
            const std::string norm_prefix =
                "L" + std::to_string(layer_idx) + "_norm_";
            g_debug_tensors[norm_prefix + "input"] =
                per_layer_norm_input_debug_buf_[layer_idx];
            g_debug_tensors[norm_prefix + "output"] =
                per_layer_norm_output_debug_buf_[layer_idx];
            g_debug_tensors[norm_prefix + "post_input"] =
                per_layer_post_norm_input_debug_buf_[layer_idx];
            g_debug_tensors[norm_prefix + "post_output"] =
                per_layer_post_norm_output_debug_buf_[layer_idx];
            if (!layer_is_full_[layer_idx]) {
                g_debug_tensors[norm_prefix + "gdn_input"] =
                    per_layer_gdn_norm_input_debug_buf_[layer_idx];
                g_debug_tensors[norm_prefix + "gdn_output"] =
                    per_layer_gdn_norm_output_debug_buf_[layer_idx];
            }
        }
        const std::string last_prefix =
            "L" + std::to_string(num_layers() - 1);
        g_debug_tensors[last_prefix + "_decoder_output"] =
            last_layer_decoder_debug_buf_;
        g_debug_tensors[last_prefix + "_final_norm_output"] =
            per_layer_debug_buf_[num_layers() - 1];
    }
    gdn_states_  = nullptr;
    conv_states_ = nullptr;

    return out;
}

void Qwen3_5Model::build_layer_subgraph(int layer_idx, const ChunkInfo& chunk) {
    const rpu_source_ops::ScopedLanguageGraphBuild language_scope(!action_mode_);
    const int64_t h = hidden_size();
    const uint32_t input_residual = addr(0, "residual1");
    stage_action_w_spm();

    // A layer = input DMA → input_layernorm → token mixer → post_norm + MLP + output.
    // The Wall residual bridge is Persistent so every layer can read the same
    // address.  The ordinary arm records a deterministic zero-fill before its
    // first use; pre-reduce mode supplies the real residual directly and never
    // reads this bridge, so it skips the otherwise-useless memset launch.
    if (wall_action_mode_ &&
        !qwen35_action_source::enabled() &&
        !wall_action_prereduce_residual_gate_enabled() &&
        layer_idx == 0) {
        rpu_launch_memset_spm_multicore(
            addr(0, "zero_resid"), chunk.len * h);
    }
    // ① input DMA: the first layer of the cross-layer group brings h_in into residual1.
    if (!ctx().input_in_spm) {
        emit_layer_input_dma(layer_idx, chunk);   // h_in → residual1
    }
    // ② input_layernorm (HF: at the DecoderLayer, NOT inside the mixer). residual1 keeps
    //    h_in (the residual); "input_norm" gets the normed input the mixer reads.
    if (action_mode_) {
        // With fused Action programs the previous layer's fused down already
        // wrote this layer's normalized input.
        if (!wall_action_fusion_ || layer_idx == 0) {
            load_adaptive_mod_row(2 * layer_idx);
            apply_adaptive_norm(
                input_residual, addr(0, "input_norm"), chunk);
        }
    } else {
        // These two exports are confined to the separate debug Graph. They
        // bracket the exact RMSNorm invocation and use stable staging across
        // BUILD/REPLAY, including the physical padding rows.
        if (get_debug_export() && ctx().seq_len > 1
            && per_layer_norm_input_debug_buf_.defined()) {
            c10::Half* norm_input_base =
                per_layer_norm_input_debug_buf_.data_ptr<c10::Half>()
                + layer_idx * per_layer_norm_input_debug_buf_.size(1)
                    * per_layer_norm_input_debug_buf_.size(2) * h
                + chunk.offset * h;
            rpu_launch_spm_copy_ddr_dma_fenced(
                input_residual, norm_input_base, chunk.len * h, NUM_CORES);
        }
        if (!(can_fuse_lang_ar_norm(chunk.len) && ctx().input_in_spm)) {
#ifdef RPU_HAS_SOURCE_LANG
        // Diagnostic: retain only GDN RMSNorm as source in this
        // mixed model Graph; all other RMSNorm sites use the release path.
        qwen35_lang_source::diagnostic_input_rmsnorm_allow = false;
#endif
        qwen35_lang_source::rmsnorm(
            input_residual, addr(0, "input_norm"),
            layer_addr(layer_idx, 0, "norm_w"), chunk.len, h, eps_,
            action_mode_);
        }
#ifdef RPU_HAS_SOURCE_LANG
        qwen35_lang_source::diagnostic_input_rmsnorm_allow = false;
#endif
        if (get_debug_export() && ctx().seq_len > 1
            && per_layer_norm_output_debug_buf_.defined()) {
            c10::Half* norm_output_base =
                per_layer_norm_output_debug_buf_.data_ptr<c10::Half>()
                + layer_idx * per_layer_norm_output_debug_buf_.size(1)
                    * per_layer_norm_output_debug_buf_.size(2) * h
                + chunk.offset * h;
            rpu_launch_spm_copy_ddr_dma_fenced(
                addr(0, "input_norm"), norm_output_base,
                chunk.len * h, NUM_CORES);
        }
    }
    // ③ token mixer (reads "input_norm"; ends with an all_reduce that adds the h_in residual).
    if (wall_action_mode_ && !wall_action_full_mask_[layer_idx]) {
        // Wall disables source linear attention for the action decoder.  Its
        // token-mixer result is the adaptive-normalized stream itself:
        // residual2 = residual1 + gate * input_norm. A fused down in
        // identity-next mode already produced it for every layer but 0.
        if (!wall_action_fusion_ || layer_idx == 0) {
            apply_wall_residual_gate(
                addr(0, "input_norm"), input_residual, chunk);
        }
    } else if (layer_is_full_[layer_idx]) {
        // full-attn's all_reduce leaves the stream in residual2 (== input_norm) directly.
        build_full_attention(layer_idx, chunk);
        if (skip_last_layer_tail(layer_idx)) {
            return;
        }
    } else {
        // decode = recurrent single step (chunk.len<=1); prefill = chunked delta-rule (L>1).
        // GDN's all_reduce leaves the stream in residual2 (== input_norm), like full-attn.
        if (chunk.len <= 1) build_gdn(layer_idx, chunk, /*decode=*/true);
        else                build_gdn(layer_idx, chunk, /*decode=*/false);
    }
    // Both mixers leave the post-mixer stream in residual2 (== input_norm).
    // ④ shared post_norm + MLP + final_norm + output (stream in input_norm).
    emit_mlp_and_output(layer_idx, chunk);
}

void Qwen3_5Model::launch_linear(
    uint32_t input, const at::Tensor& weight, uint32_t output,
    int64_t m, int64_t n, int64_t k, int partition, int num_cores,
    uint32_t bias_spm_addr, int tile_override_n) {
    if (wall_action_mode_ && qwen35_action_source::enabled()) {
        qwen35_action_source::linear(
            input, weight, output, m, n, k, partition, num_cores,
            bias_spm_addr);
        return;
    }
    if (wall_action_mode_) {
        // Explicit argument is useful for future in-tree experiments; the
        // environment remains the only way to opt into a cold tile search.
        const int env_tile = wall_action_gemm_tile_override(
            m, partition == 0 ? n : n / num_cores,
            partition == 0 ? k / num_cores : k);
        if (env_tile != 0) tile_override_n = env_tile;
    }
    if (qwen35_lang_source::linear(
            weight, input, output, m, n, k, partition, num_cores,
            bias_spm_addr, action_mode_)) {
        return;
    }
    rpu_launch_linear_spm_to_spm_acc16_kernel(
        input, weight, output, m, n, k, partition, num_cores,
        bias_spm_addr, /*scale=*/{},
        /*nvfp4_tensor_scale_spm_addr=*/0, /*nvfp4_layer_id=*/0,
        /*force_acc32=*/linear_acc32_, tile_override_n);
}

void Qwen3_5Model::load_adaptive_mod_row(int64_t row) {
    TORCH_CHECK(action_mode_ && adaptive_mod_ref_.defined(),
                "Qwen3.5 action modulation is unavailable");
    const int64_t width = 3 * hidden_size();
    const int64_t rows = 2 * num_layers() + 1;
    TORCH_CHECK(row >= 0 && row < rows, "Qwen3.5 action modulation row out of range");
    if (wall_action_rtc_enabled_) {
        // One broadcast per Euler step keeps every row of the step resident:
        // [rows, 2, width] (clean tau=1, then step condition) with RTC, else
        // [rows, width]. Row 0 is the first modulation site of each step.
        adaptive_mod_row_ = row;
        if (row != 0) return;
        const int64_t row_elems = adaptive_mod_pair() * width;
        const int64_t step = action_loop_active_ ? ctx().body_iter : 0;
        rpu_launch_ddr_broadcast_spm_dma_mutable(
            &adaptive_mod_live_base_,
            step * rows * row_elems * static_cast<int64_t>(sizeof(c10::Half)),
            rows * row_elems, addr(0, "adaptive_mod_step"), NUM_CORES);
        return;
    }
    const int64_t step_row = action_loop_active_
        ? ctx().body_iter * rows + row
        : row;
    rpu_launch_ddr_broadcast_spm_dma_mutable(
        &adaptive_mod_live_base_,
        step_row * width * static_cast<int64_t>(sizeof(c10::Half)),
        width, addr(0, "adaptive_mod"), NUM_CORES);
}

int64_t Qwen3_5Model::adaptive_mod_pair() const {
    return wall_action_rtc_delay_ > 0 ? 2 : 1;
}

uint32_t Qwen3_5Model::adaptive_mod_addr(bool clean) {
    if (!wall_action_rtc_enabled_) return addr(0, "adaptive_mod");
    const int64_t pair = adaptive_mod_pair();
    TORCH_CHECK(!clean || pair == 2, "Qwen3.5 clean modulation requires RTC");
    const int64_t row = adaptive_mod_row_ * pair + (pair == 2 && !clean ? 1 : 0);
    return addr(0, "adaptive_mod_step")
        + static_cast<uint32_t>(row * 3 * hidden_size() * DWIDTH);
}

void Qwen3_5Model::apply_adaptive_norm(
    uint32_t input, uint32_t output, const ChunkInfo& chunk) {
    const int64_t h = hidden_size();
    auto normalize = [&](uint32_t modulation, uint32_t destination) {
        if (wall_action_mode_ && qwen35_action_source::enabled()) {
            qwen35_action_source::adaptive_rmsnorm(
                input, destination, modulation,
                static_cast<float>(action_residual_eps_), static_cast<std::uint32_t>(action_len_),
                static_cast<float>(action_residual_scale_ / 4.0));
        } else {
            qwen35_lang_source::rmsnorm(
                input, destination, modulation, chunk.len, h,
                wall_action_mode_ ? action_residual_eps_ : eps_, action_mode_);
            rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(
                modulation + static_cast<uint32_t>(h * DWIDTH),
                destination, destination, chunk.len, h,
                c10::Half(1.0), ValuOpType::ADD, /*is_bopa=*/false);
        }
    };
    if (wall_action_rtc_delay_ > 0) {
        // Compute clean rows first because input and output may alias.
        normalize(adaptive_mod_addr(/*clean=*/true), addr(0, "action_rtc_scratch"));
    }
    normalize(adaptive_mod_addr(), output);
    if (wall_action_rtc_delay_ > 0) {
        rpu_launch_spm_local_copy_dma(
            addr(0, "action_rtc_scratch"), wall_action_rtc_delay_ * h,
            output, NUM_CORES);
    }
}

void Qwen3_5Model::apply_adaptive_residual_gate(
    uint32_t output, uint32_t residual, const ChunkInfo& chunk) {
    const int64_t h = hidden_size();
    const uint32_t gate = adaptive_mod_addr()
        + static_cast<uint32_t>(2 * h * DWIDTH);
    apply_raw_residual_gate(output, residual, gate, chunk.len);
}

void Qwen3_5Model::apply_raw_residual_gate(
    uint32_t output, uint32_t residual, uint32_t gate, int64_t seq_len) {
    const int64_t elems = seq_len * hidden_size();
    rpu_launch_eltwise_binary_spm_kernel(
        output, residual, output, elems,
        ValuOpType::SUB, c10::Half(1.0), NUM_CORES);
    rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(
        gate, output, output, seq_len, hidden_size(),
        c10::Half(1.0), ValuOpType::MUL, /*is_bopa=*/false);
    rpu_launch_eltwise_binary_spm_kernel(
        output, residual, output, elems,
        ValuOpType::ADD, c10::Half(1.0), NUM_CORES);
}

void Qwen3_5Model::apply_wall_residual_gate(
    uint32_t output, uint32_t residual, const ChunkInfo& chunk) {
    const int64_t h = hidden_size();
    // Wall's certified FP16 ABI keeps the mixed branch separate until after
    // gating. This avoids the add→sub cancellation used by the legacy G0.5
    // path and implements residual + (gate/physical_scale) * branch directly.
    auto apply_gate = [&](uint32_t modulation, uint32_t destination) {
        const uint32_t gate = modulation + static_cast<uint32_t>(2 * h * DWIDTH);
        if (qwen35_action_source::enabled()) {
            qwen35_action_source::residual_gate(output, residual, gate, destination, static_cast<std::uint32_t>(action_len_));
        } else {
            rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(
                gate, output, destination, chunk.len, h,
                c10::Half(1.0), ValuOpType::MUL, /*is_bopa=*/false);
            rpu_launch_eltwise_binary_spm_kernel(
                destination, residual, destination, chunk.len * h,
                ValuOpType::ADD, c10::Half(1.0), NUM_CORES);
        }
    };
    if (wall_action_rtc_delay_ > 0) {
        apply_gate(adaptive_mod_addr(/*clean=*/true), addr(0, "action_rtc_scratch"));
    }
    apply_gate(adaptive_mod_addr(), output);
    if (wall_action_rtc_delay_ > 0) {
        rpu_launch_spm_local_copy_dma(
            addr(0, "action_rtc_scratch"), wall_action_rtc_delay_ * h,
            output, NUM_CORES);
    }
}

void Qwen3_5Model::emit_wall_mlp_pipeline(
    const at::Tensor& gate_w, const at::Tensor& up_w,
    const at::Tensor& down_w, const ChunkInfo& chunk) {
    const int64_t h = hidden_size();
    const int64_t is = intermediate_size();
    const int64_t local_elems = chunk.len * (is / NUM_CORES);
    const bool fused_silu_mul = use_silu_ &&
        (qwen35_action_source::enabled() ||
         wall_action_fused_silu_mul_enabled());

    launch_linear(
        addr(0, "residual1"), gate_w, addr(0, "gate"),
        chunk.len, is, h, /*partition=*/1, NUM_CORES);
    if (use_silu_ && !fused_silu_mul) {
        rpu_launch_eltwise_unary_spm_kernel(
            addr(0, "gate"), addr(0, "gate"), local_elems,
            ValuOpType::SILU);
    }
    launch_linear(
        addr(0, "residual1"), up_w, addr(0, "up"),
        chunk.len, is, h, /*partition=*/1, NUM_CORES);
    if (fused_silu_mul) {
        // The existing release asset evaluates out = silu(x) * y in one SPM
        // launch.  Pass the gate projection as x and the up projection as y;
        // this preserves the Wall SwiGLU ordering while removing the
        // standalone SILU launch and its intermediate read/write.
        if (qwen35_action_source::enabled()) {
            qwen35_action_source::silu_mul(
                addr(0, "gate"), addr(0, "up"), addr(0, "gate"), static_cast<std::uint32_t>(action_len_));
        } else {
            rpu_launch_silu_mul_spm_kernel(
                addr(0, "gate"), addr(0, "up"), addr(0, "gate"),
                local_elems, NUM_CORES);
        }
    } else {
        rpu_launch_eltwise_binary_spm_kernel(
            addr(0, "gate"), addr(0, "up"), addr(0, "gate"),
            local_elems, ValuOpType::MUL, c10::Half(1.0), NUM_CORES);
    }
    launch_linear(
        addr(0, "gate"), down_w, addr(0, "down"),
        chunk.len, h, is, /*partition=*/0, NUM_CORES);
    if (qwen35_action_source::enabled()) {
        qwen35_action_source::reduce(
            addr(0, "down"), addr(0, "residual1"), static_cast<std::uint32_t>(action_len_));
        apply_wall_residual_gate(
            addr(0, "residual1"), addr(0, "residual2"), chunk);
    } else if (wall_action_prereduce_residual_gate_enabled()) {
        // gate * sum(partial_i) == sum(gate * partial_i): adaptive_mod is
        // replicated on all eight cores, so gate each row-partitioned down
        // partial before the ring and let the ring's residual epilogue add the
        // incoming stream.  This removes the standalone post-ring ADD.  FP16
        // rounding order differs from the certified arm, hence the cold guard.
        const uint32_t residual_gate = adaptive_mod_addr()
            + static_cast<uint32_t>(2 * h * DWIDTH);
        rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(
            residual_gate, addr(0, "down"), addr(0, "down"),
            chunk.len, h, c10::Half(1.0), ValuOpType::MUL,
            /*is_bopa=*/false);
        rpu_launch_all_reduce_sum_residual_kernel(
            addr(0, "down"), addr(0, "residual2"), addr(0, "residual1"),
            chunk.len, h, NUM_CORES, NUM_CORES);
    } else {
        rpu_launch_all_reduce_sum_residual_kernel(
            addr(0, "down"), addr(0, "zero_resid"), addr(0, "residual1"),
            chunk.len, h, NUM_CORES, NUM_CORES);
        apply_wall_residual_gate(
            addr(0, "residual1"), addr(0, "residual2"), chunk);
    }
}

void Qwen3_5Model::emit_wall_fused_down(
    int layer_idx, int kind, uint32_t input, const at::Tensor& weight,
    uint32_t partial, uint32_t residual, uint32_t stream, uint32_t norm_out,
    int64_t gate_row, int64_t next_row, int64_t next2_row, uint32_t w_out) {
    if (wall_action_mxint8_) {
        emit_wall_mxint8_down(layer_idx, kind, input, partial, residual, stream,
                              norm_out, gate_row, next_row, next2_row, w_out);
        return;
    }
    // RTC: pass the clean rows; the program reads rows [delay, horizon) from
    // the step-condition entry of each pair (the unfused chain's splice).
    const bool rtc = wall_action_rtc_delay_ > 0;
    qwen35_action_source::down_allreduce_rmsnorm(
        input, weight, partial, residual, stream, norm_out,
        action_mod_row_ddr(gate_row, rtc), action_mod_row_ddr(next_row, rtc),
        static_cast<float>(action_residual_eps_),
        action_fusion_counter(layer_idx, kind),
        next2_row >= 0 ? action_mod_row_ddr(next2_row, rtc) : 0, w_out,
        static_cast<std::uint32_t>(action_len_),
        static_cast<float>(action_residual_scale_ / 4.0),
        rtc ? static_cast<std::uint32_t>(wall_action_rtc_delay_) : 0);
}

// MXINT8 o-proj (kind 0) or MLP down (kind 1): the FP16 program's input and
// outputs with MXINT8 weights.
void Qwen3_5Model::emit_wall_mxint8_down(
    int layer_idx, int kind, uint32_t input, uint32_t partial,
    uint32_t residual, uint32_t stream, uint32_t norm_out, int64_t gate_row,
    int64_t next_row, int64_t next2_row, uint32_t w_out) {
    const auto& mx = action_mx_[layer_idx];
    const bool o = kind == 0;
    const bool rtc = wall_action_rtc_delay_ > 0;
    const bool staged =
        wall_action_w_spm_ &&
        static_cast<int64_t>(action_w_stage_.size()) == num_layers() &&
        action_w_stage_[layer_idx].staged;
    if (staged) {
        const auto& w = action_w_stage_[layer_idx];
        const uint32_t region = addr(0, "action_mx_w");
        qwen35_action_source::down_allreduce_rmsnorm_mxint8_spm(
            input, region + (o ? w.o : w.down),
            region + (o ? w.o_scale : w.down_scale),
            partial, residual, stream, norm_out,
            action_mod_row_ddr(gate_row, rtc), action_mod_row_ddr(next_row, rtc),
            static_cast<float>(action_residual_eps_),
            action_fusion_counter(layer_idx, kind),
            next2_row >= 0 ? action_mod_row_ddr(next2_row, rtc) : 0, w_out,
            static_cast<float>(action_residual_scale_ / 4.0),
            rtc ? static_cast<std::uint32_t>(wall_action_rtc_delay_) : 0);
        return;
    }
    qwen35_action_source::down_allreduce_rmsnorm_mxint8(
        input, o ? mx.o : mx.down, o ? mx.o_scale : mx.down_scale,
        partial, residual, stream, norm_out,
        action_mod_row_ddr(gate_row, rtc), action_mod_row_ddr(next_row, rtc),
        static_cast<float>(action_residual_eps_),
        action_fusion_counter(layer_idx, kind),
        next2_row >= 0 ? action_mod_row_ddr(next2_row, rtc) : 0, w_out,
        static_cast<float>(action_residual_scale_ / 4.0),
        rtc ? static_cast<std::uint32_t>(wall_action_rtc_delay_) : 0);
}

// gate/up + SiLU-mul, then down + TP8 reduce + residual gate (row 2L+1) fused
// with whatever normalization the next consumer needs.
void Qwen3_5Model::emit_wall_fused_mlp(int layer_idx) {
    const auto& lw = layer_weights_[layer_idx];
    if (wall_action_mxint8_) {
        const auto& mx = action_mx_[layer_idx];
        if (wall_action_w_spm_ && action_w_stage_[layer_idx].staged) {
            const auto& w = action_w_stage_[layer_idx];
            const uint32_t region = addr(0, "action_mx_w");
            qwen35_action_source::gate_up_silu_mxint8_spm(
                addr(0, "residual1"), region + w.gate, region + w.gate_scale,
                region + w.up, region + w.up_scale, addr(0, "gate"));
        } else {
            qwen35_action_source::gate_up_silu_mxint8(
                addr(0, "residual1"), mx.gate, mx.gate_scale, mx.up, mx.up_scale,
                addr(0, "gate"));
        }
    } else {
        qwen35_action_source::gate_up_silu(
            addr(0, "residual1"), lw.gate_w, lw.up_w, addr(0, "gate"), static_cast<std::uint32_t>(action_len_));
    }
    const int next = layer_idx + 1;
    const int64_t gate_row = 2 * layer_idx + 1;
    if (next == num_layers()) {
        // Y = final AdaRMSNorm (row 2*layers) -> residual1, the output
        // projection's input; X is not consumed.
        emit_wall_fused_down(
            layer_idx, /*kind=*/1, addr(0, "gate"), lw.down_w, addr(0, "down"),
            addr(0, "residual2"), addr(0, "action_x_scratch"),
            addr(0, "residual1"), gate_row, 2 * num_layers());
    } else if (!wall_action_full_mask_[next]) {
        // Identity next layer: its residual gate (Z -> residual2) and its
        // post-norm (W -> residual1, its MLP input); X is not consumed.
        emit_wall_fused_down(
            layer_idx, /*kind=*/1, addr(0, "gate"), lw.down_w, addr(0, "down"),
            addr(0, "residual2"), addr(0, "action_x_scratch"),
            addr(0, "residual2"), gate_row, 2 * next, 2 * next + 1,
            addr(0, "residual1"));
    } else {
        // Full next layer: X -> residual1 (its attention residual),
        // Y -> input_norm (its attention input).
        emit_wall_fused_down(
            layer_idx, /*kind=*/1, addr(0, "gate"), lw.down_w, addr(0, "down"),
            addr(0, "residual2"), addr(0, "residual1"), addr(0, "input_norm"),
            gate_row, 2 * next);
    }
}

void Qwen3_5Model::pin_wall_rtc_prefix() {
    if (wall_action_rtc_delay_ == 0) return;
    // Caller storage may move between requests. The retained Graph always
    // resolves this live base before replay, including its fast host-skip path.
    rpu_launch_ddr_broadcast_spm_dma_mutable(
        &wall_action_rtc_prefix_live_base_, 0,
        wall_action_rtc_delay_ * action_dim_pad_, addr(0, "action_input"), 1);
}

void Qwen3_5Model::emit_action_input_projection() {
    TORCH_CHECK(action_step_active_,
                "Qwen3.5 action input hook outside action-step forward");
    if (!action_loop_active_ || ctx().body_iter == 0) {
        rpu_launch_ddr_broadcast_spm_dma_mutable(
            &action_input_live_base_, /*src_offset_bytes=*/0,
            action_len_ * action_dim_pad_, addr(0, "action_input"),
            /*num_cores=*/1);
        if (wall_action_mode_) {
            rpu_launch_ddr_broadcast_spm_dma_mutable(
                &action_padding_velocity_live_base_, 0,
                action_len_ * action_dim_pad_, addr(0, "action_padding_velocity"), 1);
            if (wall_action_rtc_delay_ > 0) {
                rpu_launch_ddr_broadcast_spm_dma(
                    wall_action_rtc_zero_, 0,
                    wall_action_rtc_delay_ * action_dim_pad_,
                    addr(0, "action_padding_velocity"), 1);
            }
        }
    }
    // Initial pin and every-step entry pin use the identical request prefix.
    pin_wall_rtc_prefix();
    if (wall_action_mode_ && qwen35_action_source::enabled()) {
        qwen35_action_source::linear(
            addr(0, "action_input"), action_input_w_,
            addr(0, "action_hidden"), action_len_, hidden_size(),
            action_dim_pad_, /*partition=*/1, /*cores=*/1,
            addr(0, "action_input_bias"),
            /*scale_input_projection=*/true);
    } else {
        launch_linear(
            addr(0, "action_input"), action_input_w_,
            addr(0, "action_hidden"), action_len_, hidden_size(),
            action_dim_pad_, /*partition=*/1, /*num_cores=*/1,
            addr(0, "action_input_bias"));
    }
    if (wall_action_mode_ && !qwen35_action_source::enabled()) {
        // FP16 projection output, then the sole /4 residual-stream boundary.
        rpu_launch_eltwise_binary_scalar_spm_kernel(
            addr(0, "action_hidden"), c10::Half(0.25f), addr(0, "action_hidden"),
            action_len_ * hidden_size(), ValuOpType::MUL, /*num_cores=*/1);
    }
    // Cold priming runs outside capture. Only the subsequent debug Graph
    // records these fenced taps; it writes every step's staging slot.
    if (wall_action_mode_ && get_debug_export() && graph_dma::active()) {
        const int64_t elems = action_len_ * hidden_size();
        rpu_launch_spm_copy_ddr_dma_fenced(
            addr(0, "action_hidden"),
            action_input_debug_buf_.data_ptr<c10::Half>() + ctx().body_iter * elems,
            elems, 1);
    }
    rpu_launch_spm_copy_ddr_dma(
        addr(0, "action_hidden"),
        action_hidden_stage_.data_ptr<c10::Half>(),
        action_len_ * hidden_size());
}

void Qwen3_5Model::emit_action_output_projection() {
    TORCH_CHECK(action_step_active_,
                "Qwen3.5 action output hook outside action-step forward");
    rpu_launch_ddr_broadcast_spm_dma_mutable(
        &action_keep_mask_live_base_, /*src_offset_bytes=*/0,
        action_dim_pad_, addr(0, "action_keep_mask"),
        /*num_cores=*/1);
    launch_linear(
        addr(0, "residual1"), action_output_w_,
        addr(0, "action_velocity"), action_len_, action_dim_pad_,
        hidden_size(), /*partition=*/1, /*num_cores=*/1,
        addr(0, "action_output_bias"));
    if (wall_action_rtc_delay_ > 0) {
        // Zero prefix velocity before Euler (including the exported velocity).
        // The model-owned zero tensor is stable for every retained graph.
        rpu_launch_ddr_broadcast_spm_dma(
            wall_action_rtc_zero_, 0, wall_action_rtc_delay_ * action_dim_pad_,
            addr(0, "action_velocity"), 1);
    }
    if (wall_action_mode_ && get_debug_export() && graph_dma::active()) {
        const int64_t elems = action_len_ * action_dim_pad_;
        rpu_launch_spm_copy_ddr_dma_fenced(
            addr(0, "action_velocity"),
            action_velocity_debug_buf_.data_ptr<c10::Half>() + ctx().body_iter * elems,
            elems, 1);
    }
    const bool final_step =
        !action_loop_active_ || ctx().body_iter + 1 == action_num_steps_;
    if (final_step) {
        rpu_launch_spm_copy_ddr_dma(
            addr(0, "action_velocity"),
            action_velocity_stage_.data_ptr<c10::Half>(),
            action_len_ * action_dim_pad_);
    }
    if (wall_action_mode_) {
        // Each operation writes FP16. Inactive action dimensions follow the
        // original padding velocity; packed mask/padding columns never update.
        if (qwen35_action_source::enabled()) {
            qwen35_action_source::euler_update(
                addr(0, "action_input"), addr(0, "action_velocity"),
                addr(0, "action_keep_mask"),
                addr(0, "action_padding_velocity"),
                static_cast<float>(action_euler_scale_), static_cast<std::uint32_t>(action_len_));
        } else {
            rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(
                addr(0, "action_keep_mask"), addr(0, "action_velocity"),
                addr(0, "action_velocity"), action_len_, action_dim_pad_,
                c10::Half(1.0f), ValuOpType::MUL, false, /*num_cores=*/1);
            rpu_launch_eltwise_binary_spm_kernel(
                addr(0, "action_velocity"), addr(0, "action_padding_velocity"),
                addr(0, "action_velocity"), action_len_ * action_dim_pad_,
                ValuOpType::ADD, c10::Half(1.0f), 1);
            rpu_launch_eltwise_binary_scalar_spm_kernel(
                addr(0, "action_velocity"), action_euler_scale_,
                addr(0, "action_velocity"), action_len_ * action_dim_pad_,
                ValuOpType::MUL, 1);
            rpu_launch_eltwise_binary_spm_kernel(
                addr(0, "action_input"), addr(0, "action_velocity"),
                addr(0, "action_input"), action_len_ * action_dim_pad_,
                ValuOpType::ADD, c10::Half(1.0f), 1);
        }
    } else {
        rpu_launch_eltwise_binary_spm_kernel(
            addr(0, "action_input"), addr(0, "action_velocity"),
            addr(0, "action_input"), action_len_ * action_dim_pad_,
            ValuOpType::ADD, action_euler_scale_, /*num_cores=*/1);
        rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(
            addr(0, "action_keep_mask"), addr(0, "action_input"),
            addr(0, "action_input"), action_len_, action_dim_pad_,
            c10::Half(1.0f), ValuOpType::MUL, /*is_bopa=*/false);
    }
    // Every-step exit and final pin eliminate any FP16 update drift.
    pin_wall_rtc_prefix();
    if (wall_action_mode_ && get_debug_export() && graph_dma::active()) {
        const int64_t elems = action_len_ * action_dim_pad_;
        rpu_launch_spm_copy_ddr_dma_fenced(
            addr(0, "action_input"),
            action_state_debug_buf_.data_ptr<c10::Half>() + ctx().body_iter * elems,
            elems, 1);
    }
    if (final_step) {
        rpu_launch_spm_copy_ddr_dma_mutable(
            addr(0, "action_input"), &action_output_live_base_,
            /*dst_offset_bytes=*/0, action_len_ * action_dim_pad_);
    }
}

// ── build_full_attention: Qwen3.5 full-attention path with QK norm, partial
//    M-RoPE and the attention output gate. Qwen3.5 has no DeepStack. ──────────
void Qwen3_5Model::build_full_attention(int layer_idx, const ChunkInfo& chunk) {
    const auto& lw = layer_weights_[layer_idx];
    const bool source_action =
        wall_action_mode_ && qwen35_action_source::enabled();
    int64_t seq_len = chunk.len;
    int64_t cos_sin_start =
        action_mode_ ? chunk.offset : ctx().position + chunk.offset;
    int64_t h = hidden_size();
    int64_t nq = num_q_heads();
    int64_t nkv = num_kv_heads();
    int64_t hd = head_dim();
    // The adapter replicates logical GQA KV heads to an effective NUM_CORES
    // width. One complete effective KV head lives on each active core;
    // attention-phase kernels run on that resolved tensor-parallel width and
    // virtual_num_cores=NUM_CORES keeps the KV-cache swizzle layout.
    // MLP / all-reduce still span NUM_CORES.
    int64_t tp = attn_tp();

    // input DMA + input_layernorm are done by build_layer_subgraph; the normed input is
    // in "input_norm", h_in stays in residual1 (for the all_reduce residual).
    // Phase 2: QKV linear (col-partition over tp cores). The source candidate
    // writes four independent planar outputs directly into the established
    // buffers; decode and action retain the reference path.
    const bool source_qkv =
        qwen35_lang_packed_source::selected(rpu_source_ops::LangOp::Qkv)
        && !action_mode_ && seq_len > 1;
    const bool source_compact_qkv =
        qwen35_lang_packed_source::selected(
            rpu_source_ops::LangOp::CompactQkv)
        && !action_mode_ && seq_len > 1;
    TORCH_CHECK(!(source_qkv && source_compact_qkv),
                "qkv and compact_qkv source paths are mutually exclusive");
    if (wall_action_fusion_) {
        // q/k/v/gate projections run inside the fused QK-norm/M-RoPE program
        // below, once the M-RoPE tables are resolved.
    } else if (source_compact_qkv) {
        require_source_lang_prefill_profile("compact_qkv", seq_len,
                                            /*require_gdn=*/false);
        TORCH_CHECK(source_lang_weights_set_ && lw.source_qkv_w.defined(),
                    "compact_qkv selected but source weights were not installed");
#ifdef RPU_HAS_SOURCE_LANG_COMPACT_QKV
        qwen35_lang_packed_source::gemm(
            qwen35_lang_packed_source::abi::Entry::TpQkvCompactF16,
            addr(0, "input_norm"),
            {addr(0, "compact_qkv"), 0, 0, 0, 0, 0},
            static_cast<std::uint32_t>(seq_len), lw.source_qkv_w);
        qwen35_lang_packed_source::expand_compact_qkv(
            addr(0, "compact_qkv"), addr(0, "compact_qkv_expanded"),
            static_cast<std::uint32_t>(seq_len));
        const std::vector<int64_t> expanded_shape{seq_len, 1024};
        const std::vector<int64_t> planar_shape{seq_len, 256};
        for (const auto& output :
             std::array<std::pair<const char*, int64_t>, 4>{{
                 {"q", 0}, {"attn_gate", 256}, {"k", 512}, {"v", 768}}}) {
            // slice_spm encodes an explicit global SPM address; broadcasting
            // core 0's address would leave cores 1..7 unwritten. Emit one
            // single-core node for each physical address, as the GDN halo
            // slicing path does for the same ABI contract.
            for (int core = 0; core < tp; ++core) {
                rpu_launch_slice_spm_kernel(
                    addr(core, "compact_qkv_expanded"),
                    addr(core, output.first), expanded_shape, planar_shape,
                    {0, output.second}, /*num_cores=*/1);
            }
        }
#else
        TORCH_CHECK(false,
                    "compact_qkv requires the ABI-7 compact QKV and expansion build");
#endif
    } else if (source_qkv) {
        require_source_lang_prefill_profile("lang_qkv", seq_len,
                                            /*require_gdn=*/false);
        TORCH_CHECK(source_lang_weights_set_ && lw.source_qkv_w.defined(),
                    "lang_qkv selected but source weights were not installed");
#ifdef RPU_HAS_SOURCE_LANG_PLANAR
        // FP16 only: the language MXINT8 W8A16 prefill path was measured
        // slower at every bucket the serving profile reaches (qkv +24%,
        // qkv_zba +26% at 448 rows, K128 FP16) and is not wired. The rpu_ops
        // programs remain in the library for a future shape.
        if (wall_lang_fp8_w8a8_ && seq_len >= 64 && seq_len <= 512) {
            const bool fp8_ln1_prequant =
                can_fuse_lang_ar_norm_fp8(seq_len) && layer_idx > 0 && ctx().input_in_spm;
            const uint32_t act_q = fp8_ln1_prequant ? addr(0, "input_norm") : addr(0, "fp8_qkv_q");
            const uint32_t act_sa = fp8_ln1_prequant
                ? (act_q + static_cast<uint32_t>(Align(seq_len * h, 256)))
                : addr(0, "fp8_qkv_sa");
            qwen35_lang_packed_source::lang_qkv_fp8(
                lang_fp8_[layer_idx].qkv_or_zba, lang_fp8_[layer_idx].qkv_or_zba_scale,
                addr(0, "input_norm"), act_q, act_sa,
                addr(0, "q"), addr(0, "attn_gate"), addr(0, "k"), addr(0, "v"),
                static_cast<std::uint32_t>(seq_len), fp8_ln1_prequant);
        } else {
            qwen35_lang_packed_source::gemm(
                qwen35_lang_packed_source::abi::Entry::LangQkv,
                addr(0, "input_norm"),
                {addr(0, "q"), addr(0, "attn_gate"), addr(0, "k"),
                 addr(0, "v"), 0, 0},
                static_cast<std::uint32_t>(seq_len), lw.source_qkv_w);
        }
#else
        TORCH_CHECK(false,
                    "lang_qkv requires an ABI-7 planar language GEMM build");
#endif
    } else {
        launch_linear(
            addr(0, "input_norm"), lw.q_w, addr(0, "q"), seq_len, nq * hd, h, 1, tp);
        launch_linear(
            addr(0, "input_norm"), lw.k_w, addr(0, "k"), seq_len, nkv * hd, h, 1, tp);
        launch_linear(
            addr(0, "input_norm"), lw.v_w, addr(0, "v"), seq_len, nkv * hd, h, 1, tp);
        // Gated-attention gate projection. Compute here while "input_norm" still
        // holds the Phase-1 input RMSNorm output (Phase 3 k_norm overwrites it).
        // Applied as sigmoid(gate) ⊙ attn_out after SDPA.
        launch_linear(
            addr(0, "input_norm"), lw.attn_gate_w, addr(0, "attn_gate"),
            seq_len, nq * hd, h, 1, tp);
    }

    // Phase 3: QK RMSNorm + RoPE. M-RoPE (interleaved) + partial rotary when
    // has_mrope_ (Qwen3.5); the 1D RoPE branch stays for non-mrope models.
    int64_t local_q_heads = nq / tp;
    int64_t local_kv_dim  = nkv * hd / tp;
    // PREFILL (seq_len>1) uses the per-forward interleaved M-RoPE tables (B channel, set via
    // set_prefill_rope) when available; DECODE + the non-mrope rope branch use the static
    // position-lookup cos_/sin_ from set_weights. Empty prefill_cos_ (non-mrope models / not set)
    // ⇒ fall back to cos_ (text-only interleaved == arange, so identical there).
    const bool use_prefill_rope = (seq_len > 1) && has_mrope_
                                  && prefill_cos_.defined() && prefill_cos_.numel() > 0;
    const at::Tensor& rope_cos = use_prefill_rope ? prefill_cos_ : cos_;
    const at::Tensor& rope_sin = use_prefill_rope ? prefill_sin_ : sin_;
    c10::Half* cos_ptr = rope_cos.data_ptr<c10::Half>();
    c10::Half* sin_ptr = rope_sin.data_ptr<c10::Half>();
    // W2: DECODE after an image indexes the static cos_/sin_ at position + rope_delta
    // (HF compute_3d_position_ids). PREFILL uses prefill_cos_ which already bakes the
    // shifted per-token positions from get_rope_index, so the delta must NOT double-apply
    // there. cos_sin_start feeds only the rope kernels (KV-insert recomputes its own
    // ctx().position+chunk.offset), so shifting it here does not disturb the KV slot.
    if (!use_prefill_rope) cos_sin_start += mrope_pos_delta_;

    // The source candidate is deliberately narrower than the reference
    // operator: one complete physical prefix bucket, one D256 head per core,
    // rotary64, TP8, initial base prefill only. Non-matching requests retain
    // the reference path below. Once exact, launch/ABI rejection is fatal.
    const bool source_partial_rope =
        use_prefill_rope && has_qk_norm_ && has_mrope_ && h == 2048 &&
        qwen35_lang_attention_source::rope_exact_profile(
            action_mode_, ctx().position, ctx().seq_len, chunk.offset,
            seq_len, nq, nkv, hd, rotary_dim_, tp, wall_max_prefix_rows());

    // Partial rotary, split by phase according to the operator-asset contract:
    //   DECODE  (seq_len==1) → partial_rope_1d  (grid NUM_ELT_PER_WRP=512, grid_y=num_tokens)
    //   PREFILL (seq_len >1) → partial_mrope    (grid 64,                 grid_y=ceil(/64))
    // Both read [*, rotary_dim_/2] cos/sin tables and rotate only the first
    // rotary_dim_ values (rotate-half within rotary_dim_). The shipping operator
    // writes only that span, so input/output aliasing preserves the remaining values.
    // Text-only tables coincide (T==H==W); multimodal prefill needs cos_for_mrope.
    auto emit_partial_rope = [&](uint32_t buf, int64_t heads) {
        if (source_partial_rope) {
            TORCH_CHECK(heads == 1,
                        "Wall language source partial RoPE requires one "
                        "complete head per core");
            qwen35_lang_attention_source::partial_rope(
                buf, addr(0, "source_rope_cos"),
                addr(0, "source_rope_sin"), seq_len, ctx().seq_len,
                chunk.offset);
        } else if (seq_len <= 1)
            rpu_launch_partial_rope_1d_spm_kernel(
                buf, buf, cos_ptr, sin_ptr, cos_sin_start, seq_len, heads, hd, rotary_dim_, tp);
        else
            rpu_launch_partial_mrope_spm_kernel(
                buf, buf, cos_ptr, sin_ptr, cos_sin_start, seq_len, heads, hd, rotary_dim_, tp);
    };

    if (wall_action_fusion_) {
        TORCH_CHECK(seq_len == action_len_ && has_qk_norm_ && has_mrope_
                        && use_prefill_rope,
                    "Wall Action fusion requires the complete action chunk, QK norm "
                    "and prefill M-RoPE tables");
        if (wall_action_mxint8_) {
            const auto& mx = action_mx_[layer_idx];
            if (wall_action_w_spm_ && action_w_stage_[layer_idx].staged) {
                const auto& w = action_w_stage_[layer_idx];
                const uint32_t region = addr(0, "action_mx_w");
                qwen35_action_source::qkv_rope_mxint8_spm(
                    addr(0, "input_norm"), region + w.qkv,
                    region + w.qkv_scale, addr(0, "qkvg"),
                    layer_addr(layer_idx, 0, "qk_norm_w"), rope_cos, rope_sin,
                    static_cast<std::uint32_t>(cos_sin_start),
                    static_cast<float>(eps_));
            } else {
                qwen35_action_source::qkv_rope_mxint8(
                    addr(0, "input_norm"), mx.qkvg, mx.qkvg_scale, addr(0, "qkvg"),
                    layer_addr(layer_idx, 0, "qk_norm_w"), rope_cos, rope_sin,
                    static_cast<std::uint32_t>(cos_sin_start), static_cast<float>(eps_));
            }
        } else {
            qwen35_action_source::qkv_rope(
                addr(0, "input_norm"), action_qkvg_w_[layer_idx], addr(0, "qkvg"),
                layer_addr(layer_idx, 0, "qk_norm_w"), rope_cos, rope_sin,
                static_cast<std::uint32_t>(cos_sin_start),
                static_cast<float>(eps_), static_cast<std::uint32_t>(action_len_));
        }
    } else if (has_qk_norm_) {
        int64_t local_kv_heads = nkv / tp;
        // Q: norm + partial RoPE stay in-place because the partial kernels write
        // only the rotary span. The legacy full-RoPE path remains out-of-place.
        // Cache-only last layer only publishes K/V caches and skips Q/SDPA/MLP.
        if (!skip_last_layer_tail(layer_idx)) {
            if (has_mrope_) {
                if (source_action) {
                    qwen35_action_source::qk_rmsnorm_mrope(
                        addr(0, "q"), addr(0, "q"),
                        layer_addr(layer_idx, 0, "q_norm_w"),
                        rope_cos, rope_sin,
                        static_cast<std::uint32_t>(cos_sin_start),
                        static_cast<float>(eps_), static_cast<std::uint32_t>(action_len_));
                } else {
                    qwen35_lang_source::rmsnorm(
                        addr(0, "q"), addr(0, "q"),
                        layer_addr(layer_idx, 0, "q_norm_w"),
                        seq_len * local_q_heads, hd, eps_, action_mode_);
                    emit_partial_rope(addr(0, "q"), local_q_heads);
                }
            } else {
                qwen35_lang_source::rmsnorm(
                    addr(0, "q"), addr(0, "output"),
                    layer_addr(layer_idx, 0, "q_norm_w"),
                    seq_len * local_q_heads, hd, eps_, action_mode_);
                rpu_launch_rope_spm_kernel(
                    addr(0, "output"), addr(0, "q"), cos_ptr, sin_ptr,
                    seq_len, local_q_heads, hd, cos_sin_start);
            }
        }
        // K: norm + rope (same as Q), ONLY when each core owns >=1 whole head.
        // No GQA weight replication: attn runs on tp = min(NUM_CORES, nkv) cores,
        // so local_kv_heads = nkv / tp == 1 (one whole KV head per active core).
        // The >0 guard is belt-and-suspenders for any nkv % tp != 0 edge case.
        if (local_kv_heads > 0) {
            if (has_mrope_) {
                if (source_action) {
                    qwen35_action_source::qk_rmsnorm_mrope(
                        addr(0, "k"), addr(0, "k"),
                        layer_addr(layer_idx, 0, "k_norm_w"),
                        rope_cos, rope_sin,
                        static_cast<std::uint32_t>(cos_sin_start),
                        static_cast<float>(eps_), static_cast<std::uint32_t>(action_len_));
                } else {
                    qwen35_lang_source::rmsnorm(
                        addr(0, "k"), addr(0, "k"),
                        layer_addr(layer_idx, 0, "k_norm_w"),
                        seq_len * local_kv_heads, hd, eps_, action_mode_);
                    emit_partial_rope(addr(0, "k"), local_kv_heads);
                }
            } else {
                qwen35_lang_source::rmsnorm(
                    addr(0, "k"), addr(0, "input_norm"),
                    layer_addr(layer_idx, 0, "k_norm_w"),
                    seq_len * local_kv_heads, hd, eps_, action_mode_);
                rpu_launch_rope_spm_kernel(
                    addr(0, "input_norm"), addr(0, "k"), cos_ptr, sin_ptr,
                    seq_len, local_kv_heads, hd, cos_sin_start);
            }
        }
    } else {
        rpu_launch_rope_spm_kernel(
            addr(0, "q"), addr(0, "q"), cos_ptr, sin_ptr,
            seq_len, local_q_heads, hd, cos_sin_start);
        rpu_launch_rope_spm_kernel(
            addr(0, "k"), addr(0, "k"), cos_ptr, sin_ptr,
            seq_len, 1, local_kv_dim, cos_sin_start);
    }

    // Phase 4: KV-cache insert + SDPA + O_proj (typed offsets via addr_offset)
    auto& k_cache = (*ctx().k_caches)[layer_idx];
    auto& v_cache = (*ctx().v_caches)[layer_idx];
    const int64_t kv_insert_pos =
        (action_mode_ ? action_prefix_lens_[layer_idx] : ctx().position)
        + chunk.offset;
    if (source_action) {
        qwen35_action_source::cache_insert(
            action_plane_addr("k"), k_cache,
            static_cast<std::uint32_t>(kv_insert_pos), /*value=*/false, static_cast<std::uint32_t>(action_len_));
        qwen35_action_source::cache_insert(
            action_plane_addr("v"), v_cache,
            static_cast<std::uint32_t>(kv_insert_pos), /*value=*/true, static_cast<std::uint32_t>(action_len_));
    } else {
        rpu_launch_insert_kcache_spm_unified(
            k_cache, kv_insert_pos, addr_offset("k").value,
            seq_len, nkv, hd, tp);
        if (skip_last_layer_tail(layer_idx)) {
            rpu_launch_insert_vcache_spm_unified(
                v_cache, kv_insert_pos, addr_offset("v").value,
                seq_len, nkv, hd, tp);
            return;
        }
    }

    int64_t kv_seq_len = action_mode_
        ? action_prefix_lens_[layer_idx] + ctx().seq_len
        : chunk.kv_seq_len;
    const bool resident_attention =
        h == 2048 &&
        qwen35_lang_attention_source::resident_attention_exact_profile(
            action_mode_, ctx().position, ctx().seq_len, chunk.offset,
            seq_len, kv_seq_len, nq, nkv, hd, tp, ctx().is_causal, wall_max_prefix_rows());
    bool sdpa_causal = ctx().is_causal && (seq_len > 1);
    const int mask_type = action_mode_ ? action_sdpa_mask_type() : (sdpa_causal ? 1 : 0);
    uint32_t mask_off = 0;
    if (resident_attention) {
        // K was inserted by the exact source route above. The staged V node
        // preserves the canonical DDR cache and also publishes a transposed
        // resident handoff. The consumer sees four disjoint fixed SPM ranges.
        qwen35_lang_attention_source::staged_value_cache_insert(
            v_cache, addr(0, "v"), addr(0, "resident_v"),
            seq_len, kv_insert_pos);
        qwen35_lang_attention_source::resident_attention(
            addr(0, "output"), addr(0, "q"), addr(0, "k"),
            addr(0, "resident_v"), seq_len, kv_seq_len);
    } else {
        // The Action source route inserted V together with K above.
        if (!source_action) {
            rpu_launch_insert_vcache_spm_unified(
                v_cache, kv_insert_pos, addr_offset("v").value,
                seq_len, nkv, hd, tp);
        }
        if (mask_type == 4) {
            mask_off = addr_offset("action_prefix_mask").value;
            sdpa_dma_mask_to_spm({action_prefix_mask_, 4}, mask_off,
                                seq_len, kv_seq_len, tp);
        }
        // SDPA on tp cores; virtual_num_cores=NUM_CORES governs the KV-cache 7D swizzle.
        if (source_action) {
            TORCH_CHECK(mask_type == 4,
                        "Wall Action source SDPA requires the bucket mask");
            qwen35_action_source::masked_sdpa(
                action_plane_addr("q"), addr(0, "output"),
                addr(0, "action_prefix_mask"), k_cache, v_cache,
                static_cast<std::uint32_t>(kv_seq_len), static_cast<std::uint32_t>(action_len_));
        } else {
            rpu_launch_sdpa_spm_dispatch(
                sdpa_kernel_, k_cache, v_cache, mask_type, c10::nullopt,
                addr_offset("q").value, addr_offset("output").value,
                addr_offset("sdpa_tmp").value, mask_off,
                seq_len, nq, nkv, hd, kv_seq_len, tp, NUM_CORES);
        }
    }

    // Gated-attention output gate (Qwen3.5 attn_output_gate=true):
    //   output = sigmoid(gate) ⊙ output, before o_proj.
    {
        int64_t gate_elems = seq_len * (nq / tp) * hd;
        if (source_action) {
            qwen35_action_source::sigmoid_mul(
                action_plane_addr("attn_gate"), addr(0, "output"),
                addr(0, "output"), static_cast<std::uint32_t>(action_len_));
        } else {
            rpu_launch_eltwise_unary_spm_kernel(
                addr(0, "attn_gate"), addr(0, "attn_gate"),
                gate_elems, ValuOpType::SIGMOID, /*is_gelu=*/false, tp);
            rpu_launch_eltwise_mul_spm_kernel(
                addr(0, "attn_gate"), addr(0, "output"), addr(0, "output"), gate_elems);
        }
    }
    if (wall_action_fusion_) {
        // o-proj + TP8 reduce + residual gate (row 2L) + this layer's
        // post-norm (row 2L+1): X -> residual2, Y -> residual1 (MLP input).
        emit_wall_fused_down(
            layer_idx, /*kind=*/0, addr(0, "output"), lw.o_w, addr(0, "oproj"),
            addr(0, "residual1"), addr(0, "residual2"), addr(0, "residual1"),
            2 * layer_idx, 2 * layer_idx + 1);
        return;
    }
    // O-proj row-partition over tp cores; reduce back to NUM_CORES below.
    rpu_prepare_ring_all_reduce_input(
        addr(0, "oproj"), seq_len, h, tp);
    // FP16 only: the full-K row MXINT8 entry is slower at every language
    // prefill bucket (+2..7% at 448/512 rows); the rpu_ops program stays in
    // the library for a future shape.
    if (wall_lang_fp8_w8a8_ && !action_mode_ && seq_len >= 64 && seq_len <= 512 &&
        tp == NUM_CORES) {
        // input_norm (seq_len * 4096 B) is dead after QKV until all_reduce overwrites
        // residual2==input_norm; output occupies at most the first seq_len*512 B when aliased.
        const uint32_t fp8_o_q =
            addr(0, "input_norm") + static_cast<uint32_t>(Align(seq_len * (nq * hd / tp) * DWIDTH, 256));
        const uint32_t fp8_o_sa =
            fp8_o_q + static_cast<uint32_t>(Align(seq_len * (nq * hd / tp), 256));
        qwen35_lang_packed_source::lang_o_fp8(
            lang_fp8_[layer_idx].o, lang_fp8_[layer_idx].o_scale,
            addr(0, "output"), fp8_o_q, fp8_o_sa,
            addr(0, "oproj"), static_cast<std::uint32_t>(seq_len));
    } else {
        launch_linear(
            addr(0, "output"), lw.o_w, addr(0, "oproj"), seq_len, h, nq * hd, 0, tp);
    }

    // Phase 5: attention reduce + residual (tp inputs → NUM_CORES out).
    // In the diagnostic Wall arm, gate each row-partitioned partial before the
    // ring so its existing residual epilogue can absorb the final ADD.  The
    // default keeps the certified reduce-then-gate ordering.
    const bool wall_prereduce_gate = wall_action_mode_ && !source_action &&
        wall_action_prereduce_residual_gate_enabled();
    if (wall_prereduce_gate) {
        const uint32_t residual_gate = adaptive_mod_addr()
            + static_cast<uint32_t>(2 * h * DWIDTH);
        rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(
            residual_gate, addr(0, "oproj"), addr(0, "oproj"),
            seq_len, h, c10::Half(1.0), ValuOpType::MUL,
            /*is_bopa=*/false);
    }
    if (source_action) {
        qwen35_action_source::reduce(
            addr(0, "oproj"), addr(0, "residual2"), static_cast<std::uint32_t>(action_len_));
    } else if (can_fuse_lang_ar_norm_fp8(seq_len) && tp == NUM_CORES) {
        const uint32_t q_out = addr(0, "residual1");
        const uint32_t sa_out = q_out + static_cast<uint32_t>(Align(seq_len * h, 256));
        qwen35_lang_packed_source::all_reduce_rmsnorm_fp8(
            addr(0, "residual2"), addr(0, "oproj"), addr(0, "residual1"),
            q_out, sa_out, layer_addr(layer_idx, 0, "post_norm_w"),
            static_cast<std::uint32_t>(seq_len), static_cast<float>(eps_),
            2u * static_cast<unsigned>(layer_idx));
    } else if (can_fuse_lang_ar_norm(seq_len) && tp == NUM_CORES) {
        qwen35_lang_source::all_reduce_rmsnorm(
            addr(0, "residual2"), addr(0, "oproj"), addr(0, "residual1"),
            addr(0, "residual1"), layer_addr(layer_idx, 0, "post_norm_w"),
            seq_len, eps_, 2u * static_cast<unsigned>(layer_idx));
    } else {
        qwen35_lang_source::all_reduce(
            addr(0, "oproj"),
            (wall_action_mode_ && !wall_prereduce_gate)
                ? addr(0, "zero_resid") : addr(0, "residual1"),
            addr(0, "residual2"), seq_len, h,
            tp, NUM_CORES, 2u * static_cast<unsigned>(layer_idx), action_mode_);
    }
    if (wall_action_mode_ && !wall_prereduce_gate) {
        apply_wall_residual_gate(
            addr(0, "residual2"), addr(0, "residual1"), chunk);
    } else if (action_mode_ && !wall_action_mode_) {
        apply_adaptive_residual_gate(
            addr(0, "residual2"), addr(0, "residual1"), chunk);
    }

    // The all_reduce left the residual stream in residual2 (== input_norm); the shared
    // post_norm + MLP + final_norm + output tail runs back in build_layer_subgraph
    // (emit_mlp_and_output), same as the GDN path. build_full_attention is mixer-only.
}

// ── build_gdn: the unified Gated-DeltaNet token mixer. Shared setup/proj/tail + an
//    if(decode) split for the divergent conv + delta-rule core (decode = recurrent
//    single step; prefill = chunked delta-rule). Dispatched by build_layer_subgraph.
void Qwen3_5Model::build_gdn(int layer_idx, const ChunkInfo& chunk, bool decode) {
    const auto& lw = layer_weights_[layer_idx];
    const int64_t H = gdn_nvh_, Dk = gdn_dk_, Dv = gdn_dv_;
    const int64_t conv_dim = gdn_conv_dim_, Kc = gdn_kc_;
    const int64_t nkh = (conv_dim - H * Dv) / (2 * Dk), rep = H / nkh;
    const int64_t key_dim = nkh * Dk, value_dim = H * Dv, hidden = hidden_size();
    const int     nc = NUM_CORES;
    const int64_t Hc = H / nc, Hc_kv = nkh / nc, lval = value_dim / nc, lkey = key_dim / nc;
    const int64_t lconv = conv_dim / nc;                          // per-core conv channels
    const int64_t n_bg = ((Hc + 15) / 16) * 16, N_bg = n_bg * nc; // padded b/a width (16/core)
    const int64_t L = decode ? 1 : chunk.len;   // seq_len: decode 1 token / prefill chunk
    TORCH_CHECK(H % nc == 0 && conv_dim % nc == 0 && value_dim % nc == 0 && nkh % nc == 0,
                "build_gdn: H/conv_dim/value_dim/nkh must be divisible by 8");
    at::Tensor* st = gdn_state_for_layer(layer_idx);
    at::Tensor* cv = conv_state_for_layer(layer_idx);
    TORCH_CHECK(st && cv && st->defined() && cv->defined(),
                "build_gdn: missing recurrent/conv state cache for layer ", layer_idx);
    auto D = [&](const char* n) { return addr(0, n); };
    const bool initial_prefill_chunk =
        !decode && ctx().position == 0 && chunk.offset == 0;
    const bool fused_prefill =
        !decode && qwen35_lang_source::fusion_enabled(action_mode_);

    // Buffer selectors: decode writes its own gdn_* buffers; prefill writes the conv
    // xpad x-region (q/k at row qx, v at vx) so the halo sees [conv_state ; conv_in].
    const int64_t hist = Kc - 1;
    const uint32_t qx = (uint32_t)(hist * lkey * 2), vx = (uint32_t)(hist * lval * 2);
    const uint32_t q_out = decode ? D("gdn_q") : D("gdn_c_q_pad") + qx;
    const uint32_t k_out = decode ? D("gdn_k") : D("gdn_c_k_pad") + qx;
    const uint32_t v_out = decode ? D("gdn_v") : D("gdn_c_v_pad") + vx;
    const uint32_t z_out = decode ? D("gdn_z") : D("gdn_c_z");
    const uint32_t b_out = decode ? D("gdn_b") : D("gdn_c_b");
    const uint32_t a_out = decode ? D("gdn_a") : D("gdn_c_a");

    // ── DMA the M-independent weights/state into SPM. ──
    rpu_launch_ddr_broadcast_spm_dma(lw.gdn_norm_w.data_ptr<c10::Half>(),    Dv,      D("gdn_normw"), nc);
    rpu_launch_ddr_broadcast_spm_dma(gdn_zero_.data_ptr<c10::Half>(),        Dk * Dv, D("gdn_zero"),  nc);
    // gdn_Al: decode = RAW A_log (recurrent device-exps it); prefill = precomputed neg_exp_A.
    if (decode) {
        rpu_launch_ddr_scatter_spm_dma(lw.gdn_A_log.data_ptr<c10::Half>(), 8, 16, D("gdn_Al"), nc);
    } else {
        TORCH_CHECK(gdn_neg_exp_A_[layer_idx].defined(), "build_gdn: neg_exp_A missing for layer ", layer_idx);
        rpu_launch_ddr_scatter_spm_dma(gdn_neg_exp_A_[layer_idx].data_ptr<c10::Half>(), 8, 16, D("gdn_Al"), nc);
    }
    rpu_launch_ddr_scatter_spm_dma(lw.gdn_dt_bias.data_ptr<c10::Half>(), 8, 16, D("gdn_dt"), nc);
    if (initial_prefill_chunk && !fused_prefill) {
        qwen35_lang_source::fill(
            D("gdn_state"), Hc * Dk * Dv, c10::Half(0.0f), nc,
            /*prefill=*/!decode, action_mode_);
        qwen35_lang_source::fill(
            D("gdn_cs"), Kc * lconv, c10::Half(0.0f), nc,
            /*prefill=*/!decode, action_mode_);
    } else if (!initial_prefill_chunk) {
        rpu_launch_ddr_scatter_spm_dma_mutable(
            &gdn_state_live_addr_[layer_idx], 0, Hc * Dk * Dv,
            Hc * Dk * Dv * 2, D("gdn_state"), nc);
        rpu_launch_ddr_scatter_spm_dma_mutable(
            &conv_state_live_addr_[layer_idx], 0, Kc * lconv,
            Kc * lconv * 2, D("gdn_cs"), nc);
    }
    if (!decode && !fused_prefill) {  // fused GDR constructs masks internally
        rpu_launch_ddr_broadcast_spm_dma(gdn_tril_.data_ptr<c10::Half>(),   64 * 64, D("gdn_c_tril"),   nc);
        rpu_launch_ddr_broadcast_spm_dma(gdn_strict_.data_ptr<c10::Half>(), 64 * 64, D("gdn_c_strict"), nc);
    }

    // ── in_proj: q/k/v/z col-parallel + N_bg-padded b/a. input_layernorm is at the layer
    //    level → "input_norm"; decode writes its own buffers, prefill the conv xpad region. ──
    const bool source_qkv_zba =
        qwen35_lang_packed_source::selected(rpu_source_ops::LangOp::QkvZba)
        && !action_mode_ && !decode;
    if (source_qkv_zba) {
        require_source_lang_prefill_profile("lang_qkv_zba", L,
                                            /*require_gdn=*/true);
        TORCH_CHECK(source_lang_weights_set_ && lw.source_qkv_zba_w.defined(),
                    "lang_qkv_zba selected but source weights were not installed");
#ifdef RPU_HAS_SOURCE_LANG_PLANAR
        // FP16 only; see the qkv site for the measured MXINT8 loss.
        if (wall_lang_fp8_w8a8_ && L >= 64 && L <= 512) {
            const bool fp8_ln1_prequant =
                !decode && can_fuse_lang_ar_norm_fp8(L) && layer_idx > 0 && ctx().input_in_spm;
            const uint32_t act_q = fp8_ln1_prequant ? D("input_norm") : D("fp8_zba_q");
            const uint32_t act_sa = fp8_ln1_prequant
                ? (act_q + static_cast<uint32_t>(Align(L * hidden, 256)))
                : D("fp8_zba_sa");
            qwen35_lang_packed_source::lang_qkv_zba_fp8(
                lang_fp8_[layer_idx].qkv_or_zba, lang_fp8_[layer_idx].qkv_or_zba_scale,
                D("input_norm"), act_q, act_sa,
                q_out, k_out, v_out, z_out, b_out, a_out,
                static_cast<std::uint32_t>(L), fp8_ln1_prequant);
        } else {
            qwen35_lang_packed_source::gemm(
                qwen35_lang_packed_source::abi::Entry::LangQkvZba,
                D("input_norm"),
                {q_out, k_out, v_out, z_out, b_out, a_out},
                static_cast<std::uint32_t>(L), lw.source_qkv_zba_w);
        }
#else
        TORCH_CHECK(false,
                    "lang_qkv_zba requires an ABI-7 planar language GEMM build");
#endif
    } else {
        // Decode deliberately retains the reference projections: the source
        // ABI admits only physical prefill buckets M=64..384.
        launch_linear(D("input_norm"), lw.gdn_q_w,    q_out, L, key_dim,   hidden, 1, nc);
        launch_linear(D("input_norm"), lw.gdn_k_w,    k_out, L, key_dim,   hidden, 1, nc);
        launch_linear(D("input_norm"), lw.gdn_v_w,    v_out, L, value_dim, hidden, 1, nc);
        launch_linear(D("input_norm"), lw.gdn_in_z_w, z_out, L, value_dim, hidden, 1, nc);
        launch_linear(D("input_norm"), lw.gdn_b_bg_w, b_out, L, N_bg, hidden, 1, nc);
        launch_linear(D("input_norm"), lw.gdn_a_bg_w, a_out, L, N_bg, hidden, 1, nc);
    }

    // ── Divergent token mixer: decode = recurrent single step / prefill = chunked delta-rule.
    //    Both converge on the shared phase-6 tail below. ──
    if (decode) {
        // 2) causal conv1d update — per-path on the path-major conv-state window. gdn_cs is
        //    reinterpreted as [q:(Kc,lkey) | k:(Kc,lkey) | v:(Kc,lval)]; each path's conv is
        //    in-place (out = row Kc-1), then SiLU into its own activation buffer.
        const uint32_t cs_q = D("gdn_cs");
        const uint32_t cs_k = D("gdn_cs") + (uint32_t)(Kc * lkey * 2);
        const uint32_t cs_v = D("gdn_cs") + (uint32_t)(Kc * 2 * lkey * 2);
        qwen35_lang_source::conv_step(
            cs_q, D("gdn_q"), lw.gdn_conv_q_w, 1, lkey, Kc, nc,
            action_mode_);
        qwen35_lang_source::conv_step(
            cs_k, D("gdn_k"), lw.gdn_conv_k_w, 1, lkey, Kc, nc,
            action_mode_);
        qwen35_lang_source::conv_step(
            cs_v, D("gdn_v"), lw.gdn_conv_v_w, 1, lval, Kc, nc,
            action_mode_);
        rpu_launch_eltwise_unary_spm_kernel(cs_q + (uint32_t)((Kc - 1) * lkey * 2), D("gdn_qa"), lkey, ValuOpType::SILU, false, nc);
        rpu_launch_eltwise_unary_spm_kernel(cs_k + (uint32_t)((Kc - 1) * lkey * 2), D("gdn_ka"), lkey, ValuOpType::SILU, false, nc);
        rpu_launch_eltwise_unary_spm_kernel(cs_v + (uint32_t)((Kc - 1) * lval * 2), D("gdn_va"), lval, ValuOpType::SILU, false, nc);

        // 3) per-path q/k/v already separated by the proj (no fused split needed).
        const uint32_t a_q = D("gdn_qa");
        const uint32_t a_k = D("gdn_ka");
        const uint32_t a_v = D("gdn_va");

        // 3b) GQA expand: tile q/k from Hc_kv heads → Hc heads (repeat_interleave via
        // the [Hc_kv,1,Dk] middle-dim tile: head h → out 2h,2h+1). The recurrent
        // l2norms q/k internally and l2norm(copy)==copy(l2norm) per head, so tiling
        // first is exact. Skipped when rep==1 (non-GQA: a_q/a_k already have Hc heads).
        uint32_t rq = a_q, rk = a_k;
        if (rep > 1) {
            rpu_launch_tile_spm_kernel(a_q, D("gdn_q_rep"), Hc_kv, 1, Dk, 1, rep, 1, nc);
            rpu_launch_tile_spm_kernel(a_k, D("gdn_k_rep"), Hc_kv, 1, Dk, 1, rep, 1, nc);
            rq = D("gdn_q_rep");
            rk = D("gdn_k_rep");
        }

        // 4) l2norm + gating + recurrent delta-rule (Hc heads/core, 8-core SPMD). gdn_Al = RAW
        //    A_log (the recurrent device-exps it); consumes raw a/b/dt; state updated in place.
        rpu_emit_gdn_recurrent_multihead_seq(
            rq, rk, a_v, D("gdn_state"), D("gdn_p"), D("gdn_delta"), D("gdn_zero"),
            D("gdn_Al"), D("gdn_a"), D("gdn_b"), D("gdn_dt"),
            D("gdn_gexp"), D("gdn_beta"), D("gdn_gs"), D("gdn_out"),
            Hc, Dk, Dv, nc);
        // decode leaves the updated conv window in gdn_cs; the shared tail scatters it → cache.
    } else {

    // ── Route B (arbitrary prefill length): the adapter pads the whole prefill seq up to a multiple
    //    of 64, so L=chunk.len is ALWAYS 64-aligned and the chunk core runs on L directly (full-attn
    //    SDPA + GDN both need 64-alignment). Lv = the REAL (non-pad) tokens in this chunk =
    //    clamp(valid_prefill_len_ - chunk.offset, 0, L); it equals L for a non-tail chunk or when
    //    unset. conv/halo run on Lv (→ conv_state cso = last-3 REAL tokens), and rows [Lv:L] of
    //    k/β/g are zero-filled so the pad tokens contribute NOTHING to the carried recurrent_state
    //    (exact). Pad rows' output is garbage; the adapter slices it off the padded logits. ──
    TORCH_CHECK(L % 64 == 0 || (fused_prefill && is_admitted_prefill_bucket(L)),
                "build_gdn: prefill chunk.len (", L,
                ") must be a valid prefill bucket (64*k or fused 464)");
    int64_t Lv = L;
    if (valid_prefill_len_ > 0)
        Lv = std::max<int64_t>(0, std::min<int64_t>(L, valid_prefill_len_ - chunk.offset));
    TORCH_CHECK(Lv >= 1, "build_gdn: prefill chunk has 0 real tokens (Lv=0, chunk.offset=",
                chunk.offset, ", valid_prefill_len=", valid_prefill_len_, ") — bad chunk plan/padding");

    if (fused_prefill) {
        require_source_lang_prefill_profile("conv/GDR fusion", L, true);
#ifdef RPU_HAS_SOURCE_LANG_FUSION
        using namespace rpu_ops::fusion;
        auto O = [&](const char* name) {
            return qwen35_lang_source::offset(D(name));
        };
        qwen35_lang_source::launch_fusion(conv_silu_prefill({
            {O("gdn_c_q_pad"), O("gdn_c_k_pad"), O("gdn_c_v_pad")},
            O("gdn_cs"),
            {O("gdn_c_query"), O("gdn_c_key"), O("gdn_c_value")},
            O("gdn_c_fused_cs"),
            {qwen35_lang_source::ddr(lw.gdn_conv_q_w, "conv fusion Q"),
             qwen35_lang_source::ddr(lw.gdn_conv_k_w, "conv fusion K"),
             qwen35_lang_source::ddr(lw.gdn_conv_v_w, "conv fusion V")},
            static_cast<unsigned>(L), static_cast<unsigned>(Lv),
            initial_prefill_chunk}));
        qwen35_lang_source::launch_fusion(gdr_prefill({
            O("gdn_c_query"), O("gdn_c_key"), O("gdn_c_value"),
            O("gdn_c_z"), O("gdn_c_a"), O("gdn_c_b"),
            O("gdn_dt"), O("gdn_Al"), O("gdn_normw"),
            O("gdn_state"), O("gdn_c_gated"), O("gdn_c_fused_scratch"),
            static_cast<unsigned>(L), static_cast<unsigned>(Lv),
            initial_prefill_chunk,
            get_debug_export() ? O("gdn_c_out_tok") : 0,
            get_debug_export() ? O("gdn_c_fused_norm") : 0,
            get_debug_export()}));
#else
        TORCH_CHECK(false, "conv/GDR fusion requires a rebuilt fusion-capable SDK");
#endif
    } else {

    // ── Phase 2: causal conv1d (prefill, per-path) + SiLU → gdn_c_query/key/value. ──
    //   pad rows [0:hist] = prev-chunk conv state (fresh prefill = 0); conv writes IN PLACE into
    //   gdn_c_*_pad[hist:], then SiLU reads it → gdn_c_query/key/value (the conv-activated q/k/v).
    if (Lv == 1) {
        // Lv==1 edge (last chunk holds a single real token; real_len ≡ 1 mod cs, > cs): the prefill
        // conv kernel is L>1 only, so use the DECODE single-token conv. gdn_cs already holds the conv
        // history (loaded from the cache at setup, before the decode/prefill split); the token's
        // q/k/v projection sits at gdn_c_*_pad+qx/vx (proj wrote row hist). 1:1 with the decode
        // branch: the conv output lands in gdn_cs[Kc-1] (SiLU → gdn_c_*[0]) and gdn_cs is updated in
        // place to [h1,h2,x,out] so its [0:3] = last-3 real tokens; the shared tail scatters gdn_cs
        // to the cache. Rows [1:L] are zero-filled below, so the chunk core sees [silu(conv); 0…].
        const uint32_t cs_q = D("gdn_cs");
        const uint32_t cs_k = D("gdn_cs") + (uint32_t)(Kc * lkey * 2);
        const uint32_t cs_v = D("gdn_cs") + (uint32_t)(Kc * 2 * lkey * 2);
        qwen35_lang_source::conv_step(
            cs_q, D("gdn_c_q_pad") + qx, lw.gdn_conv_q_w,
            1, lkey, Kc, nc, action_mode_);
        qwen35_lang_source::conv_step(
            cs_k, D("gdn_c_k_pad") + qx, lw.gdn_conv_k_w,
            1, lkey, Kc, nc, action_mode_);
        qwen35_lang_source::conv_step(
            cs_v, D("gdn_c_v_pad") + vx, lw.gdn_conv_v_w,
            1, lval, Kc, nc, action_mode_);
        rpu_launch_eltwise_unary_spm_kernel(cs_q + (uint32_t)((Kc - 1) * lkey * 2), D("gdn_c_query"), lkey, ValuOpType::SILU, false, nc);
        rpu_launch_eltwise_unary_spm_kernel(cs_k + (uint32_t)((Kc - 1) * lkey * 2), D("gdn_c_key"),   lkey, ValuOpType::SILU, false, nc);
        rpu_launch_eltwise_unary_spm_kernel(cs_v + (uint32_t)((Kc - 1) * lval * 2), D("gdn_c_value"), lval, ValuOpType::SILU, false, nc);
    } else {
        const int64_t N_seg = (Lv >= 32) ? 8 : 1;
        bool balanced_halo = false;
#ifdef RPU_HAS_SOURCE_LANG
        balanced_halo = qwen35_lang_source::selected(
            rpu_source_ops::LangOp::Conv, action_mode_);
#endif
        // pad[0:hist] = prev-chunk conv carry, copied from gdn_cs (loaded from the DDR cache at
        // setup; fresh chunk 0 = 0 since the cache inits to 0). gdn_cs is path-major, SAME offsets
        // as decode's cs_q/cs_k/cs_v (q@+0, k@+Kc·lkey, v@+Kc·2lkey). The conv below writes the NEW
        // carry back into these gdn_cs regions (cso pointers) and the shared tail scatters gdn_cs →
        // cache, so conv_state carries across prefill chunks and into decode. (SPM→SPM MAX-copy.)
        rpu_launch_eltwise_binary_spm_kernel(D("gdn_cs"),                               D("gdn_cs"),                               D("gdn_c_q_pad"), hist * lkey, ValuOpType::MAX, c10::Half(1.0f), nc);
        rpu_launch_eltwise_binary_spm_kernel(D("gdn_cs") + (uint32_t)(Kc * lkey * 2),     D("gdn_cs") + (uint32_t)(Kc * lkey * 2),     D("gdn_c_k_pad"), hist * lkey, ValuOpType::MAX, c10::Half(1.0f), nc);
        rpu_launch_eltwise_binary_spm_kernel(D("gdn_cs") + (uint32_t)(Kc * 2 * lkey * 2), D("gdn_cs") + (uint32_t)(Kc * 2 * lkey * 2), D("gdn_c_v_pad"), hist * lval, ValuOpType::MAX, c10::Half(1.0f), nc);
        if (N_seg > 1) {
            if (balanced_halo) {
                // The source kernel balances the remainder over the first
                // segments. Copy all seven nonzero segment halos with fixed-size
                // multi-core SPM copies so logical lengths in one prefix bucket
                // keep identical node counts and grid dimensions on replay.
                auto emit_balanced_halo = [&](const char* pad_n,
                                              const char* halo_n, int64_t l) {
                    for (int64_t segment = 1; segment < N_seg; ++segment) {
                        const int64_t first = balanced_conv_segment_first(
                            Lv, N_seg, segment);
                        const uint32_t source =
                            D(pad_n) + (uint32_t)(first * l * 2);
                        const uint32_t destination =
                            D(halo_n) +
                            (uint32_t)(segment * hist * l * 2);
                        rpu_launch_eltwise_binary_spm_kernel(
                            source, source, destination, hist * l,
                            ValuOpType::MAX, c10::Half(1.0f), nc);
                    }
                };
                emit_balanced_halo(
                    "gdn_c_q_pad", "gdn_c_q_halo", lkey);
                emit_balanced_halo(
                    "gdn_c_k_pad", "gdn_c_k_halo", lkey);
                emit_balanced_halo(
                    "gdn_c_v_pad", "gdn_c_v_halo", lval);
            } else {
                // Preserve the release kernels exact front-loaded halo path.
                // Its two slice grids are fixed across logical lengths; only
                // source addresses and strides are rebound during replay.
                const int64_t seg_len = Lv / N_seg;
                const int64_t seg_rem = Lv % N_seg;
                auto emit_front_loaded_halo = [&](int c, const char* pad_n,
                                                   const char* halo_n,
                                                   int64_t l) {
                    rpu_launch_slice_spm_kernel(
                        addr(c, pad_n), addr(c, halo_n),
                        {1, seg_len, l}, {1, hist, l}, {0, 0, 0}, 1);
                    rpu_launch_slice_spm_kernel(
                        addr(c, pad_n) +
                            (uint32_t)((seg_rem + seg_len) * l * 2),
                        addr(c, halo_n) + (uint32_t)(hist * l * 2),
                        {N_seg - 1, seg_len, l},
                        {N_seg - 1, hist, l}, {0, 0, 0}, 1);
                };
                for (int c = 0; c < nc; ++c) {
                    emit_front_loaded_halo(
                        c, "gdn_c_q_pad", "gdn_c_q_halo", lkey);
                    emit_front_loaded_halo(
                        c, "gdn_c_k_pad", "gdn_c_k_halo", lkey);
                    emit_front_loaded_halo(
                        c, "gdn_c_v_pad", "gdn_c_v_halo", lval);
                }
            }
        }
        // cso (new conv carry = last hist inputs; only the top segment stores it) is written
        // straight into gdn_cs at the same path-major offsets decode uses → the shared tail's
        // gdn_cs→cache scatter carries it to the next chunk / decode step.
        qwen35_lang_source::conv_prefill(
            D("gdn_c_q_pad"), D("gdn_cs"), D("gdn_c_q_halo"),
            lw.gdn_conv_q_w, 1, lkey, Kc, Lv, nc, action_mode_);
        qwen35_lang_source::conv_prefill(
            D("gdn_c_k_pad"),
            D("gdn_cs") + (uint32_t)(Kc * lkey * 2),
            D("gdn_c_k_halo"), lw.gdn_conv_k_w, 1, lkey, Kc, Lv, nc,
            action_mode_);
        qwen35_lang_source::conv_prefill(
            D("gdn_c_v_pad"),
            D("gdn_cs") + (uint32_t)(Kc * 2 * lkey * 2),
            D("gdn_c_v_halo"), lw.gdn_conv_v_w, 1, lval, Kc, Lv, nc,
            action_mode_);
        rpu_launch_eltwise_unary_spm_kernel(D("gdn_c_q_pad") + qx, D("gdn_c_query"), L * lkey, ValuOpType::SILU, false, nc);
        rpu_launch_eltwise_unary_spm_kernel(D("gdn_c_k_pad") + qx, D("gdn_c_key"),   L * lkey, ValuOpType::SILU, false, nc);
        rpu_launch_eltwise_unary_spm_kernel(D("gdn_c_v_pad") + vx, D("gdn_c_value"), L * lval, ValuOpType::SILU, false, nc);
    }
    // ── Phases 3–5: prefill chunked delta-rule core. Falls through to the SHARED phase-6 tail
    //    below (gated-norm + out_proj + state/conv writeback + AllReduce residual), same as the
    //    decode branch — both leave the post-mixer stream in residual2 for build_layer_subgraph. ──
    const int64_t C = 64, N = L / C;            // GDN chunk size / sub-chunk count (L is 64-aligned)
    const int64_t vg_c = H / nc;                // beta/g heads/core (== Hc)
    // PER-CORE slice: slice_single_axis/last_dim use an explicit global per-core
    // base+offset address. A multi-core broadcast launch makes every
    // core hit core-0's SPM (cores 1..nc-1 unwritten → garbage). Launch one single-core slice per
    // core, re-based to that core's SPM. pc_addr rebases an addr(0,·) → addr(c,·) via the SPM
    // bases, so it works with the resolved buffer vars (a_gexpc/a_gc), not just literal names.
    // (N-major removed the phase-5 sub-chunk slice/insert; only the glast C-axis slice remains.)
    auto pc_addr = [&](uint32_t a0, int cc) -> uint32_t {
        return a0 - SPM_ALLOC.addr(0, 0) + SPM_ALLOC.addr(cc, 0);
    };
    auto slice_pc = [&](uint32_t s, uint32_t d, const std::vector<int64_t>& is,
                        const std::vector<int64_t>& os, const std::vector<int64_t>& b) {
        if (qwen35_lang_source::slice_last_gdn(
                s, d, is, os, b, action_mode_)) return;
        for (int cc = 0; cc < nc; ++cc)
            rpu_launch_slice_spm_kernel(pc_addr(s, cc), pc_addr(d, cc), is, os, b, 1);
    };

    // ===== Phase 3: prep (beta/g) + q/k l2norm + GQA tile =====
    slice_pc(D("gdn_c_b"), D("gdn_c_beta"), {L, n_bg}, {L, vg_c}, {0, 0});
    slice_pc(D("gdn_c_a"), D("gdn_c_g"),    {L, n_bg}, {L, vg_c}, {0, 0});
    rpu_launch_eltwise_unary_spm_kernel(D("gdn_c_beta"), D("gdn_c_beta"), L * vg_c, ValuOpType::SIGMOID, false, nc);
    rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(D("gdn_dt"), D("gdn_c_g"), D("gdn_c_g"), L, vg_c, c10::Half(1.0f), ValuOpType::ADD, false);  // +dt_bias
    rpu_launch_eltwise_unary_spm_kernel(
        D("gdn_c_g"), D("gdn_c_g"), L * vg_c, ValuOpType::SOFTPLUS,
        false, nc);
    rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(D("gdn_Al"), D("gdn_c_g"), D("gdn_c_g"), L, vg_c, c10::Half(1.0f), ValuOpType::MUL, false);  // g *= neg_exp_A
    rpu_launch_l2norm_spm_kernel(D("gdn_c_query"), D("gdn_c_query"), L * Hc_kv, Dk, 1e-6, nc);
    rpu_launch_l2norm_spm_kernel(D("gdn_c_key"),   D("gdn_c_key"),   L * Hc_kv, Dk, 1e-6, nc);
    uint32_t rq = D("gdn_c_query"), rk = D("gdn_c_key");
    const uint32_t a_v = D("gdn_c_value");
    if (rep > 1) {
        rpu_launch_tile_spm_kernel(D("gdn_c_query"), D("gdn_c_q_rep"), L * Hc_kv, 1, Dk, 1, rep, 1, nc);
        rpu_launch_tile_spm_kernel(D("gdn_c_key"),   D("gdn_c_k_rep"), L * Hc_kv, 1, Dk, 1, rep, 1, nc);
        rq = D("gdn_c_q_rep");
        rk = D("gdn_c_k_rep");
    }

    // Zero the pad rows [Lv:L] of the chunk-core inputs (route B: the last chunk's [valid:L] are pad
    // tokens). k/β/g=0 makes the pad positions contribute NOTHING to the carried recurrent_state
    // (exact, not approx); q/v zeroed too so no NaN leaks through the chunk attn (their outputs get
    // sliced off the padded logits by the adapter). Each destination owns extra
    // guard rows after its logical L rows. Write a CONSTANT number of rows from
    // Lv: valid rows are untouched and excess zeros land only in the guard.
    // This keeps all five fill grids stable WITHOUT launching blocks beyond n;
    // the release fill kernel does not safely skip those extra blocks.
    {
        const int64_t np = std::min(L - 1, kGdnPrefillPaddingCap);
        TORCH_CHECK(L - Lv <= np,
                    "GDN prefill padding exceeds its declared guard rows");
        qwen35_lang_source::fill(
            rq + (uint32_t)(Lv * Hc * Dk * 2),
            np * Hc * Dk, c10::Half(0.0f), nc, true, action_mode_);
        qwen35_lang_source::fill(
            rk + (uint32_t)(Lv * Hc * Dk * 2),
            np * Hc * Dk, c10::Half(0.0f), nc, true, action_mode_);
        qwen35_lang_source::fill(
            a_v + (uint32_t)(Lv * lval * 2),
            np * lval, c10::Half(0.0f), nc, true, action_mode_);
        qwen35_lang_source::fill(
            D("gdn_c_beta") + (uint32_t)(Lv * vg_c * 2),
            np * vg_c, c10::Half(0.0f), nc, true, action_mode_);
        qwen35_lang_source::fill(
            D("gdn_c_g") + (uint32_t)(Lv * vg_c * 2),
            np * vg_c, c10::Half(0.0f), nc, true, action_mode_);
    }

    // ===== Phase 4: CHUNK CORE (M-gen) — N-major [N,Hc,C,*] =====
    const int64_t HN = Hc * N, HL = Hc * L, CC = C * C;
    const float   qk_scale = 1.0f / std::sqrt((float)Dk);
    // N-major setup transpose: token-major [N,C,Hc,Dl] -> [N,Hc,C,Dl] (= permute(0,2,1,3)),
    // realized as N independent 3D {1,0,2} transposes ([C,Hc,Dl]->[Hc,C,Dl]) — one per sub-chunk,
    // since there is no 4D SPM permute. Keeping N outermost turns every phase-5 sub-chunk read into
    // a pure base+offset view (no slice/insert). Phase 4's ops are all per-(h,n)-group batched ops
    // (HN batch), agnostic to (h,n) vs (n,h) ordering, so the result is bit-identical to head-major.
    auto permute_nmajor = [&](uint32_t in_base, uint32_t out_base, int64_t Dl) {
        for (int64_t ni = 0; ni < N; ++ni) {
            const auto input = in_base + (uint32_t)(ni * C * Hc * Dl * 2);
            const auto output = out_base + (uint32_t)(ni * Hc * C * Dl * 2);
            if (!qwen35_lang_source::transpose_nbc_gdn(
                    input, output, C, Hc, Dl, action_mode_)) {
                rpu_launch_permute3d_spm_kernel(
                    input, output, C, Hc, Dl, {1, 0, 2}, nc);
            }
        }
    };
    permute_nmajor(rq,               D("gdn_c_q_h"),    Dk);
    permute_nmajor(rk,               D("gdn_c_k_h"),    Dk);
    permute_nmajor(a_v,              D("gdn_c_v_h"),    Dv);
    permute_nmajor(D("gdn_c_beta"),  D("gdn_c_beta_h"), 1);
    permute_nmajor(D("gdn_c_g"),     D("gdn_c_g_h"),    1);
    rpu_launch_eltwise_binary_scalar_spm_kernel(D("gdn_c_q_h"), c10::Half(qk_scale), D("gdn_c_q_h"), HL * Dk, ValuOpType::MUL);
    rpu_launch_eltwise_binary_Nx1_NxC_spm_kernel(D("gdn_c_beta_h"), D("gdn_c_k_h"), D("gdn_c_kbeta"), HL, Dk, c10::Half(1.0f), ValuOpType::MUL, false);
    rpu_launch_eltwise_binary_Nx1_NxC_spm_kernel(D("gdn_c_beta_h"), D("gdn_c_v_h"), D("gdn_c_vbeta"), HL, Dv, c10::Half(1.0f), ValuOpType::MUL, false);
    qwen35_lang_source::cumsum(
        D("gdn_c_g_h"), D("gdn_c_gcumsum"), D("gdn_c_ws"), HN, C,
        nc, action_mode_);
    qwen35_lang_source::fill(
        D("gdn_c_decay"), HN * CC, c10::Half(0.0f), nc, true,
        action_mode_);
    rpu_launch_eltwise_binary_Nx1_NxC_spm_kernel(D("gdn_c_gcumsum"), D("gdn_c_decay"), D("gdn_c_decay"), HN * C, C, c10::Half(1.0f), ValuOpType::ADD, false);
    rpu_launch_eltwise_binary_Bx1xC_BxNxC_spm_kernel(D("gdn_c_gcumsum"), D("gdn_c_decay"), D("gdn_c_decay"), HN, C, C, c10::Half(1.0f), ValuOpType::SUB, true);
    rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(D("gdn_c_tril"), D("gdn_c_decay"), D("gdn_c_decay"), HN, CC, c10::Half(1.0f), ValuOpType::MUL, false);
    rpu_launch_eltwise_unary_spm_kernel(D("gdn_c_decay"), D("gdn_c_decay"), HN * CC, ValuOpType::EXP, false, nc);
    rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(D("gdn_c_tril"), D("gdn_c_decay"), D("gdn_c_decay"), HN, CC, c10::Half(1.0f), ValuOpType::MUL, false);
    qwen35_lang_source::bmm(
        D("gdn_c_kbeta"), D("gdn_c_k_h"), D("gdn_c_attn"), C, C,
        Dk, HN, nc, BmmMode::RowByRow, action_mode_);
    rpu_launch_eltwise_binary_scalar_spm_kernel(D("gdn_c_attn"), c10::Half(-1.0f), D("gdn_c_attn"), HN * CC, ValuOpType::MUL);
    rpu_launch_eltwise_binary_spm_kernel(D("gdn_c_attn"), D("gdn_c_decay"), D("gdn_c_attn"), HN * CC, ValuOpType::MUL, c10::Half(1.0f), nc);
    rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(D("gdn_c_strict"), D("gdn_c_attn"), D("gdn_c_attn"), HN, CC, c10::Half(1.0f), ValuOpType::MUL, false);
    qwen35_lang_source::unit_tril(
        D("gdn_c_attn"), D("gdn_c_attn"), HN, nc, action_mode_);
    qwen35_lang_source::bmm(
        D("gdn_c_attn"), D("gdn_c_vbeta"), D("gdn_c_vnew"), C, Dv,
        C, HN, nc, BmmMode::RowByCol, action_mode_);
    rpu_launch_eltwise_unary_spm_kernel(D("gdn_c_gcumsum"), D("gdn_c_gexp"), HL, ValuOpType::EXP, false, nc);
    rpu_launch_eltwise_binary_Nx1_NxC_spm_kernel(D("gdn_c_gexp"), D("gdn_c_kbeta"), D("gdn_c_kbeta"), HL, Dk, c10::Half(1.0f), ValuOpType::MUL, false);
    qwen35_lang_source::bmm(
        D("gdn_c_attn"), D("gdn_c_kbeta"), D("gdn_c_kcd"), C, Dk,
        C, HN, nc, BmmMode::RowByCol, action_mode_);

    // ===== Phase 5: per-chunk recurrent loop. gdn_state [Hc,Dk,Dv] carried across i. =====
    // N-major layout ([N,Hc,C,*]) makes each sub-chunk i a CONTIGUOUS [Hc,C,*] block, so the
    // per-chunk operands are pure base+offset views into the phase-4 buffers — no slice/insert.
    // a_qc/a_kc/a_vc/a_gexpc are mutated in place below, but each gdn_c_*[i] region is touched
    // only within iteration i and dead afterwards, so aliasing the source is exact. Only glast
    // (last timestep, C-axis) still needs a real slice — orthogonal to the N reorder.
    const std::vector<int64_t> sh_gl{Hc, C}, sl_gl{Hc, 1};
    for (int64_t i = 0; i < N; ++i) {
        const std::vector<int64_t> bC{0, C - 1};
        const uint32_t a_qc    = D("gdn_c_q_h")     + (uint32_t)(i * Hc * C * Dk * 2);
        const uint32_t a_kc    = D("gdn_c_k_h")     + (uint32_t)(i * Hc * C * Dk * 2);
        const uint32_t a_vc    = D("gdn_c_vnew")    + (uint32_t)(i * Hc * C * Dv * 2);
        const uint32_t a_kcdc  = D("gdn_c_kcd")     + (uint32_t)(i * Hc * C * Dk * 2);
        const uint32_t a_decc  = D("gdn_c_decay")   + (uint32_t)(i * Hc * C * C  * 2);
        const uint32_t a_gc    = D("gdn_c_gcumsum") + (uint32_t)(i * Hc * C * 2);
        const uint32_t a_gexpc = D("gdn_c_gexp")    + (uint32_t)(i * Hc * C * 2);
        const uint32_t a_outc  = D("gdn_c_coreout") + (uint32_t)(i * Hc * C * Dv * 2);
        qwen35_lang_source::bmm(
            a_qc, a_kc, D("gdn_c_attnc"), C, C, Dk, Hc, nc,
            BmmMode::RowByRow, action_mode_);
        rpu_launch_eltwise_binary_spm_kernel(D("gdn_c_attnc"), a_decc, D("gdn_c_attnc"), Hc * C * C, ValuOpType::MUL, c10::Half(1.0f), nc);
        qwen35_lang_source::bmm(
            a_kcdc, D("gdn_state"), a_outc, C, Dv, Dk, Hc, nc,
            BmmMode::RowByCol, action_mode_);
        rpu_launch_eltwise_binary_spm_kernel(a_vc, a_outc, a_vc, Hc * C * Dv, ValuOpType::SUB, c10::Half(1.0f), nc);
        rpu_launch_eltwise_binary_Nx1_NxC_spm_kernel(a_gexpc, a_qc, a_qc, Hc * C, Dk, c10::Half(1.0f), ValuOpType::MUL, false);
        qwen35_lang_source::bmm(
            a_qc, D("gdn_state"), a_outc, C, Dv, Dk, Hc, nc,
            BmmMode::RowByCol, action_mode_);
        qwen35_lang_source::bmm(
            D("gdn_c_attnc"), a_vc, D("gdn_c_recout"), C, Dv, C,
            Hc, nc, BmmMode::RowByCol, action_mode_);
        rpu_launch_eltwise_binary_spm_kernel(a_outc, D("gdn_c_recout"), a_outc, Hc * C * Dv, ValuOpType::ADD, c10::Half(1.0f), nc);
        slice_pc(a_gexpc, D("gdn_c_glast"), sh_gl, sl_gl, bC);
        rpu_launch_eltwise_binary_Nx1_NxC_spm_kernel(D("gdn_c_glast"), D("gdn_state"), D("gdn_state"), Hc, Dk * Dv, c10::Half(1.0f), ValuOpType::MUL, false);
        slice_pc(a_gc, D("gdn_c_glast"), sh_gl, sl_gl, bC);
        rpu_launch_eltwise_binary_Nx1_NxC_spm_kernel(D("gdn_c_glast"), a_gc, a_gexpc, Hc, C, c10::Half(1.0f), ValuOpType::SUB, false);
        rpu_launch_eltwise_unary_spm_kernel(a_gexpc, a_gexpc, Hc * C, ValuOpType::EXP, false, nc);
        rpu_launch_eltwise_binary_Nx1_NxC_spm_kernel(a_gexpc, a_kc, a_kc, Hc * C, Dk, c10::Half(1.0f), ValuOpType::MUL, false);
        qwen35_lang_source::bmm(
            a_kc, a_vc, D("gdn_c_recstate"), Dk, Dv, C, Hc, nc,
            BmmMode::ColByCol, action_mode_);
        rpu_launch_eltwise_binary_spm_kernel(D("gdn_state"), D("gdn_c_recstate"), D("gdn_state"), Hc * Dk * Dv, ValuOpType::ADD, c10::Half(1.0f), nc);
        // a_outc == gdn_c_coreout[i] (written in place above) — no insert needed.
    }
    // final transpose: core_attn_out N-major [N,Hc,C,Dv] -> token-major [L,Hc,Dv] (= [N,C,Hc,Dv]),
    // N independent 3D {1,0,2} transposes ([Hc,C,Dv]->[C,Hc,Dv]), one per sub-chunk (no 4D permute).
    // Pad rows [Lv:L] carry zeroed output; the adapter slices them off the logits.
    for (int64_t ni = 0; ni < N; ++ni) {
        const auto input = D("gdn_c_coreout") +
            (uint32_t)(ni * Hc * C * Dv * 2);
        const auto output = D("gdn_c_out_tok") +
            (uint32_t)(ni * C * Hc * Dv * 2);
        if (!qwen35_lang_source::transpose_nbc_gdn(
                input, output, Hc, C, Dv, action_mode_)) {
            rpu_launch_permute3d_spm_kernel(
                input, output, Hc, C, Dv, {1, 0, 2}, nc);
        }
    }
    }  // unfused prefill comparator
    }  // end prefill (chunked delta-rule)

    // ── Phase 6 tail (SHARED decode + prefill): RMSNormGated (norm-then-gate) + out_proj
    //    (row-parallel) + recurrent-state writeback + AllReduce residual → residual2.
    //    The reference RMSNormGated contract is norm-THEN-gate
    //    ([[qwen35-rmsnormgated-norm-then-gate]]): rms_norm the raw core_attn_out over Dv · norm_w,
    //    THEN · silu(z). core_attn_out is token-major [L,Hc,Dv] per core → M = L*Hc, N = Dv;
    //    decode's gdn_out [Hc,Dv] is already token-major (L=1). ──
    const uint32_t out_buf   = decode ? D("gdn_out") :
        (fused_prefill && !get_debug_export() ? 0 : D("gdn_c_out_tok"));
    const uint32_t gated_buf = decode ? D("gdn_gated") : D("gdn_c_gated");
    const uint32_t z_buf     = decode ? D("gdn_z")     : D("gdn_c_z");
    const uint32_t m_buf     = decode ? D("gdn_m")     : D("gdn_c_m");
    if (get_debug_export() && !action_mode_ && ctx().seq_len > 1
        && per_layer_gdn_norm_input_debug_buf_.defined()) {
        TORCH_CHECK(value_dim == hidden,
                    "GDN norm debug export requires value_dim == hidden_size");
        c10::Half* stage =
            per_layer_gdn_norm_input_debug_buf_.data_ptr<c10::Half>()
            + layer_idx * per_layer_gdn_norm_input_debug_buf_.size(1)
                * per_layer_gdn_norm_input_debug_buf_.size(2) * lval
            + chunk.offset * lval;
        rpu_launch_spm_copy_ddr_dma_fenced(
            out_buf, stage, L * lval, nc);
    }
#ifdef RPU_HAS_SOURCE_LANG
    qwen35_lang_source::diagnostic_input_rmsnorm_allow = true;
#endif
    if (!fused_prefill)
        qwen35_lang_source::gdn_rmsnorm(
            out_buf, gated_buf, D("gdn_normw"), L * Hc, Dv, 1e-6,
            action_mode_);
#ifdef RPU_HAS_SOURCE_LANG
    qwen35_lang_source::diagnostic_input_rmsnorm_allow = false;
#endif
    if (get_debug_export() && !action_mode_ && ctx().seq_len > 1
        && per_layer_gdn_norm_output_debug_buf_.defined()) {
        c10::Half* stage =
            per_layer_gdn_norm_output_debug_buf_.data_ptr<c10::Half>()
            + layer_idx * per_layer_gdn_norm_output_debug_buf_.size(1)
                * per_layer_gdn_norm_output_debug_buf_.size(2) * lval
            + chunk.offset * lval;
        rpu_launch_spm_copy_ddr_dma_fenced(
            fused_prefill ? D("gdn_c_fused_norm") : gated_buf,
            stage, L * lval, nc);
    }
    // gate = silu(z) · normed as TWO SEPARATE ops (EltwiseUnary silu(z) in place
    // followed by EltwiseBinary mul). The fused llama_silu_mul operator applies
    // SILU to the other operand and therefore does not implement this contract.
    if (!fused_prefill && !qwen35_lang_source::silu_mul(
            z_buf, gated_buf, gated_buf, L * lval, L, nc,
            action_mode_)) {
        rpu_launch_eltwise_unary_spm_kernel(
            z_buf, z_buf, L * lval, ValuOpType::SILU, false, nc);
        rpu_launch_eltwise_binary_spm_kernel(
            z_buf, gated_buf, gated_buf, L * lval, ValuOpType::MUL,
            c10::Half(1.0f), nc);
    }
    // out_proj (row-parallel): gated [L,value_dim] @ gdn_out_w → per-core partial m [L,hidden].
    // FULL K = value_dim (launcher splits local_k = value_dim/tp). See [[emitter-local-vs-graphop-full-dims]].
    if (wall_lang_fp8_w8a8_ && !action_mode_ && !decode && L >= 64 && L <= 512 &&
        nc == NUM_CORES) {
        // input_norm is dead from qkv_zba through GDN O until all_reduce overwrites residual2.
        const uint32_t fp8_gdn_o_q = D("input_norm");
        const uint32_t fp8_gdn_o_sa =
            fp8_gdn_o_q + static_cast<uint32_t>(Align(L * lval, 256));
        qwen35_lang_packed_source::lang_o_fp8(
            lang_fp8_[layer_idx].o, lang_fp8_[layer_idx].o_scale,
            gated_buf, fp8_gdn_o_q, fp8_gdn_o_sa,
            m_buf, static_cast<std::uint32_t>(L));
    } else {
        launch_linear(gated_buf, lw.gdn_out_w, m_buf, L, hidden, value_dim, 0, nc);
    }
    // state + conv-window writeback (SHARED decode + prefill): both leave the updated recurrent
    // state in gdn_state and the new conv carry in gdn_cs (prefill's cso is written into gdn_cs at
    // the path offsets), so one pair of scatters carries BOTH states across chunks and into decode.
    rpu_launch_spm_scatter_ddr_dma_mutable(D("gdn_state"), &gdn_state_live_addr_[layer_idx], 0, Hc * Dk * Dv, Hc * Dk * Dv * 2, nc);
    rpu_launch_spm_scatter_ddr_dma_mutable(
        fused_prefill ? D("gdn_c_fused_cs") : D("gdn_cs"),
        &conv_state_live_addr_[layer_idx], 0, Kc * lconv, Kc * lconv * 2, nc);
    // AllReduce the out_proj partials + h_in residual → post-mixer stream (== HF `mixer_out`).
    if (!decode && can_fuse_lang_ar_norm_fp8(L) && nc == NUM_CORES) {
        const uint32_t q_out = addr(0, "residual1");
        const uint32_t sa_out = q_out + static_cast<uint32_t>(Align(L * hidden, 256));
        qwen35_lang_packed_source::all_reduce_rmsnorm_fp8(
            D("residual2"), m_buf, addr(0, "residual1"),
            q_out, sa_out, layer_addr(layer_idx, 0, "post_norm_w"),
            static_cast<std::uint32_t>(L), static_cast<float>(eps_),
            2u * static_cast<unsigned>(layer_idx));
    } else if (!decode && can_fuse_lang_ar_norm(L) && nc == NUM_CORES) {
        qwen35_lang_source::all_reduce_rmsnorm(
            D("residual2"), m_buf, addr(0, "residual1"),
            addr(0, "residual1"), layer_addr(layer_idx, 0, "post_norm_w"),
            L, eps_, 2u * static_cast<unsigned>(layer_idx));
    } else {
        qwen35_lang_source::all_reduce(
            m_buf, addr(0, "residual1"),
            D("residual2"), L, hidden, nc, NUM_CORES,
            2u * static_cast<unsigned>(layer_idx), action_mode_);
    }
    return;
}


at::Tensor* Qwen3_5Model::gdn_state_for_layer(int layer_idx) {
    if (!gdn_states_ || layer_idx < 0 ||
        layer_idx >= static_cast<int>(gdn_states_->size())) return nullptr;
    return &(*gdn_states_)[layer_idx];
}

at::Tensor* Qwen3_5Model::conv_state_for_layer(int layer_idx) {
    if (!conv_states_ || layer_idx < 0 ||
        layer_idx >= static_cast<int>(conv_states_->size())) return nullptr;
    return &(*conv_states_)[layer_idx];
}

void Qwen3_5Model::emit_lang_mlp_pipeline(
    const at::Tensor& gate_w, const at::Tensor& up_w,
    const at::Tensor& down_w, int layer_idx, int64_t seq_len) {
    const int64_t h = hidden_size();
    const int64_t intermediate = intermediate_size();
    const int64_t local_elements =
        seq_len * (intermediate / NUM_CORES);
    const bool source_silu = use_silu_ &&
        qwen35_lang_source::silu_selected(seq_len, action_mode_);

    // Gate/up remain on the established unpacked GEMMs in this stage. The
    // source GateUp entry has a packed output and is intentionally excluded.
    launch_linear(
        addr(0, "residual1"), gate_w, addr(0, "gate"),
        seq_len, intermediate, h, /*partition=*/1, NUM_CORES);
    if (use_silu_ && !source_silu) {
        rpu_launch_eltwise_unary_spm_kernel(
            addr(0, "gate"), addr(0, "gate"), local_elements,
            ValuOpType::SILU);
    }
    launch_linear(
        addr(0, "residual1"), up_w, addr(0, "up"),
        seq_len, intermediate, h, /*partition=*/1, NUM_CORES);
    if (source_silu) {
        TORCH_CHECK(qwen35_lang_source::silu_mul(
                        addr(0, "gate"), addr(0, "up"), addr(0, "gate"),
                        local_elements, seq_len, NUM_CORES, action_mode_),
                    "selected Wall language SiLU-mul profile did not dispatch");
    } else {
        rpu_launch_eltwise_binary_spm_kernel(
            addr(0, "gate"), addr(0, "up"), addr(0, "gate"),
            local_elements, ValuOpType::MUL, c10::Half(1.0));
    }

    // launch_linear selects only the layout-compatible LangDown entry here.
    // The full-K row MXINT8 entry is slower at every prefill bucket (+27..30%)
    // and is not wired; the rpu_ops program stays in the library.
    launch_linear(
        addr(0, "gate"), down_w, addr(0, "down"),
        seq_len, h, intermediate, /*partition=*/0, NUM_CORES);
    if (can_fuse_lang_ar_norm(seq_len) &&
        layer_idx + 1 < num_layers() && ctx().output_to_spm) {
        qwen35_lang_source::all_reduce_rmsnorm(
            addr(0, "residual1"), addr(0, "down"), addr(0, "residual2"),
            addr(0, "input_norm"), layer_addr(layer_idx + 1, 0, "norm_w"),
            seq_len, eps_, 2u * static_cast<unsigned>(layer_idx) + 1u);
    } else {
        qwen35_lang_source::all_reduce(
            addr(0, "down"), addr(0, "residual2"), addr(0, "residual1"),
            seq_len, h, NUM_CORES, NUM_CORES,
            2u * static_cast<unsigned>(layer_idx) + 1u, action_mode_);
    }
}

// Post-mixer layer tail, shared by full-attn and GDN (HF: residual add is fused into
// the mixer's all_reduce; this is the post_attention_layernorm + MLP + residual half).
// CONTRACT: the residual stream (h_in + mixer_out) must be in "input_norm" (== the
// "residual2" alias) on entry. Emits: residual1 = post_norm(stream); MLP(+residual) →
// residual1; final_norm at the last layer; then output DMA.
void Qwen3_5Model::emit_mlp_and_output(int layer_idx, const ChunkInfo& chunk) {
    const auto& lw = layer_weights_[layer_idx];
    const int64_t h = hidden_size(), seq_len = chunk.len;
    const bool is_last_layer = (layer_idx == num_layers() - 1);
    // post-attention RMSNorm: residual1 = post_norm(stream); input_norm keeps the stream.
    if (action_mode_) {
        // Fused: the o-proj program (full layers) or the previous layer's
        // identity-next down (identity layers) already wrote residual1.
        if (!wall_action_fusion_ || layer_idx == 0) {
            load_adaptive_mod_row(2 * layer_idx + 1);
            apply_adaptive_norm(
                addr(0, "input_norm"), addr(0, "residual1"), chunk);
        }
    } else {
        if (get_debug_export() && ctx().seq_len > 1
            && per_layer_post_norm_input_debug_buf_.defined()) {
            c10::Half* stage =
                per_layer_post_norm_input_debug_buf_.data_ptr<c10::Half>()
                + layer_idx * per_layer_post_norm_input_debug_buf_.size(1)
                    * per_layer_post_norm_input_debug_buf_.size(2) * h
                + chunk.offset * h;
            rpu_launch_spm_copy_ddr_dma_fenced(
                addr(0, "input_norm"), stage, seq_len * h, NUM_CORES);
        }
        if (!can_fuse_lang_ar_norm(seq_len)) {
        qwen35_lang_source::rmsnorm(
            addr(0, "input_norm"), addr(0, "residual1"),
            layer_addr(layer_idx, 0, "post_norm_w"), seq_len, h, eps_,
            action_mode_);
        }
        if (get_debug_export() && ctx().seq_len > 1
            && per_layer_post_norm_output_debug_buf_.defined()) {
            c10::Half* stage =
                per_layer_post_norm_output_debug_buf_.data_ptr<c10::Half>()
                + layer_idx * per_layer_post_norm_output_debug_buf_.size(1)
                    * per_layer_post_norm_output_debug_buf_.size(2) * h
                + chunk.offset * h;
            rpu_launch_spm_copy_ddr_dma_fenced(
                addr(0, "residual1"), stage, seq_len * h, NUM_CORES);
        }
    }
    // MLP (SwiGLU) + reduce + residual → residual1.
    if (wall_action_fusion_) {
        emit_wall_fused_mlp(layer_idx);
    } else if (wall_action_mode_) {
        emit_wall_mlp_pipeline(lw.gate_w, lw.up_w, lw.down_w, chunk);
    } else if (qwen35_lang_source::base_enabled(action_mode_) &&
               qwen35_lang_source::prefill_rows(seq_len)) {
        const bool source_gateup =
            qwen35_lang_packed_source::selected(
                rpu_source_ops::LangOp::GateUp);
        if (!source_gateup) {
            emit_lang_mlp_pipeline(
                lw.gate_w, lw.up_w, lw.down_w, layer_idx, seq_len);
        } else {
            require_source_lang_prefill_profile(
                "lang_gateup", seq_len, /*require_gdn=*/false);
            TORCH_CHECK(
                source_lang_weights_set_ && lw.source_gateup_w.defined(),
                "lang_gateup selected but source weights were not installed");
#ifdef RPU_HAS_SOURCE_LANG_PLANAR
            // FP16 only; see the qkv site for the measured MXINT8 loss.
            if (wall_lang_fp8_w8a8_ && seq_len >= 64 && seq_len <= 512) {
                const bool fp8_ln2_prequant = can_fuse_lang_ar_norm_fp8(seq_len);
                const uint32_t act_q = fp8_ln2_prequant ? addr(0, "residual1") : addr(0, "fp8_gateup_q");
                const uint32_t act_sa = fp8_ln2_prequant
                    ? (act_q + static_cast<uint32_t>(Align(seq_len * h, 256)))
                    : addr(0, "fp8_gateup_sa");
                qwen35_lang_packed_source::lang_gateup_fp8(
                    lang_fp8_[layer_idx].gateup, lang_fp8_[layer_idx].gateup_scale,
                    addr(0, "residual1"), act_q, act_sa,
                    addr(0, "gate"), addr(0, "up"), static_cast<std::uint32_t>(seq_len),
                    fp8_ln2_prequant);
            } else {
                qwen35_lang_packed_source::gemm(
                    qwen35_lang_packed_source::abi::Entry::LangGateUp,
                    addr(0, "residual1"),
                    {addr(0, "gate"), addr(0, "up"), 0, 0, 0, 0},
                    static_cast<std::uint32_t>(seq_len), lw.source_gateup_w);
            }
#else
            TORCH_CHECK(
                false,
                "lang_gateup requires an ABI-7 planar language GEMM build");
#endif
            const bool fp8_silu_fused = wall_lang_fp8_w8a8_ && use_silu_ &&
                seq_len >= 64 && seq_len <= 512 && (seq_len % 16) == 0 &&
                intermediate_size() == 6144 &&
                qwen35_lang_packed_source::fp8_silu_mul_k768_available();
            if (fp8_silu_fused) {
                // Fused P3: SiLU(gate)*up + per-row FP8 quant directly into dead residual1,
                // skipping intermediate FP16 gate store/reload and fp8_quant_rows_f16.
                const uint32_t fp8_down_q = addr(0, "residual1");
                const uint32_t fp8_down_sa =
                    fp8_down_q + static_cast<uint32_t>(Align(seq_len * (intermediate_size() / NUM_CORES), 256));
                qwen35_lang_packed_source::silu_mul_fp8_k768(
                    addr(0, "gate"), addr(0, "up"), fp8_down_q, fp8_down_sa,
                    static_cast<std::uint32_t>(seq_len));
                qwen35_lang_packed_source::lang_down_fp8(
                    lang_fp8_[layer_idx].down, lang_fp8_[layer_idx].down_scale,
                    addr(0, "gate"), fp8_down_q, fp8_down_sa,
                    addr(0, "down"), static_cast<std::uint32_t>(seq_len),
                    /*prequantized=*/true);
            } else {
                const int64_t local_elements =
                    seq_len * (intermediate_size() / NUM_CORES);
                const bool source_silu = use_silu_ &&
                    qwen35_lang_source::silu_selected(seq_len, action_mode_);
                if (use_silu_ && !source_silu) {
                    rpu_launch_eltwise_unary_spm_kernel(
                        addr(0, "gate"), addr(0, "gate"), local_elements,
                        ValuOpType::SILU);
                }
                if (source_silu) {
                    TORCH_CHECK(
                        qwen35_lang_source::silu_mul(
                            addr(0, "gate"), addr(0, "up"), addr(0, "gate"),
                            local_elements, seq_len, NUM_CORES, action_mode_),
                        "selected Wall language SiLU-mul profile did not dispatch");
                } else {
                    rpu_launch_eltwise_binary_spm_kernel(
                        addr(0, "gate"), addr(0, "up"), addr(0, "gate"),
                        local_elements, ValuOpType::MUL, c10::Half(1.0),
                        NUM_CORES);
                }
                if (wall_lang_fp8_w8a8_ && seq_len >= 64 && seq_len <= 512) {
                    // residual1 is dead after lang_gateup until all_reduce(_rmsnorm) overwrites it.
                    // Aliasing fp8_down_q (cs*768 B) + fp8_down_sa (cs*32 B) inside residual1 (cs*4096 B)
                    // adds zero SPM bytes to the phase-22 peak at M=512.
                    const uint32_t fp8_down_q = addr(0, "residual1");
                    const uint32_t fp8_down_sa =
                        fp8_down_q + static_cast<uint32_t>(Align(seq_len * (intermediate_size() / NUM_CORES), 256));
                    qwen35_lang_packed_source::lang_down_fp8(
                        lang_fp8_[layer_idx].down, lang_fp8_[layer_idx].down_scale,
                        addr(0, "gate"), fp8_down_q, fp8_down_sa,
                        addr(0, "down"), static_cast<std::uint32_t>(seq_len));
                } else {
                    launch_linear(
                        addr(0, "gate"), lw.down_w, addr(0, "down"),
                        seq_len, h, intermediate_size(),
                        /*partition=*/0, NUM_CORES);
                }
            }
            if (can_fuse_lang_ar_norm_fp8(seq_len) &&
                !is_last_layer && ctx().output_to_spm) {
                const uint32_t q_out = addr(0, "input_norm");
                const uint32_t sa_out = q_out + static_cast<uint32_t>(Align(seq_len * h, 256));
                qwen35_lang_packed_source::all_reduce_rmsnorm_fp8(
                    addr(0, "residual1"), addr(0, "down"), addr(0, "residual2"),
                    q_out, sa_out, layer_addr(layer_idx + 1, 0, "norm_w"),
                    static_cast<std::uint32_t>(seq_len), static_cast<float>(eps_),
                    2u * static_cast<unsigned>(layer_idx) + 1u);
            } else if (can_fuse_lang_ar_norm(seq_len) &&
                !is_last_layer && ctx().output_to_spm) {
                qwen35_lang_source::all_reduce_rmsnorm(
                    addr(0, "residual1"), addr(0, "down"), addr(0, "residual2"),
                    addr(0, "input_norm"), layer_addr(layer_idx + 1, 0, "norm_w"),
                    seq_len, eps_, 2u * static_cast<unsigned>(layer_idx) + 1u);
            } else {
                qwen35_lang_source::all_reduce(
                    addr(0, "down"), addr(0, "residual2"),
                    addr(0, "residual1"), seq_len, h,
                    NUM_CORES, NUM_CORES,
                    2u * static_cast<unsigned>(layer_idx) + 1u, action_mode_);
            }
        }
    } else {
        // Decode and action retain the established reference MLP path.
        emit_mlp_pipeline(
            lw.gate_w, lw.up_w, lw.down_w, seq_len,
            use_silu_ ? ActivationKind::SILU : ActivationKind::NONE,
            {}, {}, {},
            /*gate_nvfp4_ts_addr=*/0,
            /*up_nvfp4_ts_addr=*/0,
            /*down_nvfp4_ts_addr=*/0,
            /*nvfp4_layer_id=*/0,
            /*acc32=*/linear_acc32_);
    }
    if (action_mode_ && !wall_action_mode_) {
        apply_adaptive_residual_gate(
            addr(0, "residual1"), addr(0, "residual2"), chunk);
    }
    if (wall_action_mode_ && action_step_active_ && get_debug_export()
        && graph_dma::active()) {
        // Fused down retains the actual decoder residual in X when its next
        // consumer is an identity mixer or final norm. residual1 then holds
        // that consumer's normalized input, so exporting it would mislabel
        // the layer boundary. The unfused path always leaves X in residual1.
        const bool fused_x_scratch = wall_action_fusion_ &&
            (is_last_layer || !wall_action_full_mask_[layer_idx + 1]);
        const int64_t elems = action_len_ * h;
        rpu_launch_spm_copy_ddr_dma_fenced(
            addr(0, fused_x_scratch ? "action_x_scratch" : "residual1"),
            action_layer_debug_buf_.data_ptr<c10::Half>()
                + (ctx().body_iter * num_layers() + layer_idx) * elems,
            elems, NUM_CORES);
    }
    // Split the last decoder-layer output from final norm for debug-only
    // localization. This fixed target belongs only to the independent debug
    // graph and remains stable across its same-shape REPLAY.
    if (is_last_layer && get_debug_export() && !action_mode_
        && ctx().seq_len > 1 && last_layer_decoder_debug_buf_.defined()) {
        c10::Half* decoder_base =
            last_layer_decoder_debug_buf_.data_ptr<c10::Half>()
            + chunk.offset * h;
        rpu_launch_spm_copy_ddr_dma_fenced(
            addr(0, "residual1"), decoder_base, chunk.len * h, NUM_CORES);
    }
    // final_norm fuse at the last layer (Qwen3.5 last layer is full_attention).
    if (is_last_layer) {
        if (action_mode_) {
            // The last fused down already applied the final AdaRMSNorm.
            if (!wall_action_fusion_) {
                load_adaptive_mod_row(2 * num_layers());
                apply_adaptive_norm(
                    addr(0, "residual1"), addr(0, "residual1"), chunk);
            }
        } else {
            qwen35_lang_source::rmsnorm(
                addr(0, "residual1"), addr(0, "residual1"),
                addr(0, "final_norm_w"), seq_len, h, eps_, action_mode_);
        }
    }
    // Export the post-layer residual stream at physical prefill length. For
    // the last layer this deliberately runs after final_norm, matching the
    // localization harness's layer-23 CPU reference. Chunk offset fills the
    // corresponding rows of [layers,1,physical_seq,hidden].
    if (is_last_layer && wall_action_mode_ && action_step_active_ && get_debug_export()
        && graph_dma::active()) {
        const int64_t elems = action_len_ * h;
        rpu_launch_spm_copy_ddr_dma_fenced(
            addr(0, "residual1"),
            action_final_norm_debug_buf_.data_ptr<c10::Half>() + ctx().body_iter * elems,
            elems, NUM_CORES);
    }
    if (get_debug_export() && !action_mode_ && ctx().seq_len > 1
        && per_layer_debug_buf_.defined()) {
        c10::Half* layer_base = per_layer_debug_buf_.data_ptr<c10::Half>()
            + layer_idx * per_layer_debug_buf_.size(1)
                * per_layer_debug_buf_.size(2) * h
            + chunk.offset * h;
        rpu_launch_spm_copy_ddr_dma_fenced(
            addr(0, "residual1"), layer_base, chunk.len * h, NUM_CORES);
    }
    if (!ctx().output_to_spm && !(action_step_active_ && is_last_layer)) {
        emit_layer_output_dma(layer_idx, chunk);
    }
}

// ── declare_buffers: union of full-attention and GDN buffer sets; per-layer
//    norm preloads are guarded so empty attention slots on GDN layers are not
//    read. ───────────────────────────────────────────────────────────────────
std::vector<BufferDecl> Qwen3_5Model::declare_buffers(const LayoutContext& ctx) {
    int64_t cs = ctx.chunk_size;
    int64_t h  = hidden_size();
    int64_t nq = num_q_heads();
    int64_t nkv = num_kv_heads();
    int64_t hd = head_dim();
    int64_t is_ = intermediate_size();
    int64_t nl  = num_layers();

    // num_kv_heads() is the adapter-expanded effective KV width, so tp resolves
    // to NUM_CORES and each core owns one whole effective KV head. q/k/v/output/
    // attn_gate are sized per active core; MLP also spans NUM_CORES.
    int64_t tp = attn_tp();
    int64_t local_q  = nq / tp;
    int64_t local_kv = nkv * hd / tp;
    auto A = [](int64_t bytes) -> int64_t { return Align(bytes, 256); };

    int64_t res = A(cs * h * DWIDTH);
    int64_t q   = A(cs * local_q * hd * DWIDTH);
    int64_t kv  = A(cs * local_kv * DWIDTH);
    int64_t mlp = A(cs * (is_ / NUM_CORES) * DWIDTH);
    int64_t nw  = A(h * DWIDTH);
    int64_t hnw = A(hd * DWIDTH);
    int64_t tmp = A(sdpa_compute_tmp_v16_size(
        make_sdpa_config(action_mode_ ? action_sdpa_mask_type() : 1), cs) * 32);

    // Full attention and GDN are mutually exclusive within a layer. For the
    // wider Wall prefill, represent them on disjoint logical lifetime windows:
    // attention 2..5, GDN 11..16, then shared MLP 21..22. These are allocator
    // labels, NOT extra execution phases. Preserve GDN's internal ordering and
    // setup-mask lifetimes; keep both residual streams live across either path.
    // Retain existing phase windows for decode, <=128-row prefill and Action.
    const bool wide_prefill = !action_mode_ && cs > 128;
    const bool ces_wide_prefill = wall_v1010_profile_ && !action_mode_ && cs > 384;
    const int mixer_shift = wide_prefill ? 10 : 0;
    const int mlp_begin = wide_prefill ? 21 : 7;
    const int layer_end = wide_prefill ? 22 : 8;
    std::vector<BufferDecl> decls;
    decls.push_back({"residual1",  res,  1, layer_end, StorageClass::Temp, 0, nullptr});
    decls.push_back({"input_norm", res,  1, layer_end, StorageClass::Temp, 0, nullptr});
    decls.push_back({"residual2",  0,    0, 0, StorageClass::Temp, 0, "input_norm"});
    if (wall_action_mode_) {
        // Read-only dummy residual for pure mixed-branch AllReduce.  It is
        // initialized by a graph-recorded memset in layer 0, not here, keeping
        // declare_buffers deterministic and launch-free.
        decls.push_back({
            "zero_resid", res, 1, 8, StorageClass::Persistent, 0, nullptr});
    }
    const bool source_rope_layout =
        !action_mode_ && has_mrope_ && rotary_dim_ == 64 && h == 2048 &&
        nq == 8 && nkv == 8 && hd == 256 && tp == 8 &&
        qwen35_lang_attention_source::selected(
            rpu_source_ops::LangOp::Rope, action_mode_);
    if (source_rope_layout) {
        const int64_t kMaxRows = wall_max_prefix_rows();
        constexpr int64_t kTableCols = 32;
        const int64_t active_elements =
            qwen35_lang_attention_source::physical_prefill_bucket(cs, kMaxRows)
                ? cs * kTableCols : 0;
        auto make_source_rope_table = [&](const char* name, bool cosine) {
            BufferDecl d{
                name, A(kMaxRows * kTableCols * DWIDTH), 0, layer_end,
                StorageClass::Persistent, 0, nullptr};
            d.preload_callback =
                [this, active_elements, cs, cosine, kMaxRows](
                    FusedModelBase&, int, uint32_t core0_addr) {
                    if (active_elements == 0) return;
                    const auto& table = cosine ? prefill_cos_ : prefill_sin_;
                    TORCH_CHECK(
                        table.defined() &&
                            table.device().type() == at::kPrivateUse1 &&
                            table.scalar_type() == at::kHalf &&
                            table.is_contiguous() && table.dim() == 2 &&
                            table.size(0) == kMaxRows && table.size(1) == 32,
                        "Wall language source RoPE requires stable FP16 RPU ",
                        cosine ? "cos" : "sin",
                        " table must match the cold prefix cap before Graph execution (bucket ",
                        cs, ")");
                    rpu_launch_ddr_broadcast_spm_dma(
                        table, /*src_offset_elements=*/0, active_elements,
                        core0_addr, /*num_cores=*/8);
                };
            return d;
        };
        decls.push_back(make_source_rope_table("source_rope_cos", true));
        decls.push_back(make_source_rope_table("source_rope_sin", false));
    }
    if (wall_action_fusion_) {
        // The fused q/k/v/gate program writes [q|k|v|gate] as four adjacent
        // [action_len,256] planes; action_plane_addr() resolves each plane.
        TORCH_CHECK(q == kv, "Wall Action fusion requires equal q/k/v/gate planes");
        decls.push_back({"qkvg", 4 * q, 2, 5, StorageClass::Temp, 0, nullptr});
    } else {
        decls.push_back({"q",          q,    2, 5, StorageClass::Temp, 0, nullptr});
        decls.push_back({"k",          kv,   2, 4, StorageClass::Temp, 0, nullptr});
        decls.push_back({"v",          kv,   2, 4, StorageClass::Temp, 0, nullptr});
    }
    // CES L5: attention writes only after all Q/K/V/gate projections read
    // input_norm; O projection consumes it before residual reduction rewrites
    // that stream. Old profiles retain the original independent allocation.
    decls.push_back({"output", ces_wide_prefill ? 0 : q, 3, ces_wide_prefill ? 6 : 5,
                     StorageClass::Temp, 0, ces_wide_prefill ? "input_norm" : nullptr});
    const bool source_resident_layout =
        !action_mode_ &&
        qwen35_lang_attention_source::physical_prefill_bucket(cs, wall_max_prefix_rows()) &&
        h == 2048 && nq == 8 && nkv == 8 && hd == 256 && tp == 8 &&
        qwen35_lang_attention_source::selected(
            rpu_source_ops::LangOp::Cache, action_mode_) &&
        qwen35_lang_attention_source::selected(
            rpu_source_ops::LangOp::ResidentAttention, action_mode_);
    if (source_resident_layout) {
        // Overlaps q/k/v/output at phase 4 so the allocator must assign an
        // independent fixed range for the staged transposed V handoff.
        decls.push_back({
            "resident_v", kv, 4, 5, StorageClass::Temp, 0, nullptr});
    }
    if (!wall_action_fusion_)
        decls.push_back({"attn_gate",  q,    2, 5, StorageClass::Temp, 0, nullptr});
    const bool compact_qkv =
        !action_mode_ && cs >= 64
        && qwen35_lang_packed_source::selected(
            rpu_source_ops::LangOp::CompactQkv);
    if (compact_qkv) {
        // The compact GEMM and cross-core expansion require disjoint row-major
        // intermediates. Both overlap phase 2 with all four planar outputs so
        // the allocator cannot alias any producer/consumer interval.
        decls.push_back({
            "compact_qkv", A(cs * 640 * DWIDTH), 2, 2,
            StorageClass::Temp, 0, nullptr});
        decls.push_back({
            "compact_qkv_expanded", A(cs * 1024 * DWIDTH), 2, 2,
            StorageClass::Temp, 0, nullptr});
    }
    if (wall_action_rtc_enabled_) {
        // Every modulation row of one Euler step (load_adaptive_mod_row):
        // live across the whole layer loop, so it spans every phase.
        decls.push_back({"adaptive_mod_step", A((2 * nl + 1) * 2 * 3 * h * DWIDTH), 0, 9,
                         StorageClass::Temp, 0, nullptr});
        decls.push_back({"action_rtc_scratch", A(action_len_ * h * DWIDTH), 1, 8,
                         StorageClass::Temp, 0, nullptr});
    }
    // L1: O projection follows SDPA/gating on a separate allocator label.
    decls.push_back({"oproj", res, ces_wide_prefill ? 6 : 5,
                     ces_wide_prefill ? 6 : 5, StorageClass::Temp, 0, nullptr});
    decls.push_back({"sdpa_tmp",   tmp,  5, 5, StorageClass::Temp, 0, nullptr});
    if (action_prefix_mask_.defined()) {
        // Fixed maximum, NOT current bucket size: all retained bucket graphs
        // share one allocation layout. Reload immediately before each SDPA.
        decls.push_back({"action_prefix_mask", A(action_len_ * (wall_max_prefix_rows() + action_len_) * DWIDTH),
                         4, 5, StorageClass::Temp, 0, nullptr});
    }
    decls.push_back({"gate",       mlp,  mlp_begin, layer_end, StorageClass::Temp, 0, nullptr});
    decls.push_back({"up",         mlp,  mlp_begin, mlp_begin, StorageClass::Temp, 0, nullptr});
    // L2: the down partial is produced after gate/up/silu consume up.
    const bool late_down = ces_wide_prefill || (wall_lang_fp8_w8a8_ && wide_prefill);
    decls.push_back({"down", res, late_down ? layer_end : mlp_begin,
                     layer_end, StorageClass::Temp, 0, nullptr});

    if (wall_action_fusion_) {
        // X of a fused MLP down whose Y/Z/W leave the stream buffers: live
        // alongside the MLP buffers so it never aliases them.
        decls.push_back({"action_x_scratch", res, mlp_begin, layer_end,
                         StorageClass::Temp, 0, nullptr});
    }
    if (action_mode_ && !wall_action_rtc_enabled_) {
        decls.push_back({
            "adaptive_mod", A(3 * h * DWIDTH), 1, 8,
            StorageClass::Temp, 0, nullptr});
    }
    if (action_input_w_.defined()) {
        decls.push_back({
            "action_input", A(cs * action_dim_pad_ * DWIDTH), 0, 9,
            wall_action_mode_ ? StorageClass::Persistent : StorageClass::Temp, 0, nullptr});
        if (wall_action_mode_) {
            decls.push_back({
                "action_padding_velocity", A(cs * action_dim_pad_ * DWIDTH), 0, 9,
                StorageClass::Persistent, 0, nullptr});
        }
        decls.push_back({
            "action_hidden", A(cs * h * DWIDTH), 0, 0,
            StorageClass::Temp, 0, nullptr});
        decls.push_back({
            "action_keep_mask", A(action_dim_pad_ * DWIDTH), 8, 9,
            StorageClass::Temp, 0, nullptr});
        decls.push_back({
            "action_velocity", A(cs * action_dim_pad_ * DWIDTH), 8, 9,
            StorageClass::Temp, 0, nullptr});
        {
            BufferDecl d;
            d.name = "action_input_bias";
            d.size = A(h * DWIDTH);
            d.storage = StorageClass::Persistent;
            d.preload_callback = [this](FusedModelBase&, int, uint32_t core0_addr) {
                rpu_launch_ddr_broadcast_spm_dma(
                    action_input_b_.data_ptr<c10::Half>(), hidden_size(),
                    core0_addr, /*num_cores=*/1);
            };
            decls.push_back(d);
        }
        {
            BufferDecl d;
            d.name = "action_output_bias";
            d.size = A(action_dim_pad_ * DWIDTH);
            d.storage = StorageClass::Persistent;
            d.preload_callback = [this](FusedModelBase&, int, uint32_t core0_addr) {
                rpu_launch_ddr_broadcast_spm_dma(
                    action_output_b_.data_ptr<c10::Half>(), action_dim_pad_,
                    core0_addr, /*num_cores=*/1);
            };
            decls.push_back(d);
        }
        if (wall_action_w_spm_) {
            BufferDecl d;
            d.name = "action_mx_w";
            d.size = A(action_w_stage_bytes_);
            d.storage = StorageClass::Persistent;
            decls.push_back(d);
        }
    }

    // Per-layer input_layernorm weight, preloaded for ALL layers (full + GDN now share
    // the unified input_norm channel; the GDN mixers read this persistent "norm_w"
    // instead of a per-forward gdn_innorm_w DMA).
    {
        BufferDecl d;
        d.name = "norm_w"; d.size = nw;
        d.storage = StorageClass::PersistentPerLayer; d.per_layer = nl;
        d.preload_callback = [this](FusedModelBase&, int L, uint32_t core0_addr) {
            rpu_launch_ddr_broadcast_spm_dma(
                layer_weights_[L].input_norm_w.data_ptr<c10::Half>(),
                hidden_size(), core0_addr);
        };
        decls.push_back(d);
    }
    {
        BufferDecl d;
        d.name = "post_norm_w"; d.size = nw;
        d.storage = StorageClass::PersistentPerLayer; d.per_layer = nl;
        d.preload_callback = [this](FusedModelBase&, int L, uint32_t core0_addr) {
            // both full and GDN layers do the standard post_norm + MLP half
            rpu_launch_ddr_broadcast_spm_dma(
                layer_weights_[L].post_norm_w.data_ptr<c10::Half>(),
                hidden_size(), core0_addr);
        };
        decls.push_back(d);
    }
    if (has_qk_norm_) {
        {
            BufferDecl d;
            d.name = "q_norm_w"; d.size = hnw;
            d.storage = StorageClass::PersistentPerLayer; d.per_layer = nl;
            d.preload_callback = [this](FusedModelBase&, int L, uint32_t core0_addr) {
                if (!layer_is_full_[L]) return;
                rpu_launch_ddr_broadcast_spm_dma(
                    layer_weights_[L].q_norm_w.data_ptr<c10::Half>(),
                    head_dim(), core0_addr);
            };
            decls.push_back(d);
        }
        {
            BufferDecl d;
            d.name = "k_norm_w"; d.size = hnw;
            d.storage = StorageClass::PersistentPerLayer; d.per_layer = nl;
            d.preload_callback = [this](FusedModelBase&, int L, uint32_t core0_addr) {
                if (!layer_is_full_[L]) return;
                rpu_launch_ddr_broadcast_spm_dma(
                    layer_weights_[L].k_norm_w.data_ptr<c10::Half>(),
                    head_dim(), core0_addr);
            };
            decls.push_back(d);
        }
        if (wall_action_fusion_) {
            // The fused q/k/v/gate program reads [q_norm|k_norm] back to back.
            BufferDecl d;
            d.name = "qk_norm_w"; d.size = A(2 * hd * DWIDTH);
            d.storage = StorageClass::PersistentPerLayer; d.per_layer = nl;
            d.preload_callback = [this](FusedModelBase&, int L, uint32_t core0_addr) {
                if (!layer_is_full_[L]) return;
                rpu_launch_ddr_broadcast_spm_dma(
                    layer_weights_[L].q_norm_w.data_ptr<c10::Half>(),
                    head_dim(), core0_addr);
                rpu_launch_ddr_broadcast_spm_dma(
                    layer_weights_[L].k_norm_w.data_ptr<c10::Half>(),
                    head_dim(),
                    core0_addr + static_cast<uint32_t>(head_dim() * DWIDTH));
            };
            decls.push_back(d);
        }
    }
    {
        BufferDecl d;
        d.name = "final_norm_w"; d.size = nw;
        d.storage = StorageClass::Persistent; d.per_layer = 0;
        d.preload_callback = [this](FusedModelBase&, int, uint32_t core0_addr) {
            rpu_launch_ddr_broadcast_spm_dma(
                final_norm_w_.data_ptr<c10::Half>(), hidden_size(), core0_addr);
        };
        decls.push_back(d);
    }

    // ── GDN buffers. A forward runs exactly one mode: decode resolves below 64 rows;
    //    adapter-padded prefill resolves to a multiple of 64. Declare only the active
    //    set so an unused mode cannot inflate the planner's SPM peak. ──
    if (has_gdn_) {
        const int64_t H = gdn_nvh_, Dk = gdn_dk_, Dv = gdn_dv_;
        const int64_t conv_dim = gdn_conv_dim_, Kc = gdn_kc_, hidden = hidden_size();
        const int     nc = NUM_CORES;
        const int64_t Hc = H / nc, lconv = conv_dim / nc, lval = (H * Dv) / nc;
        const int64_t nkh = (conv_dim - H * Dv) / (2 * Dk), lkey = (nkh * Dk) / nc;
        const int64_t n_bg = ((Hc + 15) / 16) * 16, hist = Kc - 1;
        const int64_t CS = std::max<int64_t>(64, ctx.chunk_size), N = CS / 64;
        const int64_t guarded_cs = CS + std::min(CS - 1, kGdnPrefillPaddingCap);
        auto A = [](int64_t bytes) -> int64_t { return Align(bytes, 256); };
        auto B = [&](const char* n, int64_t elems) -> BufferDecl {
            return {n, A(elems * DWIDTH), 1 + mixer_shift, 6 + mixer_shift,
                    StorageClass::Temp, 0, nullptr};
        };
        // BP: phase-tagged LayerWide Temp. This model is SEQUENTIAL, not KV_FIRST;
        // the phase windows therefore share the layer-loop timeline with attention/MLP.
        auto BP = [&](const char* n, int64_t elems, int p0, int p1) -> BufferDecl {
            return {n, A(elems * DWIDTH), p0 + mixer_shift, p1 + mixer_shift,
                    StorageClass::Temp, 0, nullptr};
        };
        // Setup/state buffers are shared by both GDN modes.
        decls.insert(decls.end(), {
            B("gdn_normw", Dv), B("gdn_zero", Dk * Dv),
            B("gdn_Al", 8), B("gdn_dt", 8),
            B("gdn_state", Hc * Dk * Dv), B("gdn_cs", Kc * lconv),
        });
        // ── GDN DECODE (mixer) buffers — 8-core, Hc heads/core ──
        if (ctx.chunk_size < 64) {
            decls.insert(decls.end(), {
                B("gdn_q", lkey), B("gdn_k", lkey), B("gdn_v", lval),       // per-path proj/conv input
                B("gdn_qa", lkey), B("gdn_ka", lkey), B("gdn_va", lval),    // per-path post-conv (silu)
                B("gdn_q_rep", Hc * Dk), B("gdn_k_rep", Hc * Dk),  // GQA-tiled q/k (Hc heads)
                B("gdn_z", lval), B("gdn_a", n_bg), B("gdn_b", n_bg),
                B("gdn_p", Hc * Dk * Dv), B("gdn_delta", Hc * Dv),
                B("gdn_gexp", Hc), B("gdn_beta", Hc), B("gdn_gs", Hc),
                B("gdn_out", Hc * Dv), B("gdn_gated", lval), B("gdn_m", hidden),
            });
        }
        // ── GDN PREFILL (chunk) buffers — phase-tagged for lifecycle aliasing. Phases:
        //   1 proj | 2 conv+prep+tile | 3 transpose | 4 M-gen | 5 recurrent | 6 tail.
        //   WITHOUT phases the L=256 set sums ~10MB and OOMs; WITH them peak ~3.7MB. The
        //   build_gdn prefill branch MUST NOT read a buffer after its phase_end. ──
        if (ctx.chunk_size >= 64 &&
            qwen35_lang_source::fusion_enabled(action_mode_)) {
            // These are allocation conflict intervals for whole launches,
            // not internal device phases. Every GDR input and output overlaps
            // phase 3: one head's owner may consume z/write output while the
            // other head is still preparing chunks. Only completed conv pads
            // and the subsequent output projection can alias GDR scratch.
            if (wide_prefill) {
                // Keep the small carry beside the other long-lived setup
                // buffers. A conservative earlier start avoids placing it
                // above the short-lived conv/query matrices, where it would
                // split the free range needed by the large output projection.
                decls.push_back(BP("gdn_c_fused_cs", Kc * lconv, 1, 6));
            }
            decls.insert(decls.end(), {
                BP("gdn_c_z", CS * lval, 1, 3),
                BP("gdn_c_b", CS * n_bg, 1, 3), BP("gdn_c_a", CS * n_bg, 1, 3),
                BP("gdn_c_q_pad", (hist + CS) * lkey, 1, 2),
                BP("gdn_c_k_pad", (hist + CS) * lkey, 1, 2),
                BP("gdn_c_v_pad", (hist + CS) * lval, 1, 2),
                BP("gdn_c_query", CS * lkey, 2, 3), BP("gdn_c_key", CS * lkey, 2, 3),
                BP("gdn_c_value", CS * lval, 2, 3),
            });
            if (!wide_prefill)
                decls.push_back(BP("gdn_c_fused_cs", Kc * lconv, 2, 6));
            decls.insert(decls.end(), {
                // L3: only the exact larger buckets can fit the whole SDK
                // scratch in the input stream, dead between projections and
                // the GDN output reduction. This never aliases GDR operands.
                (ces_wide_prefill && qwen35_lang_source::fusion_scratch_bytes(wall_max_prefix_rows()) <= static_cast<uint64_t>(res))
                    ? BufferDecl{"gdn_c_fused_scratch", 0, 3 + mixer_shift, 5 + mixer_shift,
                                 StorageClass::Temp, 0, "input_norm"}
                    : BP("gdn_c_fused_scratch",
                         qwen35_lang_source::fusion_scratch_bytes(wall_max_prefix_rows()) / DWIDTH, 3, 5),
                BP("gdn_c_gated", CS * lval, 3, 6),
                BP("gdn_c_m", CS * hidden, 6, 6),
            });
            if (get_debug_export()) decls.insert(decls.end(), {
                BP("gdn_c_out_tok", CS * lval, 3, 6),
                BP("gdn_c_fused_norm", CS * lval, 3, 6),
            });
        } else if (ctx.chunk_size >= 64) decls.insert(decls.end(), {
            // ---- phase 1: proj ----  (z spans to the tail; h_in stays in residual1;
            // input_layernorm is at the layer level, reading shared "input_norm".)
            BP("gdn_c_z",      CS * lval,   1, 6),
            BP("gdn_c_b",      CS * n_bg,   1, 3), BP("gdn_c_a", CS * n_bg, 1, 3),
            // ---- phase 2: per-path conv-prefill (pad = [hist+L, l*]) + silu ----
            BP("gdn_c_q_pad", (hist + CS) * lkey, 1, 2), BP("gdn_c_k_pad", (hist + CS) * lkey, 1, 2),
            BP("gdn_c_v_pad", (hist + CS) * lval, 1, 2),
            // conv carry (cso) is written straight into the LayerWide gdn_cs at path offsets — no
            // separate gdn_c_*_cso buffers (shared with decode; tail scatters gdn_cs → cache).
            BP("gdn_c_q_halo", 8 * hist * lkey, 2, 2), BP("gdn_c_k_halo", 8 * hist * lkey, 2, 2),
            BP("gdn_c_v_halo", 8 * hist * lval, 2, 2),
            BP("gdn_c_query", guarded_cs * lkey, 2, 4), BP("gdn_c_key", guarded_cs * lkey, 2, 4),
            BP("gdn_c_value", guarded_cs * lval, 2, 4),
            // ---- phase 3: prep (beta/g [L,vg_c=Hc]) + GQA tile ----
            BP("gdn_c_beta",  guarded_cs * Hc,  3, 4), BP("gdn_c_g", guarded_cs * Hc, 3, 4),
            BP("gdn_c_q_rep", guarded_cs * Hc * Dk, 3, 4), BP("gdn_c_k_rep", guarded_cs * Hc * Dk, 3, 4),
            // ---- phase 3: token->N-major transpose [N,Hc,C,*] (== [Hc*CS,*] total) ----
            BP("gdn_c_q_h",    Hc * CS * Dk, 3, 5), BP("gdn_c_k_h", Hc * CS * Dk, 3, 5),
            BP("gdn_c_v_h",    Hc * CS * Dv, 3, 4),
            BP("gdn_c_beta_h", Hc * CS, 3, 4), BP("gdn_c_g_h", Hc * CS, 3, 4),
            // ---- phase 4: M-gen [N,Hc,C,*] ----
            BP("gdn_c_kbeta",  Hc * CS * Dk, 4, 4), BP("gdn_c_vbeta", Hc * CS * Dv, 4, 4),
            BP("gdn_c_gcumsum", Hc * CS,        4, 5),
            BP("gdn_c_decay",   Hc * N * 64 * 64, 4, 5),
            BP("gdn_c_attn",    Hc * N * 64 * 64, 4, 4),
            BP("gdn_c_vnew",    Hc * CS * Dv,   4, 5),
            BP("gdn_c_kcd",     Hc * CS * Dk,   4, 5),
            BP("gdn_c_gexp",    Hc * CS,        4, 5),
            // host-preloaded constant masks: tril (i>=j) + strict-lower (i>j). DMA'd in the
            // phase-1 SETUP (build_gdn ~L385), but READ in phase 4 (decay/M tril-muls). Scope MUST
            // span [1,4] — with a phase-4-only [4,4] scope the allocator lets phases 2-3 reuse this
            // SPM region, clobbering the mask before phase 4 reads it (tril becomes ~±4 garbage →
            // decay·tril = ±691 instead of the 0/1-masked diff). The M *= -1 and q *= qk_scale are
            // separate binary_scalar ops.
            BP("gdn_c_tril",   64 * 64, 1, 4), BP("gdn_c_strict", 64 * 64, 1, 4),
            // cumsum ABI: min(64,C)*17*16 halfs, independent of batch Hc*N.
            BP("gdn_c_ws",     64 * 17 * 16, 4, 4),
            // ---- phase 5: recurrent per-chunk scratch [Hc,C,*] ----
            // q/k/v/kcd/decay/g/gexp/out use offset views into phase-4 storage.
            BP("gdn_c_attnc", Hc * 64 * 64, 5, 5),
            BP("gdn_c_recout", Hc * 64 * Dv, 5, 5),
            BP("gdn_c_recstate", Hc * Dk * Dv, 5, 5), BP("gdn_c_glast", Hc, 5, 5),
            BP("gdn_c_coreout", Hc * CS * Dv, 5, 6),
            // ---- phase 6: tail ----
            BP("gdn_c_out_tok", CS * Hc * Dv, 6, 6),
            BP("gdn_c_gated",   CS * lval,    6, 6),
            BP("gdn_c_m",       CS * hidden,  6, 6),
        });
    }
    if (wall_lang_fp8_w8a8_ && !action_mode_ && cs >= 64) {
        // Declared after all existing buffers so first-fit preserves every FP16
        // offset without fragmentation; row-parallel sites (O, GDN O, Down)
        // alias dead input_norm / residual1 regions for zero peak increase.
        const int64_t fp8_sa = A(cs * 16 * DWIDTH);
        decls.push_back({"fp8_qkv_q",     A(cs * h), 2, 2, StorageClass::Temp, 0, nullptr});
        decls.push_back({"fp8_qkv_sa",    fp8_sa,    2, 2, StorageClass::Temp, 0, nullptr});
        decls.push_back({"fp8_gateup_q",  A(cs * h), mlp_begin, mlp_begin, StorageClass::Temp, 0, nullptr});
        decls.push_back({"fp8_gateup_sa", fp8_sa,    mlp_begin, mlp_begin, StorageClass::Temp, 0, nullptr});
        if (has_gdn_) {
            decls.push_back({"fp8_zba_q",  A(cs * h), 1 + mixer_shift, 1 + mixer_shift, StorageClass::Temp, 0, nullptr});
            decls.push_back({"fp8_zba_sa", fp8_sa,    1 + mixer_shift, 1 + mixer_shift, StorageClass::Temp, 0, nullptr});
        }
    }
    return decls;
}


int64_t Qwen3_5Model::subclass_layout_hash() const {
    // Action I/O changes declarations independently of the shared model shape.
    const int64_t io_hash = action_input_w_.defined()
        ? (action_dim_pad_ << 16) ^ (action_len_ << 2) ^ int64_t(wall_action_mode_) ^ 2
        : int64_t(wall_action_mode_);
    int64_t hash =
        io_hash ^ (action_prefix_mask_.defined() ? (int64_t(1) << 40) : 0);
    if (wall_v1010_profile_) hash = detail::layout_mix(hash, 0x43455310);
    if (wall_cache_only_ && !action_mode_) {
        hash = detail::layout_mix(hash, 0x57434f01);
        hash = detail::layout_mix(hash, get_debug_export());
    }
    if (!action_mode_ && !get_debug_export() &&
        qwen35_lang_source::all_reduce_rmsnorm_env_enabled()) {
        hash = detail::layout_mix(hash, 0x41524e4d);
    }
    if (wall_action_rtc_enabled_) hash = detail::layout_mix(hash, 0x52544301);
    // The fused Action programs use a packed q/k/v/gate plane block, packed
    // QK norm weights and an X scratch buffer.
    if (wall_action_fusion_) hash = detail::layout_mix(hash, 0x41465553);
    // MXINT8 swaps the GEMM weights for INT8 tiles plus E8M0 scale bytes
    // (the activations stay FP16 in W8A16).
    if (wall_action_mxint8_) hash = detail::layout_mix(hash, 0x4d584638);
    if (wall_action_w_spm_) {
        hash = detail::layout_mix(hash, 0x5753504d);
        for (int64_t i = 0; i < num_layers(); ++i)
            if (action_w_stage_[i].staged)
                hash = detail::layout_mix(hash, i + 1);
    }
    if (wall_lang_fp8_w8a8_) hash = detail::layout_mix(hash, 0x4c465038);
    if (wall_action_mode_ && action_residual_scale_ != 4.0)
        hash = detail::layout_mix(hash, static_cast<int64_t>(action_residual_scale_));
    // Diagnostics add fixed-target DMAs to the Graph. Toggling the global
    // debug switch must never reuse the ordinary Action Graph/layout identity.
    if (wall_action_mode_ && get_debug_export())
        hash = detail::layout_mix(hash, 0x41444247);
    // Source selection changes the base Graph program and, for RoPE/resident
    // attention, its allocation layout. Action owns no language source route,
    // so preserve its established layout identity byte-for-byte.
    if (!action_mode_ && rpu_source_ops::configuration().lang) {
        hash = detail::layout_mix(
            hash,
            static_cast<int64_t>(
                rpu_source_ops::configuration().lang_ops.mask));
        if (rpu_source_ops::lang_fusion_enabled()) {
            hash = detail::layout_mix(hash, 0x47445203);
            hash = detail::layout_mix(hash, get_debug_export());
        }
    }
    return hash;
}

ModelStaticConfig Qwen3_5Model::static_config() {
    ModelStaticConfig cfg;
    cfg.num_layers = num_layers();
    cfg.cross_layer_batch_size = num_layers();   // single group (mirror Qwen3)
    // Source convolution consumes the logical row count and derives balanced
    // halo offsets from it. Those kernel registers must be rebound when two
    // logical lengths share one physical prefix bucket. Re-walking a retained
    // graph updates mutable kernel parameters without changing its topology or
    // cache identity.
    bool source_conv_requires_rebind = false;
#ifdef RPU_HAS_SOURCE_LANG
    source_conv_requires_rebind = qwen35_lang_source::selected(
        rpu_source_ops::LangOp::Conv, action_mode_);
#endif
    cfg.fast_replay_skip_layer_loop =
        fast_replay_active_ && !source_conv_requires_rebind;
    if (wall_cache_only_ && !action_mode_ && !get_debug_export()) {
        cfg.skip_hidden_in_flush = true;
        cfg.skip_output_flush = true;
    }
    if (action_step_active_) {
        cfg.pre_layers_fn = reinterpret_cast<void (FusedModelBase::*)()>(
            &Qwen3_5Model::emit_action_input_projection);
        cfg.post_layers_fn = reinterpret_cast<void (FusedModelBase::*)()>(
            &Qwen3_5Model::emit_action_output_projection);
        cfg.body_iterations = action_loop_active_ ? action_num_steps_ : 1;
    }
    return cfg;
}

ModelDynamicConfig Qwen3_5Model::dynamic_config(const ChunkPlan& /*plan*/) {
    ModelDynamicConfig cfg;
    cfg.chunk_mode     = ChunkMode::SEQUENTIAL;
    cfg.inter_layer_io = InterLayerIO::AUTO;
    return cfg;
}

bool Qwen3_5Model::subclass_chunk_size_valid(int64_t cs, int64_t seq_len,
                                             int64_t position) const {
    if (action_mode_) {
        // G0.5 action attention is bidirectional and unpadded. It must run as
        // one whole suffix chunk so every query sees every action key. Validate
        // both sparse layer families: shared VLM prefix and action-only.
        return cs >= seq_len
            && sdpa_is_valid_chunk_size(
                make_sdpa_config(action_sdpa_mask_type()), cs, seq_len, position)
            && sdpa_is_valid_chunk_size(
                make_sdpa_config(action_sdpa_mask_type()), cs, seq_len, /*position=*/0);
    }
    if (!sdpa_is_valid_chunk_size(make_sdpa_config(), cs, seq_len, position))
        return false;
    // Decode uses the recurrent single-token path and does not have the 64-row
    // chunk constraint. Prefill consists of C=64 GDN sub-chunks.
    if (seq_len <= 1 || !has_gdn_) return true;
    if (cs % 64 != 0 && !(wall_v1010_profile_ && cs == 464 && qwen35_lang_source::fusion_enabled(false))) return false;

    // Enforce the certified envelope per candidate. Unlike CausalDecoderModel this
    // class already closed the explicit-override route below (the cap check was
    // always in the VALIDITY hook, not the cap hook), so the envelope only has to
    // join it here. The deny-by-default half lives in subclass_chunk_size_cap.
    if (!chunk_within_envelope(cs)) return false;

    // Optional cold per-handle cap. The planner still chooses a fitting valid
    // value; this is not an exact chunk-size override.
    return chunk_size_cap_ <= 0 || cs <= chunk_size_cap_;
}

// The auto scan is bounded by the validity predicate above. This hook adds a
// once-per-resolve declaration gate before SPM allocation on both planner entry
// points, including the explicit-override route.
int64_t Qwen3_5Model::subclass_chunk_size_cap(int64_t seq_len,
                                              int64_t position) const {
    // G0.5 action mode is a fixed all-full-attention expert, not a Qwen3.5
    // text-prefill profile. Its action-length override is checked separately.
    if (action_mode_) return 0;
    const int64_t envelope_chunk =
        enforce_chunk_envelope(seq_len, position, "Qwen3_5Model");
    if (chunk_size_cap_ <= 0) return envelope_chunk;
    if (envelope_chunk <= 0) return chunk_size_cap_;
    return std::min(chunk_size_cap_, envelope_chunk);
}

void Qwen3_5Model::set_wall_action_prefix_bucket(int64_t prefix_len, int64_t bucket_len) {
    TORCH_CHECK(wall_action_mode_ && action_input_w_.defined() && (action_len_ == 16 || action_len_ == 32),
                "Wall Action bucketing requires the installed FP16 I/O profile");
    const bool m464_bucket = wall_v1010_profile_ &&
        prefix_len > 448 && prefix_len <= 464 && bucket_len == 464;
    TORCH_CHECK(prefix_len >= 1 && prefix_len <= wall_max_prefix_rows()
                && (bucket_len == ((prefix_len + 63) / 64) * 64 || m464_bucket),
                "Wall Action requires a prefix within its cold cap and its admitted bucket");
    if (action_prefix_mask_.defined() &&
        last_action_mask_prefix_ == prefix_len &&
        last_action_mask_bucket_ == bucket_len &&
        last_action_mask_delay_ == 0) {
        wall_action_rtc_delay_ = 0;
        return;
    }
    // [real prefix | masked gap | action]. RoPE stays logical, independently
    // refreshed by set_prefill_rope; this changes only physical KV placement.
    auto host_mask = at::zeros({action_len_, bucket_len + action_len_},
                              at::TensorOptions().dtype(at::kHalf).device(at::kCPU));
    host_mask.narrow(1, prefix_len, bucket_len - prefix_len)
        .fill_(-std::numeric_limits<float>::infinity());
    const bool first = !action_prefix_mask_.defined();
    action_prefix_mask_ = sdpa_prepare_mask(
        host_mask, false, action_len_, bucket_len + action_len_,
        sdpa_stable_mask_cache()).ddr_tensor;
    wall_action_rtc_delay_ = 0;
    last_action_mask_prefix_ = prefix_len;
    last_action_mask_bucket_ = bucket_len;
    last_action_mask_delay_ = 0;
    // Subsequent setters refresh a stable slot without invalidating allocation
    // or any cached Graph, including when returning to an older bucket.
    if (first) invalidate_model_state();
}

void Qwen3_5Model::set_wall_v1010() {
#if defined(RPU_HAS_SOURCE_LANG) && defined(RPU_HAS_SOURCE_ACTION) && defined(RPU_HAS_SOURCE_LANG_DYNAMIC_SCRATCH)
    TORCH_CHECK(rpu_ops::abi::version == 11 && rpu_ops::library_abi_version() == 11,
                "Wall CES v1010 requires matching rpu_ops ABI 11 headers/library");
#else
    TORCH_CHECK(false, "Wall CES v1010 requires source Language and Action SDK capabilities");
#endif
    TORCH_CHECK(get_last_resolved_chunk_size() == 0,
                "Wall CES v1010 must be fixed before the first native forward");
    if (action_mode_) {
        TORCH_CHECK(wall_action_mode_ && action_len_ == 16 && hidden_size() == 1024
                    && action_input_w_.defined() && action_residual_scale_ == 256.0,
                    "Wall CES Action envelope requires installed H16/S256 I/O");
    } else {
        TORCH_CHECK(num_layers() == 24 && hidden_size() == 2048
                    && intermediate_size() == 6144 && num_q_heads() == 8
                    && num_kv_heads() == 8 && head_dim() == 256 && has_gdn_
                    && source_lang_weights_set_ && qwen35_lang_source::fusion_enabled(false),
                    "Wall CES Language envelope requires exact source H2048 profile and cold conv/GDR fusion");
    }
    if (wall_v1010_profile_) return;
    wall_v1010_profile_ = true;
    invalidate_model_state();
}

bool Qwen3_5Model::skip_last_layer_tail(int layer_idx) const {
    return wall_cache_only_ && !action_mode_ && !get_debug_export()
        && layer_idx == num_layers() - 1
        && layer_idx >= 0
        && static_cast<size_t>(layer_idx) < layer_is_full_.size()
        && layer_is_full_[layer_idx];
}

bool Qwen3_5Model::can_fuse_lang_ar_norm(int64_t seq_len) const {
    return !action_mode_ && !get_debug_export() &&
           qwen35_lang_source::all_reduce_rmsnorm_selected(
               seq_len, hidden_size(), eps_, action_mode_);
}

bool Qwen3_5Model::can_fuse_lang_ar_norm_fp8(int64_t seq_len) const {
    return wall_lang_fp8_w8a8_ && !action_mode_ && !get_debug_export() &&
           can_fuse_lang_ar_norm(seq_len) &&
           seq_len >= 64 && seq_len <= 512 && (seq_len % 16) == 0 &&
           qwen35_lang_packed_source::selected(rpu_source_ops::LangOp::Qkv) &&
           qwen35_lang_packed_source::selected(rpu_source_ops::LangOp::QkvZba) &&
           qwen35_lang_packed_source::selected(rpu_source_ops::LangOp::GateUp) &&
           qwen35_lang_packed_source::fp8_ar_rmsnorm_available();
}

void Qwen3_5Model::set_wall_cache_only(bool enabled) {
    TORCH_CHECK(!action_mode_,
                "Wall cache-only pruning applies only to the base language prefill model");
    if (wall_cache_only_ == enabled) return;
    wall_cache_only_ = enabled;
    invalidate_model_state();
}

void Qwen3_5Model::enable_wall_action_rtc() {
    TORCH_CHECK(wall_action_mode_ && action_input_w_.defined()
                && (action_len_ == 16 || action_len_ == 32) && action_dim_pad_ == 64,
                "Wall RTC requires the installed H16/H32 FP16 I/O profile");
    TORCH_CHECK(get_last_resolved_chunk_size() == 0,
                "Wall RTC must be enabled before the first Action forward");
    TORCH_CHECK((!wall_action_fusion_
                 || qwen35_action_source::fusion_rtc_available(action_len_))
                && !wall_action_prereduce_residual_gate_enabled(),
                "Wall RTC requires cold RPU_QWEN35_WALL_PREREDUCE_RESIDUAL_GATE=0 "
                "and, with Action fusion, H16 and an rpu_ops SDK with the fused "
                "RTC program (else cold RPU_QWEN35_ACTION_FUSION=0)");
    if (wall_action_rtc_enabled_) return;
    // Only host allocation/copy: no device program is added for zeroing.
    wall_action_rtc_zero_ = at::zeros(
        {1, action_len_, action_dim_pad_},
        at::TensorOptions().dtype(at::kHalf).device(at::kCPU))
        .to(action_input_w_.device());
    rpu_ddr_flush_force(wall_action_rtc_zero_.data_ptr<c10::Half>());
    wall_action_rtc_enabled_ = true;
    invalidate_model_state();
}

void Qwen3_5Model::set_wall_action_rtc_context(
    int64_t prefix_len, int64_t bucket_len, int64_t delay) {
    TORCH_CHECK(wall_action_rtc_enabled_ && delay >= 0 && delay <= 8,
                "Wall RTC requires cold admission and training delay in [0,8]");
    if (delay == 0) {
        set_wall_action_prefix_bucket(prefix_len, bucket_len);
        return;
    }
    TORCH_CHECK(wall_action_mode_ && action_input_w_.defined() && (action_len_ == 16 || action_len_ == 32),
                "Wall Action bucketing requires the installed FP16 I/O profile");
    const bool m464_bucket = wall_v1010_profile_ &&
        prefix_len > 448 && prefix_len <= 464 && bucket_len == 464;
    TORCH_CHECK(prefix_len >= 1 && prefix_len <= wall_max_prefix_rows()
                && (bucket_len == ((prefix_len + 63) / 64) * 64 || m464_bucket),
                "Wall Action requires a prefix within its cold cap and its admitted bucket");
    if (action_prefix_mask_.defined() &&
        last_action_mask_prefix_ == prefix_len &&
        last_action_mask_bucket_ == bucket_len &&
        last_action_mask_delay_ == delay) {
        wall_action_rtc_delay_ = delay;
        return;
    }
    auto host_mask = at::zeros({action_len_, bucket_len + action_len_},
                              at::TensorOptions().dtype(at::kHalf).device(at::kCPU));
    host_mask.narrow(1, prefix_len, bucket_len - prefix_len)
        .fill_(-std::numeric_limits<float>::infinity());
    // Clean action-prefix queries may see the VLM and other clean action
    // tokens, but cannot observe the still-denoising action suffix.
    host_mask.narrow(0, 0, delay)
        .narrow(1, bucket_len + delay, action_len_ - delay)
        .fill_(-std::numeric_limits<float>::infinity());
    const bool first = !action_prefix_mask_.defined();
    action_prefix_mask_ = sdpa_prepare_mask(
        host_mask, false, action_len_, bucket_len + action_len_,
        sdpa_stable_mask_cache()).ddr_tensor;
    wall_action_rtc_delay_ = delay;
    last_action_mask_prefix_ = prefix_len;
    last_action_mask_bucket_ = bucket_len;
    last_action_mask_delay_ = delay;
    if (first) invalidate_model_state();
}

// Per-forward prefill M-RoPE tables. Generic Qwen3.5 uses a fresh oneshot graph;
// fixed-profile retained graphs rely on same-shape copy_ preserving this address.
void Qwen3_5Model::set_prefill_rope(const at::Tensor& cos, const at::Tensor& sin) {
    TORCH_CHECK(cos.defined() && sin.defined() && cos.dim() == 2 && sin.dim() == 2,
                "set_prefill_rope: cos/sin must be 2D [N, rotary_dim/2]");
    TORCH_CHECK(cos.scalar_type() == at::kHalf && sin.scalar_type() == at::kHalf,
                "set_prefill_rope: cos/sin must be FP16");
    TORCH_CHECK(cos.device().type() == at::kPrivateUse1
                && sin.device().type() == at::kPrivateUse1,
                "set_prefill_rope: cos/sin must be on RPU device");
    TORCH_CHECK(cos.sizes() == sin.sizes(),
                "set_prefill_rope: cos/sin shapes must match");
    TORCH_CHECK(cos.is_contiguous() && sin.is_contiguous(),
                "set_prefill_rope: cos/sin must be contiguous");
    // Same flush/memcpy/flush as the contiguous RPU->RPU copy, without its
    // deferred-batch wait: these tables are host-built (never a Graph output)
    // and the destination belongs to this model, so a refresh may overlap a
    // deferred batch of another model (Vision before Prefill, Prefill before
    // Action). The caller must not refresh a model whose own Graph is in flight.
    const auto refresh = [](const at::Tensor& dst, const at::Tensor& src) {
        TORCH_CHECK(dst.is_contiguous() && dst.nbytes() == src.nbytes(),
                    "set_prefill_rope: table refresh shape drift");
        if (dst.data_ptr() == src.data_ptr()) return;
        rpu_ddr_flush_force_sized(src.data_ptr(), src.nbytes());
        std::memcpy(dst.data_ptr(), src.data_ptr(), src.nbytes());
        rpu_ddr_flush_force_sized(dst.data_ptr(), dst.nbytes());
    };
    // Source RoPE uses fixed-address Graph DMAs. Keep one maximum Wall table
    // allocation and refresh only the active physical bucket so all retained
    // M64..M384 Graph signatures observe the same DDR owners and addresses.
    // The unused suffix is never included in the DMA or ABI table_rows.
    if (!action_mode_ &&
        qwen35_lang_attention_source::selected(
            rpu_source_ops::LangOp::Rope, action_mode_) &&
        cos.size(0) >= 64 && cos.size(0) <= wall_max_prefix_rows() &&
        is_admitted_prefill_bucket(cos.size(0)) && cos.size(1) == 32) {
        const int64_t kMaxRows = wall_max_prefix_rows();
        constexpr int64_t kTableCols = 32;
        if (!prefill_cos_.defined() || prefill_cos_.dim() != 2 ||
            prefill_cos_.size(0) != kMaxRows ||
            prefill_cos_.size(1) != kTableCols) {
            prefill_cos_ = keep_256b_aligned_rpu_copy(
                at::zeros({kMaxRows, kTableCols}, cos.options()),
                "set_prefill_rope: stable source cos");
            prefill_sin_ = keep_256b_aligned_rpu_copy(
                at::zeros({kMaxRows, kTableCols}, sin.options()),
                "set_prefill_rope: stable source sin");
        }
        const uint32_t cver = cos.is_inference() ? 0 : cos._version();
        const uint32_t sver = sin.is_inference() ? 0 : sin._version();
        if (cos.data_ptr() == last_rope_cos_ptr_ &&
            sin.data_ptr() == last_rope_sin_ptr_ &&
            cos.size(0) == last_rope_rows_ &&
            cver == last_rope_cos_ver_ &&
            sver == last_rope_sin_ver_) {
            return;
        }
        refresh(prefill_cos_.narrow(0, 0, cos.size(0)), cos);
        refresh(prefill_sin_.narrow(0, 0, sin.size(0)), sin);
        last_rope_cos_ptr_ = cos.data_ptr();
        last_rope_sin_ptr_ = sin.data_ptr();
        last_rope_rows_ = cos.size(0);
        last_rope_cos_ver_ = cver;
        last_rope_sin_ver_ = sver;
        return;
    }
    if (prefill_cos_.defined() && prefill_cos_.sizes() == cos.sizes()) {
        // Retain the DDR addresses baked into an existing action GraphCache
        // entry. Text prefill also benefits from reusing the aligned backing.
        const uint32_t cver = cos.is_inference() ? 0 : cos._version();
        const uint32_t sver = sin.is_inference() ? 0 : sin._version();
        if (cos.data_ptr() == last_rope_cos_ptr_ &&
            sin.data_ptr() == last_rope_sin_ptr_ &&
            cos.size(0) == last_rope_rows_ &&
            cver == last_rope_cos_ver_ &&
            sver == last_rope_sin_ver_) {
            return;
        }
        refresh(prefill_cos_, cos);
        refresh(prefill_sin_, sin);
        last_rope_cos_ptr_ = cos.data_ptr();
        last_rope_sin_ptr_ = sin.data_ptr();
        last_rope_rows_ = cos.size(0);
        last_rope_cos_ver_ = cver;
        last_rope_sin_ver_ = sver;
        return;
    }
    // Always own a private backing copy so later in-place refresh() calls
    // never overwrite a caller's cached RoPE table (e.g. action_rope_tables).
    prefill_cos_ = keep_256b_aligned_rpu_copy(cos.clone(), "set_prefill_rope: cos");
    prefill_sin_ = keep_256b_aligned_rpu_copy(sin.clone(), "set_prefill_rope: sin");
    last_rope_cos_ptr_ = cos.data_ptr();
    last_rope_sin_ptr_ = sin.data_ptr();
    last_rope_rows_ = cos.size(0);
    last_rope_cos_ver_ = cos.is_inference() ? 0 : cos._version();
    last_rope_sin_ver_ = sin.is_inference() ? 0 : sin._version();
}

// ═══════════════════════════ SETUP (weights) ═══════════════════════════════

void Qwen3_5Model::require_source_lang_prefill_profile(
    const char* operation, int64_t rows, bool require_gdn) const {
    TORCH_CHECK(!action_mode_ && rows >= 64 && rows <= wall_max_prefix_rows() && is_admitted_prefill_bucket(rows),
                operation,
                " base prefill physical bucket exceeds its cold profile cap");
    TORCH_CHECK(num_layers() == 24 && hidden_size() == 2048
                    && intermediate_size() == 6144
                    && num_q_heads() == 8 && num_kv_heads() == 8
                    && head_dim() == 256 && attn_tp() == 8,
                operation,
                " supports only Wall Qwen3.5 base TP8 H2048/I6144, "
                "Q8/effective-KV8/D256");
    TORCH_CHECK(layer_is_full_.size() == 24,
                operation, " requires 24 layer-type entries");
    for (int64_t i = 0; i < 24; ++i) {
        const bool expected_full = ((i + 1) % 4) == 0;
        TORCH_CHECK(static_cast<bool>(layer_is_full_[i]) == expected_full,
                    operation, " requires full attention at layers "
                    "3,7,11,15,19,23; mismatch at layer ", i);
    }
    if (require_gdn) {
        TORCH_CHECK(has_gdn_ && gdn_nvh_ == 16 && gdn_dk_ == 128
                        && gdn_dv_ == 128 && gdn_conv_dim_ == 6144
                        && gdn_kc_ == 4,
                    operation,
                    " requires Wall GDN H16/Dk128/Dv128/conv6144/K4");
    }
}

void Qwen3_5Model::set_action_fusion_weights(at::TensorList qkvg_list) {
    TORCH_CHECK(num_layers() > 0,
                "Qwen3.5 action fusion weights require set_weights first");
    TORCH_CHECK(static_cast<int64_t>(qkvg_list.size()) == num_layers(),
                "Qwen3.5 action fusion weights must list every layer");
    std::vector<at::Tensor> packed(num_layers());
    for (int64_t i = 0; i < num_layers(); ++i) {
        const auto& qkvg = qkvg_list[i];
        if (!layer_is_full_[i] || !qkvg.defined() || qkvg.numel() == 0) continue;
        const auto& lw = layer_weights_[i];
        TORCH_CHECK(qkvg.device().type() == at::kPrivateUse1
                        && qkvg.scalar_type() == at::kHalf && qkvg.is_contiguous(),
                    "packed q/k/v/gate weight ", i,
                    " must be a contiguous FP16 RPU tensor");
        const int64_t plane = lw.q_w.numel();
        TORCH_CHECK(plane > 0 && qkvg.numel() == 4 * plane
                        && lw.k_w.numel() == plane && lw.v_w.numel() == plane
                        && lw.attn_gate_w.numel() == plane,
                    "packed q/k/v/gate weight ", i, " must hold four equal planes");
        // One storage, no second transform: the unfused path reads the same
        // bytes through q_w, k_w, v_w and attn_gate_w.
        c10::Half* base = qkvg.data_ptr<c10::Half>();
        TORCH_CHECK(lw.q_w.data_ptr<c10::Half>() == base
                        && lw.k_w.data_ptr<c10::Half>() == base + plane
                        && lw.v_w.data_ptr<c10::Half>() == base + 2 * plane
                        && lw.attn_gate_w.data_ptr<c10::Half>() == base + 3 * plane,
                    "packed q/k/v/gate weight ", i, " must be the storage viewed "
                    "by q_w, k_w, v_w and attn_gate_w, in that order");
        TORCH_CHECK((RpuGetDevAddr(base) & 0xFF) == 0,
                    "packed q/k/v/gate weight ", i,
                    " requires a 256-byte aligned DDR address");
        packed[i] = qkvg;
    }
    action_qkvg_w_ = std::move(packed);
    invalidate_model_state();
}

std::vector<at::Tensor> Qwen3_5Model::quantize_action_mxint8_weights() {
    TORCH_CHECK(num_layers() > 0 && !layer_weights_.empty(),
                "Qwen3.5 Action MXINT8 quantization requires set_weights first");
    TORCH_CHECK(!wall_action_mode_ && action_mx_.empty(),
                "Qwen3.5 Action MXINT8 quantization must run once, before "
                "enable_wall_action_mode");
    TORCH_CHECK(qwen35_action_source::mxint8_available(),
                "Wall Action MXINT8 requires an rpu_ops SDK with "
                "rpu_ops/mxint8_abi.hpp and a rebuilt RhinoForge");
    // The MXINT8 programs are fixed to the Wall Action TP8 geometry.
    TORCH_CHECK(hidden_size() == 1024 && intermediate_size() == 2048 &&
                    num_q_heads() * head_dim() == 2048,
                "Qwen3.5 Action MXINT8 requires hidden 1024, intermediate 2048 "
                "and 2048 attention columns");
    TORCH_CHECK(static_cast<int64_t>(action_qkvg_w_.size()) == num_layers(),
                "Qwen3.5 Action MXINT8 requires packed q/k/v/gate weights "
                "(qwen3_5_set_action_fusion_weights) first");
    constexpr int64_t kWeight = 1024 * 2048, kScale = kWeight / 32;
    // 256-byte aligned uint8 DDR storage on the weights' device.
    auto bytes = [](const at::Tensor& like, int64_t count) {
        auto storage = at::empty({count + 256}, like.options().dtype(at::kByte));
        const uint64_t address = RpuGetDevAddr(storage.data_ptr());
        return storage.narrow(0, static_cast<int64_t>((256 - (address & 255)) & 255), count);
    };
    std::vector<ActionMxint8Weights> weights(num_layers());
    std::vector<at::Tensor> out;
    for (int64_t i = 0; i < num_layers(); ++i) {
        const auto& lw = layer_weights_[i];
        auto& w = weights[i];
        w.gate = bytes(lw.gate_w, kWeight); w.gate_scale = bytes(lw.gate_w, kScale);
        w.up = bytes(lw.up_w, kWeight); w.up_scale = bytes(lw.up_w, kScale);
        w.down = bytes(lw.down_w, kWeight); w.down_scale = bytes(lw.down_w, kScale);
        qwen35_action_source::quant_weight(lw.gate_w, w.gate, w.gate_scale, 16, true);
        qwen35_action_source::quant_weight(lw.up_w, w.up, w.up_scale, 16, true);
        qwen35_action_source::quant_weight(lw.down_w, w.down, w.down_scale, 32, false);
        // Attention weights only on the six certified full-attention layers;
        // identity layers carry zero-filled shell weights.
        const auto& qkvg = action_qkvg_w_[i];
        const bool full = std::find(std::begin(kWallActionFullLayers),
                                    std::end(kWallActionFullLayers), i)
            != std::end(kWallActionFullLayers);
        if (full) {
            TORCH_CHECK(qkvg.defined() && qkvg.numel() > 0,
                        "Qwen3.5 Action MXINT8 full-attention layer ", i,
                        " lacks packed q/k/v/gate weights");
            // The four packed planes are consecutive column weights.
            w.qkvg = bytes(qkvg, 4 * kWeight); w.qkvg_scale = bytes(qkvg, 4 * kScale);
            w.o = bytes(lw.o_w, kWeight); w.o_scale = bytes(lw.o_w, kScale);
            qwen35_action_source::quant_weight(qkvg, w.qkvg, w.qkvg_scale, 64, true);
            qwen35_action_source::quant_weight(lw.o_w, w.o, w.o_scale, 32, false);
        }
        const auto none = at::empty({0}, lw.gate_w.options().dtype(at::kByte));
        for (const auto* t : {&w.gate, &w.gate_scale, &w.up, &w.up_scale, &w.down,
                              &w.down_scale, &w.o, &w.o_scale, &w.qkvg, &w.qkvg_scale})
            out.push_back(t->defined() ? *t : none);
    }
    action_mx_ = std::move(weights);
    invalidate_model_state();
    return out;
}

void Qwen3_5Model::enable_wall_action_w_spm(at::IntArrayRef staged_layers) {
    TORCH_CHECK(wall_action_mxint8_,
                "Qwen3.5 Action W staging requires quantized MXINT8 Action "
                "weights (qwen3_5_quantize_action_mxint8_weights) and "
                "enable_wall_action_mode first");
    TORCH_CHECK(qwen35_action_source::mxint8_spm_available(),
                "Wall Action W staging requires an rpu_ops SDK with the _spm "
                "MXINT8 plans and a rebuilt RhinoForge");
    TORCH_CHECK(get_last_resolved_chunk_size() == 0,
                "Qwen3.5 Action W staging must be selected before the first "
                "forward");
    TORCH_CHECK(action_len_ == 16,
                "Wall Action W staging requires horizon 16 (the M16 _spm "
                "programs)");
    TORCH_CHECK(action_w_stage_.empty(),
                "Qwen3.5 Action W staging is selected once, deny by default");
    constexpr int64_t kColTiles = 256 * 1024;
    constexpr int64_t kColScales = 8 * 1024;
    constexpr int64_t kRowTiles = 256 * 1024;
    constexpr int64_t kRowScales = 8 * 1024;
    constexpr int64_t kQkvPack = 4 * (kColTiles + kColScales);
    constexpr int64_t kGuPack = 2 * (kColTiles + kColScales);
    constexpr int64_t kDownPack = kRowTiles + kRowScales;
    constexpr int64_t kOPack = kRowTiles + kRowScales;
    std::vector<ActionWStage> stage(num_layers());
    int64_t bytes = 0;
    for (const int64_t raw : staged_layers) {
        TORCH_CHECK(raw >= 0 && raw < num_layers(),
                    "Wall Action staged layer ", raw, " is out of range");
        TORCH_CHECK(!stage[raw].staged,
                    "Wall Action staged layer ", raw, " is selected twice");
        auto& w = stage[raw];
        w.staged = true;
        if (wall_action_full_mask_[raw]) {
            TORCH_CHECK(action_mx_[raw].qkvg.defined(),
                        "Wall Action full-attention layer ", raw,
                        " has no q/k/v/gate weights to stage");
            w.qkv = uint32_t(bytes);
            w.qkv_scale = w.qkv + 4 * kColTiles;
            bytes += kQkvPack;
        }
        w.gate = uint32_t(bytes);
        w.up = w.gate + kColTiles;
        w.gate_scale = w.up + kColTiles;
        w.up_scale = w.gate_scale + kColScales;
        bytes += kGuPack;
        w.down = uint32_t(bytes);
        w.down_scale = w.down + kRowTiles;
        bytes += kDownPack;
        if (wall_action_full_mask_[raw]) {
            w.o = uint32_t(bytes);
            w.o_scale = w.o + kRowTiles;
            bytes += kOPack;
        }
    }
    TORCH_CHECK(bytes <= 6 * 1024 * 1024,
                "Wall Action W staging of ", staged_layers.size(),
                " layers needs ", bytes, " bytes per core, over the 6 MiB "
                "staging ceiling of the 7.9 MiB per-core SPM budget");
    action_w_stage_ = std::move(stage);
    action_w_stage_bytes_ = bytes;
    action_w_stage_gen_ = 0;
    action_w_stage_base_ = 0;
    wall_action_w_spm_ = true;
    invalidate_model_state();
}

int64_t Qwen3_5Model::wall_action_w_spm_layer_count() const {
    int64_t n = 0;
    for (const auto& w : action_w_stage_) n += w.staged;
    return n;
}

void Qwen3_5Model::stage_action_w_spm() {
    if (action_w_stage_.empty()) return;
    const uint32_t base = addr(0, "action_mx_w");
    if (action_w_stage_gen_ == SPM_ALLOC.persistent_generation() &&
        action_w_stage_base_ == base)
        return;
    const uint32_t local_base = base - SPM_ALLOC.addr(0, 0);
    const auto t0 = std::chrono::steady_clock::now();
    for (int core = 0; core < NUM_CORES; ++core) {
        uint8_t* spm = static_cast<uint8_t*>(
            SPM_ALLOC.cpu_ptr(core, local_base));
        auto tiles = [&](const at::Tensor& t, int64_t tiles_, uint32_t rel,
                         const char* role) {
            TORCH_CHECK(t.defined() &&
                            static_cast<int64_t>(t.nbytes()) ==
                                8 * tiles_ * 512,
                        "Wall Action staged ", role, " tensor size mismatch");
            const uint8_t* src = t.data_ptr<uint8_t>();
            for (int64_t i = 0; i < tiles_; ++i)
                std::memcpy(spm + rel + i * 512, src + (i * 8 + core) * 512,
                            512);
        };
        auto col_scales = [&](const at::Tensor& s, int64_t nblocks,
                              uint32_t rel, const char* role) {
            TORCH_CHECK(s.defined() &&
                            static_cast<int64_t>(s.nbytes()) ==
                                8 * nblocks * 512,
                        "Wall Action staged ", role, " size mismatch");
            const uint8_t* src = s.data_ptr<uint8_t>();
            for (int64_t j = 0; j < nblocks; ++j)
                std::memcpy(spm + rel + j * 512, src + (j * 8 + core) * 512,
                            512);
        };
        auto row_scales = [&](const at::Tensor& s, int64_t pairs,
                              uint32_t rel, const char* role) {
            TORCH_CHECK(s.defined() &&
                            static_cast<int64_t>(s.nbytes()) ==
                                8 * pairs * 256,
                        "Wall Action staged ", role, " size mismatch");
            const uint8_t* src = s.data_ptr<uint8_t>();
            for (int64_t p = 0; p < pairs; ++p)
                std::memcpy(spm + rel + p * 256, src + (p * 8 + core) * 256,
                            256);
        };
        for (int64_t L = 0; L < num_layers(); ++L) {
            const auto& w = action_w_stage_[L];
            if (!w.staged) continue;
            const auto& mx = action_mx_[L];
            if (wall_action_full_mask_[L]) {
                tiles(mx.qkvg, 4 * 16 * 32, w.qkv, "q/k/v/gate tiles");
                col_scales(mx.qkvg_scale, 64, w.qkv_scale,
                           "q/k/v/gate scales");
            }
            tiles(mx.gate, 16 * 32, w.gate, "gate tiles");
            tiles(mx.up, 16 * 32, w.up, "up tiles");
            col_scales(mx.gate_scale, 16, w.gate_scale, "gate scales");
            col_scales(mx.up_scale, 16, w.up_scale, "up scales");
            tiles(mx.down, 64 * 8, w.down, "down tiles");
            row_scales(mx.down_scale, 32, w.down_scale, "down scales");
            if (wall_action_full_mask_[L]) {
                tiles(mx.o, 64 * 8, w.o, "o tiles");
                row_scales(mx.o_scale, 32, w.o_scale, "o scales");
            }
        }
    }
    __sync_synchronize();
    action_w_stage_us_ = std::chrono::duration<double, std::micro>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
    action_w_stage_gen_ = SPM_ALLOC.persistent_generation();
    action_w_stage_base_ = base;
}

std::vector<at::Tensor> Qwen3_5Model::quantize_lang_fp8_weights() {
    TORCH_CHECK(num_layers() > 0 && !layer_weights_.empty(),
                "Qwen3.5 Language FP8 W8A8 quantization requires set_weights first");
    TORCH_CHECK(!action_mode_ && lang_fp8_.empty(),
                "Qwen3.5 Language FP8 W8A8 quantization must run once on the base language handle");
    TORCH_CHECK(qwen35_lang_packed_source::fp8_w8a8_available(),
                "Language FP8 W8A8 requires an rpu_ops SDK with rpu_ops/fp8_w8a8_abi.hpp");
    TORCH_CHECK(hidden_size() == 2048 && intermediate_size() == 6144 &&
                    num_q_heads() == 8 && num_kv_heads() == 8 && head_dim() == 256,
                "Qwen3.5 Language FP8 W8A8 requires hidden=2048, intermediate=6144, 8x256 attn");
    TORCH_CHECK(source_lang_weights_set_,
                "Qwen3.5 Language FP8 W8A8 requires qwen3_5_set_source_lang_weights first");
    auto bytes = [](const at::Tensor& like, int64_t count) {
        auto storage = at::empty({count + 256}, like.options().dtype(at::kByte));
        const uint64_t address = RpuGetDevAddr(storage.data_ptr());
        return storage.narrow(0, static_cast<int64_t>((256 - (address & 255)) & 255), count);
    };
    std::vector<LangFp8Weights> weights(num_layers());
    std::vector<at::Tensor> out;
    out.reserve(static_cast<size_t>(num_layers()) * 8);
    for (int64_t i = 0; i < num_layers(); ++i) {
        const auto& lw = layer_weights_[i];
        auto& w = weights[i];
        if (layer_is_full_[i]) {
            TORCH_CHECK(lw.source_qkv_w.defined() && lw.source_qkv_w.numel() == 8192LL * 2048,
                        "Language FP8 layer ", i, " requires planar source_qkv [8192,2048]");
            TORCH_CHECK(lw.o_w.defined() && lw.o_w.numel() == 2048LL * 2048,
                        "Language FP8 layer ", i, " requires o_w [2048,2048]");
            w.qkv_or_zba = bytes(lw.source_qkv_w, 8192LL * 2048);
            w.qkv_or_zba_scale = bytes(lw.source_qkv_w, 8192LL * 32);
            qwen35_lang_packed_source::fp8_quant_col_weight_k2048(
                lw.source_qkv_w, w.qkv_or_zba, w.qkv_or_zba_scale, 64);
            w.o = bytes(lw.o_w, 2048LL * 2048);
            w.o_scale = bytes(lw.o_w, 2048LL * 256);
            qwen35_lang_packed_source::fp8_quant_row_weight_k2048(
                lw.o_w, w.o, w.o_scale, 128);
        } else {
            TORCH_CHECK(lw.source_qkv_zba_w.defined() && lw.source_qkv_zba_w.numel() == 8448LL * 2048,
                        "Language FP8 GDN layer ", i, " requires source_qkv_zba [8448,2048]");
            TORCH_CHECK(lw.gdn_out_w.defined() && lw.gdn_out_w.numel() == 2048LL * 2048,
                        "Language FP8 GDN layer ", i, " requires gdn_out_w [2048,2048]");
            w.qkv_or_zba = bytes(lw.source_qkv_zba_w, 8448LL * 2048);
            w.qkv_or_zba_scale = bytes(lw.source_qkv_zba_w, 8448LL * 32);
            qwen35_lang_packed_source::fp8_quant_col_weight_k2048(
                lw.source_qkv_zba_w, w.qkv_or_zba, w.qkv_or_zba_scale, 66);
            w.o = bytes(lw.gdn_out_w, 2048LL * 2048);
            w.o_scale = bytes(lw.gdn_out_w, 2048LL * 256);
            qwen35_lang_packed_source::fp8_quant_row_weight_k2048(
                lw.gdn_out_w, w.o, w.o_scale, 128);
        }
        TORCH_CHECK(lw.source_gateup_w.defined() && lw.source_gateup_w.numel() == 12288LL * 2048,
                    "Language FP8 layer ", i, " requires source_gateup [12288,2048]");
        TORCH_CHECK(lw.down_w.defined() && lw.down_w.numel() == 2048LL * 6144,
                    "Language FP8 layer ", i, " requires down_w [2048,6144]");
        w.gateup = bytes(lw.source_gateup_w, 12288LL * 2048);
        w.gateup_scale = bytes(lw.source_gateup_w, 12288LL * 32);
        qwen35_lang_packed_source::fp8_quant_col_weight_k2048(
            lw.source_gateup_w, w.gateup, w.gateup_scale, 96);
        w.down = bytes(lw.down_w, 2048LL * 6144);
        w.down_scale = bytes(lw.down_w, 2048LL * 256);
        qwen35_lang_packed_source::fp8_quant_row_weight_k6144(
            lw.down_w, w.down, w.down_scale, 128);
        for (const auto* t : {&w.qkv_or_zba, &w.qkv_or_zba_scale, &w.o, &w.o_scale,
                              &w.gateup, &w.gateup_scale, &w.down, &w.down_scale})
            out.push_back(*t);
    }
    lang_fp8_ = std::move(weights);
    wall_lang_fp8_w8a8_ = true;
    invalidate_model_state();
    return out;
}

uint32_t Qwen3_5Model::action_plane_addr(const char* name) {
    if (!wall_action_fusion_) return addr(0, name);
    // [q|k|v|gate] planes of [action_len, 256] FP16 in one block.
    static constexpr const char* kPlanes[] = {"q", "k", "v", "attn_gate"};
    const uint32_t plane_bytes = static_cast<uint32_t>(
        action_len_ * head_dim() * DWIDTH);
    for (uint32_t i = 0; i < 4; ++i) {
        if (std::string_view(name) == kPlanes[i])
            return addr(0, "qkvg") + i * plane_bytes;
    }
    TORCH_CHECK(false, "unknown Wall Action plane ", name);
}

uint64_t Qwen3_5Model::action_mod_row_ddr(int64_t row, bool clean) const {
    // RTC (delay > 0) tables pair every row as [clean, step condition].
    const int64_t pair = adaptive_mod_pair();
    const auto& fixed = action_mod_fixed_[pair - 1];
    TORCH_CHECK(fixed.defined(),
                "Wall Action fused modulation copy is unavailable");
    TORCH_CHECK(!clean || pair == 2,
                "Wall Action clean modulation rows require RTC");
    const int64_t width = 3 * hidden_size();
    const int64_t rows = 2 * num_layers() + 1;
    const int64_t step_row = action_loop_active_
        ? ctx().body_iter * rows + row
        : row;
    const int64_t first = step_row * pair + (pair == 2 && !clean ? 1 : 0);
    TORCH_CHECK(row >= 0 && row < rows
                    && (step_row + 1) * pair * width <= fixed.numel(),
                "Wall Action modulation row out of range");
    return RpuGetDevAddr(fixed.data_ptr<c10::Half>())
        + static_cast<uint64_t>(first * width) * sizeof(c10::Half);
}

// Global counter ids 3..49, a deterministic function of the occurrence within
// the unrolled Graph body (kind 0 = attention o, 1 = MLP down), so consecutive
// fused launches never share an id and id 50 stays with the unfused reduce.
unsigned Qwen3_5Model::action_fusion_counter(int layer_idx, int kind) const {
    const int64_t occurrence =
        ctx().body_iter * 2 * num_layers() + 2 * layer_idx + kind;
    return 3U + static_cast<unsigned>(occurrence % 47);
}

// Fused programs bake modulation row addresses at BUILD, so they read a
// model-owned aligned copy. Copy only when the caller passes a different table
// (or a modified one, where the version counter exists); the one-graph loop
// keeps one cached table. Inference-mode tensors carry no version counter, so
// an in-place rewrite of the same table between calls is not detected.
void Qwen3_5Model::refresh_action_mod_fixed(const at::Tensor& adaptive_mod) {
    // [steps,49,2,3072] RTC tables use their own copy (slot 1).
    const size_t slot = adaptive_mod.dim() == 4 ? 1 : 0;
    auto& fixed = action_mod_fixed_[slot];
    auto& source = action_mod_source_[slot];
    if (!fixed.defined()) {
        // Host-side allocation only (RPU->RPU copy_ is a flushed memcpy), so
        // this is safe inside the caller's capture scope. A normal (not
        // inference) tensor accepts later copies with or without InferenceMode.
        c10::InferenceMode normal_tensor(false);
        fixed = keep_256b_aligned_rpu_copy(
            at::empty({adaptive_mod.numel()}, adaptive_mod.options()),
            "Wall Action fused modulation copy");
        source = at::Tensor();
    }
    TORCH_CHECK(adaptive_mod.numel() <= fixed.numel(),
                "Wall Action fused modulation table grew after its first "
                "Graph BUILD; use one step count per handle");
    const uint32_t version =
        adaptive_mod.is_inference() ? 0 : adaptive_mod._version();
    if (source.defined()
        && adaptive_mod.data_ptr() == source.data_ptr()
        && adaptive_mod.sizes() == source.sizes()
        && version == action_mod_copied_version_[slot]) {
        return;
    }
    fixed.narrow(0, 0, adaptive_mod.numel())
        .copy_(adaptive_mod.reshape({-1}));
    rpu_ddr_flush_force(fixed.data_ptr<c10::Half>());
    source = adaptive_mod;
    action_mod_copied_version_[slot] = version;
}

void Qwen3_5Model::set_source_lang_weights(
    at::TensorList source_qkv_list,
    at::TensorList source_qkv_zba_list,
    at::TensorList source_gateup_list) {
    TORCH_CHECK(num_layers() > 0 && !layer_weights_.empty(),
                "qwen3_5_set_source_lang_weights requires set_weights first");
    TORCH_CHECK(get_last_resolved_chunk_size() == 0,
                "qwen3_5_set_source_lang_weights must run before first forward");
    TORCH_CHECK(!source_lang_weights_set_,
                "qwen3_5_set_source_lang_weights may only be called once");

    const bool want_qkv = qwen35_lang_packed_source::selected(
        rpu_source_ops::LangOp::Qkv);
    const bool want_compact_qkv = qwen35_lang_packed_source::selected(
        rpu_source_ops::LangOp::CompactQkv);
    const bool want_zba = qwen35_lang_packed_source::selected(
        rpu_source_ops::LangOp::QkvZba);
    const bool want_gateup = qwen35_lang_packed_source::selected(
        rpu_source_ops::LangOp::GateUp);
    TORCH_CHECK(!(want_qkv && want_compact_qkv),
                "qkv and compact_qkv source paths are mutually exclusive");
    TORCH_CHECK(want_qkv || want_compact_qkv || want_zba || want_gateup,
                "qwen3_5_set_source_lang_weights called without a packed "
                "language source selection");
#if !defined(RPU_HAS_SOURCE_LANG_PLANAR) && \
    !defined(RPU_HAS_SOURCE_LANG_COMPACT_QKV)
    TORCH_CHECK(false,
                "packed language source weights require an ABI-7 rpu_ops build");
#endif
#ifndef RPU_HAS_SOURCE_LANG_PLANAR
    TORCH_CHECK(!want_qkv && !want_zba && !want_gateup,
                "qkv,qkv_zba,gateup require the ABI-7 planar language GEMM build");
#endif
#ifndef RPU_HAS_SOURCE_LANG_COMPACT_QKV
    TORCH_CHECK(!want_compact_qkv,
                "compact_qkv requires the ABI-7 compact QKV and expansion build");
#endif

    require_source_lang_prefill_profile(
        "qwen3_5_set_source_lang_weights", 64, /*require_gdn=*/true);
    const int64_t N = num_layers();
    const auto check_list = [N](at::TensorList list, const char* name) {
        TORCH_CHECK(static_cast<int64_t>(list.size()) == N,
                    "qwen3_5_set_source_lang_weights: ", name,
                    " must have ", N, " entries, got ", list.size());
    };
    check_list(source_qkv_list, "source_qkv_list");
    check_list(source_qkv_zba_list, "source_qkv_zba_list");
    check_list(source_gateup_list, "source_gateup_list");

    const auto store = [](const at::Tensor& tensor, const char* name,
                          int64_t layer, int64_t rows,
                          int64_t cols) -> at::Tensor {
        TORCH_CHECK(tensor.defined() && tensor.numel() > 0
                        && tensor.device().type() == at::kPrivateUse1
                        && tensor.scalar_type() == at::kHalf
                        && tensor.is_contiguous(),
                    "qwen3_5_set_source_lang_weights: ", name, "[", layer,
                    "] must be a contiguous FP16 RPU tensor");
        TORCH_CHECK(tensor.dim() == 2 && tensor.size(0) == rows
                        && tensor.size(1) == cols,
                    "qwen3_5_set_source_lang_weights: ", name, "[", layer,
                    "] must have shape [", rows, ",", cols, "], got ",
                    tensor.sizes());
        return keep_256b_aligned_rpu_copy(tensor, name);
    };
    const auto require_empty = [](const at::Tensor& tensor,
                                  const char* name, int64_t layer) {
        TORCH_CHECK(!tensor.defined() || tensor.numel() == 0,
                    "qwen3_5_set_source_lang_weights: ", name, "[", layer,
                    "] must be empty for this layer/selection");
    };

    for (int64_t i = 0; i < N; ++i) {
        auto& lw = layer_weights_[i];
        if ((want_qkv || want_compact_qkv) && layer_is_full_[i]) {
            lw.source_qkv_w = store(source_qkv_list[i], "source_qkv", i,
                                    8 * (want_compact_qkv ? 640 : 1024), 2048);
        } else {
            require_empty(source_qkv_list[i], "source_qkv", i);
        }
        if (want_zba && !layer_is_full_[i]) {
            lw.source_qkv_zba_w = store(
                source_qkv_zba_list[i], "source_qkv_zba", i,
                8 * 1056, 2048);
        } else {
            require_empty(source_qkv_zba_list[i], "source_qkv_zba", i);
        }
        if (want_gateup) {
            lw.source_gateup_w = store(
                source_gateup_list[i], "source_gateup", i,
                8 * 1536, 2048);
        } else {
            require_empty(source_gateup_list[i], "source_gateup", i);
        }
    }
    source_lang_weights_set_ = true;
    invalidate_model_state();  // Must remain the last statement.
}

// ── set_weights: store full-layer weights; GDN slots stay empty ──────────────
void Qwen3_5Model::set_weights(
    at::TensorList q_w_list, at::TensorList k_w_list,
    at::TensorList v_w_list, at::TensorList o_w_list,
    at::TensorList q_norm_list, at::TensorList k_norm_list,
    at::TensorList attn_gate_list,
    at::TensorList input_norm_list, at::TensorList post_norm_list,
    at::TensorList gate_list, at::TensorList up_list, at::TensorList down_list,
    const at::Tensor& cos, const at::Tensor& sin,
    const at::Tensor& final_norm_w,
    at::IntArrayRef layer_is_full,
    int64_t num_q_heads, int64_t num_kv_heads, int64_t head_dim,
    int64_t hidden_size, int64_t intermediate_size,
    double eps, bool use_silu,
    at::IntArrayRef mrope_section,
    at::TensorList gdn_in_z_list, at::TensorList gdn_out_list,
    at::TensorList gdn_A_log_list, at::TensorList gdn_dt_bias_list,
    at::TensorList gdn_norm_list,
    int64_t gdn_num_v_heads, int64_t gdn_key_head_dim,
    int64_t gdn_value_head_dim, int64_t gdn_conv_dim, int64_t gdn_conv_kernel,
    at::TensorList gdn_q_list, at::TensorList gdn_k_list, at::TensorList gdn_v_list,
    at::TensorList gdn_cq_list, at::TensorList gdn_ck_list, at::TensorList gdn_cv_list,
    at::TensorList gdn_b_bg_list, at::TensorList gdn_a_bg_list) {

    const int64_t N = static_cast<int64_t>(layer_is_full.size());
    TORCH_CHECK(N > 0, "qwen3_5 set_weights: layer_is_full must be non-empty");
    const auto check_list = [N](at::TensorList list, const char* name) {
        TORCH_CHECK(static_cast<int64_t>(list.size()) == N,
                    "qwen3_5 set_weights: ", name,
                    " must have num_layers=", N, " entries, got ", list.size());
    };
    check_list(q_w_list, "q_w_list");
    check_list(k_w_list, "k_w_list");
    check_list(v_w_list, "v_w_list");
    check_list(o_w_list, "o_w_list");
    check_list(q_norm_list, "q_norm_list");
    check_list(k_norm_list, "k_norm_list");
    check_list(attn_gate_list, "attn_gate_list");
    check_list(input_norm_list, "input_norm_list");
    check_list(post_norm_list, "post_norm_list");
    check_list(gate_list, "gate_list");
    check_list(up_list, "up_list");
    check_list(down_list, "down_list");
    check_list(gdn_in_z_list, "gdn_in_z_list");
    check_list(gdn_out_list, "gdn_out_list");
    check_list(gdn_A_log_list, "gdn_A_log_list");
    check_list(gdn_dt_bias_list, "gdn_dt_bias_list");
    check_list(gdn_norm_list, "gdn_norm_list");
    check_list(gdn_q_list, "gdn_q_list");
    check_list(gdn_k_list, "gdn_k_list");
    check_list(gdn_v_list, "gdn_v_list");
    check_list(gdn_cq_list, "gdn_cq_list");
    check_list(gdn_ck_list, "gdn_ck_list");
    check_list(gdn_cv_list, "gdn_cv_list");
    check_list(gdn_b_bg_list, "gdn_b_bg_list");
    check_list(gdn_a_bg_list, "gdn_a_bg_list");

    const auto check_tensor = [](const at::Tensor& tensor, const char* name,
                                 int64_t layer, int64_t dim) {
        TORCH_CHECK(tensor.defined() && tensor.numel() > 0,
                    "qwen3_5 set_weights: ", name, "[", layer,
                    "] must be non-empty");
        TORCH_CHECK(tensor.device().type() == at::kPrivateUse1
                    && tensor.scalar_type() == at::kHalf
                    && tensor.is_contiguous(),
                    "qwen3_5 set_weights: ", name, "[", layer,
                    "] must be a contiguous FP16 RPU tensor");
        TORCH_CHECK(tensor.dim() == dim,
                    "qwen3_5 set_weights: ", name, "[", layer,
                    "] must be ", dim, "D, got ", tensor.dim(), "D");
    };
    for (int64_t i = 0; i < N; ++i) {
        TORCH_CHECK(layer_is_full[i] == 0 || layer_is_full[i] == 1,
                    "qwen3_5 set_weights: layer_is_full[", i,
                    "] must be 0 or 1, got ", layer_is_full[i]);
        check_tensor(input_norm_list[i], "input_norm_list", i, 1);
        check_tensor(post_norm_list[i], "post_norm_list", i, 1);
        check_tensor(gate_list[i], "gate_list", i, 2);
        check_tensor(up_list[i], "up_list", i, 2);
        check_tensor(down_list[i], "down_list", i, 2);
        if (layer_is_full[i]) {
            check_tensor(q_w_list[i], "q_w_list", i, 2);
            check_tensor(k_w_list[i], "k_w_list", i, 2);
            check_tensor(v_w_list[i], "v_w_list", i, 2);
            check_tensor(o_w_list[i], "o_w_list", i, 2);
            check_tensor(q_norm_list[i], "q_norm_list", i, 1);
            check_tensor(k_norm_list[i], "k_norm_list", i, 1);
            check_tensor(attn_gate_list[i], "attn_gate_list", i, 2);
        } else {
            check_tensor(gdn_in_z_list[i], "gdn_in_z_list", i, 2);
            check_tensor(gdn_out_list[i], "gdn_out_list", i, 2);
            check_tensor(gdn_A_log_list[i], "gdn_A_log_list", i, 1);
            check_tensor(gdn_dt_bias_list[i], "gdn_dt_bias_list", i, 1);
            check_tensor(gdn_norm_list[i], "gdn_norm_list", i, 1);
            check_tensor(gdn_q_list[i], "gdn_q_list", i, 2);
            check_tensor(gdn_k_list[i], "gdn_k_list", i, 2);
            check_tensor(gdn_v_list[i], "gdn_v_list", i, 2);
            check_tensor(gdn_cq_list[i], "gdn_cq_list", i, 3);
            check_tensor(gdn_ck_list[i], "gdn_ck_list", i, 3);
            check_tensor(gdn_cv_list[i], "gdn_cv_list", i, 3);
            check_tensor(gdn_b_bg_list[i], "gdn_b_bg_list", i, 2);
            check_tensor(gdn_a_bg_list[i], "gdn_a_bg_list", i, 2);
        }
    }
    check_tensor(cos, "cos", -1, 2);
    check_tensor(sin, "sin", -1, 2);
    check_tensor(final_norm_w, "final_norm_w", -1, 1);
    TORCH_CHECK(cos.sizes() == sin.sizes(),
                "qwen3_5 set_weights: cos/sin shapes must match");

    has_qk_norm_ = q_norm_list.size() > 0;
    use_silu_    = use_silu;
    eps_         = eps;
    action_residual_eps_ = eps_;

    layer_is_full_.assign(layer_is_full.begin(), layer_is_full.end());
    has_gdn_ = std::any_of(
        layer_is_full_.begin(), layer_is_full_.end(),
        [](uint8_t is_full) { return !is_full; });
    action_mode_ = false;
    wall_action_mode_ = false;
    action_residual_scale_ = 4.0;
    wall_action_rtc_enabled_ = false;
    wall_action_rtc_delay_ = 0;
    wall_action_rtc_prefix_ref_ = wall_action_rtc_zero_ = at::Tensor();
    wall_action_rtc_prefix_live_base_ = 0;
    wall_action_full_mask_.clear();
    wall_action_fusion_ = false;
    action_qkvg_w_.clear();
    wall_action_mxint8_ = false;
    action_mx_.clear();
    action_w_stage_.clear();
    wall_action_w_spm_ = false;
    action_w_stage_bytes_ = 0;
    action_w_stage_gen_ = 0;
    action_w_stage_base_ = 0;
    action_w_stage_us_ = 0.0;
    wall_lang_fp8_w8a8_ = false;
    lang_fp8_.clear();
    action_mod_fixed_ = {};
    action_mod_source_ = {};
    action_mod_copied_version_ = {};
    action_step_active_ = false;
    action_loop_active_ = false;
    action_num_steps_ = 1;
    adaptive_mod_ref_ = at::Tensor();
    action_padding_velocity_ref_ = at::Tensor();
    action_padding_velocity_live_base_ = 0;
    action_input_w_ = action_input_b_ = at::Tensor();
    action_output_w_ = action_output_b_ = at::Tensor();
    action_input_ref_ = action_keep_mask_ref_ = action_output_ref_ = at::Tensor();
    action_hidden_stage_ = action_velocity_stage_ = at::Tensor();
    action_euler_scale_pinned_ = false;
    action_prefix_lens_.clear();
    action_prefix_mask_ = at::Tensor();
    source_lang_weights_set_ = false;
    layer_weights_.assign(N, LayerWeights{});
    for (int64_t i = 0; i < N; ++i) {
        auto& lw = layer_weights_[i];
        // Every layer (full + GDN) has input_layernorm (unified channel), post_norm, MLP.
        lw.input_norm_w = input_norm_list[i];
        lw.post_norm_w = post_norm_list[i];
        lw.gate_w = gate_list[i]; lw.up_w = up_list[i]; lw.down_w = down_list[i];
        if (!layer_is_full_[i]) {
            // GDN mixer weights (attention slots stay empty).
            lw.gdn_in_z_w    = gdn_in_z_list[i];
            lw.gdn_out_w     = gdn_out_list[i];
            lw.gdn_A_log     = gdn_A_log_list[i];
            lw.gdn_dt_bias   = gdn_dt_bias_list[i];
            lw.gdn_norm_w    = gdn_norm_list[i];
            // prefill (chunk) per-path weights (separate q/k/v proj + conv, N_bg b/a)
            if (gdn_q_list.size() > 0) {
                lw.gdn_q_w = gdn_q_list[i]; lw.gdn_k_w = gdn_k_list[i]; lw.gdn_v_w = gdn_v_list[i];
                lw.gdn_conv_q_w = gdn_cq_list[i]; lw.gdn_conv_k_w = gdn_ck_list[i]; lw.gdn_conv_v_w = gdn_cv_list[i];
                lw.gdn_b_bg_w = gdn_b_bg_list[i]; lw.gdn_a_bg_w = gdn_a_bg_list[i];
            }
            continue;
        }
        lw.q_w = q_w_list[i]; lw.k_w = k_w_list[i];
        lw.v_w = v_w_list[i]; lw.o_w = o_w_list[i];
        lw.q_norm_w    = has_qk_norm_ ? q_norm_list[i] : at::Tensor();
        lw.k_norm_w    = has_qk_norm_ ? k_norm_list[i] : at::Tensor();
        lw.attn_gate_w = attn_gate_list[i];
    }
    cos_ = keep_256b_aligned_rpu_copy(cos, "qwen3_5 set_weights: cos");
    sin_ = keep_256b_aligned_rpu_copy(sin, "qwen3_5 set_weights: sin");
    final_norm_w_ = final_norm_w;

    // GDN mixer dims + persistent DDR scratch (residual bridge + zeros).
    gdn_nvh_      = gdn_num_v_heads;
    gdn_dk_       = gdn_key_head_dim;
    gdn_dv_       = gdn_value_head_dim;
    gdn_conv_dim_ = gdn_conv_dim;
    gdn_kc_       = gdn_conv_kernel;
    gdn_value_dim_ = gdn_nvh_ * gdn_dv_;
    if (has_gdn_) {
        auto opt = final_norm_w.options();   // fp16 on RPU
        gdn_zero_ = at::zeros({gdn_dk_ * gdn_dv_}, opt);
        // prefill-chunk constant masks (C=64 fixed). tril keeps the diagonal (decay
        // self-score exp(0)=1); strict is the strict-lower (i>j). Both match the
        // host-prepared constant masks (the -1 is a separate binary_scalar, not folded
        // here). Built on CPU then moved to RPU (host-side fill; values exact).
        {
            const int64_t C = 64;
            auto cpuf = at::TensorOptions().dtype(at::kFloat).device(at::kCPU);
            auto ones = at::ones({C, C}, cpuf);
            gdn_tril_   = at::tril(ones).reshape({C * C}).to(opt);      // i>=j -> 1
            gdn_strict_ = at::tril(ones, -1).reshape({C * C}).to(opt);  // i>j  -> 1
        }
        // per-layer LIVE state addrs for the mutable GDN state/conv DMAs. Sized ONCE
        // here (never resized) so the graph-recorded &..._live_addr_[L] stay stable;
        // build_gdn refreshes each entry per forward before emitting the mutable DMA.
        gdn_state_live_addr_.assign(N, 0);
        conv_state_live_addr_.assign(N, 0);
        // per-layer neg_exp_A = -exp(A_log) (host; chunk multiplies g by this).
        gdn_neg_exp_A_.assign(N, at::Tensor());
        for (int64_t i = 0; i < N; ++i) {
            if (layer_is_full_[i]) continue;
            const auto& al = layer_weights_[i].gdn_A_log;
            if (al.defined() && al.numel() > 0)
                gdn_neg_exp_A_[i] = at::exp(al.to(at::kCPU).to(at::kFloat)).mul(-1.0).to(opt);
        }
    }

    set_model_params(num_q_heads, num_kv_heads, head_dim, hidden_size, intermediate_size);
    set_num_layers(N);

    // M-RoPE setup. mrope_section is [T,H,W] in rotary_dim/2 units (Qwen3.5:
    // [11,11,10], sum=32=rotary_dim/2), so rotary_dim=2*sum(mrope_section).
    // The host bakes the T/H/W interleaving into [N, rotary_dim/2] cos/sin
    // tables; the partial kernels receive rotary_dim and need no strobe masks
    // or position_ids.
    has_mrope_ = !mrope_section.empty();
    if (has_mrope_) {
        int64_t sec_sum = 0;
        for (auto s : mrope_section) sec_sum += s;
        rotary_dim_ = 2 * sec_sum;
    }

    invalidate_model_state();   // Must remain the last statement.
}

}  // namespace v3

// =============================================================================
// Instance registry + C API for TORCH_LIBRARY_IMPL (registered in rpu_backend.cpp)
// =============================================================================
using Qwen3_5Registry = ModelHandleRegistry<v3::Qwen3_5Model>;

int64_t rpu_qwen3_5_create() { return Qwen3_5Registry::create(); }
void    rpu_qwen3_5_destroy(int64_t handle) {
    Qwen3_5Registry::destroy(handle, "rpu_qwen3_5_destroy");
}

// Per-handle SPM-budget-resolved prefill chunk_size (0 before any forward).
// Read from Python after a prefill forward to observe the multi-chunk split.
//
// 返回的是 **PREFILL** 的 cs。基类的 last_resolved_chunk_size_ 每次 compute_chunks 都覆写,
// 而 decode(seq_len=1)必然跑在 prefill 之后且固定选 cs=16 —— 直接读基类那份的话,凡是
// "prefill + decode 都跑过才来读"的调用方(如 perf harness 在 warmup 之后读)拿到的永远是
// 16,与 prefill 实际用的值无关。这里优先返回 forward 里单独记下的 prefill 那份;
// 尚未跑过 prefill 时(=0)退回基类值,保持只跑 prefill 的老调用方(parity 测试)行为不变。
int64_t rpu_qwen3_5_get_resolved_chunk_size(int64_t handle) {
    auto* m = Qwen3_5Registry::get(handle, "rpu_qwen3_5_get_resolved_chunk_size");
    const int64_t prefill_cs = m->last_prefill_chunk_size();
    return prefill_cs > 0 ? prefill_cs : m->get_last_resolved_chunk_size();
}

void rpu_qwen3_5_set_chunk_size_cap(int64_t handle, int64_t cap) {
    Qwen3_5Registry::get(handle, "rpu_qwen3_5_set_chunk_size_cap")
        ->set_chunk_size_cap(cap);
}

void rpu_qwen3_5_set_prefill_chunk_size(int64_t handle, int64_t chunk_size) {
    Qwen3_5Registry::get(handle, "rpu_qwen3_5_set_prefill_chunk_size")
        ->set_prefill_chunk_size(chunk_size);
}

void rpu_qwen3_5_set_chunk_envelope(int64_t handle, int64_t max_kv_len,
                                    int64_t chunk) {
    Qwen3_5Registry::get(handle, "rpu_qwen3_5_set_chunk_envelope")
        ->set_chunk_envelope(max_kv_len, chunk);
}

void rpu_qwen3_5_set_linear_acc32(int64_t handle, bool enabled) {
    Qwen3_5Registry::get(handle, "rpu_qwen3_5_set_linear_acc32")
        ->set_linear_acc32(enabled);
}

void rpu_qwen3_5_set_fast_replay(int64_t handle, bool enabled) {
    Qwen3_5Registry::get(handle, "rpu_qwen3_5_set_fast_replay")
        ->set_fast_replay(enabled);
}

void rpu_qwen3_5_set_wall_action_prefix_bucket(
    int64_t handle, int64_t prefix_len, int64_t bucket_len) {
    Qwen3_5Registry::get(handle, "rpu_qwen3_5_set_wall_action_prefix_bucket")
        ->set_wall_action_prefix_bucket(prefix_len, bucket_len);
}

void rpu_qwen3_5_set_wall_v1010(int64_t handle) {
    Qwen3_5Registry::get(handle, "rpu_qwen3_5_set_wall_v1010")->set_wall_v1010();
}

void rpu_qwen3_5_enable_action_mode(int64_t handle) {
    Qwen3_5Registry::get(handle, "rpu_qwen3_5_enable_action_mode")
        ->enable_action_mode();
}

void rpu_qwen3_5_enable_wall_action_mode(
    int64_t handle, at::IntArrayRef full_layers) {
    Qwen3_5Registry::get(handle, "rpu_qwen3_5_enable_wall_action_mode")
        ->enable_wall_action_mode(full_layers);
}

void rpu_qwen3_5_set_wall_action_residual_scale(int64_t handle, double scale) {
    Qwen3_5Registry::get(handle, "rpu_qwen3_5_set_wall_action_residual_scale")
        ->set_wall_action_residual_scale(scale);
}

void rpu_qwen3_5_set_action_io_weights(
    int64_t handle,
    const at::Tensor& input_w, const at::Tensor& input_b,
    const at::Tensor& output_w, const at::Tensor& output_b,
    int64_t action_dim, int64_t action_dim_pad, int64_t action_len) {
    Qwen3_5Registry::get(handle, "rpu_qwen3_5_set_action_io_weights")
        ->set_action_io_weights(
            input_w, input_b, output_w, output_b,
            action_dim, action_dim_pad, action_len);
}

int64_t rpu_qwen3_5_resolve_prefill_chunk_size(
    int64_t handle, int64_t execution_len) {
    return Qwen3_5Registry::get(
        handle, "rpu_qwen3_5_resolve_prefill_chunk_size")
        ->resolve_prefill_chunk_size(execution_len);
}

void rpu_qwen3_5_set_weights(
    int64_t handle,
    at::TensorList q, at::TensorList k, at::TensorList v, at::TensorList o,
    at::TensorList qn, at::TensorList kn, at::TensorList ag,
    at::TensorList in_norm, at::TensorList post_norm,
    at::TensorList gate, at::TensorList up, at::TensorList down,
    const at::Tensor& cos, const at::Tensor& sin, const at::Tensor& final_norm,
    at::IntArrayRef layer_is_full,
    int64_t nqh, int64_t nkvh, int64_t hd, int64_t hs, int64_t is_,
    double eps, bool use_silu,
    at::IntArrayRef mrope_section,
    at::TensorList gdn_in_z, at::TensorList gdn_out, at::TensorList gdn_A_log,
    at::TensorList gdn_dt_bias, at::TensorList gdn_norm,
    int64_t gdn_nvh, int64_t gdn_dk, int64_t gdn_dv, int64_t gdn_conv_dim,
    int64_t gdn_conv_kernel,
    at::TensorList gdn_q, at::TensorList gdn_k, at::TensorList gdn_v,
    at::TensorList gdn_cq, at::TensorList gdn_ck, at::TensorList gdn_cv,
    at::TensorList gdn_b_bg, at::TensorList gdn_a_bg) {
    auto* m = Qwen3_5Registry::get(handle, "rpu_qwen3_5_set_weights");
    m->set_weights(q, k, v, o, qn, kn, ag, in_norm, post_norm, gate, up, down,
                   cos, sin, final_norm, layer_is_full,
                   nqh, nkvh, hd, hs, is_, eps, use_silu, mrope_section,
                   gdn_in_z, gdn_out, gdn_A_log, gdn_dt_bias, gdn_norm,
                   gdn_nvh, gdn_dk, gdn_dv, gdn_conv_dim, gdn_conv_kernel,
                   gdn_q, gdn_k, gdn_v, gdn_cq, gdn_ck, gdn_cv, gdn_b_bg, gdn_a_bg);
}

void rpu_qwen3_5_set_source_lang_weights(
    int64_t handle,
    at::TensorList source_qkv,
    at::TensorList source_qkv_zba,
    at::TensorList source_gateup) {
    Qwen3_5Registry::get(handle, "rpu_qwen3_5_set_source_lang_weights")
        ->set_source_lang_weights(
            source_qkv, source_qkv_zba, source_gateup);
}

void rpu_qwen3_5_set_action_fusion_weights(
    int64_t handle, at::TensorList qkvg_list) {
    Qwen3_5Registry::get(handle, "rpu_qwen3_5_set_action_fusion_weights")
        ->set_action_fusion_weights(qkvg_list);
}

std::vector<at::Tensor> rpu_qwen3_5_quantize_action_mxint8_weights(int64_t handle) {
    return Qwen3_5Registry::get(handle, "rpu_qwen3_5_quantize_action_mxint8_weights")
        ->quantize_action_mxint8_weights();
}

void rpu_qwen3_5_enable_wall_action_w_spm(
    int64_t handle, at::IntArrayRef staged_layers) {
    Qwen3_5Registry::get(handle, "rpu_qwen3_5_enable_wall_action_w_spm")
        ->enable_wall_action_w_spm(staged_layers);
}

int64_t rpu_qwen3_5_wall_action_w_spm_layer_count(int64_t handle) {
    return Qwen3_5Registry::get(handle, "rpu_qwen3_5_wall_action_w_spm_layer_count")
        ->wall_action_w_spm_layer_count();
}

int64_t rpu_qwen3_5_wall_action_w_spm_bytes(int64_t handle) {
    return Qwen3_5Registry::get(handle, "rpu_qwen3_5_wall_action_w_spm_bytes")
        ->wall_action_w_spm_bytes();
}

double rpu_qwen3_5_wall_action_w_spm_stage_us(int64_t handle) {
    return Qwen3_5Registry::get(handle, "rpu_qwen3_5_wall_action_w_spm_stage_us")
        ->wall_action_w_spm_stage_us();
}

std::vector<at::Tensor> rpu_qwen3_5_quantize_lang_fp8_weights(int64_t handle) {
    return Qwen3_5Registry::get(handle, "rpu_qwen3_5_quantize_lang_fp8_weights")
        ->quantize_lang_fp8_weights();
}

void rpu_qwen3_5_set_prefill_rope(int64_t handle, const at::Tensor& cos, const at::Tensor& sin) {
    Qwen3_5Registry::get(handle, "rpu_qwen3_5_set_prefill_rope")->set_prefill_rope(cos, sin);
}

void rpu_qwen3_5_set_valid_prefill_len(int64_t handle, int64_t n) {
    Qwen3_5Registry::get(handle, "rpu_qwen3_5_set_valid_prefill_len")->set_valid_prefill_len(n);
}

void rpu_qwen3_5_set_mrope_position_delta(int64_t handle, int64_t d) {
    Qwen3_5Registry::get(handle, "rpu_qwen3_5_set_mrope_position_delta")->set_mrope_position_delta(d);
}

at::Tensor rpu_qwen3_5_forward(
    int64_t handle, const at::Tensor& hidden,
    at::TensorList k_caches, at::TensorList v_caches, at::TensorList gdn_states,
    at::TensorList conv_states,
    const std::optional<at::Tensor>& mask, int64_t position, bool is_causal) {
    auto* m = Qwen3_5Registry::get(handle, "rpu_qwen3_5_forward");
    std::vector<at::Tensor> kc(k_caches.begin(), k_caches.end());
    std::vector<at::Tensor> vc(v_caches.begin(), v_caches.end());
    std::vector<at::Tensor> gs(gdn_states.begin(), gdn_states.end());
    std::vector<at::Tensor> cs(conv_states.begin(), conv_states.end());
    return m->forward(hidden, kc, vc, gs, cs, mask, position, is_causal);
}

at::Tensor rpu_qwen3_5_action_forward(
    int64_t handle, const at::Tensor& hidden, const at::Tensor& adaptive_mod,
    at::TensorList k_caches, at::TensorList v_caches,
    at::IntArrayRef prefix_lens) {
    auto* m = Qwen3_5Registry::get(handle, "rpu_qwen3_5_action_forward");
    std::vector<at::Tensor> kc(k_caches.begin(), k_caches.end());
    std::vector<at::Tensor> vc(v_caches.begin(), v_caches.end());
    return m->forward_action(hidden, adaptive_mod, kc, vc, prefix_lens);
}

at::Tensor rpu_qwen3_5_action_step_forward(
    int64_t handle, const at::Tensor& action,
    const at::Tensor& action_keep_mask, at::Tensor action_out,
    double delta_t, const at::Tensor& adaptive_mod,
    at::TensorList k_caches, at::TensorList v_caches,
    at::IntArrayRef prefix_lens, int64_t num_steps) {
    auto* m = Qwen3_5Registry::get(
        handle, "rpu_qwen3_5_action_step_forward");
    std::vector<at::Tensor> kc(k_caches.begin(), k_caches.end());
    std::vector<at::Tensor> vc(v_caches.begin(), v_caches.end());
    return m->forward_action_step(
        action, action_keep_mask, action_out, delta_t,
        adaptive_mod, kc, vc, prefix_lens, num_steps);
}

at::Tensor rpu_qwen3_5_wall_action_loop(
    int64_t handle, const at::Tensor& action,
    const at::Tensor& keep_mask, const at::Tensor& padding_velocity,
    at::Tensor action_out, double delta_t, const at::Tensor& adaptive_mod,
    at::TensorList k_caches, at::TensorList v_caches,
    at::IntArrayRef prefix_lens, int64_t num_steps) {
    auto* m = Qwen3_5Registry::get(handle, "rpu_qwen3_5_wall_action_loop");
    TORCH_CHECK(padding_velocity.defined(), "Wall Action requires padding velocity");
    std::vector<at::Tensor> kc(k_caches.begin(), k_caches.end());
    std::vector<at::Tensor> vc(v_caches.begin(), v_caches.end());
    m->forward_action_step(action, keep_mask, action_out, delta_t,
        adaptive_mod, kc, vc, prefix_lens, num_steps, padding_velocity);
    return action_out;
}

void rpu_qwen3_5_enable_wall_action_rtc(int64_t handle) {
    Qwen3_5Registry::get(handle, "rpu_qwen3_5_enable_wall_action_rtc")
        ->enable_wall_action_rtc();
}

void rpu_qwen3_5_set_wall_action_rtc_context(
    int64_t handle, int64_t prefix_len, int64_t bucket_len, int64_t delay) {
    Qwen3_5Registry::get(handle, "rpu_qwen3_5_set_wall_action_rtc_context")
        ->set_wall_action_rtc_context(prefix_len, bucket_len, delay);
}

at::Tensor rpu_qwen3_5_wall_action_rtc_loop(
    int64_t handle, const at::Tensor& action,
    const at::Tensor& keep_mask, const at::Tensor& padding_velocity,
    at::Tensor action_out, double delta_t, const at::Tensor& adaptive_mod,
    at::TensorList k_caches, at::TensorList v_caches,
    at::IntArrayRef prefix_lens, int64_t num_steps,
    const at::Tensor& rtc_prefix, int64_t rtc_delay) {
    TORCH_CHECK(rtc_delay >= 1 && rtc_delay <= 8
                && num_steps >= 1 && num_steps <= 10,
                "Wall RTC loop admits D=1..8 and one..ten steps; use the ordinary loop for D0");
    auto* m = Qwen3_5Registry::get(handle, "rpu_qwen3_5_wall_action_rtc_loop");
    std::vector<at::Tensor> kc(k_caches.begin(), k_caches.end());
    std::vector<at::Tensor> vc(v_caches.begin(), v_caches.end());
    m->forward_action_step(action, keep_mask, action_out, delta_t,
        adaptive_mod, kc, vc, prefix_lens, num_steps, padding_velocity,
        rtc_prefix, rtc_delay);
    return action_out;
}

void rpu_qwen3_5_set_wall_cache_only(int64_t handle, bool enabled) {
    Qwen3_5Registry::get(handle, "rpu_qwen3_5_set_wall_cache_only")
        ->set_wall_cache_only(enabled);
}

void rpu_wall_qwen35_pack_chw_fp16(
    const at::Tensor& chw, const at::Tensor& out, int64_t row_start, int64_t row_end) {
    TORCH_CHECK(chw.device().is_cpu() && chw.scalar_type() == at::kByte
                && chw.is_contiguous() && chw.dim() == 3 && chw.size(0) == 3,
                "wall_qwen35_pack_chw_fp16 requires contiguous CPU uint8 [3, H, W]");
    const int64_t H = chw.size(1);
    const int64_t W = chw.size(2);
    TORCH_CHECK(H > 0 && W > 0 && (H % 32) == 0 && (W % 32) == 0,
                "wall_qwen35_pack_chw_fp16 requires H and W divisible by 32");
    TORCH_CHECK(row_start >= 0 && row_end >= row_start && row_end <= H
                && (row_start % 32) == 0 && (row_end % 32) == 0,
                "wall_qwen35_pack_chw_fp16 requires 32-row aligned [row_start, row_end]");
    const int64_t total_patches = (H / 16) * (W / 16);
    TORCH_CHECK(out.device().is_cpu() && out.scalar_type() == at::kHalf
                && out.is_contiguous() && out.dim() == 2
                && out.size(0) == total_patches && out.size(1) == 1536,
                "wall_qwen35_pack_chw_fp16 requires contiguous CPU float16 [patches, 1536]");

    static const std::array<uint16_t, 256> kLut = []() {
        std::array<uint16_t, 256> lut{};
        for (int i = 0; i < 256; ++i) {
            const float f = (static_cast<float>(i) - 127.5f) / 127.5f;
            lut[static_cast<size_t>(i)] = c10::Half(f).x;
        }
        return lut;
    }();

    const uint8_t* __restrict__ src_base = chw.data_ptr<uint8_t>();
    uint16_t* __restrict__ dst_base = reinterpret_cast<uint16_t*>(out.data_ptr<c10::Half>());
    const int64_t merge_cols = W / 32;
    const int64_t mr0 = row_start / 32;
    const int64_t mr1 = row_end / 32;
    const int64_t plane_stride = H * W;

    for (int64_t mr = mr0; mr < mr1; ++mr) {
        for (int64_t mc = 0; mc < merge_cols; ++mc) {
            const int64_t block_patch0 = 4 * (mr * merge_cols + mc);
            for (int64_t a = 0; a < 2; ++a) {
                const int64_t y0 = mr * 32 + a * 16;
                for (int64_t b = 0; b < 2; ++b) {
                    const int64_t x0 = mc * 32 + b * 16;
                    uint16_t* __restrict__ patch_dst =
                        dst_base + (block_patch0 + a * 2 + b) * 1536;
                    for (int64_t c = 0; c < 3; ++c) {
                        uint16_t* __restrict__ d0 = patch_dst + c * 512;
                        uint16_t* __restrict__ d1 = d0 + 256;
                        const uint8_t* __restrict__ plane = src_base + c * plane_stride;
                        for (int64_t py = 0; py < 16; ++py) {
                            const uint8_t* __restrict__ srow = plane + (y0 + py) * W + x0;
                            uint16_t* __restrict__ drow = d0 + py * 16;
                            for (int64_t px = 0; px < 16; ++px) {
                                drow[px] = kLut[srow[px]];
                            }
                        }
                        std::memcpy(d1, d0, 256 * sizeof(uint16_t));
                    }
                }
            }
        }
    }
}

void rpu_wall_qwen35_hwc_bands_to_chw(
    at::TensorList bands, const at::Tensor& out_chw) {
    TORCH_CHECK(out_chw.device().is_cpu() && out_chw.scalar_type() == at::kByte
                && out_chw.is_contiguous() && out_chw.dim() == 3 && out_chw.size(0) == 3,
                "wall_qwen35_hwc_bands_to_chw requires contiguous CPU uint8 [3, H, W]");
    const int64_t H = out_chw.size(1);
    const int64_t W = out_chw.size(2);
    uint8_t* __restrict__ dst0 = out_chw.data_ptr<uint8_t>();
    uint8_t* __restrict__ dst1 = dst0 + H * W;
    uint8_t* __restrict__ dst2 = dst1 + H * W;
    int64_t y_off = 0;
    for (const at::Tensor& band : bands) {
        TORCH_CHECK(band.device().is_cpu() && band.scalar_type() == at::kByte
                    && band.is_contiguous() && band.dim() == 3
                    && band.size(1) == W && band.size(2) == 3,
                    "wall_qwen35_hwc_bands_to_chw band must be contiguous CPU uint8 [bh, W, 3]");
        const int64_t bh = band.size(0);
        TORCH_CHECK(y_off + bh <= H, "bands exceed out_chw height");
        const uint8_t* __restrict__ src = band.data_ptr<uint8_t>();
        const int64_t n = bh * W;
        const int64_t base = y_off * W;
        uint8_t* __restrict__ p0 = dst0 + base;
        uint8_t* __restrict__ p1 = dst1 + base;
        uint8_t* __restrict__ p2 = dst2 + base;
        for (int64_t i = 0; i < n; ++i) {
            p0[i] = src[3 * i + 0];
            p1[i] = src[3 * i + 1];
            p2[i] = src[3 * i + 2];
        }
        y_off += bh;
    }
    TORCH_CHECK(y_off == H, "bands total height != out_chw height");
}

void rpu_wall_qwen35_resize_pack_fp16(
    at::TensorList src_hwc_list,
    at::IntArrayRef mid_hw,
    at::IntArrayRef dst_hw,
    const at::Tensor& out_packed,
    int64_t num_threads,
    int64_t stage2_mode) {
    const int64_t n = static_cast<int64_t>(src_hwc_list.size());
    TORCH_CHECK(n > 0, "wall_qwen35_resize_pack_fp16 requires at least one camera");
    TORCH_CHECK(static_cast<int64_t>(mid_hw.size()) == 2 * n &&
                static_cast<int64_t>(dst_hw.size()) == 2 * n,
                "wall_qwen35_resize_pack_fp16 mid_hw/dst_hw length must be 2 * num_cameras");
    TORCH_CHECK(out_packed.device().is_cpu() && out_packed.is_contiguous() &&
                out_packed.dim() == 2 && out_packed.size(1) == 1536 &&
                (out_packed.scalar_type() == at::kHalf || out_packed.scalar_type() == at::kFloat),
                "wall_qwen35_resize_pack_fp16 out_packed must be contiguous CPU fp16/fp32 [patches, 1536]");
    const bool is_fp16 = (out_packed.scalar_type() == at::kHalf);
    uint16_t* out_f16 = is_fp16 ? reinterpret_cast<uint16_t*>(out_packed.data_ptr<c10::Half>()) : nullptr;
    float* out_f32 = is_fp16 ? nullptr : out_packed.data_ptr<float>();
    const auto s2_mode = (stage2_mode == 0)
        ? wall_qwen35_neon::BicubicQuantMode::PillowInt32
        : wall_qwen35_neon::BicubicQuantMode::TorchInt16;

    std::vector<wall_qwen35_neon::CameraSpec> specs(static_cast<size_t>(n));
    int64_t patch_offset = 0;
    for (int64_t i = 0; i < n; ++i) {
        const at::Tensor& src = src_hwc_list[static_cast<size_t>(i)];
        TORCH_CHECK(src.device().is_cpu() && src.scalar_type() == at::kByte &&
                    src.is_contiguous() && src.dim() == 3 &&
                    (src.size(2) == 3 || src.size(2) == 4),
                    "wall_qwen35_resize_pack_fp16 src must be contiguous CPU uint8 [H, W, 3|4]");
        const int64_t dst_h = dst_hw[static_cast<size_t>(2 * i + 0)];
        const int64_t dst_w = dst_hw[static_cast<size_t>(2 * i + 1)];
        TORCH_CHECK(dst_h > 0 && dst_w > 0 && (dst_h % 32) == 0 && (dst_w % 32) == 0,
                    "wall_qwen35_resize_pack_fp16 dst_h/dst_w must be positive multiples of 32");
        const int64_t patches = (dst_h / 16) * (dst_w / 16);
        TORCH_CHECK(patch_offset + patches <= out_packed.size(0),
                    "wall_qwen35_resize_pack_fp16 out_packed too small");
        auto& c = specs[static_cast<size_t>(i)];
        c.src_rgb = src.data_ptr<uint8_t>();
        c.src_h = static_cast<int>(src.size(0));
        c.src_w = static_cast<int>(src.size(1));
        c.src_pixel_stride = static_cast<int>(src.size(2));
        c.src_row_stride = c.src_w * c.src_pixel_stride;
        c.mid_h = static_cast<int>(mid_hw[static_cast<size_t>(2 * i + 0)]);
        c.mid_w = static_cast<int>(mid_hw[static_cast<size_t>(2 * i + 1)]);
        c.dst_h = static_cast<int>(dst_h);
        c.dst_w = static_cast<int>(dst_w);
        c.dst_fp16 = out_f16 ? (out_f16 + patch_offset * 1536) : nullptr;
        c.dst_fp32 = out_f32 ? (out_f32 + patch_offset * 1536) : nullptr;
        c.stage1_mode = wall_qwen35_neon::BicubicQuantMode::PillowInt32;
        c.stage2_mode = s2_mode;
        patch_offset += patches;
    }
    TORCH_CHECK(patch_offset == out_packed.size(0),
                "wall_qwen35_resize_pack_fp16 out_packed patch count mismatch");
    wall_qwen35_neon::resize_two_stage_pack_fp16_batch(
        specs.data(), static_cast<int>(n), static_cast<int>(num_threads));
}

void rpu_wall_qwen35_resize_pack_rowptrs_fp16(
    at::IntArrayRef row_ptr_tables,
    at::IntArrayRef src_hw,
    at::IntArrayRef pixel_strides,
    at::IntArrayRef mid_hw,
    at::IntArrayRef dst_hw,
    const at::Tensor& out_packed,
    int64_t num_threads,
    int64_t stage2_mode) {
    const int64_t n = static_cast<int64_t>(row_ptr_tables.size());
    TORCH_CHECK(n > 0, "wall_qwen35_resize_pack_rowptrs_fp16 requires at least one camera");
    TORCH_CHECK(static_cast<int64_t>(src_hw.size()) == 2 * n &&
                static_cast<int64_t>(pixel_strides.size()) == n &&
                static_cast<int64_t>(mid_hw.size()) == 2 * n &&
                static_cast<int64_t>(dst_hw.size()) == 2 * n,
                "wall_qwen35_resize_pack_rowptrs_fp16 array size mismatch");
    TORCH_CHECK(out_packed.device().is_cpu() && out_packed.is_contiguous() &&
                out_packed.dim() == 2 && out_packed.size(1) == 1536 &&
                (out_packed.scalar_type() == at::kHalf || out_packed.scalar_type() == at::kFloat),
                "wall_qwen35_resize_pack_rowptrs_fp16 out_packed must be contiguous CPU fp16/fp32 [patches, 1536]");
    const bool is_fp16 = (out_packed.scalar_type() == at::kHalf);
    uint16_t* out_f16 = is_fp16 ? reinterpret_cast<uint16_t*>(out_packed.data_ptr<c10::Half>()) : nullptr;
    float* out_f32 = is_fp16 ? nullptr : out_packed.data_ptr<float>();
    const auto s2_mode = (stage2_mode == 0)
        ? wall_qwen35_neon::BicubicQuantMode::PillowInt32
        : wall_qwen35_neon::BicubicQuantMode::TorchInt16;

    std::vector<wall_qwen35_neon::CameraSpec> specs(static_cast<size_t>(n));
    int64_t patch_offset = 0;
    for (int64_t i = 0; i < n; ++i) {
        const uintptr_t tbl = static_cast<uintptr_t>(row_ptr_tables[static_cast<size_t>(i)]);
        TORCH_CHECK(tbl != 0, "wall_qwen35_resize_pack_rowptrs_fp16 null row_ptr table");
        const int64_t dst_h = dst_hw[static_cast<size_t>(2 * i + 0)];
        const int64_t dst_w = dst_hw[static_cast<size_t>(2 * i + 1)];
        TORCH_CHECK(dst_h > 0 && dst_w > 0 && (dst_h % 32) == 0 && (dst_w % 32) == 0,
                    "wall_qwen35_resize_pack_rowptrs_fp16 dst_h/dst_w must be positive multiples of 32");
        const int64_t patches = (dst_h / 16) * (dst_w / 16);
        TORCH_CHECK(patch_offset + patches <= out_packed.size(0),
                    "wall_qwen35_resize_pack_rowptrs_fp16 out_packed too small");
        auto& c = specs[static_cast<size_t>(i)];
        c.src_row_ptrs = reinterpret_cast<const uint8_t* const*>(tbl);
        c.src_h = static_cast<int>(src_hw[static_cast<size_t>(2 * i + 0)]);
        c.src_w = static_cast<int>(src_hw[static_cast<size_t>(2 * i + 1)]);
        c.src_pixel_stride = static_cast<int>(pixel_strides[static_cast<size_t>(i)]);
        c.src_row_stride = c.src_w * c.src_pixel_stride;
        c.mid_h = static_cast<int>(mid_hw[static_cast<size_t>(2 * i + 0)]);
        c.mid_w = static_cast<int>(mid_hw[static_cast<size_t>(2 * i + 1)]);
        c.dst_h = static_cast<int>(dst_h);
        c.dst_w = static_cast<int>(dst_w);
        c.dst_fp16 = out_f16 ? (out_f16 + patch_offset * 1536) : nullptr;
        c.dst_fp32 = out_f32 ? (out_f32 + patch_offset * 1536) : nullptr;
        c.stage1_mode = wall_qwen35_neon::BicubicQuantMode::PillowInt32;
        c.stage2_mode = s2_mode;
        patch_offset += patches;
    }
    TORCH_CHECK(patch_offset == out_packed.size(0),
                "wall_qwen35_resize_pack_rowptrs_fp16 out_packed patch count mismatch");
    wall_qwen35_neon::resize_two_stage_pack_fp16_batch(
        specs.data(), static_cast<int>(n), static_cast<int>(num_threads));
}

void rpu_wall_qwen35_neon_warmup(int64_t num_threads) {
    wall_qwen35_neon::warmup_default_tables(static_cast<int>(num_threads));
}
