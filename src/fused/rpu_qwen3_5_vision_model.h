// rpu_qwen3_5_vision_model.h — Qwen3.5 Vision Encoder (Option 2, deepstack removed).
//
// 24-block ViT encoder for Qwen3.5 (2B/4B variants, depth=24, hidden=1024,
// intermediate=4096, num_heads=16, head_dim=64). HF's Qwen3.5 vision model
// inherits Qwen3-VL and explicitly removes DeepStack; this dedicated subsystem
// therefore implements the shared encoder body plus one final patch merger, with
// no deepstack outputs or text-layer injections.
//
// The production graph contains STEP0 (folded patch embedding + interpolated
// position embedding), 24 encoder blocks, and the patch merger. The merger can
// write either a standalone pooler buffer or directly into the image-token rows
// of the text hidden tensor through mutable-destination DMA.
//
// 2D RoPE uses `rope_2d_spm`; FreqCos / FreqSin are static tables
// `[max_hw, head_dim/4]` set once via set_rope. position_idx is a
// `[max_seq, 2] int16` keepalive containing one absolute (h, w) table index
// pair per token.
//
// Encoding runs as a KV_FIRST two-phase bidirectional pass (mirrors gemma):
//   Phase 1 emit_kv_first_body()   — LN1 → Q/K/V Linear+bias → 2D-rope → insert
//                                    all K/V at absolute pos → preserve rope'd Q.
//   Phase 2 build_layer_subgraph() — consume Q → SDPA over full KV (bidir) →
//                                    o_proj+AllReduce+resid → LN2 → fc1+GELU →
//                                    fc2+AllReduce+resid.
#pragma once

#include "fused_model_base.h"
#include "rpu_helpers.h"          // SdpaConfig, SdpaKernelType, sdpa_is_valid_chunk_size

#include <ATen/ATen.h>
#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace v3 {

enum class Qwen3_5VisionDebugStage : int {
    None = 0,
    KRope,
    V,
    Sdpa,
    OPartial,
    PostAttentionReduce,
    Ln2,
    Fc1PreGelu,
    Fc1PostGelu,
    Fc2Partial,
    BlockOutput,
};

class Qwen3_5VisionModel : public FusedModelBase {
public:
    struct LayerWeights {
        // All [out, in] fp16 DDR, swizzled per partition (Python adapter handles).
        at::Tensor q_w, k_w, v_w, o_w;       // attention (col/col/col/row partition)
        at::Tensor fc1_w, fc2_w;              // MLP (col/row partition)
        at::Tensor source_qkv_w;              // concatenated already-swizzled Q/K/V blocks
    };

    struct LayerBiasNorm {
        at::Tensor ln1_w, ln1_b, ln2_w, ln2_b;
        at::Tensor q_b, k_b, v_b, o_b;
        at::Tensor fc1_b, fc2_b;
        at::Tensor source_qkv_b;              // [8,3,128], one Q/K/V row per core
    };

    Qwen3_5VisionModel() = default;

    // set_weights — per-layer weight + bias storage. QKV bias is present
    // (Qwen3_5VisionAttention sets bias=True on the fused qkv Linear; the Python
    // adapter pre-splits the fused [3*dim, dim] weight into q/k/v and the [3*dim]
    // bias into q_b/k_b/v_b). No deepstack_visual_indexes param.
    void set_weights(
        at::TensorList q_w_list, at::TensorList k_w_list,
        at::TensorList v_w_list, at::TensorList o_w_list,
        at::TensorList fc1_w_list, at::TensorList fc2_w_list,
        at::TensorList ln1_w_list, at::TensorList ln1_b_list,
        at::TensorList ln2_w_list, at::TensorList ln2_b_list,
        at::TensorList q_b_list, at::TensorList k_b_list,
        at::TensorList v_b_list, at::TensorList o_b_list,
        at::TensorList fc1_b_list, at::TensorList fc2_b_list,
        int64_t num_heads, int64_t head_dim,
        int64_t hidden_size, int64_t intermediate_size,
        double eps);

    // set_rope_tables — register FreqCos / FreqSin static tables [max_hw, head_dim/4]
    // FP16 DDR (indexed by BOTH row_idx and col_idx) + pre-alloc the position_idx
    // keepalive [MAX_KEEPALIVE_SEQ, 2] int16.
    void set_rope_tables(const at::Tensor& freq_cos, const at::Tensor& freq_sin);

    // set_patch_embed — opt into in-graph STEP 0 (patch_embed + pos_embed).
    //
    // Calling this switches forward()'s input contract from pre-embedded hidden
    // [1, N, hidden] to raw folded patches [1, N, patch_dim] (patch_dim =
    // in_channels * temporal_patch_size * patch_size^2 = 1536 for Qwen3.5), and
    // makes the tower emit STEP 0 itself instead of the Python adapter doing it
    // on the CPU. If never called, the old CPU path is used unchanged.
    //
    //   pe_w      [hidden, patch_dim] fp16, COL-swizzled (transform_linear_weight
    //             partition=1) — patch_embed is column-parallel.
    //   pe_b      [hidden] fp16 — the launcher scatters hidden/tp per core, which
    //             is the COL-parallel bias convention. NOT the row-parallel
    //             fill+broadcast one.
    // Position embeddings are computed by the adapter with HF's implementation
    // and supplied to forward() as a mutable-DMA source. Source Vision uses
    // [8,N,hidden/8] col shards (legacy [N,hidden] is also accepted); temporal
    // reference uses col shards, and spatial reference keeps [N,hidden].
    void set_patch_embed(const at::Tensor& pe_w, const at::Tensor& pe_b);

    // set_merger — opt into the in-graph patch merger (runs as a post_layers_fn,
    // ONCE after the layer loop, inside the same graph scope). Moves HF's
    // `Qwen3VLVisionPatchMerger` off the CPU: LayerNorm(hidden) → reshape
    // [S, hidden] → [S/4, hidden*4] (spatial_merge_size²=4 patches per token) →
    // fc1(+bias)+GELU → fc2(+bias) → text hidden. The tower's forward() RETURN
    // IS UNCHANGED — Python reads the merged output via merger_out().
    //
    // Weights are stored SWIZZLED-AS-IS, exactly like set_weights/set_patch_embed:
    // the linear launcher does NOT re-order the weight (rpu_linear.cpp reads
    // weight.data_ptr directly), so the Python adapter must pre-swizzle —
    //   fc1_w  [hidden*4, hidden*4] fp16, COL-swizzled (transform_linear_weight
    //          partition=1) — fc1 is column-parallel.
    //   fc2_w  [out_hidden, hidden*4] fp16, ROW-swizzled (partition=0) — fc2 is
    //          row-parallel (partial sums → all_reduce, see emit_merger).
    //   fc1_b  [hidden*4] fp16 (col-scatter per core at preload).
    //   fc2_b  [out_hidden] fp16 (core-0-only + row all_reduce → counted once).
    //   norm_w/norm_b [hidden] fp16 (ln_q gamma/beta, broadcast to all cores).
    // ⚠️ A wrong col/row choice at swizzle time is NOT caught here (both
    // constraints hold for these dims) — the only symptom is a wrong result.
    void set_merger(const at::Tensor& fc1_w, const at::Tensor& fc1_b,
                    const at::Tensor& fc2_w, const at::Tensor& fc2_b,
                    const at::Tensor& norm_w, const at::Tensor& norm_b,
                    int64_t out_hidden_size);

    // G0.5 factorized temporal profile. The runtime remains spatial-only unless
    // forward() is called with this exact num_frames.
    void set_temporal(const at::Tensor& temporal_pe,
                      int64_t num_frames,
                      int64_t patches_per_frame);

    // quantize_vision_mxint8_weights — install-time W8A16 conversion of the
    // tower + merger production FP16 TP8 tiles into MXINT8 tiles and E8M0
    // scales (one quantizer launch per weight). Exactly the Wall Vision
    // profile of the fixed-K rpu_ops quantizers; requires set_weights (and
    // set_merger when the merger is in the profile) and must run once,
    // before the first forward. The returned tensors own the quantized DDR
    // storage (keepalive mirrors quantize_action_mxint8_weights).
    std::vector<at::Tensor> quantize_vision_mxint8_weights();
    std::vector<at::Tensor> quantize_vision_fp8_weights();

    // Expose the keepalive bases for adapter-side copy_in.
    at::Tensor& position_idx_keepalive() { return position_idx_keepalive_; }
    // merger_out — emit_merger's output for the LAST forward: [1, N/4, out_hidden]
    // == HF's `merger(last_hidden_state)`. Plain DDR (merged_buf_), so it needs
    // no SPM probe and none of dbg_hidden()'s caveats. Narrowed
    // to the live merged length (N/4 tokens); merged_buf_ is padded to MAX/4.
    at::Tensor merger_out() {
        TORCH_CHECK(has_merger_,
                    "qwen3_5_vision: merger_out is only available when set_merger() "
                    "opted into the in-graph patch merger");
        TORCH_CHECK(!merger_wrote_fusion_target_,
                    "qwen3_5_vision: merger_out is unavailable after direct fusion; "
                    "the merger wrote into the supplied text hidden tensor");
        TORCH_CHECK(merged_buf_.defined() && current_num_patches_ > 0,
                    "qwen3_5_vision: merger_out is unset — run a forward first");
        // / 4 == / QWEN3_5_SPATIAL_MERGE_UNIT (spatial_merge_size²); num_patches
        // is a multiple of 4 by construction (grid is even in both axes).
        return merged_buf_.narrow(1, 0, current_output_patches_ / 4);
    }

    // ── Per-layer debug snapshots (only populated under get_debug_export()) ──────────
    //   dbg_hidden = [num_layers, N, hidden]                 — Phase-2 per-layer output
    //                                                          (residual1 after Phase 6, core 0).
    //   dbg_q      = [num_layers, NUM_CORES, N, local_q_dim] — Phase-1 rope'd Q (per core).
    // Filled by in-graph DMAs (NOT SPM+cpu_ptr) so they also carry real values under
    // capture/replay; read from Python via the get_dbg_* torch ops AFTER the forward.
    // Enable with torch.rpu.set_debug_export(True) before the forward.
    // SELF-CHECK IS AN INSTRUMENT CHECK, NOT A DIAGNOSIS. dbg_hidden[num_layers-1] and the
    //     forward's return are byte-identical DMAs — both core-0 SPM → DDR, channel 0, zero
    //     barriers — emitted adjacently on the same stream off the same SPM. They
    //     CANNOT legitimately disagree, so a mismatch only
    //     ever means the probe is broken. It cannot show that the return path is wrong.
    at::Tensor dbg_hidden() {
        TORCH_CHECK(dbg_hidden_.defined(),
                    "qwen3_5_vision: dbg_hidden is unset — run a forward with "
                    "torch.rpu.set_debug_export(True) set before it.");
        return dbg_hidden_;
    }
    at::Tensor dbg_step0() {
        TORCH_CHECK(dbg_step0_ready_ && hidden_buf_.defined() && current_num_patches_ > 0,
                    "qwen3_5_vision: dbg_step0 is unset — run a STEP0 forward with "
                    "torch.rpu.set_debug_export(True) set before it.");
        // STEP0 writes the live prefix of this stable DDR buffer and the encoder
        // only reads it. Returning a view adds no diagnostic DMA or barrier.
        return hidden_buf_.narrow(1, 0, current_num_patches_).squeeze(0);
    }
    at::Tensor dbg_q() {
        TORCH_CHECK(dbg_q_.defined(),
                    "qwen3_5_vision: dbg_q is unset. It is OFF BY DEFAULT even under "
                    "set_debug_export(True) — set QWEN3_5_VISION_DBG_Q=1 too. It is opt-in "
                    "because it is an 8-core scatter and so injects a 7+7 barrier fence per "
                    "layer (dbg_hidden is num_cores=1 → zero barriers; see dbg_q_enabled()).");
        return dbg_q_;
    }
    at::Tensor dbg_probe() {
        TORCH_CHECK(dbg_probe_stage_ != Qwen3_5VisionDebugStage::None &&
                        dbg_probe_.defined(),
                    "qwen3_5_vision: targeted debug probe is unset — configure "
                    "QWEN3_5_VISION_DBG_PROBE_LAYER and "
                    "QWEN3_5_VISION_DBG_PROBE_STAGE before a debug forward.");
        return dbg_probe_;
    }

    // forward — drive the 24-block encoder. Input is fp16 RPU
    // [1, num_patches, patch_dim] with STEP0, or canonical G0.5 compact
    // [1,18,3,256,256]; without STEP0 it is [1,num_patches,hidden]. STEP0 adds
    // the supplied position tensor and the optional merger runs in the same
    // graph; output is [1, num_patches, hidden]. With Vision source operators
    // and a fusion_target (direct fusion: the merger writes the text hidden
    // rows), the tower output is not materialized and must not be read.
    at::Tensor forward(
        const at::Tensor& input,
        std::vector<at::Tensor>& k_caches,
        std::vector<at::Tensor>& v_caches,
        int64_t num_patches_in,
        const std::optional<at::Tensor>& step0_pos,
        const std::optional<at::Tensor>& fusion_target = std::nullopt,
        at::IntArrayRef fusion_row_starts = {},
        int64_t temporal_num_frames = 1,
        int64_t camera_batch_count = 1,
        at::IntArrayRef image_patch_counts = {},
        const std::optional<at::Tensor>& embedding_vocab = std::nullopt,
        const std::optional<at::Tensor>& embedding_ids = std::nullopt);

protected:
    // Graph-plan hooks + SPM layout + per-layer build (framework calls these).
    ModelStaticConfig       static_config() override;
    ModelDynamicConfig      dynamic_config(const ChunkPlan& plan) override;
    bool                    subclass_chunk_size_valid(int64_t cs, int64_t seq,
                                                      int64_t pos) const override;
    int64_t                 subclass_layout_hash() const override;
    std::vector<BufferDecl> declare_buffers(const LayoutContext& ctx) override;
    void                    build_layer_subgraph(int layer_idx, const ChunkInfo& chunk) override;  // Phase 2

    // KV_FIRST helpers + weight preload (referenced by member-fn-pointer in static_config).
    void      emit_preload_weights();
    void      emit_kv_first_body(int layer_idx, const ChunkInfo& chunk);   // Phase 1
    // Packed spatial attention boundary. A future varlen kernel replaces this
    // scheduler, not the packed projections, positions, or merger contract.
    void      emit_packed_spatial_attention(int layer_idx);
    void      emit_spatial_residual_reduce(uint32_t input, uint32_t residual,
                                           uint32_t output, const ChunkInfo& chunk);
    void      emit_debug_probe(int layer_idx, Qwen3_5VisionDebugStage stage,
                               uint32_t input, const ChunkInfo& chunk,
                               int64_t columns_per_core, int cores);
    ChunkPlan plan_kv_first_chunks(const ChunkPlan& compute_plan);
    void      emit_temporal_layer(int layer_idx);
    void      emit_spatial_group(int first_layer_idx, int last_layer_idx,
                                 int64_t offset,
                                 bool staged_qkv,
                                 int64_t staged_row_offset = 0);

    // emit_step0 — pre_layers_fn hook: pixel → hidden, once per
    // forward, before the layer loop, inside the same graph scope:
    //   broadcast pixel → col-parallel patch_embed → all_gather(axis=1)
    //   → add uploaded HF position embeddings → scatter to hidden_buf_.
    // Only registered when set_patch_embed() was called.
    //
    // Chunks over rows ITSELF: the framework's chunk planner is nested inside
    // the layer loop, and pre_layers_fn takes no ChunkInfo. Chunking is not
    // optional — pixel is broadcast full-width to every core (col-parallel does
    // not split K), so a whole 2640-row sequence would need 7.7MB of the 8MB
    // SPM before counting anything else. The row offset selects the matching
    // pixel and position slices for each mutable DMA.
    void emit_step0();

    // emit_merger — post_layers_fn hook: patch merger, once per
    // forward, AFTER the layer loop, inside the same graph scope. Reads the
    // tower's full [S, hidden] output in chunks, from persistent SPM for source
    // or output_tensor() DDR for reference, and applies
    // LN → reshape [cs,hidden]→[cs/4,hidden*4]
    // → fc1(col)+GELU → fc2(row)+all_reduce → writes merged_buf_ DDR. Only
    // registered when set_merger() was called.
    void emit_merger();

private:
    // Cold exact CES camera envelope; historical Wall and generic profiles
    // retain their original capacities and persistent scratch ownership.
    bool wall_v1010_profile_ = false;
    int64_t source_max_rows() const { return wall_v1010_profile_ ? 868 : 588; }
    int64_t wall_max_image_patches() const { return wall_v1010_profile_ ? 308 : 196; }
    bool source_persistent_scratch() const;
    std::vector<LayerWeights> layer_weights_;
    std::vector<LayerBiasNorm> layer_bias_norm_;

    // ── MXINT8 W8A16 state (quantize_vision_mxint8_weights) ─────────────────────
    // Tower weights per layer: qkv (concatenated production col tiles, full
    // rows 3072), up (col, 4096), o (row, 1024), down (row, 1024). The merger
    // pair is process-wide: fc1 (col, 4096) + fc2 (row, 2048).
    struct VisionMxint8Weights {
        at::Tensor qkv, qkv_scale;
        at::Tensor up, up_scale;
        at::Tensor o, o_scale;
        at::Tensor down, down_scale;
    };
    struct VisionMergerMxint8Weights {
        at::Tensor fc1, fc1_scale;
        at::Tensor fc2, fc2_scale;
    };
    VisionMergerMxint8Weights merger_mx_;
    std::vector<VisionMxint8Weights> vision_mx_;
    bool wall_vision_mxint8_ = false;
    // Native 2.00x FP8 E4M3FN W8A8 weights + replicated FP16 scales (RPU_C3).
    VisionMergerMxint8Weights merger_fp8_;
    std::vector<VisionMxint8Weights> vision_fp8_;
    bool wall_vision_fp8_w8a8_ = false;

    // 2D RoPE state
    at::Tensor freq_cos_;
    at::Tensor freq_sin_;
    // Stable DDR ownership across every retained Graph signature. Host expands
    // the selected (h,w) rows before each forward; preload replays the DMA.
    at::Tensor source_rope_cos_, source_rope_sin_;
    std::vector<int16_t> source_rope_positions_;
    at::Tensor position_idx_keepalive_;
    int64_t max_hw_ = 0;
    bool has_rope_ = false;
    int64_t current_num_patches_ = 0;
    int64_t current_output_patches_ = 0;
    int64_t current_camera_batch_count_ = 1;
    // Wall's three independent single-frame streams. Offsets count real rows,
    // not alignment padding. Empty preserves generic and G0.5 behavior.
    std::vector<FmbExecutionSpan> spatial_image_spans_;
    // Keep each batch view's TensorImpl stable across typed-register REPLAY,
    // not just its DDR address. Recreating narrow() inside an emitter is unsafe.
    std::vector<std::array<at::Tensor, 3>> spatial_k_caches_;
    std::vector<std::array<at::Tensor, 3>> spatial_v_caches_;
    at::Tensor q_ddr_buf_;   // Reference KV_FIRST Q staging; source keeps Q in SPM.

    // G0.5 K=6 factorized temporal attention. Only the temporal SDPA caches
    // live in DDR; Q/K/attention-output staging stays in SPM per camera.
    at::Tensor temporal_pe_;
    at::Tensor temporal_k_cache_;
    at::Tensor temporal_v_cache_;
    int64_t temporal_num_frames_ = 0;
    int64_t temporal_patches_per_frame_ = 0;
    int64_t current_temporal_num_frames_ = 1;
    bool current_compact_step0_ = false;
    bool current_step0_pos_sharded_ = false;
    bool has_temporal_ = false;

    // ── STEP 0 state (set_patch_embed / emit_step0) ─────────────────────────────
    at::Tensor pe_w_;                    // [hidden, patch_dim] fp16, col-swizzled
    at::Tensor pe_b_;                    // [hidden] fp16
    int64_t    patch_dim_     = 0;       // 1536 for Qwen3.5 (= pe_w_.size(1))
    bool       has_step0_     = false;

    // hidden_buf_ — STEP 0's output and run_all_layers' input. Allocated ONCE at
    // MAX_KEEPALIVE_SEQ and NEVER re-allocated, for the same reason q_ddr_buf_ is
    // (see the long note in forward()): emit_step0's output scatter is a FIXED
    // DMA whose address is baked into kd_buf at BUILD, and REPLAY's sync-only
    // fast path only patches registered MUTABLE DMAs. A grow-only buffer would
    // make a replayed small graph write to a freed address.
    at::Tensor hidden_buf_;              // [1, MAX_KEEPALIVE_SEQ, hidden]

    // pixel_src_base_ — the caller's per-forward pixel tensor, as a live RPU dev
    // addr. emit_step0 hands the mutable-DMA wrapper `&pixel_src_base_`, which
    // the graph registry keeps; REPLAY end() dereferences it and patches each
    // chunk DMA's src via Queue_t::update_dma_kernel. So this member's ADDRESS
    // must be stable while its VALUE is refreshed every forward — exactly the
    // framework's own hidden_in_src_base_ contract. Reading pixel through a fixed DMA instead
    // would bake forward #1's address and silently feed stale pixels thereafter.
    uint64_t pixel_src_base_ = 0;
    uint64_t step0_pos_src_base_ = 0;
    at::Tensor embedding_vocab_, embedding_ids_;
    int64_t embedding_rows_ = 0, embedding_output_rows_ = 0;
    uint64_t embedding_dst_base_ = 0;
    // Owning refs for the two bases above — the graph dereferences them at
    // execution, i.e. after forward() has returned.
    at::Tensor pixel_src_ref_;
    at::Tensor step0_pos_ref_;
    const void* last_flushed_pos_ptr_ = nullptr;
    int64_t     last_flushed_pos_bytes_ = 0;
    uint32_t    last_flushed_pos_ver_ = 0;

    // ── MERGER state (set_merger / emit_merger) ─────────────────────────────────
    // Patch merger run as a post_layers_fn. Weights stored SWIZZLED-AS-IS (Python
    // pre-swizzles, launcher does not re-order — see set_merger's header comment).
    at::Tensor merger_fc1_w_;   // [hidden*4, hidden*4] fp16, COL-swizzled (partition=1)
    at::Tensor merger_fc1_b_;   // [hidden*4] fp16
    at::Tensor merger_fc2_w_;   // [out_hidden, hidden*4] fp16, ROW-swizzled (partition=0)
    at::Tensor merger_fc2_b_;   // [out_hidden] fp16
    at::Tensor merger_norm_w_;  // [hidden] fp16 — ln_q gamma
    at::Tensor merger_norm_b_;  // [hidden] fp16 — ln_q beta
    int64_t    out_hidden_size_ = 0;   // merger output width (text hidden) = fc2's N
    int64_t    merger_hidden_   = 0;   // = hidden * spatial_merge_size² (=4096) = fc1 N/K, fc2 K
    bool       has_merger_      = false;

    // emit_merger always uses a mutable destination. Standalone vision writes the
    // stable merged_buf_; multimodal fusion points merger_dst_bases_ directly at
    // the current text hidden tensor's one or three image-token runs.
    at::Tensor merged_buf_;     // [1, MAX_KEEPALIVE_SEQ/4, out_hidden]
    at::Tensor merger_dst_ref_; // keeps a per-forward fusion target alive until sync completion
    std::array<uint64_t, 3> merger_dst_bases_{};
    bool merger_wrote_fusion_target_ = false;
    // Direct source fusion consumes only the merger output; skip copying the
    // last layer's residual stream into the unread tower output.
    bool skip_tower_output() const;

    // Per-layer debug snapshots (get_debug_export() only). See dbg_hidden()/dbg_q().
    at::Tensor dbg_hidden_;  // [num_layers, N, hidden]
    at::Tensor dbg_q_;       // [num_layers, NUM_CORES, N, local_q_dim]
    bool dbg_step0_ready_ = false;
    // A fresh debug process may select exactly one semantic boundary in one
    // layer. Replicated values are [N,C]; sharded values are [8,N,C].
    at::Tensor dbg_probe_;
    Qwen3_5VisionDebugStage dbg_probe_stage_ = Qwen3_5VisionDebugStage::None;
    int dbg_probe_layer_ = -1;
    int dbg_probe_cores_ = 0;
    int64_t dbg_probe_columns_ = 0;

    // Source preload: every per-layer norm/bias slot packed in DDR in the
    // order of its reverse_layer_alloc SPM run (slot stride = decl size), so
    // emit_preload_weights fills all layers with one DMA per buffer. Norms
    // are [layers, 1024]; biases are per core [8][layers][slot] (row-partition
    // biases hold zeros on cores 1..7, replacing the per-layer fills).
    struct SourcePreloadPack {
        const char* name;
        at::Tensor ddr;
        int64_t slot_elems;   // per-layer SPM stride in elements
        bool per_core;        // scatter [8][layers][slot] vs broadcast [layers][slot]
    };
    std::vector<SourcePreloadPack> source_preload_packs_;
    bool emit_packed_source_preload();

    // Model config
    double eps_ = 1e-6;
    int64_t orig_head_dim_ = 0;

    // The vision chunk cap is per handle and latched on first use.
    //
    // The cap must not change under an already-built same-shape GraphCache entry,
    // or that entry's replay op stream becomes inconsistent with its plan. It is
    // therefore latched once per handle; -1 means not yet latched.
    // set_chunk_size_cap() is the explicit override; absent that, the first call
    // reads the env.
    mutable int64_t chunk_size_cap_ = -1;

public:
    // Cold per-handle cap. Must precede this handle's first forward, mirroring
    // Qwen3_5Model::set_chunk_size_cap. 0 = no cap.
    void set_chunk_size_cap(int64_t cap);
    void set_wall_v1010();
};

}  // namespace v3
