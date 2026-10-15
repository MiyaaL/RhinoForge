"""Board-free source contract for the fused Wall Qwen3.5 Action programs.

The fused programs are bit-identical to the unfused Action source chain; the
board comparison lives in run_wall_qwen35_openloop.sh with
RPU_QWEN35_ACTION_FUSION=0/1. This file pins the host wiring that makes that
equivalence hold: which modulation rows each fused launch reads, which buffers
it writes, and which unfused launches it replaces.
"""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CPP = (ROOT / "src/fused/rpu_qwen3_5_model.cpp").read_text(encoding="utf-8")
HEADER = (ROOT / "src/fused/rpu_qwen3_5_model.h").read_text(encoding="utf-8")
SOURCE = (ROOT / "src/fused/rpu_qwen3_5_action_source.h").read_text(
    encoding="utf-8"
)
SOURCE_OPS = (ROOT / "src/core/rpu_source_ops.h").read_text(encoding="utf-8")
CACHE = (ROOT / "src/core/rpu_kernel_cache.inc").read_text(encoding="utf-8")
DISPATCH = (ROOT / "src/core/rpu_dispatch_registrations.inc").read_text(
    encoding="utf-8"
)
TEXT = (ROOT / "python/rpu_backend/adapters/qwen3_5/text.py").read_text(
    encoding="utf-8"
)
PROGRAMS = (
    "action_gate_up_silu_m32n256k1024_acc32",
    "action_qkv_rope_m32k1024_acc32",
    "action_down_allreduce_rmsnorm_m32n1024k256_acc32",
)


def _section(start: str, end: str, text: str = CPP) -> str:
    begin = text.index(start)
    return text[begin : text.index(end, begin)]


def test_programs_load_only_with_the_process_cold_switch():
    switch = _section("inline bool action_fusion_enabled()", "inline bool action_fusion_explicit()", SOURCE_OPS)
    assert '"RPU_QWEN35_ACTION_FUSION"' in switch
    assert "configuration().action" in switch
    assert "RPU_HAS_SOURCE_ACTION_FUSION" in switch
    for name in PROGRAMS:
        entry = CACHE[CACHE.index(f'"{name}"') :][:160]
        assert "rpu_source_ops::action_fusion_enabled()" in entry
    assert "#include <rpu_ops/action_fusion_abi.hpp>" in SOURCE
    assert "fusion::apply(*kernel, plan)" in SOURCE


def test_fusion_mode_resolves_once_and_falls_back_without_packed_weights():
    enable = _section(
        "void Qwen3_5Model::enable_wall_action_mode(",
        "void Qwen3_5Model::set_action_io_weights(",
    )
    assert "wall_action_fusion_ = qwen35_action_source::fusion_enabled();" in enable
    assert "action_fusion_explicit()" in enable
    assert "wall_action_fusion_ = false;" in enable
    assert enable.index("wall_action_full_mask_[full_layers[i]] = 1;") < enable.index(
        "wall_action_fusion_ = qwen35_action_source::fusion_enabled();"
    )
    assert '"qwen3_5_set_action_fusion_weights(int handle, Tensor[] qkvg_list) -> ()"' in DISPATCH


def test_packed_qkvg_weights_are_the_unfused_storage():
    setter = _section(
        "void Qwen3_5Model::set_action_fusion_weights(",
        "uint32_t Qwen3_5Model::action_plane_addr(",
    )
    assert "lw.q_w.data_ptr<c10::Half>() == base" in setter
    assert "lw.k_w.data_ptr<c10::Half>() == base + plane" in setter
    assert "lw.v_w.data_ptr<c10::Half>() == base + 2 * plane" in setter
    assert "lw.attn_gate_w.data_ptr<c10::Half>() == base + 3 * plane" in setter
    assert "(RpuGetDevAddr(base) & 0xFF) == 0" in setter
    packing = _section("action_qkvg = []", "if cpu_stage_weights:", TEXT)
    assert "planes = (q[index], k[index], v[index], ag[index])" in packing
    assert "packed.split(planes[0].numel())" in packing
    assert 'torch.ops.rpu.qwen3_5_set_action_fusion_weights(handle, action_qkvg)' in TEXT


def test_buffers_keep_planes_contiguous_and_scratch_disjoint():
    buffers = _section(
        "std::vector<BufferDecl> Qwen3_5Model::declare_buffers(",
        "// ── GDN buffers.",
    )
    assert 'decls.push_back({"qkvg", 4 * q, 2, 5, StorageClass::Temp, 0, nullptr});' in buffers
    assert "if (!wall_action_fusion_)" in buffers
    assert '"action_x_scratch", res, mlp_begin, layer_end' in buffers
    assert 'd.name = "qk_norm_w"; d.size = A(2 * hd * DWIDTH);' in buffers
    assert "core0_addr + static_cast<uint32_t>(head_dim() * DWIDTH)" in buffers
    planes = _section(
        "uint32_t Qwen3_5Model::action_plane_addr(",
        "uint64_t Qwen3_5Model::action_mod_row_ddr(",
    )
    assert '{"q", "k", "v", "attn_gate"}' in planes
    assert "wall_action_fusion_" in _section(
        "int64_t Qwen3_5Model::subclass_layout_hash() const",
        "ModelStaticConfig Qwen3_5Model::static_config()",
    )


def test_modulation_rows_and_counters_are_stable_across_replay():
    rows = _section(
        "uint64_t Qwen3_5Model::action_mod_row_ddr(",
        "unsigned Qwen3_5Model::action_fusion_counter(",
    )
    assert "ctx().body_iter * rows + row" in rows
    # One fixed copy per layout; RTC rows address the clean or step entry of a pair.
    assert "action_mod_fixed_[pair - 1]" in rows
    assert "fixed.data_ptr<c10::Half>()" in rows
    assert "step_row * pair + (pair == 2 && !clean ? 1 : 0)" in rows
    counter = _section(
        "unsigned Qwen3_5Model::action_fusion_counter(",
        "void Qwen3_5Model::refresh_action_mod_fixed(",
    )
    assert "3U + static_cast<unsigned>(occurrence % 47)" in counter
    refresh = _section(
        "void Qwen3_5Model::refresh_action_mod_fixed(",
        "void Qwen3_5Model::set_source_lang_weights(",
    )
    assert "keep_256b_aligned_rpu_copy(" in refresh
    assert "adaptive_mod.is_inference() ? 0 : adaptive_mod._version()" in refresh
    assert "adaptive_mod.dim() == 4 ? 1 : 0" in refresh
    assert "source = adaptive_mod;" in refresh
    assert CPP.count("if (wall_action_fusion_) refresh_action_mod_fixed(adaptive_mod);") == 2


def test_fused_mlp_reads_the_rows_of_the_chain_it_replaces():
    mlp = _section(
        "void Qwen3_5Model::emit_wall_fused_mlp(",
        "void Qwen3_5Model::emit_action_input_projection(",
    )
    assert 'addr(0, "residual1"), lw.gate_w, lw.up_w, addr(0, "gate")' in mlp
    assert "const int64_t gate_row = 2 * layer_idx + 1;" in mlp
    # Last layer: final AdaRMSNorm row into residual1 (output projection input).
    assert 'addr(0, "residual1"), gate_row, 2 * num_layers());' in mlp
    # Identity next layer: its gate/pre-norm row, its post-norm row, W -> residual1.
    assert "gate_row, 2 * next, 2 * next + 1," in mlp
    assert 'addr(0, "residual1"));' in mlp
    # Full next layer: X -> residual1, Y -> input_norm.
    assert 'addr(0, "residual2"), addr(0, "residual1"), addr(0, "input_norm"),' in mlp


def test_attention_uses_fused_qkv_and_o_programs():
    attention = _section(
        "void Qwen3_5Model::build_full_attention(",
        "void Qwen3_5Model::build_gdn(",
    )
    assert "action_residual_eps_" not in attention
    fused_qkv = attention.index("qwen35_action_source::qkv_rope(")
    assert fused_qkv < attention.index("} else if (has_qk_norm_) {")
    assert 'layer_addr(layer_idx, 0, "qk_norm_w")' in attention
    fused_o = attention.index("emit_wall_fused_down(")
    assert fused_o < attention.index("rpu_prepare_ring_all_reduce_input(")
    assert "2 * layer_idx, 2 * layer_idx + 1);\n        return;" in attention
    for plane in ('action_plane_addr("k")', 'action_plane_addr("v")',
                  'action_plane_addr("q")', 'action_plane_addr("attn_gate")'):
        assert plane in attention


def test_replaced_unfused_launches_are_skipped_only_after_layer_zero():
    layer = _section(
        "void Qwen3_5Model::build_layer_subgraph(",
        "void Qwen3_5Model::launch_linear(",
    )
    assert layer.count("if (!wall_action_fusion_ || layer_idx == 0) {") == 2
    output = _section(
        "void Qwen3_5Model::emit_mlp_and_output(",
        "std::vector<BufferDecl> Qwen3_5Model::declare_buffers(",
    )
    assert "if (!wall_action_fusion_ || layer_idx == 0) {" in output
    assert "emit_wall_fused_mlp(layer_idx);" in output
    assert "if (!wall_action_fusion_) {\n                load_adaptive_mod_row(2 * num_layers());" in output
    assert "void emit_wall_fused_mlp(int layer_idx);" in HEADER
