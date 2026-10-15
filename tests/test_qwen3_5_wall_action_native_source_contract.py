"""Board-free source contract for the certified Wall Qwen3.5 action ABI."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CPP = (ROOT / "src/fused/rpu_qwen3_5_model.cpp").read_text(encoding="utf-8")
HEADER = (ROOT / "src/fused/rpu_qwen3_5_model.h").read_text(encoding="utf-8")
DECLS = (ROOT / "src/core/rpu_kernel_decls.h").read_text(encoding="utf-8")
DISPATCH = (ROOT / "src/core/rpu_dispatch_registrations.inc").read_text(
    encoding="utf-8"
)


def _section(start: str, end: str) -> str:
    begin = CPP.index(start)
    return CPP[begin : CPP.index(end, begin)]


def test_wall_action_abi_is_registered_as_a_cold_handle_setter():
    assert "void enable_wall_action_mode(at::IntArrayRef full_layers);" in HEADER
    assert "void rpu_qwen3_5_enable_wall_action_mode(" in DECLS
    assert (
        'm.def("qwen3_5_enable_wall_action_mode(int handle, '
        'int[] full_layers) -> ()",' in DISPATCH
    )
    setter = _section(
        "void Qwen3_5Model::enable_wall_action_mode(",
        "void Qwen3_5Model::set_action_io_weights(",
    )
    for exact_guard in (
        "kWallActionNumLayers",
        "kWallActionHiddenSize",
        "kWallActionIntermediateSize",
        "kWallActionNumQHeads",
        "kWallActionEffectiveKvHeads",
        "kWallActionHeadDim",
        "!has_gdn_",
        "[3, 7, 11, 15, 19, 23]",
        "action_residual_eps_ = eps_ / 16.0",
        "invalidate_model_state()",
    ):
        assert exact_guard in setter


def test_wall_uses_separate_adaptive_epsilon_and_keeps_qk_epsilon():
    adaptive = _section(
        "void Qwen3_5Model::apply_adaptive_norm(",
        "void Qwen3_5Model::apply_adaptive_residual_gate(",
    )
    assert "wall_action_mode_ ? action_residual_eps_ : eps_" in adaptive

    attention = _section(
        "void Qwen3_5Model::build_full_attention(",
        "void Qwen3_5Model::build_gdn(",
    )
    assert "action_residual_eps_" not in attention
    assert attention.count("hd, eps_") >= 4


def test_wall_zero_residual_is_persistent_and_graph_initialized():
    buffers = _section(
        "std::vector<BufferDecl> Qwen3_5Model::declare_buffers(",
        "ModelStaticConfig Qwen3_5Model::static_config(",
    )
    assert '"zero_resid", res, 1, 8, StorageClass::Persistent' in buffers

    layer = _section(
        "void Qwen3_5Model::build_layer_subgraph(",
        "void Qwen3_5Model::launch_linear(",
    )
    assert "wall_action_mode_ &&" in layer
    assert "!wall_action_prereduce_residual_gate_enabled()" in layer
    assert "layer_idx == 0" in layer
    assert "rpu_launch_memset_spm_multicore(" in layer
    assert 'addr(0, "zero_resid"), chunk.len * h' in layer


def test_wall_identity_attention_and_mlp_gate_before_residual_add():
    layer = _section(
        "void Qwen3_5Model::build_layer_subgraph(",
        "void Qwen3_5Model::launch_linear(",
    )
    assert "wall_action_mode_ && !wall_action_full_mask_[layer_idx]" in layer
    assert "apply_wall_residual_gate(" in layer

    wall_gate = _section(
        "void Qwen3_5Model::apply_wall_residual_gate(",
        "void Qwen3_5Model::emit_wall_mlp_pipeline(",
    )
    assert wall_gate.index("ValuOpType::MUL") < wall_gate.index("ValuOpType::ADD")
    assert "ValuOpType::SUB" not in wall_gate

    wall_mlp = _section(
        "void Qwen3_5Model::emit_wall_mlp_pipeline(",
        "void Qwen3_5Model::emit_action_input_projection(",
    )
    assert 'addr(0, "down"), addr(0, "zero_resid")' in wall_mlp
    assert "apply_wall_residual_gate(" in wall_mlp

    attention = _section(
        "void Qwen3_5Model::build_full_attention(",
        "void Qwen3_5Model::build_gdn(",
    )
    assert 'addr(0, "zero_resid")' in attention
    assert "wall_action_mode_ && !wall_prereduce_gate" in attention


def test_wall_fp16_io_is_exact_and_set_weights_clears_mode():
    io_setter = _section(
        "void Qwen3_5Model::set_action_io_weights(",
        "int64_t Qwen3_5Model::resolve_prefill_chunk_size(",
    )
    assert "action_dim == 26 && action_dim_pad == 64 && (action_len == 16 || action_len == 32)" in io_setter
    assert "Wall H16 requires a rows-capable source Action SDK" in io_setter

    action_step = _section(
        "at::Tensor Qwen3_5Model::forward_action_step(",
        "// ── forward: stash GDN state",
    )
    assert "Wall identity layers require zero prefix" in action_step
    assert "euler_scale == c10::Half(0.999f / 8.0f)" in action_step
    assert "euler_scale == c10::Half(0.999f / 10.0f)" in action_step
    assert "padding_velocity.sizes() == action.sizes()" in action_step
    assert "wall_action_mode_ ? delta_t : -delta_t" in action_step

    setup = _section(
        "void Qwen3_5Model::set_weights(",
        "}  // namespace v3",
    )
    assert "wall_action_mode_ = false" in setup
    assert "wall_action_full_mask_.clear()" in setup


def test_wall_prefix_and_kv_cache_envelope_is_exact():
    forward = _section(
        "at::Tensor Qwen3_5Model::forward_action(",
        "at::Tensor Qwen3_5Model::forward_action_step(",
    )
    assert "wall_full_prefix = -1" in forward
    assert "prefix <= wall_max_prefix_rows()" in forward
    assert "int64_t wall_max_prefix_rows() const { return wall_v1010_profile_ ? 512 : 384; }" in HEADER
    assert "prefix == wall_full_prefix" in forward
    for topology_guard in (
        "kc.sizes() == vc.sizes()",
        "kc.size(0) == 1",
        "kc.size(2) == 1 && kc.size(3) == 16",
        "kc.size(4) == 8 && kc.size(5) == 16",
        "kc.size(6) == 16",
        "prefix + seq_len <= k_capacity",
        "prefix + seq_len <= v_capacity",
    ):
        assert topology_guard in forward


def test_legacy_g05_add_sub_gate_path_remains_available():
    legacy = _section(
        "void Qwen3_5Model::apply_raw_residual_gate(",
        "void Qwen3_5Model::apply_wall_residual_gate(",
    )
    assert "ValuOpType::SUB" in legacy
    assert "ValuOpType::MUL" in legacy
    assert "ValuOpType::ADD" in legacy


def test_wall_swiglu_has_cold_silu_mul_fusion_arm():
    wall_mlp = _section(
        "void Qwen3_5Model::emit_wall_mlp_pipeline(",
        "void Qwen3_5Model::emit_action_input_projection(",
    )
    assert 'RPU_QWEN35_WALL_FUSED_SILU_MUL' in CPP
    assert "wall_action_fused_silu_mul_enabled" in wall_mlp
    assert "rpu_launch_silu_mul_spm_kernel(" in wall_mlp
    assert "ValuOpType::SILU" in wall_mlp
    assert "ValuOpType::MUL" in wall_mlp


def test_wall_can_prereduce_gate_into_existing_ring_residual_epilogue():
    attention = _section(
        "void Qwen3_5Model::build_full_attention(",
        "void Qwen3_5Model::build_gdn(",
    )
    wall_mlp = _section(
        "void Qwen3_5Model::emit_wall_mlp_pipeline(",
        "void Qwen3_5Model::emit_action_input_projection(",
    )
    assert 'RPU_QWEN35_WALL_PREREDUCE_RESIDUAL_GATE' in CPP
    assert "wall_action_prereduce_residual_gate_enabled" in attention
    assert "wall_action_prereduce_residual_gate_enabled" in wall_mlp
    assert "else if (action_mode_ && !wall_action_mode_)" in attention
    assert 'addr(0, "residual2"), addr(0, "residual1")' in wall_mlp
    assert 'addr(0, "zero_resid"), addr(0, "residual1")' in wall_mlp


def test_action_debug_taps_skip_uncaptured_cold_priming():
    # The first action forward is an eager prime. Fenced debug DMA is legal
    # only in the subsequent Graph, whose body writes all step/layer slots.
    for stage in (
        "action_input_debug_buf_",
        "action_layer_debug_buf_",
        "action_final_norm_debug_buf_",
        "action_velocity_debug_buf_",
        "action_state_debug_buf_",
    ):
        destination = f"{stage}.data_ptr<c10::Half>()"
        assert CPP.count(destination) == 1
        site = CPP.index(destination)
        guard_start = CPP.rfind("if (", 0, site)
        body_start = CPP.index("{", guard_start)
        guard = CPP[guard_start:body_start]
        body_prefix = CPP[body_start:site]
        assert "get_debug_export()" in guard
        assert "graph_dma::active()" in guard
        assert "}" not in body_prefix
        assert "rpu_launch_spm_copy_ddr_dma_fenced(" in body_prefix

    # Keep the shared helper fail-closed for other accidental eager callers.
    memcpy = (ROOT / "src/ops/rpu_memcpy.cpp").read_text(encoding="utf-8")
    fenced = memcpy.split("void rpu_launch_spm_copy_ddr_dma_fenced(", 1)[1]
    fenced = fenced.split("void rpu_launch_spm_copy_ddr_dma_mutable(", 1)[0]
    assert "TORCH_CHECK(graph_dma::active()" in fenced


def test_residual_scale_is_fixed_before_graphs_and_part_of_layout_identity():
    setter = _section(
        "void Qwen3_5Model::set_wall_action_residual_scale(",
        "int64_t Qwen3_5Model::resolve_prefill_chunk_size(",
    )
    assert "get_last_resolved_chunk_size() == 0" in setter
    assert "action_len_ == 32 && scale == 4.0" in setter
    assert "action_len_ == 16 && scale == 256.0" in setter
    assert "RPU_OPS_HAS_ACTION_NORMALIZATION_SCALE" in setter
    assert "invalidate_model_state()" in setter
    layout = _section(
        "int64_t Qwen3_5Model::subclass_layout_hash() const",
        "ModelStaticConfig Qwen3_5Model::static_config(",
    )
    assert "action_residual_scale_ != 4.0" in layout
    assert "detail::layout_mix(hash, static_cast<int64_t>(action_residual_scale_))" in layout
