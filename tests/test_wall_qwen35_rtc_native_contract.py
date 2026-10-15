"""Board-free guards for the host RTC graph extension; board gates stay pending."""

from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
CPP = (ROOT / "src/fused/rpu_qwen3_5_model.cpp").read_text()


def section(start, end):
    begin = CPP.index(start)
    return CPP[begin:CPP.index(end, begin)]


def test_rtc_admission_is_cold_bounded_and_d0_has_original_modulation():
    admit = section("void Qwen3_5Model::enable_wall_action_rtc()", "// Per-forward prefill M-RoPE")
    assert "get_last_resolved_chunk_size() == 0" in admit
    assert "!wall_action_fusion_" in admit
    assert "!wall_action_prereduce_residual_gate_enabled()" in admit
    assert "delay >= 0 && delay <= 8" in admit
    step = section("at::Tensor Qwen3_5Model::forward_action_step(", "// ── forward: stash GDN state")
    assert "rtc_delay == wall_action_rtc_delay_" in step
    assert "rtc_delay == 0 && loop_active && adaptive_mod.dim() == 3" in step
    assert "rtc_delay > 0 && adaptive_mod.dim() == 4" in step
    assert "adaptive_mod.size(2) == 2" in step
    assert "num_steps == 8 || num_steps == 10" in step
    loop = CPP[CPP.index("at::Tensor rpu_qwen3_5_wall_action_rtc_loop("):]
    assert "rtc_delay >= 1 && rtc_delay <= 8" in loop
    assert "num_steps == 8 || num_steps == 10" in loop


def test_rtc_uses_request_mutable_prefix_and_preserves_euler_entry_exit_pin():
    step = section("at::Tensor Qwen3_5Model::forward_action_step(", "// ── forward: stash GDN state")
    assert "wall_action_rtc_prefix_ref_ = rtc_prefix" in step
    assert "RpuGetDevAddr(rtc_prefix.data_ptr<c10::Half>())" in step
    assert "rpu_ddr_flush_force_sized(" in step
    assert "rtc_prefix.data_ptr<c10::Half>(), rtc_prefix.nbytes()" in step
    pin = section("void Qwen3_5Model::pin_wall_rtc_prefix()", "void Qwen3_5Model::emit_action_input_projection()")
    assert "rpu_launch_ddr_broadcast_spm_dma_mutable" in pin
    assert "&wall_action_rtc_prefix_live_base_" in pin
    assert "wall_action_rtc_delay_ * action_dim_pad_" in pin
    entry = section("void Qwen3_5Model::emit_action_input_projection()", "void Qwen3_5Model::emit_action_output_projection()")
    assert entry.index("pin_wall_rtc_prefix();") < entry.index("qwen35_action_source::linear(")
    assert 'addr(0, "action_padding_velocity"), 1' in entry
    assert "wall_action_rtc_zero_, 0" in entry
    exit_ = section("void Qwen3_5Model::emit_action_output_projection()", "// ── build_full_attention:")
    assert exit_.index("wall_action_rtc_zero_, 0") < exit_.index("qwen35_action_source::euler_update(")
    assert exit_.index("qwen35_action_source::euler_update(") < exit_.index("pin_wall_rtc_prefix();")
    assert exit_.index("pin_wall_rtc_prefix();") < exit_.index("rpu_launch_spm_copy_ddr_dma_mutable(")


def test_clean_and_step_modulation_reach_all_ada_sites_without_small_gemms():
    load = section("void Qwen3_5Model::load_adaptive_mod_row(", "void Qwen3_5Model::apply_adaptive_norm(")
    # One broadcast per Euler step loads every [clean, step] row pair.
    assert "if (row != 0) return;" in load
    assert "step * rows * row_elems * static_cast<int64_t>(sizeof(c10::Half))" in load
    assert 'rows * row_elems, addr(0, "adaptive_mod_step"), NUM_CORES' in load
    assert "return wall_action_rtc_delay_ > 0 ? 2 : 1;" in load
    assert "adaptive_mod_row_ * pair + (pair == 2 && !clean ? 1 : 0)" in load
    norm = section("void Qwen3_5Model::apply_adaptive_norm(", "void Qwen3_5Model::apply_adaptive_residual_gate(")
    gate = section("void Qwen3_5Model::apply_wall_residual_gate(", "void Qwen3_5Model::emit_wall_mlp_pipeline(")
    for body in (norm, gate):
        assert body.index("adaptive_mod_addr(/*clean=*/true)") < body.index("adaptive_mod_addr(), output")
        assert "rpu_launch_spm_local_copy_dma(" in body
        assert "wall_action_rtc_delay_ * h" in body
        assert "launch_linear(" not in body
    assert "qwen35_action_source::adaptive_rmsnorm(" in norm
    assert "qwen35_action_source::residual_gate(" in gate
    buffers = section("std::vector<BufferDecl> Qwen3_5Model::declare_buffers(", "ModelStaticConfig Qwen3_5Model::static_config()")
    assert '"action_rtc_scratch", A(action_len_ * h * DWIDTH), 1, 8' in buffers
    assert '"adaptive_mod_step", A((2 * nl + 1) * 2 * 3 * h * DWIDTH), 0, 9' in buffers
    assert "if (action_mode_ && !wall_action_rtc_enabled_) {" in buffers
    assert "if (wall_action_rtc_enabled_) hash = detail::layout_mix" in buffers


def test_mask_refresh_resets_d0_and_keeps_asymmetric_rtc_boundary():
    setter = section("void Qwen3_5Model::set_wall_action_prefix_bucket(", "void Qwen3_5Model::enable_wall_action_rtc()")
    assert "wall_action_rtc_delay_ = 0" in setter
    rtc = section("void Qwen3_5Model::set_wall_action_rtc_context(", "// Per-forward prefill M-RoPE")
    assert "set_wall_action_prefix_bucket(prefix_len, bucket_len)" in rtc
    assert "host_mask.narrow(0, 0, delay)" in rtc
    assert ".narrow(1, bucket_len + delay, action_len_ - delay)" in rtc
    assert "sdpa_stable_mask_cache()" in rtc


@pytest.mark.parametrize("delay", (1, 4, 8))
def test_rtc_attention_reference_prevents_suffix_to_prefix_leak(delay):
    """Changing only denoising suffix must leave clean-prefix attention fixed."""
    generator = torch.Generator().manual_seed(90210)
    real_prefix, bucket = 61, 64
    q = torch.randn(1, 2, 32, 16, generator=generator)
    k = torch.randn(1, 2, bucket + 32, 16, generator=generator)
    v = torch.randn(k.shape, generator=generator)
    mask = torch.zeros(32, bucket + 32)
    mask[:, real_prefix:bucket] = -torch.inf
    mask[:delay, bucket + delay:] = -torch.inf
    before = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    changed = v.clone()
    changed[:, :, bucket + delay:] += 10
    after = torch.nn.functional.scaled_dot_product_attention(q, k, changed, attn_mask=mask)
    torch.testing.assert_close(before[:, :, :delay], after[:, :, :delay], atol=0, rtol=0)
    assert not torch.equal(before[:, :, delay:], after[:, :, delay:])
