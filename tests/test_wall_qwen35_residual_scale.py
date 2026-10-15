"""CPU gates for H16 residual representation and epsilon-preserving algebra."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from rpu_backend.adapters.wall_qwen35 import action
from rpu_backend.adapters.wall_qwen35.profile import LEGACY_PROFILE, MIDTRAIN_PROFILE


def test_physical_scale_is_backend_owned_and_legacy_layout_is_unchanged():
    assert LEGACY_PROFILE.fp16_residual_scale == 4
    assert MIDTRAIN_PROFILE.fp16_residual_scale == 256
    assert "fp16_residual_scale" not in MIDTRAIN_PROFILE.__dataclass_fields__


@pytest.mark.parametrize("magnitude", [0.0, 1e-8, 1e-5, 1.0, 1e3, 1e4, 6e4])
def test_compensated_normalization_preserves_upstream_epsilon(magnitude):
    # Independent upstream RMS equation, including rows where dropping epsilon
    # would produce a qualitatively wrong answer. No hardware approximations.
    x = torch.linspace(-1, 1, 1024, dtype=torch.float64).reshape(1, -1) * magnitude
    physical_scale = MIDTRAIN_PROFILE.fp16_residual_scale
    original = x * physical_scale
    expected = original * torch.rsqrt(original.square().mean(-1, keepdim=True) + 1e-6)
    f = physical_scale / 4
    actual = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) * f**2 + 1e-6 / 16)) * f
    torch.testing.assert_close(actual, expected, atol=1e-14, rtol=1e-14)
    assert torch.isfinite(actual).all()
    assert torch.tensor(1e-6 / physical_scale**2, dtype=torch.float16) == 0
    assert torch.tensor(1e-6 / 16, dtype=torch.float16) > 0


def test_input_weight_compensation_preserves_projection_and_output_contract(monkeypatch):
    generator = torch.Generator().manual_seed(814)
    wi = torch.randn(1024, 52, generator=generator) / 8
    wo = torch.randn(26, 1024, generator=generator) / 8
    processor = SimpleNamespace(w1=action.WallHostLinear(wi),
                                action_proj_back=action.WallHostLinear(wo))
    monkeypatch.setattr(action, "_processor", lambda _: processor)
    old_input, old_output = action._wall_fp16_io_weights(SimpleNamespace(profile=LEGACY_PROFILE))
    new_input, new_output = action._wall_fp16_io_weights(SimpleNamespace(profile=MIDTRAIN_PROFILE))
    assert torch.equal(old_input[:, :52], wi.half())
    assert torch.equal(old_output, new_output)
    x = torch.linspace(-1, 1, 52).reshape(1, 52)
    # Source input projection still performs its established post-GEMM /4.
    actual = F.linear(x, new_input[:, :52].float()) / 4 * 256
    expected = F.linear(x, wi)
    torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.01)


def test_ada_packing_scales_only_residual_gate(monkeypatch):
    # Replace only the projection primitive, keeping the production packing
    # and its 49-row contract. Distinct values catch scale/shift/gate swaps.
    raw = torch.cat((torch.full((1, 1024), 3.),
                     torch.full((1, 1024), -2.),
                     torch.full((1, 1024), 128.)), dim=-1)
    monkeypatch.setattr(action.F, "linear", lambda *args, **kwargs: raw.clone())
    projection = SimpleNamespace(weight=None, bias=None)
    expert = SimpleNamespace(profile=MIDTRAIN_PROFILE, _wall_ada_rows=(projection,) * 49)
    packed = action._adaptive_modulation_cpu(expert, torch.zeros(1, 1024))
    assert packed[:, :1024].eq(4).all()
    assert packed[:, 1024:2048].eq(-2).all()
    assert packed[:, 2048:].eq(0.5).all()
    expert.profile = LEGACY_PROFILE
    old = action._adaptive_modulation_cpu(expert, torch.zeros(1, 1024))
    assert torch.equal(old[:, :2048], packed[:, :2048])
    assert old[:, 2048:].eq(32).all()


def test_residual_add_fits_new_layout_without_changing_its_equation():
    # Synthetic finite operands whose sum crosses FP16 range under S4.
    raw_residual = torch.tensor([-40000.])
    normalized_branch = torch.tensor([-1800.], dtype=torch.float16)
    raw_gate = torch.tensor([140.])
    outputs = []
    for profile in (LEGACY_PROFILE, MIDTRAIN_PROFILE):
        scale = profile.fp16_residual_scale
        residual = (raw_residual / scale).half()
        gate = (raw_gate / scale).half()
        output = residual + normalized_branch * gate
        outputs.append(output.float() * scale)
    assert torch.isinf(outputs[0]).all()
    assert torch.isfinite(outputs[1]).all()
    expected = raw_residual + normalized_branch.float() * raw_gate
    torch.testing.assert_close(outputs[1], expected, atol=256, rtol=0)


def test_h16_rows_only_sdk_rejected_before_weight_loading(monkeypatch):
    import rpu_backend
    monkeypatch.setattr(action, "_source_action_prefix_selected", lambda: True)
    monkeypatch.setattr(rpu_backend, "_cpp_ext", SimpleNamespace(
        _source_action_enabled=lambda: True,
        _source_action_rows_available=lambda: True,
    ))
    with pytest.raises(RuntimeError, match="range-capable"):
        action.require_wall_fp16_loop_runtime(16)


def test_ces_down_scale_restores_mlp_gate_only(monkeypatch):
    from rpu_backend.adapters.wall_qwen35.profile import CES_V1010_PROFILE

    assert CES_V1010_PROFILE.fp16_action_down_scale == 4
    assert LEGACY_PROFILE.fp16_action_down_scale == MIDTRAIN_PROFILE.fp16_action_down_scale == 1
    raw = torch.cat((torch.full((1, 1024), 3.), torch.full((1, 1024), -2.),
                     torch.full((1, 1024), 128.)), dim=-1)
    monkeypatch.setattr(action.F, "linear", lambda *args, **kwargs: raw.clone())
    projection = SimpleNamespace(weight=None, bias=None)
    expert = SimpleNamespace(profile=CES_V1010_PROFILE, _wall_ada_rows=(projection,) * 49)
    packed = action._adaptive_modulation_cpu(expert, torch.zeros(1, 1024))
    # Rows 2L gate attention, rows 2L+1 gate the MLP, row 48 is the final norm.
    assert packed[0::2, 2048:].eq(0.5).all() and packed[1::2, 2048:].eq(2.0).all()
    assert packed[:, :2048].equal(torch.cat((torch.full((49, 1024), 4.),
                                             torch.full((49, 1024), -2.)), dim=-1))


def test_ces_down_scale_keeps_tp8_reduce_finite_with_same_residual_update():
    # FP32 CES layer-23 down_proj reaches ~96k: the TP8 reduce output overflows
    # FP16 before the /256 gate unless down_proj is stored /4.
    generator = torch.Generator().manual_seed(23)
    x = torch.randn(16, 6144, generator=generator) * 4
    w = torch.randn(2048, 6144, generator=generator) * 0.02
    w[:, :3072] += 10.0 * torch.sign(x[:1, :3072])  # four aligned TP8 slices
    reference = F.linear(x, w)
    assert reference.abs().max() > 65504
    # Like layer 23: every per-core partial fits FP16, only their sum does not.
    assert max(F.linear(x[:, k:k + 768], w[:, k:k + 768]).abs().max()
               for k in range(0, 6144, 768)) < 65504
    gate = torch.full((2048,), 0.75)
    for scale, finite in ((1, False), (4, True)):
        partials = [F.linear(x[:, k:k + 768].half().float(),
                             (w[:, k:k + 768] / scale).half().float()).half()
                    for k in range(0, 6144, 768)]
        reduced = sum(p.float() for p in partials).half()
        assert bool(torch.isfinite(reduced).all()) is finite
        if finite:
            update = (reduced.float() * (gate * scale / 256)).half().float()
            torch.testing.assert_close(update, reference * gate / 256, rtol=2e-3, atol=0.05)
