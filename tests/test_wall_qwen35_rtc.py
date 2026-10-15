"""Board-free RTC admission, time conditions, and public/runtime wiring."""

from types import SimpleNamespace
from contextlib import contextmanager

import pytest
from rpu_backend.adapters.wall_qwen35.profile import LEGACY_PROFILE, MIDTRAIN_PROFILE, CES_V1010_PROFILE

import torch

from rpu_backend.adapters.wall_qwen35 import action as wall
from rpu_backend.adapters.wall_qwen35.rtc import normalize_rtc_prefix, validate_rtc_prefix
from rpu_backend.api.wall_qwen35 import WallQwen35Policy


@pytest.mark.parametrize("delay", [-1, 9, True, 1.5, "2"])
def test_delay_rejects_outside_training_envelope(delay):
    with pytest.raises(ValueError, match="inference_delay"):
        validate_rtc_prefix(torch.zeros(32, 26), delay, enabled=True)


def test_prefix_requires_optin_shape_finiteness_and_owns_storage():
    prefix = torch.zeros(8, 26)
    with pytest.raises(ValueError, match="rtc_enabled"):
        validate_rtc_prefix(prefix, 1, enabled=False)
    with pytest.raises(ValueError, match="requires rtc_prefix_actions"):
        validate_rtc_prefix(None, 1, enabled=True)
    for invalid in (torch.zeros(7, 26), torch.zeros(8, 14), torch.full((8, 26), float("nan"))):
        with pytest.raises(ValueError):
            validate_rtc_prefix(invalid, 8, enabled=True)
    owned, d = validate_rtc_prefix(prefix, 8, enabled=True)
    prefix.fill_(3)
    assert owned.shape == (1, 8, 26) and d == 8 and owned.eq(0).all()
    assert validate_rtc_prefix(None, 0, enabled=False) == (None, 0)


def test_normalization_extrapolates_and_roundtrips_without_clamp():
    prefix = torch.linspace(-10, 10, 8 * 26).reshape(1, 8, 26)
    minimum, delta = torch.full((26,), -1.0), torch.full((26,), 2.0)
    normalized = normalize_rtc_prefix(prefix, minimum, delta)
    assert normalized.min() < -1 and normalized.max() > 1
    torch.testing.assert_close((normalized + 1) * delta / 2 + minimum, prefix)
    with pytest.raises(ValueError, match="FP16"):
        normalize_rtc_prefix(prefix * 1e10, minimum, delta)


@pytest.mark.parametrize("num_steps", [8, 10])
def test_modulation_has_exact_clean_tau_one_and_original_suffix_schedule(monkeypatch, num_steps):
    seen = []
    def time_condition(_expert, time):
        seen.append(float(time.item()))
        return time
    monkeypatch.setattr(wall, "wall_qwen35_host_time_condition", time_condition)
    monkeypatch.setattr(wall, "_adaptive_modulation_cpu",
                        lambda _expert, time: torch.full((49, 3072), time.item()))
    expert = SimpleNamespace(_rpu_qwen3_5=SimpleNamespace(action_num_flow_steps=num_steps))
    pair = wall._wall_rtc_modulation_cpu(expert)
    assert pair.shape == (num_steps, 49, 2, 3072)
    assert pair[:, :, 0].eq(1).all()
    expected = (torch.linspace(0, 1, num_steps + 1) * .999)[:num_steps]
    torch.testing.assert_close(pair[:, 0, 1, 0], expected.half(), rtol=0, atol=0)
    assert seen == [1.0, *expected.tolist()]


@pytest.mark.parametrize("delay,gap,expected_first_lane", [
    (0, 10, tuple(range(241, 257))),
    (3, 10, (231, 232, 233, *range(244, 257))),
    (0, 0, tuple(range(231, 247))),
    (3, 0, tuple(range(231, 247))),
])
def test_action_rope_gap_matches_unpinned_training_positions(
    delay, gap, expected_first_lane,
):
    # Independent integer position oracle: clean tokens retain 231..233 at D3;
    # all other flow tokens receive gap10. D0 has no clean tokens at all.
    positions = torch.arange(231, 247).expand(3, 16).clone()
    original = positions.clone()
    expected = torch.tensor(expected_first_lane).expand(3, 16)
    actual = wall._wall_action_rope_positions(
        positions, inference_delay=delay, rope_gap=gap,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(positions, original)
    assert (actual is positions) == (gap == 0)


def test_native_rtc_guard_rejects_stale_abi_before_weights(monkeypatch):
    import rpu_backend
    monkeypatch.setenv("WALL_QWEN35_OPT", "1")
    monkeypatch.setattr(rpu_backend, "_cpp_ext", SimpleNamespace(), raising=False)
    with pytest.raises(RuntimeError, match="wall_action_rtc_abi=1"):
        wall.require_wall_rtc_runtime()
    monkeypatch.setenv("WALL_QWEN35_OPT", "0")
    with pytest.raises(ValueError, match="OPT=1"):
        WallQwen35Policy.from_checkpoint("/unread", rtc_enabled=True)


def test_public_rtc_validation_precedes_runtime_and_d0_preserves_call_contract():
    calls = []
    def predict(**kwargs):
        calls.append(kwargs)
        return torch.zeros(1, 32, 26)
    policy = WallQwen35Policy.__new__(WallQwen35Policy)
    policy._profile = SimpleNamespace(profile=LEGACY_PROFILE)
    policy._runtime = SimpleNamespace(predict_action_chunk=predict)
    policy._closed = False
    policy._rtc_enabled = True
    inputs = dict(images={k: object() for k in ("face_view", "left_wrist_view", "right_wrist_view")},
                  instruction="Pick a package", proprioception=torch.zeros(26))
    with pytest.raises(ValueError):
        policy.predict_action_chunk(**inputs, inference_delay=1)
    assert not calls
    policy.predict_action_chunk(**inputs)
    assert "inference_delay" not in calls[-1] and "rtc_prefix_actions" not in calls[-1]
    prefix = torch.randn(8, 26)
    policy.predict_action_chunk(**inputs, rtc_prefix_actions=prefix, inference_delay=8)
    assert calls[-1]["inference_delay"] == 8
    prefix.zero_()
    assert calls[-1]["rtc_prefix_actions"].ne(0).any()


def test_rtc_cannot_enlarge_sdk_pool_after_native_import(monkeypatch):
    import rpu_backend
    monkeypatch.setenv("WALL_QWEN35_OPT", "1")
    for name in ("qwen3_5_enable_wall_action_rtc", "qwen3_5_set_wall_action_rtc_context", "qwen3_5_wall_action_rtc_loop"):
        monkeypatch.setattr(torch.ops.rpu, name, object(), raising=False)
    extension = SimpleNamespace(wall_action_rtc_abi=1,
        _source_action_fusion_enabled=lambda: False,
        get_lkn_batch_config=lambda: [65536, 16, 128, 131072, 32, 256])
    monkeypatch.setattr(rpu_backend, "_cpp_ext", extension, raising=False)
    with pytest.raises(RuntimeError, match="before importing"):
        wall.require_wall_rtc_runtime()
    extension.get_lkn_batch_config = lambda: [131072, 32, 256] * 2
    monkeypatch.setenv("RPU_QWEN35_ACTION_FUSION", "0")
    monkeypatch.setenv("RPU_QWEN35_WALL_PREREDUCE_RESIDUAL_GATE", "0")
    wall.require_wall_rtc_runtime()
    monkeypatch.setenv("RPU_QWEN35_ACTION_FUSION", "false")
    with pytest.raises(RuntimeError, match="FUSION=0"):
        wall.require_wall_rtc_runtime()


@pytest.mark.parametrize("current_selector", [None, "0"])
def test_rtc_rejects_fusion_frozen_on_even_when_environment_allows_it(
    monkeypatch, current_selector
):
    import os
    import rpu_backend

    monkeypatch.setenv("WALL_QWEN35_OPT", "1")
    monkeypatch.setenv("RPU_QWEN35_WALL_PREREDUCE_RESIDUAL_GATE", "0")
    if current_selector is None:
        monkeypatch.delenv("RPU_QWEN35_ACTION_FUSION", raising=False)
    else:
        monkeypatch.setenv("RPU_QWEN35_ACTION_FUSION", current_selector)
    for name in ("qwen3_5_enable_wall_action_rtc",
                 "qwen3_5_set_wall_action_rtc_context", "qwen3_5_wall_action_rtc_loop"):
        monkeypatch.setattr(torch.ops.rpu, name, object(), raising=False)
    # Native import captured fusion=True before the caller unset or changed
    # the environment. Admission must reject before it can construct a model.
    extension = SimpleNamespace(
        wall_action_rtc_abi=1,
        get_lkn_batch_config=lambda: [131072, 32, 256] * 2,
        _source_action_fusion_enabled=lambda: True,
    )
    monkeypatch.setattr(rpu_backend, "_cpp_ext", extension, raising=False)
    with pytest.raises(RuntimeError, match="native Action fusion is already enabled"):
        wall.require_wall_rtc_runtime()
    assert os.environ.get("RPU_QWEN35_ACTION_FUSION") == current_selector


@pytest.mark.parametrize("horizon,rtc_program,admitted", [
    (16, True, True), (32, True, False), (16, False, False), (None, True, False),
])
def test_rtc_keeps_action_fusion_only_with_the_h16_fused_rtc_program(
    monkeypatch, horizon, rtc_program, admitted
):
    import rpu_backend

    monkeypatch.setenv("WALL_QWEN35_OPT", "1")
    monkeypatch.setenv("RPU_QWEN35_ACTION_FUSION", "1")
    monkeypatch.setenv("RPU_QWEN35_WALL_PREREDUCE_RESIDUAL_GATE", "0")
    for name in ("qwen3_5_enable_wall_action_rtc",
                 "qwen3_5_set_wall_action_rtc_context", "qwen3_5_wall_action_rtc_loop"):
        monkeypatch.setattr(torch.ops.rpu, name, object(), raising=False)
    monkeypatch.setattr(rpu_backend, "_cpp_ext", SimpleNamespace(
        wall_action_rtc_abi=1,
        get_lkn_batch_config=lambda: [131072, 32, 256] * 2,
        _source_action_fusion_enabled=lambda: True,
        _source_action_fusion_rtc_available=lambda: rtc_program,
    ), raising=False)
    if admitted:
        wall.require_wall_rtc_runtime(horizon)
        # The pre-reduce gate still applies one gate to every row.
        monkeypatch.setenv("RPU_QWEN35_WALL_PREREDUCE_RESIDUAL_GATE", "1")
        with pytest.raises(RuntimeError, match="PREREDUCE_RESIDUAL_GATE=0"):
            wall.require_wall_rtc_runtime(horizon)
    else:
        with pytest.raises(RuntimeError, match="native Action fusion is already enabled"):
            wall.require_wall_rtc_runtime(horizon)


def test_rtc_rejects_missing_native_fusion_query(monkeypatch):
    import rpu_backend

    monkeypatch.setenv("WALL_QWEN35_OPT", "1")
    monkeypatch.setenv("RPU_QWEN35_ACTION_FUSION", "0")
    monkeypatch.setenv("RPU_QWEN35_WALL_PREREDUCE_RESIDUAL_GATE", "0")
    for name in ("qwen3_5_enable_wall_action_rtc",
                 "qwen3_5_set_wall_action_rtc_context", "qwen3_5_wall_action_rtc_loop"):
        monkeypatch.setattr(torch.ops.rpu, name, object(), raising=False)
    monkeypatch.setattr(rpu_backend, "_cpp_ext", SimpleNamespace(
        wall_action_rtc_abi=1,
        get_lkn_batch_config=lambda: [131072, 32, 256] * 2,
    ), raising=False)
    with pytest.raises(RuntimeError, match="rebuilt.*frozen Action fusion preflight"):
        wall.require_wall_rtc_runtime()


def test_runtime_normalizes_before_model_and_restores_exact_physical_prefix(monkeypatch):
    from rpu_backend.adapters.wall_qwen35 import runtime as module
    instance = module.WallQwen35Runtime.__new__(module.WallQwen35Runtime)
    instance.profile, instance.action_horizon = LEGACY_PROFILE, 32
    instance._installed, instance._closed, instance.rtc_enabled = True, False, True
    instance.wall_qwen35_opt = True
    instance._action_min, instance._action_delta = torch.full((26,), -1.), torch.full((26,), 2.)
    instance.action_expert = SimpleNamespace(profile=LEGACY_PROFILE, action_horizon=32, _rpu_qwen3_5=SimpleNamespace(action_prefix_bucket=64))
    instance.base_model = None
    instance._prepare = lambda **kw: SimpleNamespace(dof_mask=torch.tensor([1]*20+[0]*6),
                                                     action_position_ids=None, prefix_length=60)
    instance._build_prefix = lambda prepared: None
    captured = []
    def loop(expert, **kw):
        captured.append(kw)
        result = torch.zeros(1, 32, 26)
        result[:, :kw["inference_delay"]] = kw["rtc_prefix_actions"].half().float()
        return result
    monkeypatch.setattr(module, "_wall_modules", lambda: (None, SimpleNamespace(run_wall_qwen35_action_loop=loop)))
    prefix = torch.linspace(-2.1, 3.1, 8 * 26).reshape(8, 26)
    result = instance.predict_action_chunk(images={}, instruction="WRC", state=torch.zeros(26),
                                           rtc_prefix_actions=prefix, inference_delay=8)
    assert captured[0]["inference_delay"] == 8
    torch.testing.assert_close(captured[0]["rtc_prefix_actions"], prefix.unsqueeze(0))
    torch.testing.assert_close(result["actions"][:, :8], prefix.unsqueeze(0), rtol=0, atol=0)
    assert result["extra"]["inference_delay"] == 8
    instance._build_prefix = lambda _: pytest.fail("bad RTC input must reject before model execution")
    with pytest.raises(ValueError):
        instance.predict_action_chunk(images={}, instruction="WRC", state=torch.zeros(26), inference_delay=9)


@pytest.mark.parametrize("profile", [LEGACY_PROFILE, MIDTRAIN_PROFILE, CES_V1010_PROFILE])
@pytest.mark.parametrize("num_steps", [8, 10])
def test_rtc_graph_host_wiring_d8_d0_d8_updates_owned_prefix(monkeypatch, profile, num_steps):
    """Exercise actual host orchestration; the fake op does not claim RPU parity."""
    import rpu_backend
    entries, contexts, payloads, rotary_positions = set(), [], [], []
    class Cache:
        def lookup(self, signature):
            return True if tuple(signature.dyn_dims) in entries else None
        def is_frozen(self):
            return False
        @contextmanager
        def capture(self, signature):
            entries.add(tuple(signature.dyn_dims))
            yield
    state = SimpleNamespace(action_rtc_enabled=True, action_one_graph=True, action_num_flow_steps=num_steps,
                            action_max_prefix_length=profile.max_prefix_length,
                            action_graph_cache=Cache(), action_prefix_source=False,
                            action_k_caches=[], action_v_caches=[], handle=17)
    horizon = profile.action_horizon
    expert = SimpleNamespace(profile=profile, action_horizon=horizon, _rpu_qwen3_5=state, _wall_qwen35_action_ready=True, training=False)
    monkeypatch.setattr(rpu_backend, "graph", SimpleNamespace(GraphSignature=lambda **kw: SimpleNamespace(**kw)))
    monkeypatch.setattr(wall, "_copy_physical_prefix", lambda *a: [])
    monkeypatch.setattr(wall, "_ensure_action_rope",
                        lambda _state, positions: rotary_positions.append(positions.clone()))
    monkeypatch.setattr(wall, "_wall_loop_modulation", lambda _: torch.zeros(num_steps, 49, 3072))
    monkeypatch.setattr(wall, "_wall_rtc_loop_modulation", lambda _: torch.zeros(num_steps, 49, 2, 3072))
    original_to = torch.Tensor.to
    def cpu_to(tensor, *args, **kwargs):
        if args == ("rpu",):
            return tensor.clone()
        return original_to(tensor, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, "to", cpu_to)
    monkeypatch.setattr(torch.ops.rpu, "qwen3_5_set_wall_action_rtc_context",
                        lambda handle, real, bucket, d: contexts.append((real, bucket, d)), raising=False)
    monkeypatch.setattr(torch.ops.rpu, "qwen3_5_set_wall_action_prefix_bucket",
                        lambda handle, real, bucket: contexts.append((real, bucket, 0)), raising=False)
    def ordinary(handle, packed, keep, padding, output, *args):
        output.copy_(packed)
        return output
    def rtc(handle, packed, keep, padding, output, dt, modulation, kc, vc, lens, steps, prefix, delay):
        assert steps == num_steps and modulation.shape == (num_steps, 49, 2, 3072)
        payloads.append(prefix)
        output.copy_(packed)
        output[:, :delay] = prefix[:, :delay]
        return output
    monkeypatch.setattr(torch.ops.rpu, "qwen3_5_wall_action_loop", ordinary, raising=False)
    monkeypatch.setattr(torch.ops.rpu, "qwen3_5_wall_action_rtc_loop", rtc, raising=False)
    prefix_len = 442 if profile is CES_V1010_PROFILE else 60
    bucket = 448 if profile is CES_V1010_PROFILE else 64
    inputs = dict(action=torch.zeros(1, horizon, 26), dof_mask=torch.tensor([1]*20+[0]*6),
                  padding_velocity=torch.zeros(1, horizon, 26), prefix_cache=None,
                  position_ids=torch.arange(20, 20 + horizon), prefix_len=prefix_len)
    first = wall.run_wall_qwen35_action_loop(expert, **inputs, rtc_prefix_actions=torch.ones(8, 26), inference_delay=8)
    zero = wall.run_wall_qwen35_action_loop(expert, **inputs)
    last = wall.run_wall_qwen35_action_loop(expert, **inputs, rtc_prefix_actions=torch.full((8, 26), 2.), inference_delay=8)
    assert contexts == [(prefix_len, bucket, 8), (prefix_len, bucket, 0), (prefix_len, bucket, 8)]
    assert len(entries) == 2
    assert payloads[0].data_ptr() != payloads[-1].data_ptr()
    assert first[:, :8].eq(1).all() and last[:, :8].eq(2).all() and zero.eq(0).all()
    assert payloads[-1][:, :8, 26:52].eq(inputs["dof_mask"].half()).all()
    expected_pinned = torch.tensor([
        20 + token + (profile.rtc_rope_gap if token >= 8 else 0)
        for token in range(horizon)
    ]).expand(3, horizon)
    expected_plain = torch.arange(20 + profile.rtc_rope_gap,
                                  20 + profile.rtc_rope_gap + horizon).expand(3, horizon)
    assert torch.equal(rotary_positions[0], expected_pinned)
    assert torch.equal(rotary_positions[1], expected_plain)
    assert torch.equal(rotary_positions[2], expected_pinned)


def test_rtc_execution_budget_and_cold_admission(monkeypatch):
    from rpu_backend.adapters.wall_qwen35.execution import configure_wall_qwen35_execution
    import os
    configure_wall_qwen35_execution(True, rtc_enabled=True)
    assert os.environ["RPU_GRAPH_MAX_SEGMENT_ENTRIES"] == "32768"
    assert os.environ["LKN_MAX_BATCH_ENTRIES"] == "131072"
    assert os.environ["LKN_KD_BUF_MB"] == "32"
    assert os.environ["LKN_INSTR_BUF_MB"] == "256"
    configure_wall_qwen35_execution(True)
    assert os.environ["RPU_GRAPH_MAX_SEGMENT_ENTRIES"] == "32768"
    with pytest.raises(ValueError, match="OPT=1"):
        configure_wall_qwen35_execution(False, rtc_enabled=True)
