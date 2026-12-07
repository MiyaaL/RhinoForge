"""CPU-only unit tests for T3B-1 host metadata & DDR upload caching."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from rpu_backend.adapters.qwen3_5 import text as qwen35_text
from rpu_backend.adapters.wall_qwen35 import action as wall_action
from rpu_backend.adapters.wall_qwen35.profile import CES_V1010_PROFILE


def _reference_pack(action, dof_mask, padding_velocity):
    a, m, pv = wall_action.validate_wall_qwen35_euler_profile(
        action, dof_mask, padding_velocity
    )
    ah = wall_action._finite_half(a, "Wall action")
    mh = m.half()
    ph = wall_action._finite_half(pv, "Wall padding velocity")
    packed = F.pad(torch.cat((ah, mh.expand_as(ah)), dim=-1), (0, 12))
    keep = F.pad(mh.reshape(26), (0, 38))
    padding = F.pad(ph * (1 - mh), (0, 38))
    return packed.contiguous(), keep.contiguous(), padding.contiguous()


@pytest.mark.parametrize("horizon", [16, 32])
@pytest.mark.parametrize(
    "mask_shape,mask_dtype",
    [
        ((26,), torch.int64),
        ((1, 26), torch.float32),
        ((1, 1, 26), torch.bool),
        ((26,), torch.bfloat16),
    ],
)
def test_pack_wall_fp16_loop_inputs_bit_exact_and_independent(
    horizon, mask_shape, mask_dtype
):
    gen = torch.Generator().manual_seed(700 + horizon)
    x = torch.randn(1, horizon, 26, generator=gen, dtype=torch.float32) * 3.0
    # Include negative values, exact zero, and subnormal boundaries so -0.0 and
    # rounding parity are verified at the uint16 bit level.
    x[0, 0, :6] = torch.tensor([-0.0, 0.0, -1.5, 2**-24, 1.0 + 2**-11, -65504.0])
    pv = torch.randn(1, horizon, 26, generator=gen, dtype=torch.float32) * 5.0
    pv[0, 0, :4] = torch.tensor([-3.5, -0.0, 0.0, 65504.0])
    raw_mask = torch.tensor([1] * 20 + [0] * 6, dtype=mask_dtype).reshape(mask_shape)

    ref_p, ref_k, ref_pv = _reference_pack(x, raw_mask, pv)
    got_p, got_k, got_pv = wall_action._pack_wall_fp16_loop_inputs(x, raw_mask, pv)

    assert torch.equal(got_p.view(torch.uint16), ref_p.view(torch.uint16))
    assert torch.equal(got_k.view(torch.uint16), ref_k.view(torch.uint16))
    assert torch.equal(got_pv.view(torch.uint16), ref_pv.view(torch.uint16))

    # Non-contiguous input and float64 double-rounding parity.
    x_nc = x.transpose(1, 2).contiguous().transpose(1, 2)
    pv_f64 = pv.double()
    ref_p2, ref_k2, ref_pv2 = _reference_pack(x_nc, raw_mask, pv_f64)
    got_p2, got_k2, got_pv2 = wall_action._pack_wall_fp16_loop_inputs(
        x_nc, raw_mask, pv_f64
    )
    assert torch.equal(got_p2.view(torch.uint16), ref_p2.view(torch.uint16))
    assert torch.equal(got_k2.view(torch.uint16), ref_k2.view(torch.uint16))
    assert torch.equal(got_pv2.view(torch.uint16), ref_pv2.view(torch.uint16))

    # Storage independence (mutating caller inputs or returned keep must not alias).
    x.fill_(9.0)
    pv.fill_(9.0)
    got_k.fill_(7.0)
    assert torch.equal(got_p.view(torch.uint16), ref_p.view(torch.uint16))
    assert torch.equal(got_pv.view(torch.uint16), ref_pv.view(torch.uint16))
    _, got_k_again, _ = wall_action._pack_wall_fp16_loop_inputs(
        torch.zeros(1, horizon, 26), raw_mask, torch.zeros(1, horizon, 26)
    )
    assert torch.equal(got_k_again.view(torch.uint16), ref_k.view(torch.uint16))


def test_pack_wall_fp16_loop_inputs_preserves_exact_error_messages():
    ok = torch.zeros(1, 16, 26)
    mask = torch.ones(26)
    with pytest.raises(ValueError, match="Wall Euler action must contain only finite values"):
        wall_action._pack_wall_fp16_loop_inputs(
            torch.full((1, 16, 26), float("nan")), mask, ok
        )
    with pytest.raises(ValueError, match="Wall action is not finite after FP16 conversion"):
        wall_action._pack_wall_fp16_loop_inputs(
            torch.full((1, 16, 26), 1e10), mask, ok
        )
    with pytest.raises(ValueError, match="Wall padding_velocity must contain only finite values"):
        wall_action._pack_wall_fp16_loop_inputs(
            ok, mask, torch.full((1, 16, 26), float("inf"))
        )
    with pytest.raises(ValueError, match="Wall padding velocity is not finite after FP16 conversion"):
        wall_action._pack_wall_fp16_loop_inputs(
            ok, mask, torch.full((1, 16, 26), 1e10)
        )
    with pytest.raises(ValueError, match="zero or one"):
        wall_action._pack_wall_fp16_loop_inputs(ok, torch.full((26,), 2.0), ok)


def test_action_mask_keep_signature_and_sentinel_caches(monkeypatch):
    import rpu_backend

    sig_builds = []

    def make_sig(**kw):
        sig_builds.append(kw)
        return (
            kw["op_id"],
            tuple(kw["shapes"]),
            tuple(kw["dyn_dims"]),
        )

    monkeypatch.setattr(rpu_backend.graph, "GraphSignature", make_sig)
    monkeypatch.setattr(torch.rpu, "get_debug_export", lambda: False)

    class Cache:
        def __init__(self):
            self.entries = set()

        def lookup(self, sig):
            return True if sig in self.entries else None

        def is_frozen(self):
            return False

        @contextlib.contextmanager
        def capture(self, sig):
            self.entries.add(sig)
            yield

    state = SimpleNamespace(
        action_rtc_enabled=True,
        action_one_graph=True,
        action_num_flow_steps=4,
        action_max_prefix_length=512,
        action_graph_cache=Cache(),
        action_prefix_source=False,
        action_k_caches=[],
        action_v_caches=[],
        action_mask_key=None,
        action_sig_cache={},
        action_keep_rpu_cache=None,
        action_nan_sentinel=None,
        handle=23,
    )
    expert = SimpleNamespace(
        profile=CES_V1010_PROFILE,
        action_horizon=16,
        _rpu_qwen3_5=state,
        _wall_qwen35_action_ready=True,
        training=False,
    )

    to_rpu_shapes = []
    original_to = torch.Tensor.to

    def tracked_to(tensor, *args, **kwargs):
        if args == ("rpu",):
            to_rpu_shapes.append(tuple(tensor.shape))
            return tensor.clone()
        return original_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", tracked_to)
    monkeypatch.setattr(wall_action, "_copy_physical_prefix", lambda *a: [464] * 24)
    monkeypatch.setattr(wall_action, "_ensure_action_rope", lambda *a: None)
    monkeypatch.setattr(
        wall_action, "_wall_loop_modulation", lambda _: torch.zeros(4, 49, 3072)
    )
    monkeypatch.setattr(
        wall_action, "_wall_rtc_loop_modulation", lambda _: torch.zeros(4, 49, 2, 3072)
    )

    mask_calls = []
    fail_next = {"bucket": False}

    def set_bucket(handle, p, b):
        if fail_next["bucket"]:
            fail_next["bucket"] = False
            raise RuntimeError("transient mask error")
        mask_calls.append(("d0", p, b, 0))

    def set_rtc(handle, p, b, d):
        mask_calls.append(("rtc", p, b, d))

    monkeypatch.setattr(
        torch.ops.rpu, "qwen3_5_set_wall_action_prefix_bucket", set_bucket, raising=False
    )
    monkeypatch.setattr(
        torch.ops.rpu, "qwen3_5_set_wall_action_rtc_context", set_rtc, raising=False
    )
    monkeypatch.setattr(
        torch.ops.rpu,
        "qwen3_5_wall_action_loop",
        lambda h, packed, keep, padding, out, *a: out.copy_(packed),
        raising=False,
    )
    monkeypatch.setattr(
        torch.ops.rpu,
        "qwen3_5_wall_action_rtc_loop",
        lambda h, packed, keep, padding, out, *a: out.copy_(packed),
        raising=False,
    )

    mask_a = torch.tensor([1] * 20 + [0] * 6)
    mask_b = torch.tensor([1] * 14 + [0] * 12)
    base_kw = dict(
        action=torch.zeros(1, 16, 26),
        padding_velocity=torch.zeros(1, 16, 26),
        position_ids=torch.arange(300, 316),
        prefix_cache=object(),
    )

    # 3 consecutive identical D0 calls -> mask uploaded once, keep uploaded once, sig built once.
    for _ in range(3):
        wall_action.run_wall_qwen35_action_loop(
            expert, **base_kw, dof_mask=mask_a, prefix_len=456
        )
    assert mask_calls == [("d0", 456, 464, 0)]
    assert len(sig_builds) == 1
    assert to_rpu_shapes.count((64,)) == 1
    sentinel_id = id(state.action_nan_sentinel)

    # Change prefix_len within same bucket -> mask refreshed, signature & keep & sentinel reused!
    wall_action.run_wall_qwen35_action_loop(
        expert, **base_kw, dof_mask=mask_a, prefix_len=452
    )
    assert mask_calls == [("d0", 456, 464, 0), ("d0", 452, 464, 0)]
    assert len(sig_builds) == 1
    assert to_rpu_shapes.count((64,)) == 1
    assert id(state.action_nan_sentinel) == sentinel_id

    # Switch to RTC delay=3 twice -> uploaded once on first delay=3, skipped on second.
    for _ in range(2):
        wall_action.run_wall_qwen35_action_loop(
            expert,
            **base_kw,
            dof_mask=mask_a,
            prefix_len=452,
            rtc_prefix_actions=torch.ones(3, 26),
            inference_delay=3,
        )
    assert mask_calls[-1] == ("rtc", 452, 464, 3)
    assert len(mask_calls) == 3
    assert len(sig_builds) == 2

    # Switch dof_mask -> keep re-uploaded once.
    wall_action.run_wall_qwen35_action_loop(
        expert,
        **base_kw,
        dof_mask=mask_b,
        prefix_len=452,
        rtc_prefix_actions=torch.ones(3, 26),
        inference_delay=3,
    )
    assert to_rpu_shapes.count((64,)) == 2
    assert len(mask_calls) == 3  # mask key unchanged

    # Fail-closed: error while switching back to D0 leaves action_mask_key=None so retry runs setter.
    fail_next["bucket"] = True
    with pytest.raises(RuntimeError, match="transient mask error"):
        wall_action.run_wall_qwen35_action_loop(
            expert, **base_kw, dof_mask=mask_b, prefix_len=452
        )
    assert state.action_mask_key is None
    wall_action.run_wall_qwen35_action_loop(
        expert, **base_kw, dof_mask=mask_b, prefix_len=452
    )
    assert mask_calls[-1] == ("d0", 452, 464, 0)
    assert state.action_mask_key == (452, 464, 0)


def test_action_rope_multi_entry_cache_and_fail_closed(monkeypatch):
    builds = []
    uploads = []
    fail_next = {"upload": False}

    def fake_build(pos):
        builds.append(int(pos[0, 0]))
        val = float(pos[0, 0])
        return torch.full((16, 32), val, dtype=torch.float16), torch.full(
            (16, 32), -val, dtype=torch.float16
        )

    def fake_upload(handle, cos, sin):
        if fail_next["upload"]:
            fail_next["upload"] = False
            raise RuntimeError("rope upload error")
        uploads.append((handle, float(cos[0, 0])))

    monkeypatch.setattr(wall_action, "_build_action_rope_tables", fake_build)
    monkeypatch.setattr(
        torch.ops.rpu, "qwen3_5_set_prefill_rope", fake_upload, raising=False
    )

    state = SimpleNamespace(
        handle=11, action_horizon=16, action_rope_cache=None, action_rope_tables={}
    )
    pos_a = torch.arange(300, 316).expand(3, 16).contiguous()
    pos_b = torch.arange(310, 326).expand(3, 16).contiguous()

    wall_action._ensure_action_rope(state, pos_a)
    wall_action._ensure_action_rope(state, pos_a)  # active hit: skip build & upload
    wall_action._ensure_action_rope(state, pos_b)  # new: build & upload
    wall_action._ensure_action_rope(state, pos_a)  # table hit: skip build, still upload!

    assert builds == [300, 310]
    assert uploads == [(11, 300.0), (11, 310.0), (11, 300.0)]

    fail_next["upload"] = True
    with pytest.raises(RuntimeError, match="rope upload error"):
        wall_action._ensure_action_rope(state, pos_b)
    assert state.action_rope_cache is None
    wall_action._ensure_action_rope(state, pos_b)
    assert uploads[-1] == (11, 310.0)


def test_canonical_action_positions_fast_path_and_errors():
    p3 = torch.arange(100, 116, dtype=torch.int64).expand(3, 16).contiguous()
    got = wall_action._canonical_action_positions(p3, 120, action_horizon=16)
    assert got.data_ptr() == p3.data_ptr() and torch.equal(got, p3)

    p1 = torch.arange(100, 116, dtype=torch.int32)
    got1 = wall_action._canonical_action_positions(p1, 120, action_horizon=16)
    assert got1.dtype is torch.int64 and tuple(got1.shape) == (3, 16)
    assert torch.equal(got1, p3)

    p4 = torch.cat([torch.zeros(1, 16, dtype=torch.int64), p3], dim=0)
    got4 = wall_action._canonical_action_positions(p4, 120, action_horizon=16)
    assert torch.equal(got4, p3)

    bad_gap = torch.arange(100, 116, dtype=torch.int64)
    bad_gap[5] = 999
    with pytest.raises(ValueError, match="contiguous"):
        wall_action._canonical_action_positions(bad_gap, 120, action_horizon=16)

    bad_lanes = p3.clone()
    bad_lanes[2, 0] += 1
    with pytest.raises(ValueError, match="coincide"):
        wall_action._canonical_action_positions(bad_lanes, 120, action_horizon=16)

    with pytest.raises(ValueError, match="start within the physical prefix"):
        wall_action._canonical_action_positions(p3, 99, action_horizon=16)


def test_prepare_physical_prefix_topology_cache_and_invalidation():
    class Physical:
        device = SimpleNamespace(type="rpu")
        dtype = torch.float16
        ndim = 7

        def __init__(self, ptr, blocks=49):
            self._ptr = ptr
            self.shape = (1, blocks, 1, 16, 8, 16, 16)

        def data_ptr(self):
            return self._ptr

    src_k = [Physical(0x1000 + i) for i in range(24)]
    src_v = [Physical(0x2000 + i) for i in range(24)]
    dst_k = [Physical(0x3000 + i) for i in range(24)]
    dst_v = [Physical(0x4000 + i) for i in range(24)]
    state = SimpleNamespace(
        action_max_prefix_length=512,
        action_horizon=16,
        action_k_caches=dst_k,
        action_v_caches=dst_v,
        action_prefix_plan_cache=None,
    )
    cache = SimpleNamespace(position=456, k_caches=src_k, v_caches=src_v)

    plan1 = wall_action._prepare_physical_prefix(state, cache, 456, 464)
    plan2 = wall_action._prepare_physical_prefix(state, cache, 456, 464)
    assert plan2 is plan1

    # Different prefix_len within same cache reuses validated topology.
    cache.position = 452
    plan3 = wall_action._prepare_physical_prefix(state, cache, 452, 464)
    assert plan3 is not plan1 and plan3.prefix_len == 452 and plan3.bucket_len == 464
    assert plan3.source_k == plan1.source_k

    # Position drift still raises even with warm cache.
    with pytest.raises(ValueError, match="position 452 != prefix_len 456"):
        wall_action._prepare_physical_prefix(state, cache, 456, 464)

    # Replacing a layer tensor with an invalid topology invalidates cache.
    src_k[3] = Physical(0x9999, blocks=10)
    with pytest.raises(ValueError, match="invalid topology"):
        wall_action._prepare_physical_prefix(state, cache, 452, 464)


def test_text_prefill_rope_upload_skip_aba_reset_and_fail_closed(monkeypatch):
    import rpu_backend

    builds = []
    uploads = []
    fail_next = {"upload": False}

    def fake_build(pid, rd, theta, section):
        builds.append(int(pid[0, 0]))
        return (
            torch.full((pid.shape[1], rd // 2), float(pid[0, 0]), dtype=torch.float16),
            torch.zeros((pid.shape[1], rd // 2), dtype=torch.float16),
        )

    def fake_upload(handle, cos, sin):
        if fail_next["upload"]:
            fail_next["upload"] = False
            raise RuntimeError("text rope upload failed")
        uploads.append((handle, int(cos.shape[0]), float(cos[0, 0])))

    monkeypatch.setattr(qwen35_text, "_build_interleaved_mrope_cos_sin", fake_build)
    monkeypatch.setattr(
        torch.ops.rpu, "qwen3_5_set_prefill_rope", fake_upload, raising=False
    )
    monkeypatch.setattr(
        torch.ops.rpu, "qwen3_5_set_valid_prefill_len", lambda *a: None, raising=False
    )
    monkeypatch.setattr(
        torch.ops.rpu,
        "qwen3_5_resolve_prefill_chunk_size",
        lambda _h, n: n,
        raising=False,
    )
    monkeypatch.setattr(
        torch.ops.rpu,
        "qwen3_5_get_resolved_chunk_size",
        lambda _h: 64,
        raising=False,
    )
    monkeypatch.setattr(
        torch.ops.rpu,
        "qwen3_5_forward",
        lambda _h, hidden, *_a: hidden.clone(),
        raising=False,
    )
    monkeypatch.setattr(torch.rpu, "get_debug_export", lambda: False)
    monkeypatch.setattr(
        rpu_backend.graph,
        "GraphSignature",
        lambda **kw: (kw["op_id"], tuple(kw["shapes"]), tuple(kw["dyn_dims"])),
    )

    class DummyCache:
        def __init__(self):
            self.position = 0
            self.max_seq_len = 512
            self.allocated_max_seq_len = 512
            self.k_caches = []
            self.v_caches = []
            self.gdn_states = []
            self.conv_states = []

        def update_position(self, count):
            self.position += int(count)

    class DummyGraphCache:
        @contextlib.contextmanager
        def capture(self, _sig):
            yield

        def evict(self, _sig):
            pass

    def make_model(opt_in_cache: bool):
        st = SimpleNamespace(
            handle=7,
            graph_cache=DummyGraphCache(),
            num_layers=24,
            hidden_size=4,
            rotary_dim=64,
            rope_theta=10_000.0,
            mrope_section=[11, 11, 10],
            padding_budget=64,
            padding_rows="auto",
            exact_chunk_size=None,
            prefill_plan_key=None,
            prefill_plan=None,
            prefill_graph=object(),
            prefill_graph_cache=DummyGraphCache(),
            prefill_graph_sig=None,
            prefill_bucket_sizes=(64,),
            prefill_graph_op_id="rpu_wall_qwen35_prefill",
        )
        if opt_in_cache:
            st.prefill_rope_cache = None
        return SimpleNamespace(_rpu_qwen3_5=st)

    hidden = torch.zeros(1, 64, 4, dtype=torch.float16)
    pid_a = torch.arange(0, 64, dtype=torch.long).expand(3, 64).contiguous()
    pid_b = torch.arange(5, 69, dtype=torch.long).expand(3, 64).contiguous()

    # Wall opt-in: A, A (skip), B (build+upload), A (table hit -> skip build, still upload!)
    model = make_model(opt_in_cache=True)
    for pid in (pid_a, pid_a, pid_b, pid_a):
        c = DummyCache()
        qwen35_text.run_qwen3_5_text(
            model, hidden, c, position_ids=pid, valid_input_len=60, snapshot=False
        )
    assert builds == [0, 5]
    assert uploads == [(7, 64, 0.0), (7, 64, 5.0), (7, 64, 0.0)]

    # Explicitly resetting prefill_rope_cache = None forces rebuild and upload.
    model._rpu_qwen3_5.prefill_rope_cache = None
    qwen35_text.run_qwen3_5_text(
        model, hidden, DummyCache(), position_ids=pid_a, valid_input_len=60, snapshot=False
    )
    assert builds == [0, 5, 0]
    assert len(uploads) == 4

    # Fail-closed on upload failure.
    fail_next["upload"] = True
    with pytest.raises(RuntimeError, match="text rope upload failed"):
        qwen35_text.run_qwen3_5_text(
            model, hidden, DummyCache(), position_ids=pid_b, valid_input_len=60, snapshot=False
        )
    assert model._rpu_qwen3_5._prefill_rope_uploaded is None
    qwen35_text.run_qwen3_5_text(
        model, hidden, DummyCache(), position_ids=pid_b, valid_input_len=60, snapshot=False
    )
    assert uploads[-1] == (7, 64, 5.0)

    # Generic Qwen3.5 without prefill_rope_cache attr stays completely unchanged.
    builds.clear()
    uploads.clear()
    generic = make_model(opt_in_cache=False)
    for _ in range(2):
        qwen35_text.run_qwen3_5_text(
            generic, hidden, DummyCache(), position_ids=pid_a, valid_input_len=60, snapshot=False
        )
    assert builds == [0, 0]
    assert uploads == [(7, 64, 0.0), (7, 64, 0.0)]


def test_text_frozen_prefill_plan_and_signature_cache(monkeypatch):
    import rpu_backend

    resolve_calls = []
    sig_builds = []

    def make_sig(**kw):
        sig_builds.append(kw)
        return (kw["op_id"], tuple(kw["shapes"]), tuple(kw["dyn_dims"]))

    monkeypatch.setattr(rpu_backend.graph, "GraphSignature", make_sig)
    monkeypatch.setattr(torch.rpu, "get_debug_export", lambda: False)
    monkeypatch.setattr(
        torch.ops.rpu,
        "qwen3_5_resolve_prefill_chunk_size",
        lambda _h, n: resolve_calls.append(n) or n,
        raising=False,
    )
    monkeypatch.setattr(
        torch.ops.rpu, "qwen3_5_set_valid_prefill_len", lambda *a: None, raising=False
    )
    monkeypatch.setattr(
        torch.ops.rpu, "qwen3_5_get_resolved_chunk_size", lambda _h: 64, raising=False
    )
    monkeypatch.setattr(
        torch.ops.rpu,
        "qwen3_5_forward",
        lambda _h, hidden, *_a: hidden.clone(),
        raising=False,
    )

    class FreezableGraphCache:
        def __init__(self):
            self.frozen = False

        def is_frozen(self):
            return self.frozen

        @contextlib.contextmanager
        def capture(self, _sig):
            yield

    class DummyCache:
        def __init__(self):
            self.position = 0
            self.max_seq_len = 512
            self.allocated_max_seq_len = 512
            self.k_caches = []
            self.v_caches = []
            self.gdn_states = []
            self.conv_states = []

        def update_position(self, count):
            self.position += int(count)

    gc = FreezableGraphCache()
    st = SimpleNamespace(
        handle=9,
        graph_cache=gc,
        num_layers=24,
        hidden_size=4,
        rotary_dim=64,
        rope_theta=10_000.0,
        mrope_section=[],
        padding_budget=64,
        padding_rows="auto",
        exact_chunk_size=None,
        prefill_plan_key=None,
        prefill_plan=None,
        prefill_graph=object(),
        prefill_graph_cache=gc,
        prefill_graph_sig=None,
        prefill_bucket_sizes=(64,),
        prefill_graph_op_id="rpu_wall_qwen35_prefill",
        prefill_require_whole_bucket=True,
    )
    model = SimpleNamespace(_rpu_qwen3_5=st)
    hidden = torch.zeros(1, 64, 4, dtype=torch.float16)

    # Unfrozen: resolves every call, signature cached after first call.
    qwen35_text.run_qwen3_5_text(model, hidden, DummyCache(), valid_input_len=60, snapshot=False)
    qwen35_text.run_qwen3_5_text(model, hidden, DummyCache(), valid_input_len=60, snapshot=False)
    assert resolve_calls == [64, 64]
    assert len(sig_builds) == 1

    # Freeze: first frozen call caches plan/chunk; subsequent same or different real_len
    # in same bucket skips native resolver!
    gc.frozen = True
    qwen35_text.run_qwen3_5_text(model, hidden, DummyCache(), valid_input_len=60, snapshot=False)
    assert resolve_calls == [64, 64]  # hit st.prefill_plan_key == plan_key directly!
    qwen35_text.run_qwen3_5_text(model, hidden, DummyCache(), valid_input_len=58, snapshot=False)
    assert resolve_calls == [64, 64, 64]  # populated _frozen_prefill_bucket_chunks
    qwen35_text.run_qwen3_5_text(model, hidden, DummyCache(), valid_input_len=56, snapshot=False)
    assert resolve_calls == [64, 64, 64]  # reused _frozen_prefill_bucket_chunks!

    # Unfreeze: clears frozen chunk cache and resolves live again.
    gc.frozen = False
    qwen35_text.run_qwen3_5_text(model, hidden, DummyCache(), valid_input_len=56, snapshot=False)
    assert resolve_calls == [64, 64, 64, 64]
