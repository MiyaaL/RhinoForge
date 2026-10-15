"""Action bucketing semantics and retained-state checks without a board."""
import inspect
from pathlib import Path

import pytest
import torch

from rpu_backend.adapters.wall_qwen35 import action

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("prefix,bucket", [
    (1, 64), (63, 64), (64, 64), (65, 128), (299, 320),
    (313, 320), (319, 320), (320, 320), (321, 384), (384, 384),
])
def test_bucket_and_swizzled_gap(prefix, bucket):
    assert action._action_prefix_bucket(prefix) == bucket
    # Distinct K/V layouts: include dirty finite and NaN padding, and preserve
    # prefix/suffix exactly. Use independent logical views for the assertions.
    k = torch.randn(1, 26, 1, 16, 8, 16, 16, dtype=torch.float16)
    v = torch.randn_like(k)
    old_k, old_v = k.clone(), v.clone()
    action._zero_action_prefix_padding(k, v, prefix, bucket)

    def logical(t, is_k):
        order = (0, 4, 2, 1, 5, 3, 6) if is_k else (0, 4, 2, 1, 6, 3, 5)
        return t.permute(order).reshape(1, 8, 416, 256)

    for t, old, is_k in ((k, old_k, True), (v, old_v, False)):
        actual, before = logical(t, is_k), logical(old, is_k)
        assert torch.equal(actual[:, :, :prefix], before[:, :, :prefix])
        assert actual[:, :, prefix:bucket].eq(0).all()
        assert torch.equal(actual[:, :, bucket:], before[:, :, bucket:])
    k.fill_(float("nan"))
    v.fill_(float("nan"))
    action._zero_action_prefix_padding(k, v, prefix, bucket)
    assert logical(k, True)[:, :, prefix:bucket].eq(0).all()
    assert logical(v, False)[:, :, prefix:bucket].eq(0).all()


@pytest.mark.parametrize("value", [0, -1, 385, True, 64.0, "64", None])
def test_reject_invalid_prefix(value):
    with pytest.raises(ValueError, match="integer"):
        action._action_prefix_bucket(value)


@pytest.mark.parametrize("prefix,bucket", [(442, 448), (512, 512)])
def test_ces_physical_prefix_keeps_old_default_closed(prefix, bucket):
    from types import SimpleNamespace
    with pytest.raises(ValueError):
        action._action_prefix_bucket(prefix)
    assert action._action_prefix_bucket(prefix, max_prefix_length=512) == bucket
    class Physical:
        device = SimpleNamespace(type="rpu")
        dtype = torch.float16
        ndim = 7
        shape = (1, 49, 1, 16, 8, 16, 16)
        def __init__(self, pointer):
            self.pointer = pointer
        def data_ptr(self):
            return self.pointer
    source_k, source_v, dest_k, dest_v = ([Physical(offset + i) for i in range(24)]
                                        for offset in (100, 200, 300, 400))
    state = SimpleNamespace(action_max_prefix_length=512, action_horizon=16,
                            action_k_caches=dest_k, action_v_caches=dest_v)
    cache = SimpleNamespace(position=prefix, k_caches=source_k, v_caches=source_v)
    plan = action._prepare_physical_prefix(state, cache, prefix, bucket)
    assert [value for value in plan.prefix_lens if value] == [bucket] * 6
    assert plan.source_k == tuple(source_k[i] for i in action._FULL_LAYERS)
    with pytest.raises(ValueError):
        action._action_prefix_bucket(513, max_prefix_length=512)


def test_bucket_gap_mask_preserves_attention_semantics():
    # Independent FP32 math anchor for relocating action keys, not a claim of
    # native FP16 bitwise parity (kernel tiling/rounding needs board evidence).
    gen = torch.Generator().manual_seed(4901)
    for p in (1, 63, 64, 65, 299, 313, 320, 321, 384):
        b = action._action_prefix_bucket(p)
        q = torch.randn(2, 32, 16, generator=gen)
        k = torch.randn(2, p + 32, 16, generator=gen)
        v = torch.randn(2, p + 32, 16, generator=gen)
        kb = torch.cat((k[:, :p], torch.zeros(2, b-p, 16), k[:, p:]), dim=1)
        vb = torch.cat((v[:, :p], torch.zeros(2, b-p, 16), v[:, p:]), dim=1)
        mask = torch.zeros(32, b + 32)
        mask[:, p:b] = -torch.inf
        ref = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        got = torch.nn.functional.scaled_dot_product_attention(q, kb, vb, attn_mask=mask)
        torch.testing.assert_close(got, ref, atol=3e-7, rtol=2e-5)


def test_native_mask_shape_and_layout_are_stable_and_update_outside_capture():
    src = (ROOT / "src/fused/rpu_qwen3_5_model.cpp").read_text()
    setter = src.split("void Qwen3_5Model::set_wall_action_prefix_bucket", 1)[1].split(
        "// Per-forward prefill M-RoPE tables", 1)[0]
    assert "sdpa_stable_mask_cache()" in setter
    assert "narrow(1, prefix_len, bucket_len - prefix_len)" in setter
    assert "-std::numeric_limits<float>::infinity()" in setter
    assert 'A(action_len_ * (wall_max_prefix_rows() + action_len_) * DWIDTH)' in src
    assert 'sdpa_dma_mask_to_spm({action_prefix_mask_, 4}' in src
    py = inspect.getsource(action.run_wall_qwen35_action_loop)
    assert py.index("qwen3_5_set_wall_action_prefix_bucket") < py.index("with cache.capture")
    assert 'shapes=[1, expert.action_horizon, 64, bucket_len]' in py
    assert 'if not state.action_one_graph and cache.size()' in py
    patch = inspect.getsource(action.patch_wall_qwen35_action_for_rpu)
    assert ('max_entries=((9 if rtc_enabled else 1) * len(expert.profile.prefix_buckets))'
            ' if one_graph else 1') in patch


def test_old_native_without_bucket_abi_is_rejected(monkeypatch):
    import rpu_backend
    from types import SimpleNamespace
    monkeypatch.setenv("RPU_SOURCE_OPS", "")
    monkeypatch.setattr(rpu_backend, "_cpp_ext", SimpleNamespace(graph_single_segment_abi=1))
    monkeypatch.setattr(torch.ops.rpu, "qwen3_5_wall_action_loop", object(), raising=False)
    # Supply an operator namespace that really lacks the new entry.
    monkeypatch.setattr(torch.ops, "rpu", SimpleNamespace(qwen3_5_wall_action_loop=object()))
    with pytest.raises(RuntimeError, match="prefix bucketing"):
        action.require_wall_fp16_loop_runtime()


@pytest.mark.parametrize("expected_bucket", [299, 320])
def test_source_prefix_dispatches_all_six_layers_once(
    monkeypatch, expected_bucket
):
    from types import SimpleNamespace

    class Physical:
        device = SimpleNamespace(type="rpu")
        dtype = torch.float16
        ndim = 7
        shape = (1, 26, 1, 16, 8, 16, 16)

        def __init__(self, address):
            self._address = address

        def data_ptr(self):
            return self._address

    source_k = [Physical(0x100000 + i * 0x10000) for i in range(24)]
    source_v = [Physical(0x300000 + i * 0x10000) for i in range(24)]
    destination_k = [Physical(0x500000 + i * 0x10000) for i in range(24)]
    destination_v = [Physical(0x700000 + i * 0x10000) for i in range(24)]
    state = SimpleNamespace(
        action_prefix_source=True,
        action_k_caches=destination_k,
        action_v_caches=destination_v,
    )
    prefix_cache = SimpleNamespace(
        position=299, k_caches=source_k, v_caches=source_v
    )
    calls = []
    monkeypatch.setattr(
        torch.ops.rpu,
        "qwen3_5_copy_physical_prefix",
        lambda *args: calls.append(args),
        raising=False,
    )

    prefix_lens = action._copy_physical_prefix(
        state, prefix_cache, 299, expected_bucket
    )

    assert len(calls) == 1
    sk, sv, dk, dv, actual_prefix, actual_bucket = calls[0]
    assert sk == [source_k[i] for i in action._FULL_LAYERS]
    assert sv == [source_v[i] for i in action._FULL_LAYERS]
    assert dk == [destination_k[i] for i in action._FULL_LAYERS]
    assert dv == [destination_v[i] for i in action._FULL_LAYERS]
    assert (actual_prefix, actual_bucket) == (299, expected_bucket)
    assert [i for i, value in enumerate(prefix_lens) if value] == list(
        action._FULL_LAYERS
    )
    assert all(
        prefix_lens[i] == expected_bucket for i in action._FULL_LAYERS
    )


def test_source_prefix_failure_does_not_commit_state(monkeypatch):
    from types import SimpleNamespace

    class Physical:
        device = SimpleNamespace(type="rpu")
        dtype = torch.float16
        ndim = 7
        shape = (1, 26, 1, 16, 8, 16, 16)

        def data_ptr(self):
            return id(self)

    source_k = [Physical() for _ in range(24)]
    source_v = [Physical() for _ in range(24)]
    destination_k = [Physical() for _ in range(24)]
    destination_v = [Physical() for _ in range(24)]
    state = SimpleNamespace(
        action_prefix_source=True,
        action_k_caches=destination_k,
        action_v_caches=destination_v,
        action_prefix_lens=[7] * 24,
        action_prefix_len=7,
        action_prefix_bucket=7,
    )
    prefix_cache = SimpleNamespace(
        position=299, k_caches=source_k, v_caches=source_v
    )

    def fail(*_args):
        raise RuntimeError("launch failed")

    monkeypatch.setattr(
        torch.ops.rpu, "qwen3_5_copy_physical_prefix", fail, raising=False
    )
    with pytest.raises(RuntimeError, match="launch failed"):
        action._copy_physical_prefix(state, prefix_cache, 299, 320)
    assert state.action_prefix_lens == [7] * 24
    assert state.action_prefix_len == 7
    assert state.action_prefix_bucket == 7


def test_source_prefix_is_first_node_of_one_graph_build_and_replay(monkeypatch):
    import contextlib
    from types import SimpleNamespace
    import rpu_backend

    class Physical:
        device = SimpleNamespace(type="rpu")
        dtype = torch.float16
        ndim = 7
        shape = (1, 26, 1, 16, 8, 16, 16)

        def __init__(self, address):
            self._address = address

        def data_ptr(self):
            return self._address

    events = []

    class Cache:
        def __init__(self):
            self.counts = {}

        def lookup(self, signature):
            return self.counts.get(signature)

        def is_frozen(self):
            return False

        def size(self):
            return len(self.counts)

        def clear(self):
            pytest.fail("same-bucket replay must not clear the cache")

        @contextlib.contextmanager
        def capture(self, signature):
            events.append("enter")
            self.counts[signature] = self.counts.get(signature, 0) + 1
            yield
            events.append("exit")

    source_k = [Physical(0x100000 + i * 0x10000) for i in range(24)]
    source_v = [Physical(0x300000 + i * 0x10000) for i in range(24)]
    destination_k = [Physical(0x500000 + i * 0x10000) for i in range(24)]
    destination_v = [Physical(0x700000 + i * 0x10000) for i in range(24)]
    cache = Cache()
    state = SimpleNamespace(
        action_one_graph=True,
        action_prefix_source=True,
        action_graph_cache=cache,
        handle=1,
        action_k_caches=destination_k,
        action_v_caches=destination_v,
        action_prefix_lens=[0] * 24,
        action_prefix_len=None,
        action_prefix_bucket=None,
    )
    expert = SimpleNamespace(action_horizon=32,
        _wall_qwen35_action_ready=True,
        training=False,
        _rpu_qwen3_5=state,
    )
    prefix_cache = SimpleNamespace(
        position=299, k_caches=source_k, v_caches=source_v
    )

    monkeypatch.setattr(
        rpu_backend.graph,
        "GraphSignature",
        lambda **kwargs: tuple(kwargs["shapes"]),
    )
    original_to = torch.Tensor.to
    monkeypatch.setattr(
        torch.Tensor,
        "to",
        lambda tensor, *args, **kwargs: (
            tensor.clone()
            if args and args[0] == "rpu"
            else original_to(tensor, *args, **kwargs)
        ),
    )
    monkeypatch.setattr(action, "_ensure_action_rope", lambda *_args: None)
    monkeypatch.setattr(
        action, "_wall_loop_modulation", lambda _expert: torch.zeros(1)
    )
    monkeypatch.setattr(
        action,
        "_copy_physical_prefix",
        lambda *_args, **_kwargs: pytest.fail(
            "optimized source prefix must execute inside capture"
        ),
    )
    monkeypatch.setattr(
        torch.ops.rpu,
        "qwen3_5_set_wall_action_prefix_bucket",
        lambda *_args: None,
        raising=False,
    )
    monkeypatch.setattr(
        torch.ops.rpu,
        "qwen3_5_copy_physical_prefix",
        lambda *_args: events.append("prefix"),
        raising=False,
    )
    original_commit = action._commit_physical_prefix
    monkeypatch.setattr(
        action,
        "_commit_physical_prefix",
        lambda state, plan: (
            events.append("commit"), original_commit(state, plan)
        )[1],
    )

    def native(_handle, packed, _keep, _padding, output, *_args):
        events.append("action")
        return output.copy_(packed)

    monkeypatch.setattr(
        torch.ops.rpu, "qwen3_5_wall_action_loop", native, raising=False
    )
    kwargs = dict(
        action=torch.zeros(1, 32, 26),
        dof_mask=torch.ones(26),
        padding_velocity=torch.zeros(1, 32, 26),
        position_ids=torch.arange(32),
        prefix_cache=prefix_cache,
        prefix_len=299,
    )
    first = action.run_wall_qwen35_action_loop(expert, **kwargs)
    second = action.run_wall_qwen35_action_loop(expert, **kwargs)

    assert first.eq(0).all() and second.eq(0).all()
    assert events == [
        "prefix", "action",  # cold persistent-state prime
        "enter", "prefix", "action", "exit", "commit",  # BUILD
        "enter", "prefix", "action", "exit", "commit",  # REPLAY
    ]
    assert state.action_prefix_len == 299
    assert all(state.action_prefix_lens[i] == 320 for i in action._FULL_LAYERS)


def test_source_prefix_requires_graph_submit_before_state_commit():
    source = inspect.getsource(action.run_wall_qwen35_action_loop)
    assert source.index("with cache.capture(signature)") < source.index(
        "_commit_physical_prefix(state, prefix_plan)"
    )
    decoder = inspect.getsource(action.run_wall_qwen35_action)
    assert decoder.index("with state.action_graph_cache.capture(signature)") < (
        decoder.index("_commit_physical_prefix(state, prefix_plan)")
    )


@pytest.mark.parametrize("selector", ["action_prefix", "1"])
def test_source_prefix_graph_requires_dedicated_native_abi(monkeypatch, selector):
    import rpu_backend
    from types import SimpleNamespace

    monkeypatch.setenv("RPU_SOURCE_OPS", selector)
    monkeypatch.setattr(
        rpu_backend,
        "_cpp_ext",
        SimpleNamespace(
            graph_single_segment_abi=1,
            _source_action_prefix_enabled=lambda: True,
            _source_action_enabled=lambda: True,
        ),
    )
    monkeypatch.setattr(
        torch.ops,
        "rpu",
        SimpleNamespace(
            qwen3_5_wall_action_loop=object(),
            qwen3_5_set_wall_action_prefix_bucket=object(),
            qwen3_5_copy_physical_prefix=object(),
        ),
    )

    with pytest.raises(RuntimeError, match="Graph-integrated prefix replay ABI 1"):
        action.require_wall_fp16_loop_runtime()


def test_physical_prefix_requires_action_suffix_capacity():
    from types import SimpleNamespace

    class Physical:
        device = SimpleNamespace(type="rpu")
        dtype = torch.float16
        ndim = 7
        shape = (1, 20, 1, 16, 8, 16, 16)

        def data_ptr(self):
            return id(self)

    source_k = [Physical() for _ in range(24)]
    source_v = [Physical() for _ in range(24)]
    destination_k = [Physical() for _ in range(24)]
    destination_v = [Physical() for _ in range(24)]
    state = SimpleNamespace(
        action_prefix_source=True,
        action_k_caches=destination_k,
        action_v_caches=destination_v,
    )
    prefix_cache = SimpleNamespace(
        position=299, k_caches=source_k, v_caches=source_v
    )
    with pytest.raises(ValueError, match="invalid topology"):
        action._copy_physical_prefix(state, prefix_cache, 299, 320)


def test_all_buckets_retained_with_aba_and_frozen_replay(monkeypatch):
    import contextlib
    from types import SimpleNamespace
    import rpu_backend
    monkeypatch.setattr(rpu_backend.graph, "GraphSignature", lambda **kw: tuple(kw["shapes"]))

    class Cache:
        frozen = False

        def __init__(self):
            self.counts = {}

        def lookup(self, sig):
            return self.counts.get(sig)

        def is_frozen(self):
            return self.frozen

        def size(self):
            return len(self.counts)

        @contextlib.contextmanager
        def capture(self, sig):
            self.counts[sig] = self.counts.get(sig, 0) + 1
            yield

        def clear(self):
            pytest.fail("optimized cache must never clear on a new bucket")

    cache = Cache()
    state = SimpleNamespace(action_one_graph=True, action_graph_cache=cache,
                            handle=1, action_k_caches=[], action_v_caches=[])
    expert = SimpleNamespace(action_horizon=32, _wall_qwen35_action_ready=True, training=False,
                             _rpu_qwen3_5=state)
    original_to = torch.Tensor.to
    monkeypatch.setattr(torch.Tensor, "to", lambda t, *a, **kw:
                        t.clone() if a and a[0] == "rpu" else original_to(t, *a, **kw))
    updates, ropes = [], []
    monkeypatch.setattr(action, "_copy_physical_prefix", lambda s, c, p, b: [b]*24)
    monkeypatch.setattr(action, "_ensure_action_rope", lambda s, p: ropes.append(p.clone()))
    monkeypatch.setattr(action, "_wall_loop_modulation", lambda e: torch.zeros(10, 49, 3072))
    monkeypatch.setattr(torch.ops.rpu, "qwen3_5_set_wall_action_prefix_bucket",
                        lambda h, p, b: updates.append((p, b)), raising=False)
    calls = []

    def native(h, x, keep, padding, out, dt, mod, k, v, lens, steps):
        calls.append(lens[0])
        return out.copy_(x)

    monkeypatch.setattr(torch.ops.rpu, "qwen3_5_wall_action_loop", native, raising=False)
    prefixes = [299, 313, 321, 299, 1, 64, 65, 129, 193, 384, 320, 299]
    seen = set()
    for i, p in enumerate(prefixes):
        b = action._action_prefix_bucket(p)
        seen.add(b)
        result = action.run_wall_qwen35_action_loop(
            expert, action=torch.full((1,32,26), float(i)), dof_mask=torch.ones(26),
            padding_velocity=torch.zeros(1,32,26), position_ids=torch.arange(32),
            prefix_cache=object(), prefix_len=p,
        )
        assert result.eq(i).all()
        assert len(cache.counts) == len(seen)
        if len(seen) == 6:
            cache.frozen = True
    assert len(calls) == len(prefixes) + 6  # one prime per previously unseen bucket
    assert sum(cache.counts.values()) == len(prefixes)
    assert updates == [(p, action._action_prefix_bucket(p)) for p in prefixes]
    assert all(torch.equal(p[0], torch.arange(32)) for p in ropes)
