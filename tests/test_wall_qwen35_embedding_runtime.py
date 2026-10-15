"""Board-free contracts for Wall's bucketed on-device embedding path."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest
import torch


def test_source_packed_vision_abi_is_rejected_before_text_install(monkeypatch):
    from rpu_backend.adapters import qwen3_5
    from rpu_backend.adapters.qwen3_5 import vision

    tower = SimpleNamespace(_wall_qwen35_packed_vision=True)
    model = SimpleNamespace(model=SimpleNamespace(visual=tower))
    adapter = qwen3_5.Qwen3_5Adapter.__new__(qwen3_5.Qwen3_5Adapter)
    adapter.model = model
    adapter._rpu_is_ready = False
    monkeypatch.setattr(qwen3_5, "_admit_wall_cache_only_model", lambda _model: True)
    monkeypatch.setattr(qwen3_5, "_qwen3_5_text_runtime_state", lambda _model: None)
    monkeypatch.setenv("RPU_SOURCE_OPS", "vision")
    monkeypatch.setattr(vision.rpu_backend, "_cpp_ext", SimpleNamespace(
        _source_vision_enabled=lambda: True))
    schema = torch._C.parse_schema(
        "rpu::qwen3_5_vision_forward(Tensor input, int[] image_patch_counts=[]) -> Tensor")
    monkeypatch.setattr(torch.ops.rpu, "qwen3_5_vision_forward",
                        SimpleNamespace(default=SimpleNamespace(_schema=schema)), raising=False)
    monkeypatch.setattr(qwen3_5, "_claim_live_instance",
                        lambda *_args: pytest.fail("ABI admission must precede ownership claim"))
    monkeypatch.setattr(qwen3_5, "install_qwen3_5_text_for_rpu",
                        lambda *_args, **_kwargs: pytest.fail("ABI admission must precede text swizzle"))
    before = vars(model).copy()
    with pytest.raises(RuntimeError, match="deferred embedding.*rebuilding"):
        adapter.to_rpu()
    assert vars(model) == before
    assert vars(tower) == {"_wall_qwen35_packed_vision": True}
    assert not qwen3_5._SWIZZLE_LOCK.locked()


def test_configure_padded_embedding_binds_original_vocab_and_one_staging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rpu_backend.adapters.wall_qwen35 import runtime as wall_runtime

    fp16 = object()
    int32 = object()

    class FakeTensor:
        def __init__(self, shape, dtype, *, device="rpu"):
            self.shape = tuple(shape)
            self.dtype = dtype
            self.device = SimpleNamespace(type=device)

        def is_contiguous(self):
            return True

        def storage_offset(self):
            return 0

    vocab = FakeTensor((256277, 2048), fp16)
    allocations = []

    def empty(elements, *, dtype, device):
        allocations.append((elements, dtype, device))
        return FakeTensor((elements,), dtype, device=device)

    fake_torch = SimpleNamespace(
        Tensor=FakeTensor,
        float16=fp16,
        int32=int32,
        empty=empty,
        ops=SimpleNamespace(
            rpu=SimpleNamespace(gather_embedding_padded=lambda *_args: None)
        ),
    )
    monkeypatch.setattr(wall_runtime, "torch", fake_torch)

    state = SimpleNamespace()
    wall_runtime._configure_padded_embedding(
        SimpleNamespace(embed_tokens=SimpleNamespace(weight=vocab)), state
    )

    assert state.wall_embedding_vocab is vocab
    assert allocations == [(384, int32, "rpu")]
    assert state.wall_embedding_ids.shape == (384,)
    assert state.wall_embedding_ids.dtype is int32
    assert state.wall_embedding_ids.device.type == "rpu"
    assert state.wall_embedding_buckets == wall_runtime.WALL_PREFIX_BUCKETS


def test_wall_embedding_uses_stable_ids_and_returns_fresh_zero_tailed_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rpu_backend.adapters import qwen3_5

    monkeypatch.setattr(qwen3_5, "_WALL_QWEN35_VOCAB_SIZE", 8)
    monkeypatch.setattr(qwen3_5, "_WALL_QWEN35_HIDDEN_SIZE", 4)
    vocab = torch.arange(32, dtype=torch.float16).reshape(8, 4)
    staging = torch.full((384,), -1, dtype=torch.int32)
    state = SimpleNamespace(
        wall_embedding_vocab=vocab,
        wall_embedding_ids=staging,
        wall_embedding_buckets=(64, 128, 192, 256, 320, 384),
    )
    text_model = SimpleNamespace(_rpu_qwen3_5=state)
    calls = []

    def gather(weight, ids, valid_rows, output_rows):
        calls.append((ids.data_ptr(), ids.clone(), valid_rows, output_rows))
        output = torch.zeros((output_rows, weight.shape[1]), dtype=weight.dtype)
        output[:valid_rows].copy_(weight.index_select(0, ids.long()))
        return output

    monkeypatch.setattr(
        torch.ops.rpu, "gather_embedding_padded", gather, raising=False
    )
    first, first_len = qwen3_5._wall_qwen35_padded_embedding(
        text_model, torch.tensor([[1, 7, 3]], dtype=torch.int64)
    )
    second, second_len = qwen3_5._wall_qwen35_padded_embedding(
        text_model, torch.tensor([[6, 2]], dtype=torch.int64)
    )

    assert (first_len, second_len) == (3, 2)
    assert tuple(first.shape) == tuple(second.shape) == (1, 64, 4)
    assert torch.equal(first[0, :3], vocab[[1, 7, 3]])
    assert torch.equal(second[0, :2], vocab[[6, 2]])
    assert first[0, 3:].view(torch.uint16).eq(0).all()
    assert second[0, 2:].view(torch.uint16).eq(0).all()
    assert first.data_ptr() != second.data_ptr()
    assert calls[0][0] == calls[1][0] == staging.data_ptr()
    assert calls[0][1].tolist() == [1, 7, 3]
    assert calls[1][1].tolist() == [6, 2]


def test_wall_embedding_rejects_oob_before_native_and_generic_state_is_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rpu_backend.adapters import qwen3_5

    assert qwen3_5._wall_qwen35_padded_embedding(
        SimpleNamespace(_rpu_qwen3_5=SimpleNamespace()),
        torch.tensor([[1]], dtype=torch.int64),
    ) is None

    monkeypatch.setattr(qwen3_5, "_WALL_QWEN35_VOCAB_SIZE", 8)
    monkeypatch.setattr(qwen3_5, "_WALL_QWEN35_HIDDEN_SIZE", 4)
    state = SimpleNamespace(
        wall_embedding_vocab=torch.zeros((8, 4), dtype=torch.float16),
        wall_embedding_ids=torch.empty((384,), dtype=torch.int32),
        wall_embedding_buckets=(64, 128, 192, 256, 320, 384),
    )
    monkeypatch.setattr(
        torch.ops.rpu,
        "gather_embedding_padded",
        lambda *_args: pytest.fail("out-of-range IDs must fail before native"),
        raising=False,
    )
    for ids in (
        torch.tensor([[-1]], dtype=torch.int64),
        torch.tensor([[8]], dtype=torch.int64),
    ):
        with pytest.raises(ValueError, match="outside the embedding vocabulary"):
            qwen3_5._wall_qwen35_padded_embedding(
                SimpleNamespace(_rpu_qwen3_5=state), ids
            )


def test_deferred_embedding_refreshes_full_bucket_and_never_launches_immediate(monkeypatch):
    from rpu_backend.adapters import qwen3_5

    monkeypatch.setattr(qwen3_5, "_WALL_QWEN35_VOCAB_SIZE", 8)
    monkeypatch.setattr(qwen3_5, "_WALL_QWEN35_HIDDEN_SIZE", 4)
    state = SimpleNamespace(
        wall_embedding_vocab=torch.zeros((8, 4), dtype=torch.float16),
        wall_embedding_ids=torch.empty(384, dtype=torch.int32),
        wall_embedding_buckets=(64, 128, 192, 256, 320, 384),
    )
    monkeypatch.setattr(torch.ops.rpu, "gather_embedding_padded",
        lambda *_args: pytest.fail("deferred embedding must launch inside Vision"), raising=False)
    owner = SimpleNamespace(_rpu_qwen3_5=state)
    first, n = qwen3_5._wall_qwen35_padded_embedding(
        owner, torch.tensor([[1, 7, 3]]), defer_to_vision=True)
    assert n == 3 and tuple(first.shape) == (1, 64, 4)
    assert state.wall_embedding_ids[:3].tolist() == [1, 7, 3]
    assert state.wall_embedding_ids[3:64].eq(-1).all()
    second, n = qwen3_5._wall_qwen35_padded_embedding(
        owner, torch.tensor([[2]]), defer_to_vision=True)
    assert n == 1 and second.data_ptr() != first.data_ptr()
    assert state.wall_embedding_ids[0] == 2
    assert state.wall_embedding_ids[1:64].eq(-1).all()


def test_wall_top_forward_validates_cache_position_against_logical_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rpu_backend.adapters import qwen3_5
    from rpu_backend.runtime import hw_attrs

    class Cache:
        position = 0

    cache = Cache()
    inner = SimpleNamespace()
    model = SimpleNamespace(model=SimpleNamespace(language_model=inner))
    hidden_calls = []

    monkeypatch.setattr(qwen3_5, "Qwen3_5Cache", Cache)
    monkeypatch.setattr(qwen3_5, "_is_admitted_wall_cache_only", lambda _model: True)
    monkeypatch.setattr(hw_attrs, "mark_first_forward_done", lambda _model: None)
    monkeypatch.setattr(
        qwen3_5,
        "_wall_qwen35_padded_embedding",
        lambda _inner, _ids: (
            torch.zeros((1, 64, 4), dtype=torch.float16),
            3,
        ),
    )

    def run_text(_inner, hidden, _cache, **kwargs):
        hidden_calls.append((tuple(hidden.shape), kwargs["valid_input_len"]))
        # Cache-only reads only the shape: no device snapshot of the output.
        assert kwargs["snapshot"] is False
        return hidden[:, : kwargs["valid_input_len"]]

    monkeypatch.setattr(qwen3_5, "run_qwen3_5_text", run_text)
    output = qwen3_5._rpu_qwen3_5_forward(
        model,
        input_ids=torch.tensor([[1, 2, 3]]),
        past_key_values=cache,
        attention_mask=torch.ones((1, 3), dtype=torch.long),
        cache_position=torch.arange(3),
        logits_to_keep=1,
    )

    assert hidden_calls == [((1, 64, 4), 3)]
    assert tuple(output.logits.shape) == (1, 1, 0)
    with pytest.raises(ValueError, match="input length 3"):
        qwen3_5._rpu_qwen3_5_forward(
            model,
            input_ids=torch.tensor([[1, 2, 3]]),
            past_key_values=cache,
            attention_mask=torch.ones((1, 3), dtype=torch.long),
            cache_position=torch.arange(4),
            logits_to_keep=1,
        )


@pytest.mark.parametrize(
    ("bucket", "logical_lengths", "resolved_chunks", "whole_bucket"),
    [
        (320, (299, 300, 299), (320, 320, 320), False),
        # Same input geometry, less available SPM after another subsystem has
        # allocated persistent storage: a generic bucketed policy still admits
        # the new physical plan. Optimized Wall requires a whole bucket.
        (384, (360, 360, 360), (384, 192, 192), False),
        (320, (299, 300, 299), (320, 320, 320), True),
        (384, (328, 332, 328), (384, 384, 384), True),
    ],
)
def test_prepadded_text_uses_logical_length_without_python_padding(
    monkeypatch: pytest.MonkeyPatch,
    bucket: int,
    logical_lengths: tuple[int, ...],
    resolved_chunks: tuple[int, ...],
    whole_bucket: bool,
) -> None:
    import rpu_backend
    from rpu_backend.adapters.qwen3_5 import text

    monkeypatch.setattr(torch.rpu, "get_debug_export", lambda: False)
    monkeypatch.setattr(
        rpu_backend.graph,
        "GraphSignature",
        lambda **values: (
            values["op_id"],
            tuple(values["shapes"]),
            tuple(values["dyn_dims"]),
        ),
    )

    class GraphCache:
        def __init__(self):
            self.signatures = []
            self.capture_active = False

        @contextlib.contextmanager
        def capture(self, signature):
            self.signatures.append(signature)
            assert not self.capture_active
            self.capture_active = True
            try:
                yield
            finally:
                self.capture_active = False

        def evict(self, _signature):
            pytest.fail("fixed bucket entries must be retained")

    graph_cache = GraphCache()
    state = SimpleNamespace(
        handle=17,
        graph_cache=GraphCache(),
        num_layers=24,
        hidden_size=4,
        rotary_dim=2,
        rope_theta=10_000.0,
        mrope_section=[],
        padding_budget=64,
        padding_rows="auto",
        exact_chunk_size=None,
        prefill_plan_key=None,
        prefill_plan=None,
        prefill_graph=object(),
        prefill_graph_cache=graph_cache,
        prefill_graph_sig=None,
        prefill_bucket_sizes=(64, 128, 192, 256, 320, 384),
        prefill_graph_op_id="rpu_wall_qwen35_prefill",
        prefill_require_whole_bucket=whole_bucket,
    )
    model = SimpleNamespace(_rpu_qwen3_5=state)

    class Cache:
        position = 0
        max_seq_len = 780
        allocated_max_seq_len = 780
        k_caches = []
        v_caches = []
        gdn_states = []
        conv_states = []

        def update_position(self, count):
            self.position += int(count)

    cache = Cache()
    valid_updates = []
    stable_output = torch.empty((1, bucket, 4), dtype=torch.float16)
    clone_events = []
    resolve_calls = []
    original_clone = torch.Tensor.clone

    def resolve(_handle, execution_len):
        assert not graph_cache.capture_active
        resolve_calls.append(execution_len)
        return resolved_chunks[len(resolve_calls) - 1]

    def stable_forward(_handle, hidden, *_args):
        stable_output.copy_(hidden)
        return stable_output

    def tracked_clone(tensor, *args, **kwargs):
        if (
            tensor.untyped_storage().data_ptr()
            == stable_output.untyped_storage().data_ptr()
        ):
            clone_events.append((graph_cache.capture_active, tuple(tensor.shape)))
        return original_clone(tensor, *args, **kwargs)

    monkeypatch.setattr(
        torch.ops.rpu,
        "qwen3_5_resolve_prefill_chunk_size",
        resolve,
        raising=False,
    )
    monkeypatch.setattr(
        torch.ops.rpu,
        "qwen3_5_set_valid_prefill_len",
        lambda _handle, length: valid_updates.append(length),
        raising=False,
    )
    monkeypatch.setattr(
        torch.ops.rpu,
        "qwen3_5_forward",
        stable_forward,
        raising=False,
    )
    monkeypatch.setattr(
        torch.ops.rpu,
        "qwen3_5_get_resolved_chunk_size",
        lambda _handle: resolved_chunks[len(resolve_calls) - 1],
        raising=False,
    )
    monkeypatch.setattr(
        torch,
        "cat",
        lambda *_args, **_kwargs: pytest.fail(
            "pre-padded hidden must not allocate a zero tail with torch.cat"
        ),
    )
    monkeypatch.setattr(torch.Tensor, "clone", tracked_clone)

    outputs = []
    for valid_rows, chunk_size, fill in zip(
        logical_lengths, resolved_chunks, (1.0, 2.0, 1.0)
    ):
        cache.position = 0
        hidden = torch.full((1, bucket, 4), fill, dtype=torch.float16)
        outputs.append(
            text.run_qwen3_5_text(
                model, hidden, cache, valid_input_len=valid_rows
            )
        )
        assert tuple(outputs[-1].shape) == (1, valid_rows, 4)
        assert cache.position == valid_rows
        assert model._rpu_last_execution_plan == {
            "stage": "prefill",
            "logical_len": valid_rows,
            "execution_len": bucket,
            "bucket_len": bucket,
            "chunk_size": chunk_size,
            "padding_rows": bucket - valid_rows,
            "position": 0,
        }

    assert resolve_calls == [bucket] * 3
    assert valid_updates == list(logical_lengths)
    assert (graph_cache.signatures[0] == graph_cache.signatures[1]) == (
        resolved_chunks[0] == resolved_chunks[1]
    )
    assert graph_cache.signatures[1] == graph_cache.signatures[2]
    assert clone_events == [
        (False, (1, length, 4)) for length in logical_lengths
    ]
    assert len({value.data_ptr() for value in outputs}) == 3
    assert torch.equal(outputs[0], torch.ones_like(outputs[0]))
    assert torch.equal(outputs[1], torch.full_like(outputs[1], 2.0))
    assert torch.equal(outputs[2], torch.ones_like(outputs[2]))

    if whole_bucket:
        # Persistent storage can grow after the first BUILD. A later resolver
        # must not silently capture/replay a split plan for optimized Wall.
        monkeypatch.setattr(
            torch.ops.rpu,
            "qwen3_5_resolve_prefill_chunk_size",
            lambda _handle, execution_len: execution_len // 2,
        )
        cache.position = 0
        with pytest.raises(
            RuntimeError,
            match=rf"whole-bucket SPM plan.*bucket={bucket}, chunk_size={bucket // 2}",
        ):
            text.run_qwen3_5_text(
                model, hidden, cache, valid_input_len=logical_lengths[-1]
            )
        assert len(graph_cache.signatures) == 3
        assert valid_updates == list(logical_lengths)
        assert cache.position == 0

    # A later capacity rejection must fail before entering an old Graph even
    # when its logical length and bucket still match the preceding request.
    def reject(_handle, _execution_len):
        raise RuntimeError("no chunk satisfies SPM budget")

    monkeypatch.setattr(torch.ops.rpu, "qwen3_5_resolve_prefill_chunk_size", reject)
    cache.position = 0
    with pytest.raises(RuntimeError, match="SPM budget"):
        text.run_qwen3_5_text(
            model, hidden, cache, valid_input_len=logical_lengths[-1]
        )
    assert len(graph_cache.signatures) == 3
    assert cache.position == 0


@pytest.mark.parametrize(
    ("bucket", "logical_lengths"),
    [(320, (299, 300)), (384, (328, 332))],
)
def test_bucketed_embedding_vision_prefill_build_then_replay_contract(
    monkeypatch: pytest.MonkeyPatch,
    bucket: int,
    logical_lengths: tuple[int, int],
) -> None:
    """Exercise the complete board-free Wall prefill ownership boundary.

    Different logical lengths in one physical bucket must reuse the retained
    text Graph while the gather still returns a fresh mutable destination for
    Vision.  Cache and output slicing remain indexed by the logical length.
    """

    import rpu_backend
    from rpu_backend.adapters import qwen3_5
    from rpu_backend.runtime import hw_attrs

    monkeypatch.setattr(qwen3_5, "_WALL_QWEN35_VOCAB_SIZE", 32)
    monkeypatch.setattr(qwen3_5, "_WALL_QWEN35_HIDDEN_SIZE", 4)
    monkeypatch.setattr(qwen3_5, "_is_admitted_wall_cache_only", lambda _m: True)
    monkeypatch.setattr(hw_attrs, "mark_first_forward_done", lambda _m: None)
    monkeypatch.setattr(torch.rpu, "get_debug_export", lambda: False)
    monkeypatch.setattr(
        rpu_backend.graph,
        "GraphSignature",
        lambda **values: (
            values["op_id"],
            tuple(values["shapes"]),
            tuple(values["dyn_dims"]),
        ),
    )

    class LifecycleGraphCache:
        def __init__(self):
            self.entries = set()
            self.builds = 0
            self.replays = 0

        @contextlib.contextmanager
        def capture(self, signature):
            if signature in self.entries:
                self.replays += 1
            else:
                self.entries.add(signature)
                self.builds += 1
            yield

        def evict(self, _signature):
            pytest.fail("one fixed bucket must retain one Graph entry")

    prefill_cache = LifecycleGraphCache()
    vocab = torch.arange(32 * 4, dtype=torch.float16).reshape(32, 4)
    staging = torch.full((384,), -1, dtype=torch.int32)
    state = SimpleNamespace(
        handle=17,
        graph_cache=LifecycleGraphCache(),
        num_layers=24,
        hidden_size=4,
        rotary_dim=2,
        rope_theta=10_000.0,
        mrope_section=[],
        padding_budget=64,
        padding_rows="auto",
        exact_chunk_size=None,
        prefill_plan_key=None,
        prefill_plan=None,
        prefill_graph=object(),
        prefill_graph_cache=prefill_cache,
        prefill_graph_sig=None,
        prefill_bucket_sizes=(64, 128, 192, 256, 320, 384),
        prefill_graph_op_id="rpu_wall_qwen35_prefill",
        prefill_require_whole_bucket=True,
        wall_embedding_vocab=vocab,
        wall_embedding_ids=staging,
        wall_embedding_buckets=(64, 128, 192, 256, 320, 384),
    )
    inner = SimpleNamespace(_rpu_qwen3_5=state)
    fusion = SimpleNamespace(language_model=inner)
    model = SimpleNamespace(model=fusion)

    class Cache:
        def __init__(self):
            self.position = 0
            self.max_seq_len = 780
            self.allocated_max_seq_len = 780
            self.k_caches = []
            self.v_caches = []
            self.gdn_states = []
            self.conv_states = []

        def update_position(self, count):
            self.position += int(count)

    monkeypatch.setattr(qwen3_5, "Qwen3_5Cache", Cache)
    valid_updates = []
    fusion_destinations = []
    decoder_inputs = []
    vision_ranges = []

    def gather(weight, ids, valid_rows, output_rows):
        output = torch.zeros((output_rows, weight.shape[1]), dtype=weight.dtype)
        output[:valid_rows].copy_(weight.index_select(0, ids.long()))
        return output

    def fuse(_model, hidden, _ids, _pixels, _grid, **kwargs):
        call = len(fusion_destinations)
        start, stop = 40 + call, 44 + call
        assert hidden[0, kwargs["position_ids"].shape[-1] :].view(
            torch.uint16
        ).eq(0).all()
        fusion_destinations.append(hidden)
        hidden[:, start:stop].fill_(1000 + call)
        vision_ranges.append((start, stop, 1000 + call))
        return hidden, kwargs["position_ids"]

    def decoder(_handle, hidden, *_args):
        decoder_inputs.append(hidden.clone())
        return hidden.clone()

    monkeypatch.setattr(
        torch.ops.rpu, "gather_embedding_padded", gather, raising=False
    )
    monkeypatch.setattr(qwen3_5, "fuse_visual_embeds", fuse)
    monkeypatch.setattr(
        torch.ops.rpu,
        "qwen3_5_resolve_prefill_chunk_size",
        lambda _handle, execution_len: execution_len,
        raising=False,
    )
    monkeypatch.setattr(
        torch.ops.rpu,
        "qwen3_5_set_valid_prefill_len",
        lambda _handle, length: valid_updates.append(length),
        raising=False,
    )
    monkeypatch.setattr(
        torch.ops.rpu, "qwen3_5_forward", decoder, raising=False
    )
    monkeypatch.setattr(
        torch.ops.rpu,
        "qwen3_5_get_resolved_chunk_size",
        lambda _handle: bucket,
        raising=False,
    )

    cache = Cache()
    plans = []
    for valid_rows in logical_lengths:
        input_ids = (torch.arange(valid_rows) % 32).view(1, -1)
        position_ids = torch.arange(valid_rows).view(1, -1).expand(3, -1)
        result = qwen3_5._rpu_qwen3_5_forward(
            model,
            input_ids=input_ids,
            past_key_values=cache,
            attention_mask=torch.ones((1, valid_rows), dtype=torch.long),
            position_ids=position_ids,
            pixel_values=torch.ones((1, 4), dtype=torch.float16),
            image_grid_thw=torch.tensor([[1, 2, 2]]),
            mm_token_type_ids=torch.zeros((1, valid_rows), dtype=torch.int32),
            cache_position=torch.arange(valid_rows),
            logits_to_keep=1,
        )
        assert tuple(result.logits.shape) == (1, 1, 0)
        assert cache.position == valid_rows
        plans.append(dict(inner._rpu_last_execution_plan))
        cache.position = 0

    assert valid_updates == list(logical_lengths)
    assert prefill_cache.builds == 1
    assert prefill_cache.replays == 1
    assert len(prefill_cache.entries) == 1
    assert plans == [
        {
            "stage": "prefill",
            "logical_len": valid_rows,
            "execution_len": bucket,
            "bucket_len": bucket,
            "chunk_size": bucket,
            "padding_rows": bucket - valid_rows,
            "position": 0,
        }
        for valid_rows in logical_lengths
    ]
    assert fusion_destinations[0].data_ptr() != fusion_destinations[1].data_ptr()
    for hidden, (start, stop, value), valid_rows in zip(
        decoder_inputs, vision_ranges, logical_lengths
    ):
        assert tuple(hidden.shape) == (1, bucket, 4)
        assert hidden[0, start:stop].eq(value).all()
        assert hidden[0, valid_rows:].view(torch.uint16).eq(0).all()


def test_visual_mask_tail_is_inert_for_bucketed_hidden() -> None:
    from rpu_backend.adapters.qwen3_5.vision import (
        _expand_visual_mask_for_hidden,
    )

    logical = torch.tensor([[False, True, False, True]])
    hidden = torch.empty((1, 6, 3), dtype=torch.float16)
    expanded = _expand_visual_mask_for_hidden(logical, hidden)

    assert tuple(expanded.shape) == tuple(hidden.shape)
    assert expanded[:, :4, 0].tolist() == logical.tolist()
    assert not bool(expanded[:, 4:].any())
    with pytest.raises(RuntimeError, match="fewer hidden rows"):
        _expand_visual_mask_for_hidden(logical, hidden[:, :3])


def test_vision_position_fallback_observes_only_logical_hidden_rows() -> None:
    from rpu_backend.adapters.qwen3_5.vision import (
        _resolve_prefill_position_ids,
    )

    calls = []

    def compute(**kwargs):
        calls.append(kwargs)
        length = int(kwargs["input_ids"].shape[1])
        return torch.arange(length).view(1, 1, length).expand(3, 1, length)

    result = _resolve_prefill_position_ids(
        SimpleNamespace(compute_3d_position_ids=compute),
        None,
        input_ids_cpu=torch.tensor([[1, 2, 3, 4]]),
        hidden=torch.randn((1, 6, 3), dtype=torch.float16),
        image_grid_thw=torch.tensor([[1, 2, 2]]),
        attention_mask=None,
        past_key_values=object(),
        mm_token_type_ids=torch.zeros((1, 4), dtype=torch.int32),
    )

    assert tuple(result.shape) == (3, 4)
    assert tuple(calls[0]["inputs_embeds"].shape) == (1, 4, 3)


def test_bucketed_mrope_preserves_logical_rows_and_only_extends_tail() -> None:
    from rpu_backend.adapters.qwen3_5.text import (
        _normalize_prefill_position_ids,
    )

    logical = torch.stack(
        (
            torch.arange(299),
            torch.arange(299) * 2,
            torch.arange(299) * 3,
        )
    )
    physical = _normalize_prefill_position_ids(
        logical, real_len=299, padded_len=320
    )

    assert tuple(physical.shape) == (3, 320)
    assert torch.equal(physical[:, :299], logical)
    assert torch.equal(
        physical[:, 299:],
        logical[:, -1:] + torch.arange(1, 22).view(1, -1),
    )
