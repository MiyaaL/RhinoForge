"""Board-free contract for opt-in deferred Graph completion.

With RPU_WALL_QWEN35_DEFERRED_GRAPHS=1 the Wall Vision and Prefill REPLAYs
return after enqueue, so the next stage's host preparation overlaps the device.
Board evidence (byte-identical sorting predictions, Graph lifecycle, latency)
comes from the sorting open-loop A/B. This file pins the synchronization
contract that makes the overlap safe: the SDK forbids concurrent submission, so
every submission and every host read of RPU memory waits for the in-flight
batch, frees are deferred until it completes, and only the Wall Vision+Prefill
call opts in.
"""

import contextlib
import re
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def _after(text: str, start: str, length: int = 700) -> str:
    return text[text.index(start):][:length]


def test_every_sdk_submission_path_waits_for_a_deferred_batch():
    get = _after(_read("src/core/rpu_kernel_cache.h"),
                 "inline ::rhino_lkn::Queue_t* get(uint8_t core_num", 300)
    assert "rpu_inflight::wait();" in get
    execute = _read("src/graph/graph_runtime_execute.cpp")
    for start in (
        "::rhino_lkn::Queue_t* passthrough_kernel_queue(size_t core_num) {",
        "::rhino_lkn::Queue_t* RpuKernelGraph::ensure_private_queue(size_t num_cores) {",
        "void RpuKernelGraph::launch_segment_for_replay(Segment& seg) {",
    ):
        assert "rpu_inflight::wait();" in _after(execute, start, 400), start
    # Outside src/ops (which submit through QueueCache or the PASSTHROUGH
    # queue), only these Graph launch sites submit a batch.
    sites = []
    for path in (ROOT / "src").rglob("*"):
        if path.suffix not in (".cpp", ".h", ".inc") or "ops" in path.parts:
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if re.search(r"\benqueu?e?_batch\(", line) and not line.lstrip().startswith(("//", "*")):
                sites.append(path.name)
    assert sorted(sites) == ["graph_runtime_execute.cpp"] * 4


def test_host_reads_teardown_and_frees_wait_for_completion():
    ops = _read("src/core/rpu_tensor_ops.inc")
    copy = _after(ops, "at::Tensor &rpu_copy_impl(at::Tensor &self", 1200)
    assert "if (src.device().type() == c10::DeviceType::PrivateUse1) {\n    rpu_inflight::wait();" in copy
    assert copy.index("rpu_inflight::wait();") < copy.index("std::memcpy")
    assert "rpu_inflight::wait();" in _after(ops, "static at::Tensor rpu_to_cpu_zerocopy_impl(", 500)
    allocator = _read("src/core/rpu_caching_allocator.cpp")
    assert "rpu_inflight::free_or_defer(&free_registered_ddr_now, cpu_base);" in allocator
    assert "rpu_inflight::free_or_defer(&caching_free_now, p);" in allocator
    shutdown = _after(_read("src/core/rpu_backend.cpp"), "void rpu_shutdown() {", 600)
    assert shutdown.index("rpu_inflight::wait();") < shutdown.index("RpuExecutionCleanupGuard")
    destructor = _after(_read("src/graph/graph_runtime.cpp"), "RpuKernelGraph::~RpuKernelGraph() {", 200)
    assert "rpu_inflight::owns(private_queue_.get())" in destructor


def test_only_an_eligible_requested_replay_returns_after_enqueue():
    execute = _read("src/graph/graph_runtime_execute.cpp")
    eligible = _after(execute, "bool RpuKernelGraph::deferred_replay_completion_eligible() const {", 900)
    for clause in (
        "segments_.size() == 1",
        "segments_.front().start_idx == 0",
        "segments_.front().end_idx == nodes_.size()",
        "!force_oneshot_on_replay_enabled()",
        "!rpu_hw_perf_trace_enabled()",
        "!kernel_register_outer_fast_build_state_.staged",
    ):
        assert clause in eligible
    assert execute.count("enqueu_batch(/*wait_finish=*/true)") == 2  # BUILD and one-shot stay synchronous
    assert "enqueu_batch(/*wait_finish=*/!defer_replay_completion_)" in execute
    assert execute.count("rpu_inflight::begin(") == 2
    end = _read("src/graph/graph_runtime.cpp")
    replay = _after(end, "case State::REPLAYING: {", 3000)
    assert "rpu_inflight::deferred_completion_requested() &&\n                    deferred_replay_completion_eligible();" in replay
    assert replay.count("defer_replay_completion_ = false;") == 2


def test_prefill_rope_refresh_repeats_the_contiguous_copy_without_waiting():
    setter = _after(_read("src/fused/rpu_qwen3_5_model.cpp"),
                    "void Qwen3_5Model::set_prefill_rope(", 4000)
    refresh = setter[setter.index("const auto refresh = "):]
    assert refresh.index("rpu_ddr_flush_force_sized(src.data_ptr(), src.nbytes());") < \
        refresh.index("std::memcpy(dst.data_ptr(), src.data_ptr(), src.nbytes());") < \
        refresh.index("rpu_ddr_flush_force_sized(dst.data_ptr(), dst.nbytes());")
    assert ".copy_(cos)" not in setter and ".copy_(sin)" not in setter


def test_wall_opt_in_is_cold_validated_and_scoped_to_vision_prefill(monkeypatch):
    from rpu_backend.adapters.wall_qwen35 import runtime

    monkeypatch.delenv("RPU_WALL_QWEN35_DEFERRED_GRAPHS", raising=False)
    assert runtime._deferred_graphs_requested() is False
    monkeypatch.setenv("RPU_WALL_QWEN35_DEFERRED_GRAPHS", "1")
    assert runtime._deferred_graphs_requested() is True
    monkeypatch.setenv("RPU_WALL_QWEN35_DEFERRED_GRAPHS", "on")
    with pytest.raises(ValueError, match="accepts only 0 or 1"):
        runtime._deferred_graphs_requested()

    source = _read("python/rpu_backend/adapters/wall_qwen35/runtime.py")
    prefix = _after(source, "    def _build_prefix(self, prepared", 4000)
    scope = prefix.index("deferred = deferred_completion()")
    assert scope < prefix.index("output = self.base_model(")
    assert prefix.count("deferred_completion") == 2  # import + one scope
    install = _after(source, 'action_state = getattr(self.action_expert, "_rpu_qwen3_5", None)', 900)
    assert 'getattr(action_state, "action_one_graph", False)' in install
    assert 'getattr(action_state, "action_prefix_source", False)' in install


def test_deferred_scope_requires_the_backend_and_restores_the_request(monkeypatch):
    from rpu_backend.graph import _runtime

    monkeypatch.setattr(_runtime, "_cpp_loaded", False)
    with pytest.raises(RuntimeError, match="requires the C\\+\\+ backend"):
        with _runtime.deferred_completion():
            pass

    calls = []

    class FakeExt:
        requested = False

        def graph_deferred_completion_requested(self):
            return self.requested

        def graph_set_deferred_completion(self, value):
            calls.append(value)
            self.requested = value

        def graph_wait_inflight(self):
            calls.append("wait")

    fake = FakeExt()
    monkeypatch.setattr(_runtime, "_cpp_loaded", True)
    monkeypatch.setattr(_runtime, "_cpp_ext", fake)
    with pytest.raises(KeyError):
        with _runtime.deferred_completion():
            assert fake.requested is True
            raise KeyError("body failure")
    # A failed scope completes its batch before the request flag is restored.
    assert calls == [True, "wait", False] and fake.requested is False


def test_reentry_cleanup_and_eager_paths_wait_for_a_deferred_batch():
    graph = _read("src/graph/graph_runtime.cpp")
    owns = "if (rpu_inflight::owns(private_queue_.get())) rpu_inflight::wait();"
    for start in ("void RpuKernelGraph::begin_impl(", "void RpuKernelGraph::abort() {",
                  "void RpuKernelGraph::invalidate_impl(bool from_abort) {"):
        assert owns in _after(graph, start, 700), start
    cleanup = _after(graph, "RpuExecutionCoordinator::Claim RpuExecutionCoordinator::enter_cleanup(", 500)
    assert "rpu_inflight::wait();" in cleanup
    execute = _read("src/graph/graph_runtime_execute.cpp")
    for start in ("void RpuKernelGraph::execute_graph_for_recording() {",
                  "void RpuKernelGraph::execute_graph_for_replaying() {",
                  "void RpuKernelGraph::execute_graph_oneshot() {"):
        assert "rpu_inflight::wait();" in _after(execute, start, 200), start
    proxy = _after(_read("src/graph/graph_runtime.h"), "    RpuQueue* get(uint8_t core_num) {", 400)
    assert "if (!RpuKernelGraph::has_active()) rpu_inflight::wait();" in proxy
    retry = _after(_read("src/core/rpu_caching_allocator.cpp"), "stats_.num_alloc_retries++;", 300)
    assert retry.index("rpu_inflight::wait();") < retry.index("release_blocks(small_blocks_);")


def _capturing_scope(log):
    """A _GraphCaptureScope over fake cache/signature/graph objects."""

    class _Graph:
        def begin(self, sig):
            log.append("begin")

        def state(self):
            return 3  # REPLAYING: end() leaves the cache untouched

        def end(self):
            log.append("end")

        def abort(self):
            log.append("abort")

    class _Cache:
        _impl = object()

        def _graph_for_capture(self, sig):
            return _Graph()

    from rpu_backend.graph._runtime import _GraphCaptureScope

    return _GraphCaptureScope(_Cache(), SimpleNamespace(_impl=object()))


def _record_function_names(names):
    def factory(name):
        names.append(name)
        return contextlib.nullcontext()

    return factory


def test_deferred_wait_span_is_profiler_only_and_precedes_the_submission(
        monkeypatch):
    """The drain is named only under a profiler; the served path is untouched."""
    import torch.profiler as torch_profiler

    from rpu_backend.graph import _runtime

    log, names = [], []
    monkeypatch.setattr(_runtime, "wait_inflight", lambda: log.append("wait"))
    monkeypatch.setattr(torch_profiler, "record_function",
                        _record_function_names(names))

    monkeypatch.setattr(_runtime, "_profiler_active", lambda: False)
    with _capturing_scope(log):
        pass
    # No profiler: no extra wait and no idle record_function (25 us each).
    assert log == ["begin", "end"]
    assert "rpu_graph:wait_inflight" not in names

    monkeypatch.setattr(_runtime, "_profiler_active", lambda: True)
    log.clear()
    names.clear()
    with _capturing_scope(log):
        pass
    # Profiler: the drain is named and completed before end() submits.
    assert log == ["begin", "wait", "end"]
    assert "rpu_graph:wait_inflight" in names


def test_deferred_wait_span_never_breaks_the_graph(monkeypatch):
    from rpu_backend.graph import _runtime

    log = []
    monkeypatch.setattr(_runtime, "_profiler_active", lambda: True)

    def _fail():
        raise RuntimeError("wait failed")

    monkeypatch.setattr(_runtime, "wait_inflight", _fail)
    with _capturing_scope(log):
        pass
    assert log == ["begin", "end"]


def test_action_mask_is_a_host_write_and_errors_complete_the_batch():
    sdpa = _after(_read("src/ops/rpu_sdpa.cpp"), "PreparedMask sdpa_prepare_mask(", 4000)
    assert "slot.copy_(mask_padded);" in sdpa
    assert "mask_padded.to(at::kPrivateUse1)" not in sdpa
    source = _read("python/rpu_backend/adapters/wall_qwen35/runtime.py")
    assert "    @_complete_deferred_on_error\n    def predict_action_chunk(" in source
    wrapper = _after(source, "def _complete_deferred_on_error(method):", 600)
    assert "except BaseException:" in wrapper and "wait_inflight()" in wrapper
