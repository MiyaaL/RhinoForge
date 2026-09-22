import gzip
import hashlib
import importlib.util
import json
from argparse import Namespace
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
HARNESS_PATH = ROOT / "tests/embedding_source_integration_validation.py"


def _load_harness():
    spec = importlib.util.spec_from_file_location(
        "embedding_source_integration_validation_under_test", HARNESS_PATH
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


HARNESS = _load_harness()


def _process(index: int, arm: str) -> dict:
    offsets = {"reference": 100, "source": 200, "legacy": 300}
    return {
        "boot_id": "offline-test-boot",
        "pid": index + offsets[arm],
        "run_uuid": f"{arm}-{index}",
    }


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _selection(arm: str) -> dict:
    source = arm == "source"
    return {
        "normalized": ["embedding"] if source else [],
        "vision_implementation": "reference",
        "action_prefix_implementation": "reference",
        "embedding_implementation": "source" if source else "reference",
    }


def _provenance(arm: str) -> dict:
    return {
        "rhinoforge_version": "0.0.test",
        "python_package": "/test/rhinoforge",
        "rhinoforge_source": {
            "root": "/test/RhinoForge",
            "git_head": "1" * 40,
            "workspace_sha256": _digest("rhinoforge workspace"),
            "runner_sha256": _digest("runner"),
            "installed_python_tree_sha256": _digest("installed python"),
        },
        "rpu_ops_source": {
            "root": "/test/rpu_ops",
            "git_head": "2" * 40,
            "workspace_sha256": _digest("rpu_ops workspace"),
        },
        "extension": {
            "path": "/test/rpu_backend.so",
            "sha256": _digest("extension"),
        },
        "operator_asset": {
            "path": "/test/rhino_ops.ref",
            "sha256": _digest("operator asset"),
        },
        "launch_library": {
            "path": "/test/librhino_launch.so",
            "sha256": _digest("launch library"),
        },
        "loaded_source_operator_libraries": (
            {"/test/gather_embedding.ref": _digest("source library")}
            if arm in {"source", "reference"} else {}
        ),
        "checkpoint_file_sha256": {
            "config.json": _digest("checkpoint config"),
        },
        "checkpoint_tensor_manifest_sha256": _digest("tensor manifest"),
        "checkpoint_action_manifest_sha256": _digest("action manifest"),
        "checkpoint_base_manifest_sha256": _digest("base manifest"),
    }


def _run_binding(arm: str, profile_artifacts: list[dict]) -> dict:
    selection = _selection(arm)
    provenance = _provenance(arm)
    meta_artifacts = [
        {
            "request_idx": artifact["request_idx"],
            "path": f"/test/{arm}-{artifact['request_idx']}.trace.json.gz",
            "trace_bytes": artifact["trace_bytes"],
            "trace_sha256": artifact["sha256"],
        }
        for artifact in profile_artifacts
    ]
    return {
        "binding": "openloop_meta",
        "path": f"/test/{arm}-meta.json",
        "sha256": _digest(f"{arm} meta"),
        "run_id": f"{arm}-run",
        "status": "complete",
        "model_requests": len(profile_artifacts),
        "source_operator_selection": selection,
        "source_operator_selection_sha256": HARNESS._json_sha256(selection),
        "provenance": provenance,
        "provenance_sha256": HARNESS._json_sha256(provenance),
        "torch_profile_artifacts": meta_artifacts,
        "torch_profile_artifacts_sha256": HARNESS._json_sha256(meta_artifacts),
        "provenance_complete": True,
    }


def _write_run_meta(tmp_path: Path, arm: str, profiles: list[Path]) -> Path:
    artifacts = []
    for index, profile in enumerate(profiles):
        raw = profile.read_bytes()
        artifacts.append({
            "path": str(profile.resolve()),
            "trace_bytes": len(raw),
            "trace_sha256": hashlib.sha256(raw).hexdigest(),
            "request_idx": index,
        })
    meta = {
        "run_id": f"{arm}-run",
        "status": "complete",
        "model_requests": len(profiles),
        "source_operator_selection": _selection(arm),
        "provenance": _provenance(arm),
        "torch_profile": {
            "enabled": True,
            "mode": "per_request",
            "includes_graph_build": True,
            "includes_lazy_first_request_setup": True,
            "accumulate_request_events": False,
            "latency_is_diagnostic_only": True,
            "artifacts": artifacts,
        },
    }
    path = tmp_path / f"{arm}-meta.json"
    path.write_text(json.dumps(meta), encoding="utf-8")
    return path


def _embedding_receipt(arm: str, index: int, samples: list[int]) -> dict:
    timing = {"padded_op_ns": samples}
    if arm == "reference":
        timing["legacy_cpu_embedding_copy_ns"] = [3_000_000] * len(samples)
    return {
        "schema": HARNESS.SCHEMA,
        "release_eligible": False,
        "arm": arm,
        "process": _process(index, arm),
        "cases": [{
            "valid_rows": 299,
            "output_rows": 320,
            "variant": 2,
            "uint16_sha256": "a" * 64,
        }],
        "anti_cache": {
            "same_address_changed": True,
            "different_address_equal": True,
            "retained_output": True,
            "inputs_immutable": True,
        },
        "timing": timing,
    }


def _request_receipt(
    arm: str, index: int, samples: list[int], prevision: list[int]
) -> dict:
    process = _process(index + 1000, arm)
    artifacts = [
        {
            "request_idx": request_idx,
            "sha256": _digest(f"{arm}-{index}-profile-{request_idx}"),
            "trace_bytes": 100 + request_idx,
            "events": 10 + request_idx,
            "classification": "build" if request_idx == 0 else "steady",
            "graph_replay_events": 0 if request_idx == 0 else 1,
        }
        for request_idx in range(len(samples) + 1)
    ]
    process["run_uuid"] = hashlib.sha256(
        "".join(artifact["sha256"] for artifact in artifacts).encode("ascii")
    ).hexdigest()
    return {
        "schema": HARNESS.REQUEST_RECEIPT_SCHEMA,
        "release_eligible": False,
        "arm": arm,
        "process": process,
        "excluded_leading_build_profiles": 1,
        "steady_profiles": len(samples),
        "prevision_ns": prevision,
        "request_total_ns": samples,
        "profile_artifacts": artifacts,
        "run_metadata": _run_binding(arm, artifacts),
    }


def test_request_receipt_is_extracted_from_steady_profiles_only(
    tmp_path: Path,
) -> None:
    profiles = []
    for index, (request_us, prevision_us) in enumerate(
        ((6_000_000, 1_000_000), (280_000, 20_000), (270_000, 18_000)),
        start=1,
    ):
        path = tmp_path / f"request-{index:04d}.trace.json.gz"
        events = [
            {
                "name": HARNESS.REQUIRED_REQUEST_SCOPE,
                "ph": "X", "ts": 0, "dur": request_us,
                "pid": 1234, "tid": 7,
            },
            {
                "name": HARNESS.REQUIRED_PREPROCESS_SCOPE,
                "ph": "X", "ts": 10, "dur": 100,
                "pid": 1234, "tid": 7,
            },
            {
                "name": HARNESS.REQUIRED_VISION_SCOPE,
                "ph": "X", "ts": 10 + prevision_us, "dur": 100,
                "pid": 1234, "tid": 7,
            },
        ]
        if index > 1:
            events.append({
                "name": HARNESS.REQUIRED_GRAPH_REPLAY_EVENT,
                "ph": "X", "ts": 50, "dur": 1,
                "pid": 1234, "tid": 7,
            })
        path.write_bytes(gzip.compress(json.dumps({"traceEvents": events}).encode()))
        profiles.append(path)

    run_meta = _write_run_meta(tmp_path, "source", profiles)
    output = tmp_path / "request.json"
    assert HARNESS._extract_request_receipt(Namespace(
        profile=profiles,
        exclude_leading_build=1,
        arm="source",
        run_meta=run_meta,
        allow_unbound_diagnostic=False,
        output=output,
    )) == 0
    receipt = json.loads(output.read_text())
    assert receipt["schema"] == HARNESS.REQUEST_RECEIPT_SCHEMA
    assert receipt["excluded_leading_build_profiles"] == 1
    assert receipt["steady_profiles"] == 2
    assert receipt["prevision_ns"] == [20_000_000, 18_000_000]
    assert receipt["request_total_ns"] == [280_000_000, 270_000_000]
    assert receipt["process"]["pid"] == 1234
    assert [item["classification"] for item in receipt["profile_artifacts"]] == [
        "build", "steady", "steady",
    ]
    assert [item["graph_replay_events"] for item in receipt["profile_artifacts"]] == [
        0, 1, 1,
    ]
    assert receipt["run_metadata"]["provenance_complete"] is True
    assert receipt["run_metadata"]["sha256"] == hashlib.sha256(
        run_meta.read_bytes()
    ).hexdigest()
    assert HARNESS._load_request_receipts([output], "source") == [receipt]


def test_request_receipt_rejects_stage_outside_request(tmp_path: Path) -> None:
    path = tmp_path / "malformed.trace.json.gz"
    path.write_bytes(gzip.compress(json.dumps({"traceEvents": [
        {
            "name": HARNESS.REQUIRED_REQUEST_SCOPE,
            "ph": "X", "ts": 0, "dur": 100,
            "pid": 1234, "tid": 7,
        },
        {
            "name": HARNESS.REQUIRED_PREPROCESS_SCOPE,
            "ph": "X", "ts": 10, "dur": 100,
            "pid": 1234, "tid": 7,
        },
        {
            "name": HARNESS.REQUIRED_VISION_SCOPE,
            "ph": "X", "ts": 20, "dur": 10,
            "pid": 1234, "tid": 7,
        },
    ]}).encode()))

    with pytest.raises(RuntimeError, match="not nested in the request"):
        HARNESS._extract_request_receipt(Namespace(
            profile=[path],
            exclude_leading_build=0,
            arm="legacy",
            run_meta=None,
            allow_unbound_diagnostic=True,
            output=tmp_path / "request.json",
        ))


def _write_receipts(
    tmp_path: Path, stem: str, receipts: list[dict]
) -> list[Path]:
    paths = []
    for index, receipt in enumerate(receipts):
        path = tmp_path / f"{stem}-{index}.json"
        path.write_text(json.dumps(receipt), encoding="utf-8")
        paths.append(path)
    return paths


def _args(
    tmp_path: Path,
    reference: list[Path],
    source: list[Path],
    *,
    request_reference: list[Path] | None = None,
    request_source: list[Path] | None = None,
    request_legacy: list[Path] | None = None,
    profile: list[Path] | None = None,
    profile_arm: str | None = "source",
    require: bool = False,
) -> Namespace:
    return Namespace(
        reference=reference,
        source=source,
        request_reference=request_reference or [],
        request_source=request_source or [],
        request_legacy=request_legacy or [],
        profile=profile or [],
        profile_arm=profile_arm,
        output=tmp_path / "comparison.json",
        require_performance_gates=require,
    )


def test_source_slower_by_more_than_half_ms_prefers_release(tmp_path: Path) -> None:
    reference = _write_receipts(
        tmp_path, "reference",
        [_embedding_receipt("reference", 0, [1_000_000] * 16)],
    )
    source = _write_receipts(
        tmp_path, "source",
        [_embedding_receipt("source", 0, [1_500_001] * 16)],
    )

    assert HARNESS._compare(_args(tmp_path, reference, source)) == 0
    result = json.loads((tmp_path / "comparison.json").read_text())
    assert result["operation"]["timing_preference"] == "release"
    assert result["operation"]["paired_median_delta_ns"] == 500_001
    assert result["local_admission"]["status"] == "pending"
    assert result["runtime_selection"] == {
        "scope": "local_diagnostic_only",
        "selected": "release",
        "RPU_SOURCE_OPS": "",
        "reason": "source_median_slower_than_release_by_more_than_0_5ms",
    }


def test_complete_five_by_sixteen_profile_receipts_cannot_admit_source(
    tmp_path: Path,
) -> None:
    references = [
        _embedding_receipt("reference", index, [2_000_000 + index] * 16)
        for index in range(5)
    ]
    sources = [
        _embedding_receipt("source", index, [1_800_000 + index] * 16)
        for index in range(5)
    ]
    request_references = [
        _request_receipt(
            "reference", index, [100_000_000 + index] * 16,
            [12_000_000 + index] * 16,
        )
        for index in range(5)
    ]
    request_sources = [
        _request_receipt(
            "source", index, [99_000_000 + index] * 16,
            [9_000_000 + index] * 16,
        )
        for index in range(5)
    ]
    request_legacy = [
        _request_receipt(
            "legacy", index, [100_500_000 + index] * 16,
            [12_500_000 + index] * 16,
        )
        for index in range(5)
    ]
    profile = tmp_path / "clean.trace.json"
    profile.write_text(json.dumps({"traceEvents": [
        {
            "name": "wall_qwen35_vision_text_prefill", "ph": "X", "ts": 0,
            "dur": 200, "pid": 1, "tid": 2,
        },
        {
            "name": "wall_qwen35_embedding", "ph": "X", "ts": 10,
            "dur": 100, "pid": 1, "tid": 2,
        },
        {
            "name": "rpu::gather_embedding_padded", "ph": "X", "ts": 20,
            "dur": 20, "pid": 1, "tid": 2,
        },
    ]}), encoding="utf-8")
    args = _args(
        tmp_path,
        _write_receipts(tmp_path, "reference", references),
        _write_receipts(tmp_path, "source", sources),
        request_reference=_write_receipts(
            tmp_path, "request-reference", request_references
        ),
        request_source=_write_receipts(
            tmp_path, "request-source", request_sources
        ),
        request_legacy=_write_receipts(
            tmp_path, "request-legacy", request_legacy
        ),
        profile=[profile],
        require=True,
    )

    assert HARNESS._compare(args) == 2
    result = json.loads(args.output.read_text())
    assert result["operation"]["full_steady_protocol"] is True
    assert result["prevision"]["median_improvement_at_least_2ms"] is True
    assert result["whole_request"]["paired_ci_no_regression"] is True
    assert result["whole_request"]["p95_regression_within_0_5ms"] is True
    assert result["local_admission"]["diagnostic_evidence_complete"] is True
    assert result["local_admission"]["status"] == "pending"
    assert result["request_measurement"]["admission_eligible"] is False
    assert result["runtime_selection"]["selected"] == "release"
    assert result["runtime_selection"]["RPU_SOURCE_OPS"] == ""
    assert result["legacy_cpu_fallback"]["full_steady_protocol"] is True
    assert result["three_arm_deltas_ns"]["status"] == "complete"
    assert result["release_eligible"] is False

    # A caller cannot relabel the producer's trace-derived timing.
    for path in args.request_source + args.request_reference + args.request_legacy:
        forged = json.loads(path.read_text())
        forged["profiler_enabled"] = False
        path.write_text(json.dumps(forged), encoding="utf-8")
    assert HARNESS._compare(args) == 2
    assert json.loads(args.output.read_text())["local_admission"]["status"] == "pending"

    args.profile_arm = "reference"
    assert HARNESS._compare(args) == 2
    mismatched = json.loads(args.output.read_text())
    assert mismatched["profile"]["arm_matches_selection"] is False
    assert mismatched["runtime_selection"]["selected"] == "release"

    args.profile_arm = "source"
    unbound_legacy = json.loads(args.request_legacy[0].read_text())
    unbound_legacy["run_metadata"] = HARNESS._unbound_request_binding()
    args.request_legacy[0].write_text(json.dumps(unbound_legacy), encoding="utf-8")
    assert HARNESS._compare(args) == 2
    incomplete = json.loads(args.output.read_text())
    assert incomplete["request_provenance_complete"] is False
    assert incomplete["local_admission"]["status"] == "pending"
    assert incomplete["runtime_selection"]["selected"] == "release"


def test_whole_request_p95_regression_keeps_release(tmp_path: Path) -> None:
    references = [
        _embedding_receipt("reference", index, [2_000_000] * 16)
        for index in range(5)
    ]
    sources = [
        _embedding_receipt("source", index, [1_800_000] * 16)
        for index in range(5)
    ]
    request_references = [
        _request_receipt(
            "reference", index, [100_000_000] * 16, [12_000_000] * 16
        )
        for index in range(5)
    ]
    # Fifteen improved iterations keep the process median/CI below zero, while
    # one outlier per process pushes aggregate P95 above the 0.5 ms limit.
    request_sources = [
        _request_receipt(
            "source", index, [99_900_000] * 15 + [101_000_000],
            [9_000_000] * 16,
        )
        for index in range(5)
    ]
    request_legacy = [
        _request_receipt(
            "legacy", index, [100_000_000] * 16, [12_000_000] * 16
        )
        for index in range(5)
    ]
    profile = tmp_path / "clean.trace.json"
    profile.write_text(json.dumps({"traceEvents": [
        {
            "name": "wall_qwen35_vision_text_prefill", "ph": "X", "ts": 0,
            "dur": 200, "pid": 1, "tid": 2,
        },
        {
            "name": "wall_qwen35_embedding", "ph": "X", "ts": 10,
            "dur": 100, "pid": 1, "tid": 2,
        },
        {
            "name": "rpu::gather_embedding_padded", "ph": "X", "ts": 20,
            "dur": 20, "pid": 1, "tid": 2,
        },
    ]}), encoding="utf-8")
    args = _args(
        tmp_path,
        _write_receipts(tmp_path, "reference", references),
        _write_receipts(tmp_path, "source", sources),
        request_reference=_write_receipts(
            tmp_path, "request-reference", request_references
        ),
        request_source=_write_receipts(
            tmp_path, "request-source", request_sources
        ),
        request_legacy=_write_receipts(
            tmp_path, "request-legacy", request_legacy
        ),
        profile=[profile],
        require=True,
    )

    assert HARNESS._compare(args) == 2
    result = json.loads(args.output.read_text())
    assert result["whole_request"]["paired_ci_no_regression"] is True
    assert result["whole_request"]["p95_regression_within_0_5ms"] is False
    assert result["local_admission"]["status"] == "pending"
    assert result["runtime_selection"]["selected"] == "release"


def test_prevision_improvement_below_two_ms_keeps_release(tmp_path: Path) -> None:
    references = [
        _embedding_receipt("reference", index, [2_000_000] * 16)
        for index in range(5)
    ]
    sources = [
        _embedding_receipt("source", index, [1_800_000] * 16)
        for index in range(5)
    ]
    request_references = [
        _request_receipt(
            "reference", index, [100_000_000] * 16, [12_000_000] * 16
        )
        for index in range(5)
    ]
    request_sources = [
        _request_receipt(
            "source", index, [99_000_000] * 16, [10_500_001] * 16
        )
        for index in range(5)
    ]
    request_legacy = [
        _request_receipt(
            "legacy", index, [100_000_000] * 16, [12_000_000] * 16
        )
        for index in range(5)
    ]
    profile = tmp_path / "clean.trace.json"
    profile.write_text(json.dumps({"traceEvents": [
        {
            "name": "wall_qwen35_vision_text_prefill", "ph": "X", "ts": 0,
            "dur": 200, "pid": 1, "tid": 2,
        },
        {
            "name": "wall_qwen35_embedding", "ph": "X", "ts": 10,
            "dur": 100, "pid": 1, "tid": 2,
        },
        {
            "name": "rpu::gather_embedding_padded", "ph": "X", "ts": 20,
            "dur": 20, "pid": 1, "tid": 2,
        },
    ]}), encoding="utf-8")
    args = _args(
        tmp_path,
        _write_receipts(tmp_path, "reference", references),
        _write_receipts(tmp_path, "source", sources),
        request_reference=_write_receipts(
            tmp_path, "request-reference", request_references
        ),
        request_source=_write_receipts(
            tmp_path, "request-source", request_sources
        ),
        request_legacy=_write_receipts(
            tmp_path, "request-legacy", request_legacy
        ),
        profile=[profile],
        require=True,
    )

    assert HARNESS._compare(args) == 2
    result = json.loads(args.output.read_text())
    assert result["prevision"]["median_improvement_ns"] == 1_499_999
    assert result["prevision"]["median_improvement_at_least_2ms"] is False
    assert result["runtime_selection"]["selected"] == "release"


def test_request_receipt_without_prevision_field_fails_closed(
    tmp_path: Path,
) -> None:
    receipt = _request_receipt(
        "reference", 0, [100_000_000] * 16, [12_000_000] * 16
    )
    del receipt["prevision_ns"]
    path = tmp_path / "request.json"
    path.write_text(json.dumps(receipt), encoding="utf-8")

    with pytest.raises(RuntimeError, match="missing prevision_ns"):
        HARNESS._load_request_receipts([path], "reference")


def test_request_receipt_rejects_schema_release_and_trace_binding_tampering(
    tmp_path: Path,
) -> None:
    receipt = _request_receipt(
        "source", 0, [99_000_000] * 16, [9_000_000] * 16
    )

    for label, mutate, message in (
        (
            "schema",
            lambda value: value.update(schema="rhinoforge-wall-request-profile-v1"),
            "not arm=source",
        ),
        (
            "release",
            lambda value: value.update(release_eligible=True),
            "release_eligible=false",
        ),
        (
            "artifact",
            lambda value: value["profile_artifacts"][1].update(
                sha256=_digest("tampered trace")
            ),
            "profile SHA-256 mismatch",
        ),
    ):
        changed = json.loads(json.dumps(receipt))
        mutate(changed)
        path = tmp_path / f"{label}.json"
        path.write_text(json.dumps(changed), encoding="utf-8")
        with pytest.raises(RuntimeError, match=message):
            HARNESS._load_request_receipts([path], "source")


def test_request_receipt_rejects_native_selection_and_graph_phase_tampering(
    tmp_path: Path,
) -> None:
    receipt = _request_receipt(
        "source", 0, [99_000_000] * 16, [9_000_000] * 16
    )
    wrong_selection = json.loads(json.dumps(receipt))
    wrong_selection["run_metadata"]["source_operator_selection"] = _selection(
        "reference"
    )
    wrong_selection["run_metadata"]["source_operator_selection_sha256"] = (
        HARNESS._json_sha256(
            wrong_selection["run_metadata"]["source_operator_selection"]
        )
    )
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(json.dumps(wrong_selection), encoding="utf-8")
    with pytest.raises(RuntimeError, match="requires source selection"):
        HARNESS._load_request_receipts([selection_path], "source")

    no_replay = json.loads(json.dumps(receipt))
    no_replay["profile_artifacts"][1]["graph_replay_events"] = 0
    replay_path = tmp_path / "no-replay.json"
    replay_path.write_text(json.dumps(no_replay), encoding="utf-8")
    with pytest.raises(RuntimeError, match="missing Graph REPLAY"):
        HARNESS._load_request_receipts([replay_path], "source")


def test_same_boot_pid_with_different_run_uuid_is_not_fresh_process_evidence() -> None:
    first = {"process": _process(0, "source")}
    second = {"process": {**_process(0, "source"), "run_uuid": "different"}}
    assert HARNESS._fresh_processes([first, second]) is False


def test_unbound_legacy_requires_explicit_flag_and_cannot_complete_gate(
    tmp_path: Path,
) -> None:
    profile = tmp_path / "legacy.trace.json.gz"
    profile.write_bytes(gzip.compress(json.dumps({"traceEvents": [
        {
            "name": HARNESS.REQUIRED_REQUEST_SCOPE,
            "ph": "X", "ts": 0, "dur": 1_000,
            "pid": 1234, "tid": 7,
        },
        {
            "name": HARNESS.REQUIRED_PREPROCESS_SCOPE,
            "ph": "X", "ts": 10, "dur": 100,
            "pid": 1234, "tid": 7,
        },
        {
            "name": HARNESS.REQUIRED_VISION_SCOPE,
            "ph": "X", "ts": 500, "dur": 100,
            "pid": 1234, "tid": 7,
        },
    ]}).encode()))
    base = dict(
        profile=[profile],
        exclude_leading_build=0,
        arm="legacy",
        run_meta=None,
        output=tmp_path / "legacy.json",
    )
    with pytest.raises(RuntimeError, match="allow-unbound-diagnostic"):
        HARNESS._extract_request_receipt(Namespace(
            **base, allow_unbound_diagnostic=False,
        ))
    assert HARNESS._extract_request_receipt(Namespace(
        **base, allow_unbound_diagnostic=True,
    )) == 0
    receipt = json.loads((tmp_path / "legacy.json").read_text())
    assert receipt["run_metadata"]["binding"] == "unbound_diagnostic"
    assert receipt["run_metadata"]["provenance_complete"] is False
    assert HARNESS._load_request_receipts(
        [tmp_path / "legacy.json"], "legacy"
    ) == [receipt]


def test_gzip_profile_gate_finds_forbidden_ops_and_hidden_copy(
    tmp_path: Path,
) -> None:
    trace = {
        "traceEvents": [
            {
                "name": "wall_qwen35_vision_text_prefill", "ph": "X", "ts": 0,
                "dur": 200, "pid": 1, "tid": 2,
            },
            {
                "name": "wall_qwen35_embedding", "ph": "X", "ts": 5,
                "dur": 100, "pid": 1, "tid": 2,
            },
            {
                "name": "rpu::gather_embedding_padded", "ph": "X", "ts": 10,
                "dur": 80, "pid": 1, "tid": 2,
            },
            {
                "name": "aten::embedding", "ph": "X", "ts": 20,
                "dur": 1, "pid": 1, "tid": 2, "args": {},
            },
            {
                "name": "aten::_to_copy", "ph": "X", "ts": 30,
                "dur": 1, "pid": 1, "tid": 2,
                "args": {"Input Dims": [[1, 320, 2048]]},
            },
            {
                # A same-device/dtype Tensor.to wrapper is not evidence of a
                # CPU->RPU copy unless a real copy op is nested beneath it.
                "name": "aten::to", "ph": "X", "ts": 40,
                "dur": 1, "pid": 1, "tid": 2,
                "args": {"Input Dims": [[1, 320, 2048]]},
            },
            {
                # Vision positional interpolation may use an nn.Embedding on
                # cold BUILD. The gate targets the language-embedding scope.
                "name": "aten::embedding", "ph": "X", "ts": 110,
                "dur": 1, "pid": 1, "tid": 2, "args": {},
            },
            {
                "name": "aten::new_zeros", "ph": "X", "ts": 120,
                "dur": 1, "pid": 1, "tid": 2,
                "args": {"Input Dims": [[1, 21, 2048]]},
            },
            {
                "name": "aten::cat", "ph": "X", "ts": 130,
                "dur": 1, "pid": 1, "tid": 2,
                "args": {"Input Dims": [[1, 299, 2048], [1, 21, 2048]]},
            },
            {
                "name": "aten::cat", "ph": "X", "ts": 140,
                "dur": 1, "pid": 1, "tid": 2,
                "args": {"Input Dims": [[1, 320, 4]]},
            },
        ]
    }
    path = tmp_path / "profile.trace.json.gz"
    path.write_bytes(gzip.compress(json.dumps(trace).encode()))

    result = HARNESS._profile_summary([path])
    assert result["passed"] is False
    assert {hit["reason"] for hit in result["forbidden_hits"]} == {
        "forbidden_cpu_embedding_or_index_op",
        "forbidden_hidden_padding_op",
        "forbidden_1xNx2048_hidden_copy",
    }
    assert all("args" not in hit for hit in result["forbidden_hits"])
    assert {hit["name"] for hit in result["forbidden_hits"]} == {
        "aten::embedding", "aten::_to_copy", "aten::new_zeros", "aten::cat",
    }
    assert sum(hit["name"] == "aten::cat" for hit in result["forbidden_hits"]) == 1


def test_profile_without_required_ranges_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "empty.trace.json"
    path.write_text(json.dumps({"traceEvents": []}), encoding="utf-8")

    result = HARNESS._profile_summary([path])
    assert result["status"] == "complete"
    assert result["passed"] is False
    assert result["forbidden_hits"] == []
    assert result["required_event_hits"] == {
        "outer_scope": 0,
        "embedding_scope": 0,
        "gather_embedding_padded": 0,
        "source_kernel_optional": 0,
    }
