"""Independent numerical and lifecycle fixtures; no backend imports required."""

from __future__ import annotations

import json
from pathlib import Path
import runpy

import pytest


_HELPER = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "wall_openloop_reporting.py"))
build_openloop_report = _HELPER["build_openloop_report"]
format_openloop_report = _HELPER["format_openloop_report"]


def _graph(signatures, replays):
    return {
        component: {
            "size": len(signatures),
            "invariant_ok": True,
            "entries": [
                {"signature": f"{component}:{signature}", "replay_count": count, "recapture_count": 0}
                for signature, count in zip(signatures, replays)
            ],
        }
        for component in ("action", "vision", "base_prefill")
    }


def _meta(frames):
    return {
        "action_horizon": 16,
        "evaluated_steps": frames,
        "install_seconds": 42,
        "metrics": {"position_mae": 0.125, "rotation_geodesic_deg": 12.5, "gripper_mae": 0.25},
        "torch_profile": {"enabled": False},
        "hw_perf": {"enabled": False},
    }


def test_late_graph_build_is_excluded_and_partial_tail_is_not_generated_rows():
    segments = [
        {"seconds": 100, "prediction_steps": 16, "graph": _graph(["A"], [0])},
        {"seconds": 2, "prediction_steps": 16, "graph": _graph(["A"], [1])},
        {"seconds": 40, "prediction_steps": 16, "graph": _graph(["A", "B"], [1, 0])},
        {"seconds": 4, "prediction_steps": 16, "graph": _graph(["A", "B"], [1, 1])},
        {"seconds": 6, "prediction_steps": 8, "graph": _graph(["A", "B"], [1, 2])},
    ]
    report = build_openloop_report(_meta(72), segments)
    timing = report["performance"]
    assert timing["request_phases"] == ["capture", "replay", "capture", "replay", "replay"]
    assert timing["capture_request_indices"] == [0, 2]
    assert timing["all_requests"]["mean_seconds"] == pytest.approx(30.4)
    assert timing["all_requests"]["p50_seconds"] == 6
    assert timing["all_requests"]["p95_seconds"] == pytest.approx(88)
    assert timing["all_requests"]["generated_action_rows"] == 80
    replay = timing["replay_only"]
    assert replay["requests"] == 3
    assert replay["mean_seconds"] == 4
    assert replay["p50_seconds"] == 4
    assert replay["p95_seconds"] == pytest.approx(5.8)
    assert replay["requests_per_second"] == pytest.approx(0.25)
    assert replay["generated_action_rows_per_second"] == 4
    assert report["accuracy"]["metrics"]["position_mae"] == 0.125
    json.dumps(report, allow_nan=False)
    log = format_openloop_report(report)
    assert "原始记录单位" in log
    assert "闭环任务成功率" in log
    assert "包含 checkpoint 权重读取、变换、上传" in log
    assert "不含包导入、host 预检和首请求" in log
    assert "includes checkpoint weight reading" in report["startup"]["boundary"]


def test_one_request_and_empty_run_have_no_invented_replay_rate():
    report = build_openloop_report(_meta(7), [{"seconds": 2, "prediction_steps": 7, "graph": _graph(["A"], [0])}])
    assert report["performance"]["replay_only"]["requests"] == 0
    assert report["performance"]["replay_only"]["requests_per_second"] is None
    assert "N/A" in format_openloop_report(report)
    empty = build_openloop_report({}, [])
    assert empty["status"] == "unavailable"
    assert empty["evaluated_frames"] == 0
    assert empty["performance"]["first_request_seconds"] is None
    json.dumps(empty, allow_nan=False)


def test_missing_graph_evidence_is_not_replay_and_profiling_is_diagnostic():
    meta = _meta(32)
    meta["hw_perf"]["enabled"] = True
    report = build_openloop_report(meta, [
        {"seconds": 2, "prediction_steps": 16},
        {"seconds": 1, "prediction_steps": 16},
    ])
    assert report["performance"]["unknown_request_indices"] == [0, 1]
    assert report["performance"]["replay_only"]["requests"] == 0
    assert report["performance"]["latency_is_diagnostic_only"] is True
    assert "采集开销" in format_openloop_report(report)


def test_recapture_counter_change_and_signature_reappearance_are_not_replay():
    graphs = [_graph(["A"], [0]), _graph(["A"], [1]), _graph(["B"], [0]), _graph(["A"], [0])]
    for cache in graphs[1].values():
        cache["entries"][0]["recapture_count"] = 1
    report = build_openloop_report(_meta(64), [
        {"seconds": 1, "prediction_steps": 16, "graph": graph}
        for graph in graphs
    ])
    assert report["performance"]["request_phases"] == ["capture"] * 4


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -1, 0, True, "2"])
def test_invalid_request_seconds_reject(invalid):
    with pytest.raises(ValueError, match="seconds"):
        build_openloop_report(_meta(16), [{"seconds": invalid, "prediction_steps": 16}])


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -1])
def test_invalid_accuracy_reject(invalid):
    meta = _meta(16)
    meta["metrics"]["rotation_geodesic_deg"] = invalid
    with pytest.raises(ValueError, match="rotation_geodesic_deg"):
        build_openloop_report(meta, [{"seconds": 1, "prediction_steps": 16}])


def test_inconsistent_frame_counts_reject():
    with pytest.raises(ValueError, match="disagrees"):
        build_openloop_report(_meta(15), [{"seconds": 1, "prediction_steps": 16}])


def test_finite_inputs_cannot_publish_infinite_throughput_or_total():
    with pytest.raises(ValueError, match="finite"):
        build_openloop_report(_meta(16), [{"seconds": 1e-320, "prediction_steps": 16}])
    with pytest.raises(ValueError, match="overflowed"):
        build_openloop_report(_meta(32), [{"seconds": 1e308, "prediction_steps": 16}] * 2)
