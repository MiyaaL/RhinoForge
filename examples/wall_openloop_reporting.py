"""Board-free summaries of recorded Wall open-loop results.

The timing denominator is the sum of measured policy-request times, rather
than episode wall time. Video decoding, GT comparison and artifact writing
are outside that boundary. Graph snapshots conservatively identify requests
that replay every component; removing only the first request is insufficient
when a later prompt introduces a new signature.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from numbers import Integral, Real
import unicodedata
from typing import Any


_METRICS = ("position_mae", "rotation_geodesic_deg", "gripper_mae")
_REQUIRED_GRAPHS = ("action", "vision", "base_prefill")
_REQUEST_BOUNDARY = (
    "host preprocessing + Vision + Prefill + Action + policy output materialization; "
    "excludes video decoding, GT comparison, logging and artifact writing"
)


def _number(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result) or result < 0 or (positive and result == 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return result


def _count(value: Any, name: str, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    if result < 0 or (positive and result == 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'nonnegative'}")
    return result


def _percentile(values: Sequence[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _timing_summary(seconds: Sequence[float], horizon: int | None) -> dict[str, Any]:
    try:
        total = math.fsum(seconds)
    except OverflowError as exc:
        raise ValueError("total request seconds overflowed") from exc
    count = len(seconds)
    result = {
        "requests": count,
        "generated_action_rows": count * horizon if horizon is not None else 0,
        "total_request_seconds": total,
        "mean_seconds": total / count if count else None,
        "p50_seconds": _percentile(seconds, 0.5) if count else None,
        "p95_seconds": _percentile(seconds, 0.95) if count else None,
        "requests_per_second": count / total if count else None,
        "generated_action_rows_per_second": count * horizon / total if count else None,
    }
    if any(isinstance(value, float) and not math.isfinite(value) for value in result.values()):
        raise ValueError("derived timing statistics must be finite")
    return result


def _graph_snapshot(graph: Any) -> dict[str, dict[str, tuple[int, int]]] | None:
    """Return counters for a complete, valid set of retained Graph caches."""
    if not isinstance(graph, Mapping):
        return None
    names = list(_REQUIRED_GRAPHS)
    if graph.get("preprocess") is not None:
        names.append("preprocess")
    result: dict[str, dict[str, tuple[int, int]]] = {}
    for name in names:
        cache = graph.get(name)
        if not isinstance(cache, Mapping) or cache.get("invariant_ok") is not True:
            return None
        entries = cache.get("entries")
        if not isinstance(entries, list) or not entries:
            return None
        if cache.get("size") != len(entries):
            return None
        counters: dict[str, tuple[int, int]] = {}
        for entry in entries:
            if not isinstance(entry, Mapping):
                return None
            signature = entry.get("signature")
            replay, recapture = entry.get("replay_count"), entry.get("recapture_count")
            if (
                not isinstance(signature, str) or not signature
                or signature in counters or entry.get("non_replayable_reason")
                or isinstance(replay, bool) or not isinstance(replay, Integral) or replay < 0
                or isinstance(recapture, bool) or not isinstance(recapture, Integral) or recapture < 0
            ):
                return None
            counters[signature] = (int(replay), int(recapture))
        result[name] = counters
    return result


def _request_phase(
    previous: dict[str, dict[str, tuple[int, int]]] | None,
    current: dict[str, dict[str, tuple[int, int]]] | None,
) -> str:
    if current is None:
        return "unknown"
    if previous is None:
        return "capture"
    # Component appearance/disappearance or cache eviction cannot establish
    # replay-only execution. Re-added signatures can BUILD again even if they
    # occurred earlier in the episode.
    capture = current.keys() != previous.keys()
    replay_proven = True
    for name, entries in current.items():
        old = previous.get(name, {})
        if entries.keys() != old.keys():
            capture = True
        replay_delta = 0
        for signature, (replays, recaptures) in entries.items():
            prior = old.get(signature)
            if prior is None:
                capture = True
                continue
            if replays < prior[0] or recaptures < prior[1]:
                return "unknown"
            capture |= recaptures > prior[1]
            replay_delta += replays - prior[0]
        replay_proven &= replay_delta > 0
    if capture:
        return "capture"
    return "replay" if replay_proven else "unknown"


def build_openloop_report(meta: Mapping[str, Any], segments: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Build a finite JSON report from ``meta.json`` and ``segments.json``.

    Empty runs produce an unavailable report. Invalid counts, times or metrics
    raise ValueError instead of publishing NaN, infinity or misleading rates.
    The caller supplies aggregate accuracy metrics computed over all evaluated
    frames; this helper never converts action error into a success percentage.
    """
    if not isinstance(meta, Mapping) or not isinstance(segments, Sequence) or isinstance(segments, (str, bytes)):
        raise ValueError("meta must be a mapping and segments must be a sequence")
    horizon_value = meta.get("action_horizon")
    horizon = _count(horizon_value, "action_horizon", positive=True) if horizon_value is not None else None
    if segments and horizon is None:
        raise ValueError("action_horizon is required for measured requests")
    seconds: list[float] = []
    replay_seconds: list[float] = []
    phases: list[str] = []
    evaluated = 0
    previous = None
    for index, segment in enumerate(segments):
        if not isinstance(segment, Mapping):
            raise ValueError(f"segment {index} must be a mapping")
        elapsed = _number(segment.get("seconds"), f"segment {index} seconds", positive=True)
        steps = _count(segment.get("prediction_steps", segment.get("eval_steps")), f"segment {index} prediction_steps", positive=True)
        if horizon is not None and steps > horizon:
            raise ValueError(f"segment {index} prediction_steps exceeds action_horizon")
        evaluated += steps
        seconds.append(elapsed)
        current = _graph_snapshot(segment.get("graph"))
        phase = _request_phase(previous, current)
        phases.append(phase)
        if phase == "replay":
            replay_seconds.append(elapsed)
        previous = current
    if meta.get("evaluated_steps") is not None:
        if _count(meta["evaluated_steps"], "evaluated_steps") != evaluated:
            raise ValueError("evaluated_steps disagrees with segment prediction_steps")
    install = meta.get("install_seconds")
    install_seconds = _number(install, "install_seconds") if install is not None else None
    raw_metrics = meta.get("metrics", {})
    if not isinstance(raw_metrics, Mapping):
        raise ValueError("metrics must be a mapping")
    metrics = {
        name: _number(raw_metrics[name], name) if name in raw_metrics else None
        for name in _METRICS
    }
    ground_truth_source = meta.get("ground_truth_source")
    if ground_truth_source is not None and not isinstance(ground_truth_source, str):
        raise ValueError("ground_truth_source must be text or None")
    profiling = any(
        isinstance(meta.get(name), Mapping) and meta[name].get("enabled") is True
        for name in ("torch_profile", "hw_perf")
    )
    return {
        "schema": "wall-openloop-report-v1",
        "status": "complete" if seconds else "unavailable",
        "requests": len(seconds),
        "action_horizon": horizon,
        "evaluated_frames": evaluated,
        "accuracy": {
            "metrics": metrics,
            "position_unit": "original recording unit; no conversion assumed",
            "rotation_unit": "degree",
            "gripper_unit": "original recording unit",
            "ground_truth_source": ground_truth_source,
            "interpretation": "recorded-action error; no closed-loop success-rate claim",
        },
        "startup": {
            "install_seconds": install_seconds,
            "boundary": (
                "policy.to('rpu'): includes checkpoint weight reading, layout conversion, "
                "device upload and runtime/handle installation; excludes package imports, "
                "host preflight and first-request lazy initialization/Graph BUILD"
            ),
        },
        "performance": {
            "request_boundary": _REQUEST_BOUNDARY,
            "throughput_denominator": "sum of measured request seconds, not episode wall time",
            "generated_row_definition": "one logical action row; H generated rows per policy request",
            "profiling_enabled": profiling,
            "latency_is_diagnostic_only": profiling,
            "first_request_seconds": seconds[0] if seconds else None,
            "all_requests": _timing_summary(seconds, horizon),
            "replay_only": _timing_summary(replay_seconds, horizon),
            "request_phases": phases,
            "capture_request_indices": [i for i, phase in enumerate(phases) if phase == "capture"],
            "unknown_request_indices": [i for i, phase in enumerate(phases) if phase == "unknown"],
            "replay_selection": (
                "unchanged component signatures, invariant caches, monotonic counters, "
                "no recapture and increased replay count in every component; "
                "first observed snapshots are excluded conservatively"
            ),
            "warmup_protocol": "no separate declared performance warmup; replay-only is an observed subset, not a release steady-state benchmark",
        },
    }


def _display_width(value: str) -> int:
    return sum(2 if unicodedata.east_asian_width(character) in ("W", "F") else 1 for character in value)


def _table(rows: Sequence[Sequence[str]]) -> str:
    widths = [max(_display_width(row[column]) for row in rows) for column in range(len(rows[0]))]
    return "\n".join(
        " | ".join(value + " " * (widths[column] - _display_width(value)) for column, value in enumerate(row))
        for row in rows
    )


def _format_number(value: Any, places: int = 6) -> str:
    return "N/A" if value is None else f"{value:.{places}f}"


def format_openloop_report(report: Mapping[str, Any]) -> str:
    """Render an explicit Chinese accuracy/timing summary for the run log."""
    accuracy = report["accuracy"]
    metrics = accuracy["metrics"]
    performance = report["performance"]
    rows = [["请求范围", "数量", "均值(s)", "P50(s)", "P95(s)", "请求/s", "生成动作行/s"]]
    for key, label in (("all_requests", "全部请求"), ("replay_only", "仅 Graph REPLAY 请求")):
        stats = performance[key]
        rows.append([
            label, str(stats["requests"]),
            *[_format_number(stats[name], 4) for name in (
                "mean_seconds", "p50_seconds", "p95_seconds", "requests_per_second", "generated_action_rows_per_second"
            )],
        ])
    accuracy_rows = [
        ["开环误差指标", "数值", "单位"],
        ["位置 MAE", _format_number(metrics["position_mae"]), "原始记录单位"],
        ["旋转测地角均值", _format_number(metrics["rotation_geodesic_deg"]), "度"],
        ["夹爪 MAE", _format_number(metrics["gripper_mae"]), "原始记录单位"],
    ]
    return "\n".join([
        "[openloop-report] 开环精度与推理性能",
        f"评估帧数: {report['evaluated_frames']} | 请求数: {report['requests']} | action horizon: {report['action_horizon']}",
        _table(accuracy_rows),
        "参考: 录制动作 GT；上述误差不等同于闭环任务成功率。",
        f"安装冷启动 policy.to('rpu'): {_format_number(report['startup']['install_seconds'], 3)} s（包含 checkpoint 权重读取、变换、上传及运行时安装）",
        "安装计时不含包导入、host 预检和首请求惰性初始化/Graph BUILD。",
        f"首请求: {_format_number(performance['first_request_seconds'], 4)} s",
        _table(rows),
        "计时: host 预处理 + Vision + Prefill + Action + 策略输出；不含视频解码、GT 比较、日志和落盘。",
        "吞吐: 请求数或生成动作行数 / 请求耗时之和；每请求生成 H 行，末尾实际评估帧可能少于 H。",
        f"Graph capture 请求: {len(performance['capture_request_indices'])} | 生命周期证据不足请求: {len(performance['unknown_request_indices'])}",
        "REPLAY 子集按逐请求 Graph signature/计数器筛选；未另设性能 warmup，不作发布级稳态基准。",
        "Profiling: " + ("开启，耗时包含采集开销，仅作诊断" if performance["profiling_enabled"] else "关闭"),
    ])


if __name__ == "__main__":
    # Importable board-free reporting module: the only direct entry point is
    # the configuration probe.
    import sys

    if "--check-config" in sys.argv[1:]:
        print("configuration OK: wall_openloop_reporting board-free summaries")
        raise SystemExit(0)
    print('usage: import wall_openloop_reporting (library module)')
    raise SystemExit(2)
