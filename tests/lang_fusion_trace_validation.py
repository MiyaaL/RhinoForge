#!/usr/bin/env python3
"""Validate the exact 18-mixer/two-program Wall language native trace census.

Standalone, board-free CLI. Input traces and JSON receipts must be outside the
repository. This proves native Compute topology for one trace, not numerical
accuracy, unprofiled latency, or Graph lifecycle.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = ("lang_conv_silu_prefill_f16", "lang_gdr_prefill_f16")
LAYERS = 18


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value, label):
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0, f"Invalid {label}")
    return float(value)


def positive_integer(value, label):
    require(not isinstance(value, bool) and str(value).isdigit(), f"Invalid {label}")
    result = int(value)
    require(result > 0, f"Invalid {label}")
    return result


def census(document, report):
    require(isinstance(document, dict), "Trace root must be an object")
    require(isinstance(document.get("otherData"), dict), "Missing native trace metadata")
    metadata = document["otherData"]
    require(metadata.get("source") == "rhino-launch-kernel HW perf trace",
            "Unknown trace source; a native Rhino Launch HW perf trace is required")
    frequency = positive_integer(metadata.get("frequency_hz"), "frequency_hz")
    report["frequency_hz"] = frequency
    events = document.get("traceEvents")
    require(isinstance(events, list) and events, "Missing traceEvents")
    active = {}
    spans = []
    for index, event in enumerate(events):
        require(isinstance(event, dict), f"Event {index} is not an object")
        phase, category = event.get("ph"), event.get("cat")
        if phase in ("s", "f"):
            require(category == "SYNC", f"Event {index}: unknown flow category")
            continue
        require(phase in ("B", "E"), f"Event {index}: unknown phase {phase!r}")
        require(category in ("Compute", "DMA"), f"Event {index}: unknown span category {category!r}")
        name = event.get("name")
        require(isinstance(name, str) and name.strip(), f"Event {index}: missing span name")
        require(category != "Compute" or not name.lower().startswith("unknown"),
                f"Event {index}: unresolved Compute program name")
        require("pid" in event and "tid" in event, f"Event {index}: missing track identity")
        key = (event["pid"], event["tid"])
        require(all(isinstance(value, (str, int)) and not isinstance(value, bool) for value in key),
                f"Event {index}: invalid track identity")
        timestamp = number(event.get("ts"), f"timestamp at event {index}")
        if phase == "B":
            require(key not in active, f"Event {index}: nested/unpaired begin on one native stream")
            active[key] = event
            continue
        require(key in active, f"Event {index}: end without begin")
        begin = active.pop(key)
        require(begin["name"] == name and begin["cat"] == category,
                f"Event {index}: begin/end name or category mismatch")
        start = float(begin["ts"])
        require(timestamp >= start, f"Event {index}: end precedes begin")
        span = {"name": name, "category": category, "start_us": start,
                "end_us": timestamp, "wall_us": timestamp - start, "track": key}
        if category == "Compute":
            args = event.get("args")
            require(isinstance(args, dict), f"Event {index}: missing native Compute duration")
            cycles = positive_integer(args.get("duration_cycles"), "Compute duration_cycles")
            duration = cycles * 1e6 / frequency
            declared = number(args.get("duration_us"), "Compute duration_us")
            # Native JSON timestamps/durations have 0.001 us decimal precision.
            require(abs(duration - span["wall_us"]) <= 0.00101
                    and abs(duration - declared) <= 0.00101,
                    f"Event {index}: native cycle and timestamp durations disagree")
            span.update(duration_cycles=cycles, native_us=duration)
        spans.append(span)
    require(not active, "Unpaired begin events at end of trace")
    require(spans, "Trace has no paired native spans")
    compute = sorted((span for span in spans if span["category"] == "Compute"),
                     key=lambda span: (span["start_us"], span["end_us"]))
    require(compute, "Trace has no Compute spans")
    for previous, current in zip(compute, compute[1:]):
        require(current["start_us"] >= previous["end_us"],
                "Overlapping Compute spans make the projection-boundary census ambiguous")
    start = min(span["start_us"] for span in spans)
    end = max(span["end_us"] for span in spans)
    report.update(trace_start_us=start, trace_end_us=end, trace_duration_us=end - start,
                  total_compute_calls=len(compute),
                  total_compute_native_us=sum(span["native_us"] for span in compute))
    projection_indices = [i for i, span in enumerate(compute) if span["name"] == "lang_qkv_zba"]
    report["linear_mixer_count"] = len(projection_indices)
    errors = report["errors"]
    if len(projection_indices) != LAYERS:
        errors.append(f"Expected {LAYERS} lang_qkv_zba boundaries, found {len(projection_indices)}")
    blocks = []
    durations = defaultdict(list)
    covered = set()
    for ordinal, begin_index in enumerate(projection_indices):
        begin = compute[begin_index]
        end_index = None
        for candidate in range(begin_index + 1, len(compute)):
            name = compute[candidate]["name"]
            if name in ("lang_qkv_zba", "lang_qkv"):
                break
            if name == "lang_o":
                end_index = candidate
                break
        if end_index is None:
            errors.append(f"Mixer {ordinal}: missing lang_o before the next projection/end")
            continue
        end_span = compute[end_index]
        require(begin["track"] == end_span["track"],
                f"Mixer {ordinal}: projection boundaries are on different streams")
        inner = compute[begin_index + 1:end_index]
        names = [span["name"] for span in inner]
        passed = names == list(EXPECTED)
        if not passed:
            errors.append(f"Mixer {ordinal}: expected ordered conv/GDR pair; observed {dict(Counter(names))}")
        for index in range(begin_index + 1, end_index):
            covered.add(index)
        for span in inner:
            durations[span["name"]].append(span["native_us"])
        blocks.append({"ordinal": ordinal, "compute_count": len(inner), "compute_names": names,
                       "interval_us": end_span["start_us"] - begin["end_us"],
                       "compute_native_us": sum(span["native_us"] for span in inner),
                       "compute_native_cycles": sum(span["duration_cycles"] for span in inner),
                       "passed": passed})
    extra = Counter(span["name"] for index, span in enumerate(compute)
                    if span["name"] in EXPECTED and index not in covered)
    if extra:
        errors.append(f"Fusion Compute spans occur outside paired mixer intervals: {dict(extra)}")
    report["mixers"] = blocks
    report["paired_mixer_count"] = len(blocks)
    report["mixer_compute_calls"] = sum(block["compute_count"] for block in blocks)
    report["mixer_interval_us_sum"] = sum(block["interval_us"] for block in blocks)
    report["mixer_compute_native_us_sum"] = sum(block["compute_native_us"] for block in blocks)
    report["operators"] = {
        name: {"count": len(values), "native_us_sum": sum(values),
               "native_us_mean": statistics.mean(values), "native_us_median": statistics.median(values),
               "native_us_min": min(values), "native_us_max": max(values)}
        for name, values in sorted(durations.items())
    }
    report["passed"] = not errors and len(blocks) == LAYERS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    trace, output = args.trace.resolve(), args.output.resolve()
    for path in (trace, output):
        if path == ROOT or ROOT in path.parents:
            parser.error("Sensitive trace inputs and receipts must stay outside the repository")
    if output.exists() or output == trace:
        parser.error("Output must be a new file, distinct from the input trace")
    report = {"schema": "wall-qwen35-linear-fusion-trace-v1", "trace": str(trace),
              "expected_mixers": LAYERS, "expected_compute_order": list(EXPECTED),
              "timing_source": "native duration_cycles / frequency_hz; timestamps are microseconds",
              "scope": "one profiled replay; no numerical, unprofiled-latency or Graph-lifecycle claim",
              "verifier_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "passed": False, "errors": []}
    try:
        raw = trace.read_bytes()
        report["trace_sha256"] = hashlib.sha256(raw).hexdigest()
        report["trace_bytes"] = len(raw)
        def reject_constant(value):
            raise ValueError(f"Non-finite JSON constant: {value}")
        census(json.loads(raw, parse_constant=reject_constant), report)
    except (OSError, TypeError, ValueError, KeyError) as error:
        report["errors"].append(str(error))
        report["passed"] = False
    os.umask(0o077)
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"passed": report["passed"], "receipt": str(output),
                      "linear_mixer_count": report.get("linear_mixer_count"),
                      "mixer_compute_calls": report.get("mixer_compute_calls"),
                      "error_count": len(report["errors"])}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
