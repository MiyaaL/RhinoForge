#!/usr/bin/env python3
"""Board differential and timing harness for Wall padded embedding gather.

Run the two arms in fresh processes under the canonical board lease, then
compare their pointer-free receipts::

    RPU_SOURCE_OPS= python tests/embedding_source_integration_validation.py run \
        --arm reference --output /tmp/embedding-reference.json
    RPU_SOURCE_OPS=embedding python tests/embedding_source_integration_validation.py run \
        --arm source --output /tmp/embedding-source.json
    python tests/embedding_source_integration_validation.py compare \
        --reference /tmp/embedding-reference.json \
        --source /tmp/embedding-source.json

Request-level receipts are derived from per-request Torch traces without
counting the leading Graph BUILD profile::

    python tests/embedding_source_integration_validation.py request \
        --arm source --profile /tmp/profile/request-0001.trace.json.gz \
        --profile /tmp/profile/request-0002.trace.json.gz \
        --run-meta /tmp/wall-run/meta.json \
        --output /tmp/source-request.json

Source and reference request receipts must bind the complete open-loop
``meta.json`` that produced the traces.  An old legacy trace without such a
producer may still be summarized with ``--allow-unbound-diagnostic``, but that
receipt is deliberately ineligible for the complete performance gate.

For the strict local runtime-selection gate, pass five independently generated
``--reference`` and ``--source`` receipts (each collected with
``--timing-iters 16``), five whole-request receipts for each of release,
source, and legacy CPU fallback, and a Torch trace whose ``--profile-arm``
matches the source-vs-release winner. A schema-v2 whole-request receipt binds
``arm``, process identity, trace hashes, Graph classification, run provenance,
``prevision_ns`` and ``request_total_ns``. The two sample arrays have distinct
timing boundaries: the former ends when Vision starts; the latter covers the
complete request. The prevision and whole-request gates compare the selected
source/release arm against legacy, never source against release. Missing or
unbound evidence is reported as pending and selects release.

The native op accepts RPU IDs to avoid a device-to-host validation round trip.
Consequently this harness, like the Wall adapter, validates the ID value domain
on CPU before refreshing the persistent RPU staging allocation. The source
kernel's out-of-range zeroing remains a second safety net, not the primary host
validation contract. Receipts are local diagnostics and are never release
attestation.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import time
import uuid

import torch
import torch.nn.functional as F


VOCAB_ROWS = 256277
HIDDEN = 2048
MAX_ROWS = 384
CASES = (
    (1, 1), (15, 15), (16, 16), (17, 17),
    (31, 31), (32, 32), (33, 33),
    (63, 63), (64, 64), (65, 65),
    (299, 320), (320, 320), (383, 384), (384, 384),
)
SCHEMA = "rhinoforge-wall-embedding-local-diagnostic-v1"
FULL_PROCESS_PAIRS = 5
FULL_STEADY_ITERATIONS = 16
MAX_REGRESSION_NS = 500_000
MIN_PREVISION_IMPROVEMENT_NS = 2_000_000
BOOTSTRAP_TRIALS = 4096
BOOTSTRAP_SEED = 0xE6BED
FORBIDDEN_PROFILE_OPS = (
    "aten::embedding",
    "aten::index_select",
    "aten::new_zeros",
    "aten::cat",
)
HIDDEN_COPY_OPS = (
    "aten::_to_copy",
    "aten::copy_",
    "memcpy htod",
)
REQUIRED_GATHER_EVENT = "rpu::gather_embedding_padded"
REQUIRED_EMBEDDING_SCOPE = "wall_qwen35_embedding"
REQUIRED_OUTER_SCOPE = "wall_qwen35_vision_text_prefill"
REQUIRED_REQUEST_SCOPE = "generate_flow_action_batch"
REQUIRED_PREPROCESS_SCOPE = "wall_qwen35_preprocess"
REQUIRED_VISION_SCOPE = "rpu_wall_qwen35_vision"
REQUIRED_GRAPH_REPLAY_EVENT = "rpu_graph::end_REPLAYING"
REQUEST_RECEIPT_SCHEMA = "rhinoforge-wall-request-profile-v2"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_GIT_HEAD_RE = re.compile(r"^[0-9a-f]{40}(?:[0-9a-f]{24})?$")


def _sha256_bits(value: torch.Tensor) -> str:
    raw = value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _validate_ids_cpu(ids: torch.Tensor) -> torch.Tensor:
    ids = ids.detach().to(device="cpu", dtype=torch.int32).contiguous()
    if ids.dim() != 1 or ids.numel() < 1 or ids.numel() > MAX_ROWS:
        raise ValueError("embedding IDs must be a non-empty CPU int32 vector <=384")
    low = int(ids.min().item())
    high = int(ids.max().item())
    if low < 0 or high >= VOCAB_ROWS:
        raise ValueError(
            f"embedding ID outside [0,{VOCAB_ROWS}): min={low}, max={high}"
        )
    return ids


def _ids(valid_rows: int, variant: int) -> torch.Tensor:
    if variant == 1:
        return torch.full((valid_rows,), 42, dtype=torch.int32)
    base = torch.tensor(
        [0, VOCAB_ROWS - 1, 1, VOCAB_ROWS - 2, 42, 65535, 131071, 17],
        dtype=torch.int32,
    )
    values = base.repeat((valid_rows + base.numel() - 1) // base.numel())[:valid_rows]
    if variant == 2:
        generator = torch.Generator().manual_seed(0xE6BED)
        values = values[torch.randperm(valid_rows, generator=generator)]
    return values.contiguous()


def _make_vocab() -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    vocab = torch.zeros((VOCAB_ROWS, HIDDEN), dtype=torch.float16)
    bits = vocab.view(torch.int16)
    selected = sorted({
        int(value)
        for valid, _ in CASES
        for variant in range(3)
        for value in _ids(valid, variant).tolist()
    })
    raw_pattern = (
        0x0000, 0x8000, 0x0001, 0x03FF, 0x0400, 0x3C00,
        0xBC00, 0x7C00, 0xFC00, 0x7E01, 0x3555, 0xB555,
    )
    signed_pattern = torch.tensor(
        [value if value < 0x8000 else value - 0x10000 for value in raw_pattern],
        dtype=torch.int16,
    )
    row = signed_pattern.repeat((HIDDEN + len(raw_pattern) - 1) // len(raw_pattern))[:HIDDEN]
    for ordinal, index in enumerate(selected):
        bits[index].copy_(torch.roll(row, ordinal % len(raw_pattern)))
    return vocab, bits, selected


def _expected(vocab_bits: torch.Tensor, ids: torch.Tensor,
              output_rows: int) -> torch.Tensor:
    result = torch.zeros((output_rows, HIDDEN), dtype=torch.int16)
    result[: ids.numel()].copy_(vocab_bits.index_select(0, ids.long()))
    return result


def _percentile95(samples: list[int]) -> float:
    ordered = sorted(samples)
    return float(ordered[max(0, (95 * len(ordered) + 99) // 100 - 1)])


def _quantile(samples: list[float], fraction: float) -> float:
    if not samples:
        raise ValueError("quantile requires at least one sample")
    ordered = sorted(samples)
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return float(ordered[lower] * (1.0 - weight) + ordered[upper] * weight)


def _paired_median_ci95(process_deltas: list[float]) -> tuple[float, float]:
    """Return a deterministic process-level bootstrap CI.

    Each input is one fresh process pair's median sample delta. Resampling the
    process pairs (rather than treating all iterations as independent
    processes) avoids pseudo-replication of the 16 steady iterations.
    """
    if not process_deltas:
        raise ValueError("paired CI requires at least one process delta")
    rng = random.Random(BOOTSTRAP_SEED)
    count = len(process_deltas)
    bootstrap = [
        float(statistics.median(
            process_deltas[rng.randrange(count)] for _ in range(count)
        ))
        for _ in range(BOOTSTRAP_TRIALS)
    ]
    return _quantile(bootstrap, 0.025), _quantile(bootstrap, 0.975)


def _read_json(path: Path) -> dict:
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise RuntimeError(f"expected a JSON object: {path}")
    return value


def _json_sha256(value: object) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require_sha256(value: object, *, label: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise RuntimeError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _require_nonempty_string(value: object, *, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"{label} must be a non-empty string")
    return value


def _validate_file_identity(value: object, *, label: str) -> None:
    if not isinstance(value, dict) or set(value) != {"path", "sha256"}:
        raise RuntimeError(f"{label} must contain exactly path and sha256")
    _require_nonempty_string(value["path"], label=f"{label}.path")
    _require_sha256(value["sha256"], label=f"{label}.sha256")


def _validate_source_identity(
    value: object, *, label: str, rhinoforge: bool,
) -> None:
    required = {"root", "git_head", "workspace_sha256"}
    if rhinoforge:
        required |= {"runner_sha256", "installed_python_tree_sha256"}
    if not isinstance(value, dict) or not required.issubset(value):
        raise RuntimeError(f"{label} is missing source identity fields")
    _require_nonempty_string(value["root"], label=f"{label}.root")
    head = value["git_head"]
    if not isinstance(head, str) or _GIT_HEAD_RE.fullmatch(head) is None:
        raise RuntimeError(f"{label}.git_head must be a Git object ID")
    _require_sha256(
        value["workspace_sha256"], label=f"{label}.workspace_sha256"
    )
    if rhinoforge:
        _require_sha256(
            value["runner_sha256"], label=f"{label}.runner_sha256"
        )
        _require_sha256(
            value["installed_python_tree_sha256"],
            label=f"{label}.installed_python_tree_sha256",
        )


def _validate_run_provenance(value: object, *, source_selected: bool) -> dict:
    if not isinstance(value, dict):
        raise RuntimeError("run metadata has no provenance object")
    _require_nonempty_string(
        value.get("rhinoforge_version"), label="provenance.rhinoforge_version"
    )
    _require_nonempty_string(
        value.get("python_package"), label="provenance.python_package"
    )
    _validate_source_identity(
        value.get("rhinoforge_source"),
        label="provenance.rhinoforge_source",
        rhinoforge=True,
    )
    _validate_source_identity(
        value.get("rpu_ops_source"),
        label="provenance.rpu_ops_source",
        rhinoforge=False,
    )
    for key in ("extension", "operator_asset", "launch_library"):
        _validate_file_identity(value.get(key), label=f"provenance.{key}")

    loaded = value.get("loaded_source_operator_libraries")
    if not isinstance(loaded, dict):
        raise RuntimeError(
            "provenance.loaded_source_operator_libraries must be an object"
        )
    for path, digest in loaded.items():
        _require_nonempty_string(
            path, label="provenance.loaded_source_operator_libraries path"
        )
        _require_sha256(
            digest,
            label=f"provenance.loaded_source_operator_libraries[{path!r}]",
        )
    if source_selected and not loaded:
        raise RuntimeError("source run metadata has no loaded source library")
    # A source-linked extension has a DT_NEEDED dependency on the pinned ABI-6
    # library even when an explicit empty selector chooses the reference
    # implementation. Selection is proven independently by the immutable
    # source_operator_selection receipt; a verified dependency mapping alone
    # must not be treated as source-kernel execution.

    checkpoint_files = value.get("checkpoint_file_sha256")
    if not isinstance(checkpoint_files, dict) or not checkpoint_files:
        raise RuntimeError("provenance.checkpoint_file_sha256 must be non-empty")
    for path, digest in checkpoint_files.items():
        _require_nonempty_string(
            path, label="provenance.checkpoint_file_sha256 path"
        )
        _require_sha256(
            digest, label=f"provenance.checkpoint_file_sha256[{path!r}]"
        )
    for key in (
        "checkpoint_tensor_manifest_sha256",
        "checkpoint_action_manifest_sha256",
        "checkpoint_base_manifest_sha256",
    ):
        _require_sha256(value.get(key), label=f"provenance.{key}")
    return value


def _validate_source_selection(value: object, *, arm: str) -> dict:
    if not isinstance(value, dict):
        raise RuntimeError("run metadata has no source_operator_selection object")
    normalized = value.get("normalized")
    if (
        not isinstance(normalized, list)
        or any(not isinstance(item, str) or not item for item in normalized)
        or normalized != sorted(set(normalized))
    ):
        raise RuntimeError("source_operator_selection.normalized is not canonical")
    expected = ["embedding"] if arm == "source" else []
    if normalized != expected:
        raise RuntimeError(
            f"{arm} request run requires source selection {expected!r}; "
            f"got {normalized!r}"
        )
    implementations = {
        "vision": value.get("vision_implementation"),
        "action_prefix": value.get("action_prefix_implementation"),
        "embedding": value.get("embedding_implementation"),
    }
    for operator, implementation in implementations.items():
        expected_implementation = "source" if operator in normalized else "reference"
        if implementation != expected_implementation:
            raise RuntimeError(
                f"source selection disagrees with native {operator} implementation"
            )
    return value


def _positive_samples(value: object, *, label: str) -> list[int]:
    if not isinstance(value, list) or not value:
        raise RuntimeError(f"{label} must be a non-empty sample list")
    samples = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise RuntimeError(f"{label} contains a non-numeric sample")
        if not math.isfinite(float(item)) or item <= 0:
            raise RuntimeError(f"{label} contains a non-positive sample")
        samples.append(int(item))
    return samples


def _process_identity(receipt: dict) -> tuple[object, object, object] | None:
    process = receipt.get("process")
    if not isinstance(process, dict):
        return None
    identity = (process.get("boot_id"), process.get("pid"), process.get("run_uuid"))
    if not isinstance(identity[0], str) or not identity[0]:
        return None
    if isinstance(identity[1], bool) or not isinstance(identity[1], int):
        return None
    if not isinstance(identity[2], str) or not identity[2]:
        return None
    return identity


def _fresh_processes(receipts: list[dict]) -> bool:
    identities = [_process_identity(receipt) for receipt in receipts]
    if not all(identity is not None for identity in identities):
        return False
    # A caller-controlled run UUID cannot turn two receipts split from one OS
    # process into independent fresh-process evidence.  Require the boot/PID
    # pair itself to be unique in addition to the full receipt identity.
    process_ids = {(identity[0], identity[1]) for identity in identities}
    return (
        len(set(identities)) == len(receipts)
        and len(process_ids) == len(receipts)
    )


def _current_process_identity() -> dict:
    boot_id_path = Path("/proc/sys/kernel/random/boot_id")
    boot_id = (
        boot_id_path.read_text(encoding="utf-8").strip()
        if boot_id_path.is_file()
        else "unavailable"
    )
    return {
        "boot_id": boot_id,
        "pid": os.getpid(),
        "run_uuid": str(uuid.uuid4()),
    }


def _has_sample_key(receipt: dict, key: str) -> bool:
    timing = receipt.get("timing")
    return (
        isinstance(timing, dict) and key in timing
    ) or key in receipt or (key == "request_total_ns" and "samples_ns" in receipt)


def _sample_series(receipt: dict, key: str, *, label: str) -> list[int]:
    timing = receipt.get("timing")
    if isinstance(timing, dict) and key in timing:
        return _positive_samples(timing[key], label=label)
    if key in receipt:
        return _positive_samples(receipt[key], label=label)
    if key == "request_total_ns" and "samples_ns" in receipt:
        return _positive_samples(receipt["samples_ns"], label=label)
    raise RuntimeError(f"{label} is missing {key}")


def _timing_summary(reference: list[dict], source: list[dict], key: str) -> dict:
    if not reference and not source:
        return {
            "status": "missing",
            "full_steady_protocol": False,
            "process_pairs": 0,
            "sample_pairs": 0,
        }
    key_presence = [
        _has_sample_key(receipt, key) for receipt in reference + source
    ]
    if not any(key_presence):
        return {
            "status": "missing",
            "full_steady_protocol": False,
            "process_pairs": 0,
            "sample_pairs": 0,
        }
    if not all(key_presence):
        raise RuntimeError(f"{key} is present in only part of the receipt set")
    if len(reference) != len(source):
        raise RuntimeError(
            f"{key} requires equal reference/source process counts: "
            f"{len(reference)} != {len(source)}"
        )
    reference_samples = []
    source_samples = []
    process_deltas = []
    for index, (reference_receipt, source_receipt) in enumerate(
        zip(reference, source, strict=True)
    ):
        reference_process = _sample_series(
            reference_receipt, key, label=f"reference[{index}] {key}"
        )
        source_process = _sample_series(
            source_receipt, key, label=f"source[{index}] {key}"
        )
        if len(reference_process) != len(source_process):
            raise RuntimeError(
                f"{key} process pair {index} has unequal sample counts"
            )
        reference_samples.extend(reference_process)
        source_samples.extend(source_process)
        process_deltas.append(float(statistics.median(
            source_value - reference_value
            for reference_value, source_value in zip(
                reference_process, source_process, strict=True
            )
        )))
    process_count = len(reference)
    sample_counts = [
        len(_sample_series(receipt, key, label=f"{key} receipt"))
        for receipt in reference + source
    ]
    distinct_processes = _fresh_processes(reference + source)
    full_protocol = (
        process_count >= FULL_PROCESS_PAIRS
        and min(sample_counts) >= FULL_STEADY_ITERATIONS
        and distinct_processes
    )
    ci_low, ci_high = _paired_median_ci95(process_deltas)
    reference_p95 = _percentile95(reference_samples)
    source_p95 = _percentile95(source_samples)
    paired_median_delta = float(statistics.median(process_deltas))
    return {
        "status": "complete" if full_protocol else "partial",
        "full_steady_protocol": full_protocol,
        "required_process_pairs": FULL_PROCESS_PAIRS,
        "required_iterations_per_process": FULL_STEADY_ITERATIONS,
        "process_pairs": process_count,
        "sample_pairs": len(reference_samples),
        "min_iterations_per_process": min(sample_counts),
        "distinct_processes": distinct_processes,
        "reference_median_ns": float(statistics.median(reference_samples)),
        "source_median_ns": float(statistics.median(source_samples)),
        "reference_p95_ns": reference_p95,
        "source_p95_ns": source_p95,
        "p95_delta_ns": source_p95 - reference_p95,
        "paired_median_delta_ns": paired_median_delta,
        "paired_median_delta_ci95_ns": [ci_low, ci_high],
        "median_regression_within_0_5ms": paired_median_delta <= MAX_REGRESSION_NS,
        "p95_regression_within_0_5ms": (
            source_p95 - reference_p95 <= MAX_REGRESSION_NS
        ),
        "paired_ci_no_regression": ci_high <= 0.0,
    }


def _single_arm_timing_summary(receipts: list[dict], key: str) -> dict:
    if not receipts or not any(_has_sample_key(receipt, key) for receipt in receipts):
        return {
            "status": "missing",
            "full_steady_protocol": False,
            "processes": 0,
            "samples": 0,
        }
    if not all(_has_sample_key(receipt, key) for receipt in receipts):
        raise RuntimeError(f"{key} is present in only part of the receipt set")
    per_process = [
        _sample_series(receipt, key, label=f"{key} receipt")
        for receipt in receipts
    ]
    samples = [sample for process in per_process for sample in process]
    full_protocol = (
        len(receipts) >= FULL_PROCESS_PAIRS
        and min(map(len, per_process)) >= FULL_STEADY_ITERATIONS
        and _fresh_processes(receipts)
    )
    return {
        "status": "complete" if full_protocol else "partial",
        "full_steady_protocol": full_protocol,
        "processes": len(receipts),
        "samples": len(samples),
        "min_iterations_per_process": min(map(len, per_process)),
        "distinct_processes": _fresh_processes(receipts),
        "median_ns": float(statistics.median(samples)),
        "p95_ns": _percentile95(samples),
    }


def _contains_wall_hidden_shape(value: object) -> bool:
    if isinstance(value, dict):
        return any(_contains_wall_hidden_shape(item) for item in value.values())
    if isinstance(value, list):
        for index in range(max(0, len(value) - 2)):
            first, rows, hidden = value[index:index + 3]
            if (
                first == 1
                and isinstance(rows, int) and not isinstance(rows, bool)
                and 1 <= rows <= MAX_ROWS
                and hidden == HIDDEN
            ):
                return True
        return any(_contains_wall_hidden_shape(item) for item in value)
    if isinstance(value, str):
        return bool(re.search(
            rf"[\[\(]\s*1\s*,\s*(?:[1-9]|[1-9]\d|[1-2]\d{{2}}|3[0-7]\d|38[0-4])"
            rf"\s*,\s*{HIDDEN}\s*[\]\)]",
            value,
        ))
    return False


def _event_interval(event: dict) -> tuple[object, object, float, float] | None:
    if event.get("ph") != "X":
        return None
    timestamp = event.get("ts")
    duration = event.get("dur")
    if (
        isinstance(timestamp, bool) or not isinstance(timestamp, (int, float))
        or isinstance(duration, bool) or not isinstance(duration, (int, float))
        or not math.isfinite(float(timestamp))
        or not math.isfinite(float(duration))
        or duration < 0
        or event.get("pid") is None
        or event.get("tid") is None
    ):
        return None
    start = float(timestamp)
    return event["pid"], event["tid"], start, start + float(duration)


def _event_in_scope(event: dict, scopes: list[tuple]) -> bool:
    interval = _event_interval(event)
    if interval is None:
        return False
    pid, tid, start, end = interval
    return any(
        pid == scope_pid
        and tid == scope_tid
        and start >= scope_start
        and end <= scope_end
        for scope_pid, scope_tid, scope_start, scope_end in scopes
    )


def _profile_summary(paths: list[Path]) -> dict:
    if not paths:
        return {
            "status": "missing",
            "passed": False,
            "scope_aware": True,
            "scope": REQUIRED_EMBEDDING_SCOPE,
            "outer_scope": REQUIRED_OUTER_SCOPE,
            "traces": 0,
            "forbidden_hits": [],
            "required_event_hits": {
                "outer_scope": 0,
                "embedding_scope": 0,
                "gather_embedding_padded": 0,
                "source_kernel_optional": 0,
            },
        }
    hits = []
    artifacts = []
    required_hits = {
        "outer_scope": 0,
        "embedding_scope": 0,
        "gather_embedding_padded": 0,
        "source_kernel_optional": 0,
    }
    for path in paths:
        compressed = path.read_bytes()
        trace = _read_json(path)
        events = trace.get("traceEvents")
        if not isinstance(events, list):
            raise RuntimeError(f"profile has no traceEvents list: {path}")
        sha256 = hashlib.sha256(compressed).hexdigest()
        artifacts.append({"sha256": sha256, "events": len(events)})
        outer_scopes = []
        for event in events:
            if not isinstance(event, dict):
                continue
            name = str(event.get("name", ""))
            if name == REQUIRED_OUTER_SCOPE or name.startswith(
                REQUIRED_OUTER_SCOPE + " "
            ):
                interval = _event_interval(event)
                if interval is not None and interval[3] > interval[2]:
                    outer_scopes.append(interval)
        required_hits["outer_scope"] += len(outer_scopes)
        embedding_scopes = []
        for event in events:
            if not isinstance(event, dict):
                continue
            name = str(event.get("name", ""))
            if (
                name == REQUIRED_EMBEDDING_SCOPE
                or name.startswith(REQUIRED_EMBEDDING_SCOPE + " ")
            ) and _event_in_scope(event, outer_scopes):
                interval = _event_interval(event)
                if interval is not None and interval[3] > interval[2]:
                    embedding_scopes.append(interval)
        required_hits["embedding_scope"] += len(embedding_scopes)
        for event in events:
            if not isinstance(event, dict):
                continue
            name = str(event.get("name", ""))
            lower_name = name.lower()
            in_embedding_scope = _event_in_scope(event, embedding_scopes)
            if in_embedding_scope:
                if name == REQUIRED_GATHER_EVENT or name.startswith(
                    REQUIRED_GATHER_EVENT + " "
                ):
                    required_hits["gather_embedding_padded"] += 1
                if "gather_embedding_f16" in name:
                    required_hits["source_kernel_optional"] += 1
            if not _event_in_scope(event, outer_scopes):
                continue
            hidden_shape = _contains_wall_hidden_shape(event.get("args", {}))
            if in_embedding_scope and any(
                name == forbidden or name.startswith(forbidden + ".")
                for forbidden in FORBIDDEN_PROFILE_OPS[:2]
            ):
                hits.append({
                    "artifact_sha256": sha256,
                    "name": name,
                    "reason": "forbidden_cpu_embedding_or_index_op",
                })
            if hidden_shape:
                if any(
                    name == forbidden or name.startswith(forbidden + ".")
                    for forbidden in FORBIDDEN_PROFILE_OPS[2:]
                ):
                    hits.append({
                        "artifact_sha256": sha256,
                        "name": name,
                        "reason": "forbidden_hidden_padding_op",
                    })
                if any(token in lower_name for token in HIDDEN_COPY_OPS):
                    hits.append({
                        "artifact_sha256": sha256,
                        "name": name,
                        "reason": "forbidden_1xNx2048_hidden_copy",
                    })
    return {
        "status": "complete",
        "scope_aware": True,
        "scope": REQUIRED_EMBEDDING_SCOPE,
        "outer_scope": REQUIRED_OUTER_SCOPE,
        "passed": (
            not hits
            and required_hits["outer_scope"] > 0
            and required_hits["embedding_scope"] > 0
            and required_hits["gather_embedding_padded"] > 0
        ),
        "traces": len(paths),
        "artifacts": artifacts,
        "forbidden_hits": hits,
        "required_event_hits": required_hits,
    }


def _one_profile_interval(events: list[dict], name: str, path: Path) -> dict:
    matches = [
        event for event in events
        if isinstance(event, dict) and event.get("name") == name
        and _event_interval(event) is not None
        and float(event.get("dur", 0)) > 0
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"profile must contain exactly one positive {name!r} range: "
            f"{path} has {len(matches)}"
        )
    return matches[0]


def _canonical_existing_file(path: Path, *, label: str) -> Path:
    if path.is_symlink():
        raise RuntimeError(f"{label} must not be a symlink: {path}")
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise RuntimeError(f"cannot resolve {label}: {path}") from exc
    if not resolved.is_file():
        raise RuntimeError(f"{label} is not a regular file: {path}")
    return resolved


def _bound_request_profiles(
    paths: list[Path], run_meta_path: Path, *, arm: str,
) -> tuple[list[Path], dict]:
    run_meta_file = _canonical_existing_file(
        run_meta_path, label="open-loop run metadata"
    )
    run_meta_raw = run_meta_file.read_bytes()
    run_meta = _read_json(run_meta_file)
    if run_meta.get("status") != "complete":
        raise RuntimeError("open-loop run metadata must have status=complete")
    run_id = _require_nonempty_string(
        run_meta.get("run_id"), label="open-loop run metadata run_id"
    )
    model_requests = run_meta.get("model_requests")
    if (
        isinstance(model_requests, bool)
        or not isinstance(model_requests, int)
        or model_requests <= 0
        or model_requests != len(paths)
    ):
        raise RuntimeError(
            "open-loop run metadata model_requests must equal the supplied "
            "profile count"
        )

    selection = _validate_source_selection(
        run_meta.get("source_operator_selection"), arm=arm
    )
    provenance = _validate_run_provenance(
        run_meta.get("provenance"), source_selected=arm == "source"
    )
    torch_profile = run_meta.get("torch_profile")
    if not isinstance(torch_profile, dict):
        raise RuntimeError("open-loop run metadata has no torch_profile object")
    required_profile_fields = {
        "enabled": True,
        "mode": "per_request",
        "includes_graph_build": True,
        "includes_lazy_first_request_setup": True,
        "accumulate_request_events": False,
        "latency_is_diagnostic_only": True,
    }
    for key, expected in required_profile_fields.items():
        if torch_profile.get(key) != expected:
            raise RuntimeError(
                f"open-loop torch_profile.{key} must be {expected!r}"
            )
    meta_artifacts = torch_profile.get("artifacts")
    if not isinstance(meta_artifacts, list) or len(meta_artifacts) != model_requests:
        raise RuntimeError(
            "open-loop torch_profile artifacts must cover every model request"
        )

    supplied: dict[Path, Path] = {}
    for path in paths:
        canonical = _canonical_existing_file(path, label="request profile")
        if canonical in supplied:
            raise RuntimeError(f"duplicate request profile: {path}")
        supplied[canonical] = path
    ordered_paths: list[Path | None] = [None] * model_requests
    normalized_artifacts: list[dict | None] = [None] * model_requests
    for artifact in meta_artifacts:
        if not isinstance(artifact, dict):
            raise RuntimeError("open-loop torch_profile artifact must be an object")
        request_idx = artifact.get("request_idx")
        if (
            isinstance(request_idx, bool)
            or not isinstance(request_idx, int)
            or not 0 <= request_idx < model_requests
            or ordered_paths[request_idx] is not None
        ):
            raise RuntimeError(
                "open-loop torch_profile request_idx values must be unique and "
                "contiguous"
            )
        artifact_path = _canonical_existing_file(
            Path(_require_nonempty_string(
                artifact.get("path"), label="torch_profile artifact path"
            )),
            label="torch_profile artifact",
        )
        if artifact_path not in supplied:
            raise RuntimeError(
                "supplied profile is not the artifact named by open-loop metadata: "
                f"{artifact_path}"
            )
        data = artifact_path.read_bytes()
        trace_bytes = artifact.get("trace_bytes")
        if (
            isinstance(trace_bytes, bool)
            or not isinstance(trace_bytes, int)
            or trace_bytes <= 0
            or trace_bytes != len(data)
        ):
            raise RuntimeError("torch_profile artifact byte count mismatch")
        digest = _require_sha256(
            artifact.get("trace_sha256"),
            label="torch_profile artifact trace_sha256",
        )
        if hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError("torch_profile artifact SHA-256 mismatch")
        ordered_paths[request_idx] = supplied[artifact_path]
        normalized_artifacts[request_idx] = {
            "request_idx": request_idx,
            "path": str(artifact_path),
            "trace_bytes": trace_bytes,
            "trace_sha256": digest,
        }
    if any(path is None for path in ordered_paths):
        raise RuntimeError("open-loop torch_profile artifact coverage is incomplete")
    assert all(artifact is not None for artifact in normalized_artifacts)
    artifacts_snapshot = [
        artifact for artifact in normalized_artifacts if artifact is not None
    ]
    binding = {
        "binding": "openloop_meta",
        "path": str(run_meta_file),
        "sha256": hashlib.sha256(run_meta_raw).hexdigest(),
        "run_id": run_id,
        "status": "complete",
        "model_requests": model_requests,
        "source_operator_selection": selection,
        "source_operator_selection_sha256": _json_sha256(selection),
        "provenance": provenance,
        "provenance_sha256": _json_sha256(provenance),
        "torch_profile_artifacts": artifacts_snapshot,
        "torch_profile_artifacts_sha256": _json_sha256(artifacts_snapshot),
        "provenance_complete": True,
    }
    return [path for path in ordered_paths if path is not None], binding


def _unbound_request_binding() -> dict:
    return {
        "binding": "unbound_diagnostic",
        "provenance_complete": False,
        "reason": "legacy profile has no complete open-loop run metadata",
    }


def _extract_request_receipt(args: argparse.Namespace) -> int:
    run_meta = getattr(args, "run_meta", None)
    allow_unbound = bool(getattr(args, "allow_unbound_diagnostic", False))
    if args.arm in {"reference", "source"}:
        if run_meta is None:
            raise RuntimeError(
                f"{args.arm} request receipt requires --run-meta"
            )
        if allow_unbound:
            raise RuntimeError(
                "--allow-unbound-diagnostic is only valid for legacy receipts"
            )
    elif run_meta is None and not allow_unbound:
        raise RuntimeError(
            "legacy receipt without --run-meta requires "
            "--allow-unbound-diagnostic"
        )

    if run_meta is not None:
        paths, run_binding = _bound_request_profiles(
            list(args.profile), run_meta, arm=args.arm
        )
    else:
        paths = sorted(args.profile, key=lambda path: path.name)
        run_binding = _unbound_request_binding()
    excluded = args.exclude_leading_build
    if excluded < 0 or excluded >= len(paths):
        raise RuntimeError(
            "request receipt must retain at least one profile after excluding "
            "leading Graph BUILD requests"
        )
    if run_binding["provenance_complete"] and excluded != 1:
        raise RuntimeError(
            "run-metadata-bound receipts must exclude exactly one leading "
            "Graph BUILD profile"
        )

    samples = []
    artifacts = []
    process_ids = set()
    for index, path in enumerate(paths):
        compressed = path.read_bytes()
        trace = _read_json(path)
        events = trace.get("traceEvents")
        if not isinstance(events, list):
            raise RuntimeError(f"profile has no traceEvents list: {path}")
        request = _one_profile_interval(events, REQUIRED_REQUEST_SCOPE, path)
        preprocess = _one_profile_interval(
            events, REQUIRED_PREPROCESS_SCOPE, path
        )
        vision = _one_profile_interval(events, REQUIRED_VISION_SCOPE, path)
        request_interval = _event_interval(request)
        preprocess_interval = _event_interval(preprocess)
        vision_interval = _event_interval(vision)
        assert request_interval is not None
        assert preprocess_interval is not None and vision_interval is not None
        if (
            request_interval[0:2] != preprocess_interval[0:2]
            or request_interval[0:2] != vision_interval[0:2]
            or preprocess_interval[2] < request_interval[2]
            or preprocess_interval[3] > request_interval[3]
            or vision_interval[2] <= preprocess_interval[2]
            or vision_interval[2] > request_interval[3]
            or vision_interval[3] > request_interval[3]
        ):
            raise RuntimeError(
                "preprocess-to-Vision boundary is not nested in the request "
                f"range: {path}"
            )
        pid = request.get("pid")
        if isinstance(pid, bool) or not isinstance(pid, int):
            raise RuntimeError(f"profile request range has no integer pid: {path}")
        process_ids.add(pid)
        digest = hashlib.sha256(compressed).hexdigest()
        replay_events = sum(
            1
            for event in events
            if isinstance(event, dict)
            and event.get("name") == REQUIRED_GRAPH_REPLAY_EVENT
            and _event_in_scope(event, [request_interval])
        )
        classification = "build" if index < excluded else "steady"
        if run_binding["provenance_complete"]:
            if classification == "build" and replay_events != 0:
                raise RuntimeError(
                    f"leading Graph BUILD trace contains REPLAY evidence: {path}"
                )
            if classification == "steady" and replay_events <= 0:
                raise RuntimeError(
                    f"steady request trace has no Graph REPLAY evidence: {path}"
                )
        artifacts.append({
            "request_idx": index,
            "sha256": digest,
            "trace_bytes": len(compressed),
            "events": len(events),
            "classification": classification,
            "graph_replay_events": replay_events,
        })
        samples.append({
            "prevision_ns": int(round(
                (vision_interval[2] - preprocess_interval[2]) * 1000.0
            )),
            "request_total_ns": int(round(float(request["dur"]) * 1000.0)),
        })

    if len(process_ids) != 1:
        raise RuntimeError("request profiles must come from one fresh process")
    retained = samples[excluded:]
    process = _current_process_identity()
    process["pid"] = next(iter(process_ids))
    process["run_uuid"] = hashlib.sha256(
        "".join(item["sha256"] for item in artifacts).encode("ascii")
    ).hexdigest()
    receipt = {
        "schema": REQUEST_RECEIPT_SCHEMA,
        "arm": args.arm,
        "process": process,
        "excluded_leading_build_profiles": excluded,
        "steady_profiles": len(retained),
        "prevision_ns": [sample["prevision_ns"] for sample in retained],
        "request_total_ns": [sample["request_total_ns"] for sample in retained],
        "profile_artifacts": artifacts,
        "run_metadata": run_binding,
        "release_eligible": False,
    }
    encoded = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0


def _timing(staging: torch.Tensor, vocab_rpu: torch.Tensor,
            vocab_cpu: torch.Tensor, iterations: int, include_legacy: bool) -> dict:
    if iterations <= 0:
        return {}
    ids = _validate_ids_cpu(_ids(299, 2))
    staging.copy_(torch.nn.functional.pad(ids, (0, MAX_ROWS - ids.numel())))
    view = staging.narrow(0, 0, ids.numel())
    for _ in range(3):
        torch.ops.rpu.gather_embedding_padded(vocab_rpu, view, 299, 320)
    samples = []
    for _ in range(iterations):
        start = time.perf_counter_ns()
        torch.ops.rpu.gather_embedding_padded(vocab_rpu, view, 299, 320)
        samples.append(time.perf_counter_ns() - start)
    result = {
        "padded_op_ns": samples,
        "padded_op_median_ns": statistics.median(samples),
        "padded_op_p95_ns": _percentile95(samples),
    }
    if include_legacy:
        legacy = []
        for _ in range(3):
            hidden = F.embedding(ids.long(), vocab_cpu)
            torch.cat((hidden, torch.zeros((21, HIDDEN), dtype=torch.float16))).to("rpu")
        for _ in range(iterations):
            start = time.perf_counter_ns()
            hidden = F.embedding(ids.long(), vocab_cpu)
            torch.cat((hidden, torch.zeros((21, HIDDEN), dtype=torch.float16))).to("rpu")
            legacy.append(time.perf_counter_ns() - start)
        result.update({
            "legacy_cpu_embedding_copy_ns": legacy,
            "legacy_median_ns": statistics.median(legacy),
            "legacy_p95_ns": _percentile95(legacy),
        })
    return result


def _run(args: argparse.Namespace) -> int:
    selector = os.environ.get("RPU_SOURCE_OPS", "")
    expected_selector = "embedding" if args.arm == "source" else ""
    if selector != expected_selector:
        raise RuntimeError(
            f"{args.arm} arm requires exactly RPU_SOURCE_OPS={expected_selector!r}; "
            f"got {selector!r}"
        )
    import rpu_backend

    if not rpu_backend._cpp_loaded:
        if args.allow_skip_no_board:
            print("SKIP: RhinoForge native extension/device is unavailable")
            return 77
        raise RuntimeError("RhinoForge native extension/device is unavailable")
    native_selected = bool(rpu_backend._cpp_ext._source_embedding_enabled())
    if native_selected != (args.arm == "source"):
        raise RuntimeError("Python selector and immutable native selection disagree")

    # Prove the CPU validation boundary rejects both invalid directions before
    # any staging refresh or native call.
    for invalid in (
        torch.tensor([-1], dtype=torch.int32),
        torch.tensor([VOCAB_ROWS], dtype=torch.int32),
    ):
        try:
            _validate_ids_cpu(invalid)
        except ValueError:
            pass
        else:
            raise RuntimeError("CPU ID-domain validation accepted an invalid ID")

    vocab_cpu, vocab_bits, selected_rows = _make_vocab()
    selected_before = vocab_bits[selected_rows].clone()
    vocab_rpu = vocab_cpu.to("rpu")
    staging = torch.zeros(MAX_ROWS, dtype=torch.int32).to("rpu")
    results = []
    retained = None
    for valid_rows, output_rows in CASES:
        for variant in range(3):
            ids = _validate_ids_cpu(_ids(valid_rows, variant))
            padded = torch.zeros(MAX_ROWS, dtype=torch.int32)
            padded[:valid_rows].copy_(ids)
            staging.copy_(padded)
            staging_view = staging.narrow(0, 0, valid_rows)
            before_ids = staging_view.cpu()
            output = torch.ops.rpu.gather_embedding_padded(
                vocab_rpu, staging_view, valid_rows, output_rows
            )
            actual = output.cpu().contiguous().view(torch.int16)
            expected = _expected(vocab_bits, ids, output_rows)
            if not torch.equal(actual, expected):
                mismatch = int((actual != expected).nonzero()[0, 0].item())
                raise RuntimeError(
                    f"bit mismatch arm={args.arm} rows={valid_rows}/{output_rows} "
                    f"variant={variant} first_row={mismatch}"
                )
            if output_rows > valid_rows and torch.count_nonzero(
                actual[valid_rows:]
            ).item() != 0:
                raise RuntimeError("padding tail is not bitwise positive zero")
            if not torch.equal(staging_view.cpu(), before_ids):
                raise RuntimeError("embedding op mutated its ID staging input")
            if retained is not None and not torch.equal(
                retained[0], retained[1].cpu().view(torch.int16)
            ):
                raise RuntimeError("a later call mutated retained output storage")
            retained = (actual.clone(), output)
            results.append({
                "valid_rows": valid_rows,
                "output_rows": output_rows,
                "variant": variant,
                "uint16_sha256": _sha256_bits(actual),
            })

    # Same staging address with changed contents, then a different address with
    # equal contents. This detects stale-content and pointer-identity caching.
    ids_a = _validate_ids_cpu(_ids(33, 0))
    ids_b = _validate_ids_cpu(_ids(33, 2))
    padded = torch.zeros(MAX_ROWS, dtype=torch.int32)
    padded[:33].copy_(ids_a)
    staging.copy_(padded)
    first = torch.ops.rpu.gather_embedding_padded(
        vocab_rpu, staging.narrow(0, 0, 33), 33, 64
    )
    first_bits = first.cpu().view(torch.int16).clone()
    padded[:33].copy_(ids_b)
    staging.copy_(padded)
    changed = torch.ops.rpu.gather_embedding_padded(
        vocab_rpu, staging.narrow(0, 0, 33), 33, 64
    )
    changed_bits = changed.cpu().view(torch.int16).clone()
    if torch.equal(first_bits, changed_bits):
        raise RuntimeError("same staging address ignored changed ID contents")
    staging2 = padded.clone().to("rpu")
    moved = torch.ops.rpu.gather_embedding_padded(
        vocab_rpu, staging2.narrow(0, 0, 33), 33, 64
    )
    moved_bits = moved.cpu().view(torch.int16).clone()
    if not torch.equal(changed_bits, moved_bits):
        raise RuntimeError("equal IDs at a different address changed output")
    if not torch.equal(first.cpu().view(torch.int16), first_bits):
        raise RuntimeError("retained output changed after later calls")
    final_ids = torch.tensor(selected_rows, dtype=torch.int32)
    final_padded = torch.zeros(MAX_ROWS, dtype=torch.int32)
    final_padded[: final_ids.numel()].copy_(final_ids)
    staging.copy_(final_padded)
    final_rows = torch.ops.rpu.gather_embedding_padded(
        vocab_rpu, staging.narrow(0, 0, final_ids.numel()),
        final_ids.numel(), final_ids.numel(),
    ).cpu().view(torch.int16)
    if not torch.equal(final_rows, selected_before):
        raise RuntimeError("embedding op mutated selected vocabulary rows")

    receipt = {
        "schema": SCHEMA,
        "release_eligible": False,
        "arm": args.arm,
        "process": _current_process_identity(),
        "selector": selector,
        "source_selected": native_selected,
        "library_identity": getattr(
            rpu_backend._cpp_ext, "_source_ops_loaded_identity", None
        ),
        "shape": {"vocab_rows": VOCAB_ROWS, "hidden": HIDDEN, "max_rows": MAX_ROWS},
        "cases": results,
        "anti_cache": {
            "same_address_changed": True,
            "different_address_equal": True,
            "retained_output": True,
            "inputs_immutable": True,
        },
        "timing": _timing(
            staging, vocab_rpu, vocab_cpu, args.timing_iters,
            include_legacy=args.arm == "reference",
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"passed": True, "arm": args.arm, "output": str(args.output)}))
    del moved, changed, first, staging2, staging, vocab_rpu, vocab_cpu
    gc.collect()
    rpu_backend._cpp_ext.shutdown()
    return 0


def _load_embedding_receipts(paths: list[Path], arm: str) -> list[dict]:
    receipts = [_read_json(path) for path in paths]
    for receipt in receipts:
        if receipt.get("schema") != SCHEMA or receipt.get("arm") != arm:
            raise RuntimeError(f"invalid {arm} receipt")
        if receipt.get("release_eligible") is not False:
            raise RuntimeError(f"{arm} receipt must remain release_eligible=false")
        anti_cache = receipt.get("anti_cache")
        if not isinstance(anti_cache, dict) or not all(
            anti_cache.get(gate) is True
            for gate in (
                "same_address_changed",
                "different_address_equal",
                "retained_output",
                "inputs_immutable",
            )
        ):
            raise RuntimeError(f"{arm} receipt has incomplete anti-cache evidence")
    return receipts


def _case_identity(receipt: dict) -> list[tuple]:
    cases = receipt.get("cases")
    if not isinstance(cases, list):
        raise RuntimeError("embedding receipt has no cases list")
    return [
        (
            case["valid_rows"], case["output_rows"], case["variant"],
            case["uint16_sha256"],
        )
        for case in cases
    ]


def _validate_request_run_binding(
    binding: object, *, arm: str, profile_artifacts: list[dict],
) -> bool:
    if not isinstance(binding, dict):
        raise RuntimeError(f"{arm} request receipt has no run_metadata object")
    kind = binding.get("binding")
    if kind == "unbound_diagnostic":
        if arm != "legacy":
            raise RuntimeError(
                f"{arm} request receipt may not use unbound diagnostic evidence"
            )
        if binding.get("provenance_complete") is not False:
            raise RuntimeError("unbound legacy receipt must be provenance-incomplete")
        _require_nonempty_string(
            binding.get("reason"), label="unbound diagnostic reason"
        )
        return False
    if kind != "openloop_meta":
        raise RuntimeError(f"{arm} request receipt has an unknown metadata binding")
    if binding.get("provenance_complete") is not True:
        raise RuntimeError("bound request receipt must be provenance-complete")
    _require_nonempty_string(binding.get("path"), label="run metadata path")
    _require_sha256(binding.get("sha256"), label="run metadata sha256")
    _require_nonempty_string(binding.get("run_id"), label="run metadata run_id")
    if binding.get("status") != "complete":
        raise RuntimeError("bound request receipt run status must be complete")
    model_requests = binding.get("model_requests")
    if (
        isinstance(model_requests, bool)
        or not isinstance(model_requests, int)
        or model_requests != len(profile_artifacts)
    ):
        raise RuntimeError("bound request receipt model_requests mismatch")

    selection = _validate_source_selection(
        binding.get("source_operator_selection"), arm=arm
    )
    if _json_sha256(selection) != _require_sha256(
        binding.get("source_operator_selection_sha256"),
        label="source operator selection sha256",
    ):
        raise RuntimeError("source operator selection digest mismatch")
    provenance = _validate_run_provenance(
        binding.get("provenance"), source_selected=arm == "source"
    )
    if _json_sha256(provenance) != _require_sha256(
        binding.get("provenance_sha256"), label="run provenance sha256"
    ):
        raise RuntimeError("run provenance digest mismatch")

    meta_artifacts = binding.get("torch_profile_artifacts")
    if not isinstance(meta_artifacts, list) or len(meta_artifacts) != model_requests:
        raise RuntimeError("bound run metadata has incomplete profile artifacts")
    if _json_sha256(meta_artifacts) != _require_sha256(
        binding.get("torch_profile_artifacts_sha256"),
        label="run metadata profile artifacts sha256",
    ):
        raise RuntimeError("run metadata profile artifact digest mismatch")
    for index, (meta_artifact, receipt_artifact) in enumerate(
        zip(meta_artifacts, profile_artifacts, strict=True)
    ):
        if not isinstance(meta_artifact, dict):
            raise RuntimeError("run metadata profile artifact must be an object")
        if meta_artifact.get("request_idx") != index:
            raise RuntimeError("run metadata profile request_idx is not contiguous")
        _require_nonempty_string(
            meta_artifact.get("path"), label="run metadata profile path"
        )
        if meta_artifact.get("trace_bytes") != receipt_artifact["trace_bytes"]:
            raise RuntimeError("run metadata profile byte count mismatch")
        if _require_sha256(
            meta_artifact.get("trace_sha256"),
            label="run metadata profile trace_sha256",
        ) != receipt_artifact["sha256"]:
            raise RuntimeError("run metadata profile SHA-256 mismatch")
    return True


def _request_receipt_provenance_complete(receipt: dict) -> bool:
    binding = receipt.get("run_metadata")
    return isinstance(binding, dict) and binding.get("provenance_complete") is True


def _load_request_receipts(paths: list[Path], arm: str) -> list[dict]:
    receipts = [_read_json(path) for path in paths]
    for receipt in receipts:
        if (
            receipt.get("schema") != REQUEST_RECEIPT_SCHEMA
            or receipt.get("arm") != arm
        ):
            raise RuntimeError(f"whole-request receipt is not arm={arm}")
        if receipt.get("release_eligible") is not False:
            raise RuntimeError(
                f"{arm} request receipt must remain release_eligible=false"
            )
        process = _process_identity(receipt)
        if process is None:
            raise RuntimeError(f"{arm} request receipt has invalid process identity")
        # Parse now so malformed or sentinel latency data cannot reach the
        # admission summary as merely "pending".
        prevision = _sample_series(
            receipt, "prevision_ns", label=f"{arm} prevision"
        )
        request_total = _sample_series(
            receipt, "request_total_ns", label=f"{arm} request"
        )
        if len(prevision) != len(request_total):
            raise RuntimeError(f"{arm} request receipt sample counts differ")
        excluded = receipt.get("excluded_leading_build_profiles")
        steady = receipt.get("steady_profiles")
        if (
            isinstance(excluded, bool)
            or not isinstance(excluded, int)
            or excluded < 0
            or isinstance(steady, bool)
            or not isinstance(steady, int)
            or steady <= 0
            or steady != len(prevision)
        ):
            raise RuntimeError(f"{arm} request receipt has invalid profile counts")
        artifacts = receipt.get("profile_artifacts")
        if (
            not isinstance(artifacts, list)
            or len(artifacts) != excluded + steady
        ):
            raise RuntimeError(f"{arm} request receipt has invalid profile artifacts")
        for index, artifact in enumerate(artifacts):
            if not isinstance(artifact, dict):
                raise RuntimeError("request profile artifact must be an object")
            if artifact.get("request_idx") != index:
                raise RuntimeError("request profile artifact indices are not contiguous")
            _require_sha256(
                artifact.get("sha256"), label="request profile artifact sha256"
            )
            for key in ("trace_bytes", "events"):
                value = artifact.get(key)
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value <= 0
                ):
                    raise RuntimeError(
                        f"request profile artifact {key} must be positive"
                    )
            replay_events = artifact.get("graph_replay_events")
            if (
                isinstance(replay_events, bool)
                or not isinstance(replay_events, int)
                or replay_events < 0
            ):
                raise RuntimeError(
                    "request profile graph_replay_events must be non-negative"
                )
            expected_classification = "build" if index < excluded else "steady"
            if artifact.get("classification") != expected_classification:
                raise RuntimeError("request profile classification mismatch")
        provenance_complete = _validate_request_run_binding(
            receipt.get("run_metadata"),
            arm=arm,
            profile_artifacts=artifacts,
        )
        if provenance_complete:
            if excluded != 1:
                raise RuntimeError(
                    "bound request receipt must exclude one leading Graph BUILD"
                )
            if artifacts[0]["graph_replay_events"] != 0:
                raise RuntimeError("Graph BUILD profile contains replay evidence")
            if any(
                artifact["graph_replay_events"] <= 0
                for artifact in artifacts[1:]
            ):
                raise RuntimeError("steady profile is missing Graph REPLAY evidence")
        expected_run_uuid = hashlib.sha256(
            "".join(artifact["sha256"] for artifact in artifacts).encode("ascii")
        ).hexdigest()
        if process[2] != expected_run_uuid:
            raise RuntimeError("request receipt run_uuid does not bind its traces")
    return receipts


def _compare(args: argparse.Namespace) -> int:
    reference = _load_embedding_receipts(args.reference, "reference")
    source = _load_embedding_receipts(args.source, "source")
    if len(reference) != len(source):
        raise RuntimeError("embedding comparison requires paired process receipts")
    reference_cases = _case_identity(reference[0])
    for receipt in reference[1:] + source:
        if _case_identity(receipt) != reference_cases:
            raise RuntimeError("source and release receipts differ")

    operation = _timing_summary(reference, source, "padded_op_ns")
    legacy = _single_arm_timing_summary(
        reference, "legacy_cpu_embedding_copy_ns"
    )
    three_arm_deltas = {"status": "missing"}
    if operation["status"] != "missing" and legacy["status"] != "missing":
        three_arm_deltas = {
            "status": "complete" if (
                operation["full_steady_protocol"]
                and legacy["full_steady_protocol"]
            ) else "partial",
            "median_ns": {
                "source_minus_release": operation["paired_median_delta_ns"],
                "release_minus_legacy": (
                    operation["reference_median_ns"] - legacy["median_ns"]
                ),
                "source_minus_legacy": (
                    operation["source_median_ns"] - legacy["median_ns"]
                ),
            },
            "p95_ns": {
                "source_minus_release": operation["p95_delta_ns"],
                "release_minus_legacy": (
                    operation["reference_p95_ns"] - legacy["p95_ns"]
                ),
                "source_minus_legacy": (
                    operation["source_p95_ns"] - legacy["p95_ns"]
                ),
            },
        }
    if operation["status"] == "missing":
        timing_preference = "release"
        timing_reason = "missing_source_vs_release_timing"
    elif not operation["median_regression_within_0_5ms"]:
        timing_preference = "release"
        timing_reason = "source_median_slower_than_release_by_more_than_0_5ms"
    else:
        timing_preference = "source"
        timing_reason = "source_median_within_0_5ms_of_release"
    operation["timing_preference"] = timing_preference
    operation["timing_preference_reason"] = timing_reason

    request_reference = _load_request_receipts(
        args.request_reference, "reference"
    ) if args.request_reference else []
    request_source = _load_request_receipts(
        args.request_source, "source"
    ) if args.request_source else []
    request_legacy = _load_request_receipts(
        args.request_legacy, "legacy"
    ) if args.request_legacy else []

    def request_comparison(candidate: list[dict], key: str) -> dict:
        if not request_legacy or not candidate:
            return _timing_summary([], [], key)
        return _timing_summary(request_legacy, candidate, key)

    request_arm_comparisons = {}
    for arm, receipts in (
        ("reference", request_reference), ("source", request_source)
    ):
        arm_prevision = request_comparison(receipts, "prevision_ns")
        if arm_prevision["status"] != "missing":
            arm_prevision["median_improvement_ns"] = -arm_prevision[
                "paired_median_delta_ns"
            ]
            arm_prevision["median_improvement_at_least_2ms"] = (
                arm_prevision["median_improvement_ns"]
                >= MIN_PREVISION_IMPROVEMENT_NS
            )
        arm_request = request_comparison(receipts, "request_total_ns")
        arm_prevision["baseline_arm"] = "legacy"
        arm_prevision["candidate_arm"] = arm
        arm_request["baseline_arm"] = "legacy"
        arm_request["candidate_arm"] = arm
        request_arm_comparisons[arm] = {
            "baseline": "legacy_cpu_fallback",
            "prevision": arm_prevision,
            "whole_request": arm_request,
        }
    selected_request_arm = (
        "reference" if timing_preference == "release" else "source"
    )
    prevision = request_arm_comparisons[selected_request_arm]["prevision"]
    whole_request = request_arm_comparisons[selected_request_arm]["whole_request"]
    request_processes_distinct = bool(
        request_reference and request_source and request_legacy
        and _fresh_processes(
            request_reference + request_source + request_legacy
        )
    )
    request_provenance_complete = bool(
        request_reference and request_source and request_legacy
        and all(
            _request_receipt_provenance_complete(receipt)
            for receipt in (
                request_reference + request_source + request_legacy
            )
        )
    )
    profile = _profile_summary(args.profile)
    profile["declared_arm"] = args.profile_arm
    profile["expected_arm"] = selected_request_arm
    profile["arm_matches_selection"] = (
        args.profile_arm == selected_request_arm
    )
    profile["passed"] = bool(
        profile["passed"] and profile["arm_matches_selection"]
    )

    diagnostic_evidence_complete = (
        operation["full_steady_protocol"]
        and legacy["full_steady_protocol"]
        and request_arm_comparisons["reference"]["prevision"][
            "full_steady_protocol"
        ]
        and request_arm_comparisons["reference"]["whole_request"][
            "full_steady_protocol"
        ]
        and request_arm_comparisons["source"]["prevision"][
            "full_steady_protocol"
        ]
        and request_arm_comparisons["source"]["whole_request"][
            "full_steady_protocol"
        ]
        and request_processes_distinct
        and request_provenance_complete
        and prevision["full_steady_protocol"]
        and whole_request["full_steady_protocol"]
        and profile["status"] == "complete"
    )
    # This request schema is produced exclusively from Torch traces. Even
    # hash-bound 5x16 traces cannot establish profiler-off latency. An added
    # caller-supplied profiler flag cannot change that producer contract.
    # Admission needs a separately reviewed unprofiled producer/schema.
    request_measurement = {
        "kind": "torch_profiler_trace",
        "admission_eligible": False,
        "reason": "unprofiled_request_producer_not_implemented",
    }
    evidence_complete = bool(
        diagnostic_evidence_complete and request_measurement["admission_eligible"]
    )
    performance_gates_passed = bool(
        evidence_complete
        and prevision["median_improvement_at_least_2ms"]
        and whole_request["paired_ci_no_regression"]
        and whole_request["p95_regression_within_0_5ms"]
        and profile["passed"]
    )
    if performance_gates_passed:
        admission_status = "passed"
        selected_runtime = (
            "release" if selected_request_arm == "reference" else "source"
        )
        selected_selector = (
            "embedding" if selected_runtime == "source" else ""
        )
        selection_reason = (
            "selected_source_or_release_passed_all_legacy_comparison_gates"
        )
    else:
        selected_runtime = "release"
        selected_selector = ""
        admission_status = "failed" if evidence_complete else "pending"
        if (
            operation["status"] != "missing"
            and not operation["median_regression_within_0_5ms"]
        ):
            selection_reason = (
                "source_median_slower_than_release_by_more_than_0_5ms"
            )
        elif evidence_complete:
            selection_reason = "one_or_more_local_performance_gates_failed"
        else:
            selection_reason = "incomplete_performance_or_profile_evidence"

    result = {
        "schema": "rhinoforge-wall-embedding-comparison-v1",
        "passed": True,
        "cases": len(reference_cases),
        "release_eligible": False,
        "thresholds": {
            "process_pairs": FULL_PROCESS_PAIRS,
            "steady_iterations_per_process": FULL_STEADY_ITERATIONS,
            "max_regression_ns": MAX_REGRESSION_NS,
            "min_prevision_improvement_ns": MIN_PREVISION_IMPROVEMENT_NS,
            "paired_confidence": 0.95,
        },
        "operation": operation,
        "legacy_cpu_fallback": legacy,
        "three_arm_deltas_ns": three_arm_deltas,
        "request_processes_distinct": request_processes_distinct,
        "request_provenance_complete": request_provenance_complete,
        "request_measurement": request_measurement,
        "selected_request_arm": selected_request_arm,
        "request_arm_comparisons": request_arm_comparisons,
        "prevision": prevision,
        "whole_request": whole_request,
        "profile": profile,
        "local_admission": {
            "status": admission_status,
            "diagnostic_evidence_complete": diagnostic_evidence_complete,
            "evidence_complete": evidence_complete,
            "performance_gates_passed": performance_gates_passed,
        },
        "runtime_selection": {
            "scope": "local_diagnostic_only",
            "selected": selected_runtime,
            "RPU_SOURCE_OPS": selected_selector,
            "reason": selection_reason,
        },
    }
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    if args.require_performance_gates and not performance_gates_passed:
        return 2
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run")
    run.add_argument("--arm", choices=("reference", "source"), required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--timing-iters", type=int, default=0)
    run.add_argument("--allow-skip-no-board", action="store_true")
    request = subparsers.add_parser("request")
    request.add_argument(
        "--arm", choices=("reference", "source", "legacy"), required=True,
    )
    request.add_argument("--profile", type=Path, action="append", required=True)
    request.add_argument(
        "--run-meta",
        type=Path,
        help=(
            "complete open-loop meta.json that names and hashes every profile; "
            "required for source/reference"
        ),
    )
    request.add_argument(
        "--allow-unbound-diagnostic",
        action="store_true",
        help=(
            "allow a legacy-only receipt without run metadata; such evidence "
            "cannot satisfy local admission"
        ),
    )
    request.add_argument("--exclude-leading-build", type=int, default=1)
    request.add_argument("--output", type=Path, required=True)
    compare = subparsers.add_parser("compare")
    compare.add_argument(
        "--reference", type=Path, action="append", required=True,
        help="release-arm embedding receipt; repeat once per fresh process",
    )
    compare.add_argument(
        "--source", type=Path, action="append", required=True,
        help="source-arm embedding receipt; repeat once per fresh process",
    )
    compare.add_argument(
        "--request-reference", type=Path, action="append", default=[],
        help="release prevision/request samples; repeat once per fresh process",
    )
    compare.add_argument(
        "--request-source", type=Path, action="append", default=[],
        help="source prevision/request samples; repeat once per fresh process",
    )
    compare.add_argument(
        "--request-legacy", type=Path, action="append", default=[],
        help="legacy CPU-fallback samples; repeat once per fresh process",
    )
    compare.add_argument(
        "--profile", type=Path, action="append", default=[],
        help="selected-arm Torch Chrome trace (.json or .json.gz)",
    )
    compare.add_argument(
        "--profile-arm", choices=("reference", "source"),
        help="arm that produced every --profile artifact",
    )
    compare.add_argument("--output", type=Path)
    compare.add_argument(
        "--require-performance-gates", action="store_true",
        help="exit 2 unless the complete local performance gate passes",
    )
    args = parser.parse_args()
    if args.command == "run":
        if args.timing_iters < 0:
            parser.error("--timing-iters must be non-negative")
        return _run(args)
    if args.command == "request":
        return _extract_request_receipt(args)
    return _compare(args)


if __name__ == "__main__":
    raise SystemExit(main())
