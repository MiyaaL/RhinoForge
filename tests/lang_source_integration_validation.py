#!/usr/bin/env python3
"""Independent Wall Qwen3.5 language source integration verifier.

This program has two process-isolated phases:

``gold``
    Streams the exact Wall checkpoint as CPU FP16, removes the unrelated
    Vision/Action owners, rounds the language inputs and weights to FP16, then
    promotes those same values to CPU FP32.  Hugging Face eager execution is
    the numerical oracle.  No release operator is used as an accuracy oracle.

``candidate``
    Installs the same checkpoint through ``install_qwen3_5_text_for_rpu``,
    enables the retained Wall bucket GraphCache, then runs global A1 ascending,
    B descending, and A2 ascending prefix sweeps with two decode steps each.
    It checks CPU-FP32 accuracy, per-layer debug A/B/A exports, Graph
    BUILD/REPLAY, cache invariants, and exact source-kernel topology from raw
    replay plans.

Artifacts contain checkpoint-derived activations.  They must be written to a
private directory outside the repository.  The current campaign uses
``TMPDIR=/mnt/nvme/miyaa/work/tmp`` and output directories below that root.  Run the
candidate under the canonical board lease in a fresh process.

Example::

    TMPDIR=/mnt/nvme/miyaa/work/tmp \\
      PYTHONPATH=/path/to/exact/RhinoForge/worktree/python \\
      RPU_SOURCE_OPS= \\
      RPU_QWEN35_LANG_SOURCE_OPS= \\
      python tests/lang_source_integration_validation.py gold \\
      --output /mnt/nvme/miyaa/work/tmp/wall-lang-gold

    TMPDIR=/mnt/nvme/miyaa/work/tmp \\
      MPLCONFIGDIR=/mnt/nvme/miyaa/work/tmp/wall-lang-mplconfig \\
      PYTHONPATH=/path/to/reviewed/artifact/package \\
      LD_LIBRARY_PATH=/path/to/rpu_ops/install/lib:/path/to/rhino/launch/lib \\
      RPU_KERNEL_LIB_PATH=/path/to/release/kernel.ref \\
      RPU_OPS_LIBRARY=/path/to/rpu_ops/install/lib/librpu_ops.so.1 \\
      RHINO_LAUNCH_LIB_DIR=/path/to/rhino/launch/lib \\
      RPU_SOURCE_OPS=1 \\
      RPU_GRAPH_MAX_SEGMENT_ENTRIES=32768 \\
      RPU_GRAPH_MAX_SEGMENT_COMMAND_MB=8 \\
      RPU_GRAPH_MAX_SEGMENT_INSTRUCTION_MB=64 \\
      LKN_MAX_BATCH_ENTRIES=65536 LKN_KD_BUF_MB=16 LKN_INSTR_BUF_MB=128 \\
      python tests/lang_source_integration_validation.py candidate \\
      --gold /mnt/nvme/miyaa/work/tmp/wall-lang-gold \\
      --rpu-ops-root /path/to/the/exact/rpu_ops/worktree \\
      --output /mnt/nvme/miyaa/work/tmp/wall-lang-candidate
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time
import traceback
import uuid


ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN_TMP_ROOT = Path("/mnt/nvme/miyaa/work/tmp")
DEFAULT_CHECKPOINT = Path("/mnt/nvme/miyaa/work/ckpt/0_200000")
ALL_BUCKETS = (64, 128, 192, 256, 320, 384)
CORE_BUCKETS = frozenset((320, 384))
HIDDEN_SIZE = 2048
NUM_LAYERS = 24
FULL_ATTENTION_LAYERS = 6
GDN_LAYERS = 18
MLP_LAYERS = 24
DEBUG_DMA_STREAMS = 8
DEBUG_TAPS_PER_PREFILL = 5 * NUM_LAYERS + 2 * GDN_LAYERS + 1
DEBUG_FENCE_BARRIERS_PER_TAP = 2 * (DEBUG_DMA_STREAMS - 1)
DEBUG_FENCE_NODES_PER_TAP = DEBUG_FENCE_BARRIERS_PER_TAP + 1
DEBUG_FENCE_DATA_NODE_DELTA = DEBUG_TAPS_PER_PREFILL * DEBUG_FENCE_NODES_PER_TAP
WALL_MAX_SEQ_LENGTH = 780
MIN_CACHE_BLOCKS = 49  # ceil(780 / 16)
CASE_LOGICAL_LENGTHS = {
    320: {"a": 299, "b": 313},
    384: {"a": 321, "b": 383},
}

GOLD_SCHEMA = "rhinoforge-wall-lang-fp32-gold-v1"
RECEIPT_SCHEMA = "rhinoforge-wall-lang-source-validation-v1"
EVIDENCE_VERSION = "wall-qwen35-language-component-v1"
RHINOFORGE_BUILD_IDENTITY_SCHEMA = "rhinoforge-build-identity-v1"
RHINOFORGE_BUILD_IDENTITY_NAME = "rhinoforge_build_identity.json"
SHA256_RE = re.compile(r"[0-9a-f]{64}")

ROW_COSINE_MEAN_MIN = 0.999
THRESHOLDS = {
    "row_cosine_mean_min": ROW_COSINE_MEAN_MIN,
    "row_cosine_min_min": 0.90,
    "relative_l2_max": math.sqrt(2.0 * (1.0 - ROW_COSINE_MEAN_MIN)),
    "near_zero_row_norm": 1.0e-8,
    "near_zero_row_max_abs": 1.0e-6,
    "legacy_relative_denominator_floor": 1.0e-6,
}

LANG_OPS = (
    "rmsnorm", "qkv", "qkv_zba", "compact_qkv", "gateup", "o",
    "down", "conv", "scan", "tril", "bmm", "allreduce", "fill",
    "rope", "cache", "resident_attention", "silu", "slice", "transpose", "binary",
    "scalar", "unary", "bcast", "l2norm",
)
LANG_BITS = {name: 1 << index for index, name in enumerate(LANG_OPS)}
DEFAULT_ALL_OPS = tuple(name for name in LANG_OPS if name != "compact_qkv")

# Every selected program must appear in the installed catalog.  Runtime plan
# coverage below is narrower: decode-only and exact-M384 routes are checked in
# the stage where they execute.
CATALOG_KERNELS = {
    "rmsnorm": ("rmsnorm_f16", "rmsnorm_gdn_f16"),
    "qkv": ("lang_qkv",),
    "qkv_zba": ("lang_qkv_zba",),
    "compact_qkv": ("tp_qkv_compact_f16", "qkv_expand_kv_f16"),
    "gateup": ("lang_gateup",),
    "o": ("lang_o",),
    "down": ("lang_down",),
    "conv": (
        "causal_depthwise_conv1d_prefill_f16",
        "causal_depthwise_conv1d_step_f16",
    ),
    "scan": ("cumsum_fp16",),
    "tril": ("unit_tril_inv_fp16",),
    "bmm": (
        "bmm_fp16_spm",
        "bmm_fp16_spm_128x128x64_colcol",
        "bmm_fp16_spm_64x64x128_rowrow",
        "bmm_fp16_spm_64x128x64_rowcol",
        "bmm_fp16_spm_64x128x128_rowcol",
    ),
    "allreduce": ("all_reduce_residual",),
    "fill": ("fill_f16",),
    "rope": ("rope_f16",),
    "cache": (
        "kcache_insert_d256_f16",
        "vcache_insert_d256_f16",
    ),
    "resident_attention": (
        "kcache_insert_d256_f16",
        "vcache_insert_staged_d256_f16",
        "causal_sdpa_prefix_spm_d256_f16",
    ),
    "silu": ("silu_mul_fp16",),
    "slice": ("lang_slice_last_f16",),
    "transpose": (
        "lang_transpose_nbc_c128_f16", "lang_transpose_nbc_c1_f16",
    ),
    "binary": (
        "lang_binary_add_f16", "lang_binary_sub_f16",
        "lang_binary_mul_f16", "lang_binary_max_f16",
    ),
    "scalar": ("lang_scalar_mul_f16",),
    "unary": ("lang_unary_f16",),
    "bcast": ("lang_bcast_rows_f16", "lang_bcast_tiles_f16"),
    "l2norm": ("lang_l2norm_f16",),
}

# The generic BMM is loaded for ABI coverage, while the exact Wall graph must
# hit all four fixed shapes.  Requiring the generic name in a replay plan would
# incorrectly turn an optimized exact-shape dispatch into a failure.
PREFILL_PLAN_KERNELS = {
    **{name: value for name, value in CATALOG_KERNELS.items()
       if name not in {"conv", "bmm", "cache", "resident_attention"}},
    "conv": ("causal_depthwise_conv1d_prefill_f16",),
    "bmm": (
        "bmm_fp16_spm_128x128x64_colcol",
        "bmm_fp16_spm_64x64x128_rowrow",
        "bmm_fp16_spm_64x128x64_rowcol",
        "bmm_fp16_spm_64x128x128_rowcol",
    ),
}
DECODE_PLAN_KERNELS = {
    "conv": ("causal_depthwise_conv1d_step_f16",),
}
CACHE_KERNELS = frozenset(
    CATALOG_KERNELS["cache"] + CATALOG_KERNELS["resident_attention"]
)
ORDINARY_SDPA_KERNEL = "causal_sdpa_d256_f16"


def source_kernel_exact_counts(bucket: int) -> dict[str, dict[str, dict[str, int]]]:
    """Return exact source-kernel counts for one complete Wall graph."""
    if bucket not in ALL_BUCKETS:
        raise ValueError(f"unsupported Wall language bucket {bucket}")
    subchunks = bucket // 64
    return {
        "rmsnorm": {
            "prefill": {
                "rmsnorm_f16": 2 * NUM_LAYERS + 2 * FULL_ATTENTION_LAYERS + 1,
                "rmsnorm_gdn_f16": GDN_LAYERS,
            },
            "decode": {
                "rmsnorm_f16": 2 * NUM_LAYERS + 2 * FULL_ATTENTION_LAYERS
                + 1 + GDN_LAYERS,
            },
        },
        "qkv": {"prefill": {"lang_qkv": FULL_ATTENTION_LAYERS}},
        "qkv_zba": {"prefill": {"lang_qkv_zba": GDN_LAYERS}},
        "compact_qkv": {"prefill": {
            "tp_qkv_compact_f16": FULL_ATTENTION_LAYERS,
            "qkv_expand_kv_f16": FULL_ATTENTION_LAYERS,
        }},
        "gateup": {"prefill": {"lang_gateup": MLP_LAYERS}},
        # Both full attention and GDN use a 2048x2048 output projection.
        "o": {"prefill": {"lang_o": NUM_LAYERS}},
        "down": {"prefill": {"lang_down": MLP_LAYERS}},
        "conv": {
            "prefill": {
                "causal_depthwise_conv1d_prefill_f16": 3 * GDN_LAYERS,
            },
            "decode": {
                "causal_depthwise_conv1d_step_f16": 3 * GDN_LAYERS,
            },
        },
        "scan": {"prefill": {"cumsum_fp16": GDN_LAYERS}},
        "tril": {"prefill": {"unit_tril_inv_fp16": GDN_LAYERS}},
        "bmm": {"prefill": {
            "bmm_fp16_spm_128x128x64_colcol": GDN_LAYERS * subchunks,
            "bmm_fp16_spm_64x64x128_rowrow": GDN_LAYERS * (1 + subchunks),
            "bmm_fp16_spm_64x128x64_rowcol": GDN_LAYERS * (2 + subchunks),
            "bmm_fp16_spm_64x128x128_rowcol": GDN_LAYERS * (2 * subchunks),
        }},
        # One mixer reduction and one MLP reduction in every decoder layer.
        "allreduce": {"prefill": {"all_reduce_residual": 2 * NUM_LAYERS}},
        # Per GDN: two cold-state fills, five fixed guard fills, one decay fill.
        "fill": {"prefill": {"fill_f16": 8 * GDN_LAYERS}},
        "rope": {"prefill": {"rope_f16": 2 * FULL_ATTENTION_LAYERS}},
        # Cache and resident attention are handled below because the two
        # paths have mutually exclusive V/SDPA programs.
        "cache": {},
        "resident_attention": {},
        # One GDN output gate plus one MLP SwiGLU per corresponding layer.
        "silu": {"prefill": {"silu_mul_fp16": GDN_LAYERS + MLP_LAYERS}},
        "slice": {"prefill": {
            "lang_slice_last_f16": GDN_LAYERS * (2 + 2 * subchunks),
        }},
        "transpose": {"prefill": {
            "lang_transpose_nbc_c128_f16": GDN_LAYERS * 4 * subchunks,
            "lang_transpose_nbc_c1_f16": GDN_LAYERS * 2 * subchunks,
        }},
        "binary": {},
        "scalar": {
            "prefill": {"lang_scalar_mul_f16": 2 * GDN_LAYERS},
            "decode": {"lang_scalar_mul_f16": 2 * GDN_LAYERS},
        },
        # Audited release topology: 204+18 / 222+18 in M320/M384
        # Prefill, and 156+18 in Decode. The source program covers all four
        # opcodes with one kernel name.
        "unary": {
            "prefill": {"lang_unary_f16":
                        6 * GDN_LAYERS + MLP_LAYERS + GDN_LAYERS * subchunks},
            "decode": {"lang_unary_f16": 174},
        },
        # Per GDN Prefill layer: two [L,2] column, five [2L,C<=128] row/group
        # and three per-subchunk row broadcasts run one row per thread; three
        # [HN,4096] masks plus one [2,16384] state decay per subchunk run
        # 4096-element tiles. Decode's recurrent step has 7 row plus 2 column
        # C128 broadcasts per GDN layer.
        "bcast": {
            "prefill": {
                "lang_bcast_rows_f16": GDN_LAYERS * (7 + 3 * subchunks),
                "lang_bcast_tiles_f16": GDN_LAYERS * (3 + subchunks),
            },
            "decode": {"lang_bcast_rows_f16": 9 * GDN_LAYERS},
        },
        "l2norm": {
            "prefill": {"lang_l2norm_f16": 2 * GDN_LAYERS},
            "decode": {"lang_l2norm_f16": 2 * GDN_LAYERS},
        },
    }


ALL_SOURCE_PLAN_KERNELS = frozenset().union(
    *(set(kernels) for kernels in CATALOG_KERNELS.values())
)

REQUIRED_GRAPH_ENV = {
    "RPU_GRAPH_MAX_SEGMENT_ENTRIES": "32768",
    "RPU_GRAPH_MAX_SEGMENT_COMMAND_MB": "8",
    "RPU_GRAPH_MAX_SEGMENT_INSTRUCTION_MB": "64",
    "LKN_MAX_BATCH_ENTRIES": "65536",
    "LKN_KD_BUF_MB": "16",
    "LKN_INSTR_BUF_MB": "128",
}

SOURCE_UNTRACKED_ROOTS = frozenset({
    "cmake", "docs", "examples", "include", "kernels", "knowledge",
    "python", "runtime", "scripts", "src", "tests", "tools",
})
SOURCE_UNTRACKED_SUFFIXES = frozenset({
    ".c", ".cc", ".cmake", ".cpp", ".cxx", ".h", ".hpp", ".inc",
    ".json", ".md", ".py", ".rc", ".sh", ".toml", ".txt", ".yaml",
    ".yml",
})


def sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def json_hash(value) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path | str, value) -> None:
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def tensor_hash(value) -> str:
    import torch

    value = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str((tuple(value.shape), str(value.dtype))).encode())
    digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def tensor_metadata(value) -> dict:
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "device": value.device.type,
        "stride": list(value.stride()),
        "sha256": tensor_hash(value),
    }


def parse_buckets(raw: str | tuple[int, ...] | list[int]) -> tuple[int, ...]:
    if isinstance(raw, str):
        pieces = raw.split(",")
        if not raw or any(not piece or not piece.isdecimal() for piece in pieces):
            raise ValueError("buckets must be a comma-separated integer list")
        values = tuple(int(piece) for piece in pieces)
    else:
        values = tuple(int(value) for value in raw)
    if not values or len(values) != len(set(values)) or tuple(sorted(values)) != values:
        raise ValueError("buckets must be non-empty, unique, and increasing")
    invalid = tuple(value for value in values if value not in ALL_BUCKETS)
    if invalid:
        raise ValueError(
            f"unsupported Wall language buckets {invalid}; expected a subset of {ALL_BUCKETS}"
        )
    if not CORE_BUCKETS.issubset(values):
        raise ValueError("language integration evidence must include core buckets 320 and 384")
    return values


def case_logical_length(bucket: int, case_name: str) -> int:
    if bucket not in ALL_BUCKETS or case_name not in {"a", "b"}:
        raise ValueError(f"invalid Wall fixture key M{bucket}/{case_name}")
    return CASE_LOGICAL_LENGTHS.get(bucket, {}).get(case_name, bucket)


def parse_lang_selector(raw: str) -> tuple[str, ...]:
    if not raw:
        raise ValueError("RPU_QWEN35_LANG_SOURCE_OPS must be non-empty")
    if raw == "all":
        return DEFAULT_ALL_OPS
    tokens = raw.split(",")
    if any(not token for token in tokens):
        raise ValueError("language source selector contains an empty token")
    unknown = tuple(token for token in tokens if token not in LANG_OPS)
    if unknown:
        raise ValueError(f"unknown language source selector(s): {unknown}")
    if len(tokens) != len(set(tokens)):
        raise ValueError("language source selector contains a duplicate token")
    if "qkv" in tokens and "compact_qkv" in tokens:
        raise ValueError("qkv and compact_qkv cannot be selected together")
    if "resident_attention" in tokens and "cache" not in tokens:
        raise ValueError("resident_attention requires cache")
    if "all" in tokens:
        raise ValueError("all cannot be combined with another selector")
    return tuple(tokens)


def require_canonical_selector(
    command: str, source_raw: str | None = None, lang_raw: str | None = None
) -> tuple[str, ...]:
    source_raw = os.environ.get("RPU_SOURCE_OPS", "") if source_raw is None else source_raw
    lang_raw = (
        os.environ.get("RPU_QWEN35_LANG_SOURCE_OPS", "")
        if lang_raw is None else lang_raw
    )
    if command == "gold":
        if source_raw not in ("", "0") or lang_raw:
            raise RuntimeError(
                "gold requires reference RPU_SOURCE_OPS (empty or 0) and an "
                "empty RPU_QWEN35_LANG_SOURCE_OPS"
            )
        return ()
    # Production uses RPU_SOURCE_OPS=1; the lang token isolates the language
    # component. Either selects the complete admitted set unless the
    # per-operator variable narrows it for a diagnostic.
    if source_raw not in ("1", "lang"):
        raise RuntimeError(
            f"candidate requires RPU_SOURCE_OPS=1 or lang; got {source_raw!r}"
        )
    try:
        return parse_lang_selector(lang_raw or "all")
    except ValueError as error:
        raise RuntimeError(
            f"candidate requires a strict RPU_QWEN35_LANG_SOURCE_OPS: {error}"
        ) from error


def require_campaign_tmp(raw: str | None = None) -> Path:
    raw = os.environ.get("TMPDIR", "") if raw is None else raw
    if not raw:
        raise RuntimeError("TMPDIR must be set to /mnt/nvme/miyaa/work/tmp for this campaign")
    value = Path(raw).expanduser().resolve()
    if value != CAMPAIGN_TMP_ROOT.resolve() or not value.is_dir():
        raise RuntimeError(
            f"TMPDIR must resolve to {CAMPAIGN_TMP_ROOT}; got {value}"
        )
    return value


def require_graph_environment(environment=None) -> dict[str, str]:
    environment = os.environ if environment is None else environment
    problems = {
        name: {"expected": expected, "actual": environment.get(name)}
        for name, expected in REQUIRED_GRAPH_ENV.items()
        if environment.get(name) != expected
    }
    if problems:
        raise RuntimeError(
            "candidate requires the optimized Wall Graph/SDK budget before import: "
            + json.dumps(problems, sort_keys=True)
        )
    return dict(REQUIRED_GRAPH_ENV)


def source_untracked_path(name: str) -> bool:
    path = Path(name)
    return (
        (bool(path.parts) and path.parts[0] in SOURCE_UNTRACKED_ROOTS)
        or path.suffix.lower() in SOURCE_UNTRACKED_SUFFIXES
    )


def _git_command(root: Path, *arguments: str) -> list[str]:
    # Board leases execute the verifier as root against a user-owned reviewed
    # worktree. Scope Git's ownership exception to this exact repository and do
    # not mutate process-global or user-global configuration.
    return [
        "git", "-c", f"safe.directory={root}", "-C", str(root), *arguments,
    ]


def source_identity(root: Path | str) -> dict:
    root = Path(root).resolve(strict=True)
    git_environment = dict(os.environ)
    git_environment["GIT_OPTIONAL_LOCKS"] = "0"
    tracked = subprocess.check_output(
        _git_command(root, "ls-files", "-z", "--cached"),
        env=git_environment,
    ).decode().split("\0")
    untracked = subprocess.check_output(
        _git_command(root, "ls-files", "-z", "--others", "--exclude-standard"),
        env=git_environment,
    ).decode().split("\0")
    names = tracked + [name for name in untracked if source_untracked_path(name)]
    rows = []
    for name in sorted(set(filter(None, names))):
        path = root / name
        if path.is_symlink():
            rows.append((name, "symlink", os.readlink(path)))
        elif path.is_file():
            rows.append((name, "file", sha256(path)))
        else:
            rows.append((name, "missing", None))
    return {
        "root": str(root),
        "head": subprocess.check_output(
            _git_command(root, "rev-parse", "HEAD"),
            text=True,
            env=git_environment,
        ).strip(),
        "workspace_sha256": json_hash(rows),
        "file_count": len(rows),
        "status": subprocess.check_output(
            _git_command(root, "status", "--short"),
            text=True,
            env=git_environment,
        ).splitlines(),
    }


def source_ops_runtime_identity(root: Path | str, backend) -> dict:
    extension = getattr(backend, "_cpp_ext", None)
    loaded = getattr(extension, "_source_ops_loaded_identity", None)
    required = {"schema", "abi_version", "soname", "sha256", "path"}
    if not isinstance(loaded, dict) or set(loaded) != required:
        raise RuntimeError("source language requires a loader-verified rpu_ops identity")
    abi = loaded["abi_version"]
    if (
        loaded["schema"] != "rhinoforge-rpu-ops-identity-v1"
        or isinstance(abi, bool)
        or not isinstance(abi, int)
        or abi <= 0
        or loaded["soname"] != f"librpu_ops.so.{abi}"
    ):
        raise RuntimeError("loaded rpu_ops identity has an invalid ABI/SONAME pair")
    library = Path(loaded["path"]).resolve(strict=True)
    if sha256(library) != loaded["sha256"]:
        raise RuntimeError("loaded rpu_ops library changed after verified preload")

    share = library.parent.parent / "share/rpu_ops"
    build_path = share / "build.json"
    catalog_path = share / "catalog.json"
    try:
        build = json.loads(build_path.read_text(encoding="utf-8"))
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise RuntimeError("loaded rpu_ops install lacks valid build/catalog manifests") from error
    if (
        build.get("schema") != "rpu-ops-build-v1"
        or build.get("abi_version") != abi
        or catalog.get("abi_version") != abi
        or not isinstance(build.get("sources"), dict)
        or not isinstance(catalog.get("kernels"), list)
    ):
        raise RuntimeError("loaded rpu_ops build/catalog identity is incompatible")

    root = Path(root).resolve(strict=True)
    kernels_root = (root / "kernels").resolve(strict=True)
    for name, metadata in build["sources"].items():
        if not isinstance(name, str) or not isinstance(metadata, dict):
            raise RuntimeError("rpu_ops build manifest contains an invalid source row")
        source = (kernels_root / name).resolve(strict=True)
        if (
            kernels_root not in source.parents
            or not isinstance(metadata.get("sha256"), str)
            or sha256(source) != metadata["sha256"]
        ):
            raise RuntimeError(f"loaded rpu_ops source identity mismatch: {name}")
    catalog_names = []
    for row in catalog["kernels"]:
        if not isinstance(row, dict) or not isinstance(row.get("name"), str):
            raise RuntimeError("rpu_ops catalog contains an invalid kernel row")
        catalog_names.append(row["name"])
    if len(catalog_names) != len(set(catalog_names)):
        raise RuntimeError("rpu_ops catalog contains duplicate kernel names")
    return {
        "loader_identity": {**loaded, "path": str(library)},
        "build_manifest": {
            "path": str(build_path.resolve()),
            "sha256": sha256(build_path),
            "source_count": len(build["sources"]),
            "artifact_role": build.get("artifact_role"),
            "release_eligible": build.get("release_eligible"),
            "performance_claim": build.get("performance_claim"),
        },
        "catalog": {
            "path": str(catalog_path.resolve()),
            "sha256": sha256(catalog_path),
            "kernel_count": len(catalog_names),
            "kernel_names": sorted(catalog_names),
        },
    }


def runtime_files_identity() -> dict[str, str]:
    files: set[Path] = set()
    for name in (
        "RPU_KERNEL_LIB_PATH", "RPU_OPS_LIBRARY", "RPU_OPS_LIB_PATH",
        "RPU_SOURCE_OPS_LIB_PATH", "RHINO_LAUNCH_LIB_DIR",
    ):
        raw = os.environ.get(name)
        if not raw:
            continue
        path = Path(raw)
        if path.is_file():
            files.add(path.resolve())
        elif path.is_dir():
            files.update(item.resolve() for item in path.glob("*.so*") if item.is_file())
    for line in Path("/proc/self/maps").read_text(encoding="utf-8").splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6 or not fields[5].startswith("/"):
            continue
        decoded = re.sub(
            r"\\([0-7]{3})", lambda match: chr(int(match.group(1), 8)), fields[5]
        ).removesuffix(" (deleted)")
        path = Path(decoded)
        if (
            path.is_file()
            and ".so" in path.name
            and any(token in path.name for token in ("rpu_ops", "rhino_launch", "rpu_backend"))
        ):
            files.add(path.resolve())
    return {str(path): sha256(path) for path in sorted(files)}


def _decode_proc_maps_path(value: str) -> str:
    return re.sub(
        r"\\([0-7]{3})", lambda match: chr(int(match.group(1), 8)), value
    )


def mapped_rhino_launch_identity(
    launch_root: Path | str, *, maps_text: str | None = None,
) -> dict:
    launch_root = Path(launch_root).resolve(strict=True)
    expected = (launch_root / "librhino_launch.so").resolve(strict=True)
    expected_stat = expected.stat()
    if expected.parent != launch_root or not stat.S_ISREG(expected_stat.st_mode):
        raise RuntimeError(
            "RHINO_LAUNCH_LIB_DIR does not own a regular librhino_launch.so"
        )
    if maps_text is None:
        maps_text = Path("/proc/self/maps").read_text(encoding="utf-8")

    rows = []
    for line in maps_text.splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6 or not fields[5].startswith("/"):
            continue
        decoded = _decode_proc_maps_path(fields[5])
        deleted = decoded.endswith(" (deleted)")
        candidate = decoded.removesuffix(" (deleted)")
        if re.fullmatch(r"librhino_launch\.so(?:\.[0-9]+)*", Path(candidate).name) is None:
            continue
        if deleted:
            raise RuntimeError("mapped Rhino Launch library was deleted after load")
        try:
            major_raw, minor_raw = fields[3].split(":", 1)
            device_major = int(major_raw, 16)
            device_minor = int(minor_raw, 16)
            maps_inode = int(fields[4])
        except (ValueError, TypeError) as error:
            raise RuntimeError("mapped Rhino Launch metadata is malformed") from error
        if maps_inode <= 0:
            raise RuntimeError("mapped Rhino Launch has no stable inode")
        try:
            maps_device = os.makedev(device_major, device_minor)
        except (OverflowError, ValueError) as error:
            raise RuntimeError("mapped Rhino Launch device is malformed") from error
        if device_major < 0 or device_minor < 0 or maps_device == 0:
            raise RuntimeError("mapped Rhino Launch has no stable device identity")
        raw_path = Path(candidate)
        try:
            actual = raw_path.resolve(strict=True)
            actual_stat = actual.stat()
        except OSError as error:
            raise RuntimeError(
                "mapped Rhino Launch path cannot be resolved after load"
            ) from error
        if (
            actual != expected
            or actual.parent != launch_root
            or not stat.S_ISREG(actual_stat.st_mode)
            or actual_stat.st_ino != maps_inode
            or actual_stat.st_ino != expected_stat.st_ino
            or actual_stat.st_dev != expected_stat.st_dev
        ):
            raise RuntimeError(
                "mapped Rhino Launch path/inode differs from "
                "RHINO_LAUNCH_LIB_DIR/librhino_launch.so"
            )
        rows.append({
            "raw_path": candidate,
            "path": str(actual),
            "device_major": device_major,
            "device_minor": device_minor,
            "inode": maps_inode,
        })
    if not rows:
        raise RuntimeError(
            "candidate process must map exactly one unambiguous Rhino Launch "
            "library identity; found 0"
        )
    devices = {
        (row["device_major"], row["device_minor"])
        for row in rows
    }
    if len(devices) != 1:
        raise RuntimeError(
            "mapped Rhino Launch segments have inconsistent device identities"
        )
    unique = {
        (
            row["raw_path"], row["path"], row["inode"],
        )
        for row in rows
    }
    if len(unique) != 1:
        raise RuntimeError(
            "candidate process must map exactly one unambiguous Rhino Launch "
            f"library identity; found {len(unique)}"
        )
    row = rows[0]
    return {
        "path": row["path"],
        "sha256": sha256(expected),
        "maps_device": {
            "major": row["device_major"],
            "minor": row["device_minor"],
        },
        "stat_device": {
            "major": os.major(expected_stat.st_dev),
            "minor": os.minor(expected_stat.st_dev),
        },
        "inode": row["inode"],
        "mapping_count": len(rows),
    }


def boot_id() -> str:
    value = Path("/proc/sys/kernel/random/boot_id").read_text(
        encoding="ascii"
    ).strip()
    if not re.fullmatch(
        r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
        value,
    ):
        raise RuntimeError(f"invalid Linux boot_id {value!r}")
    return value


def _tree_identity(root: Path) -> dict:
    rows = []
    for path in sorted(root.rglob("*")):
        if (
            not path.is_file()
            or "__pycache__" in path.parts
            or path.suffix not in {".py", ".so", ".json"}
        ):
            continue
        rows.append((str(path.relative_to(root)), sha256(path)))
    if not rows:
        raise RuntimeError(f"imported package tree is empty: {root}")
    return {
        "root": str(root),
        "file_count": len(rows),
        "tree_sha256": json_hash(rows),
        "files": dict(rows),
    }


def python_source_identity(root: Path | str) -> dict:
    root = Path(root).resolve(strict=True)
    rows = []
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts or not path.is_file():
            continue
        if path.is_symlink():
            raise RuntimeError(f"Python package identity rejects symlinks: {path}")
        rows.append((path.relative_to(root).as_posix(), sha256(path)))
    if not rows:
        raise RuntimeError(f"Python package contains no .py sources: {root}")
    return {
        "file_count": len(rows),
        "tree_sha256": json_hash(rows),
        "files": dict(rows),
    }


def _require_sha256(value, label: str) -> str:
    if not isinstance(value, str) or SHA256_RE.fullmatch(value) is None:
        raise RuntimeError(f"{label} must be a lowercase SHA-256 digest")
    return value


def validate_rhinoforge_build_identity(
    package_root: Path, native: Path, source_root: Path,
    rhinoforge_source: dict,
) -> dict:
    manifest_path = package_root / RHINOFORGE_BUILD_IDENTITY_NAME
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise RuntimeError(
            "candidate package lacks a valid RhinoForge build identity"
        ) from error
    if not isinstance(manifest, dict) or set(manifest) != {
        "schema", "rhinoforge_source", "native_extension", "python_sources",
    }:
        raise RuntimeError("RhinoForge build identity has an invalid top-level schema")
    if manifest["schema"] != RHINOFORGE_BUILD_IDENTITY_SCHEMA:
        raise RuntimeError("RhinoForge build identity schema is incompatible")

    expected_source = {
        name: rhinoforge_source[name]
        for name in ("head", "workspace_sha256", "file_count", "status")
    }
    if expected_source["status"]:
        raise RuntimeError(
            "candidate RhinoForge source worktree must be clean: "
            f"{expected_source['status']}"
        )
    if manifest["rhinoforge_source"] != expected_source:
        raise RuntimeError(
            "candidate package was not bound to the reviewed RhinoForge worktree"
        )

    native_identity = manifest["native_extension"]
    if not isinstance(native_identity, dict) or set(native_identity) != {
        "relative_path", "sha256",
    }:
        raise RuntimeError("RhinoForge native build identity is malformed")
    try:
        native_relative = native.relative_to(package_root).as_posix()
    except ValueError as error:
        raise RuntimeError(
            "candidate native extension is outside the imported package"
        ) from error
    if (
        native_identity["relative_path"] != native_relative
        or _require_sha256(
            native_identity.get("sha256"), "native_extension.sha256"
        ) != sha256(native)
    ):
        raise RuntimeError(
            "candidate native extension differs from its packaged build identity"
        )

    packaged_python = python_source_identity(package_root)
    source_python = python_source_identity(source_root / "python/rpu_backend")
    declared_python = manifest["python_sources"]
    if not isinstance(declared_python, dict) or set(declared_python) != {
        "file_count", "tree_sha256", "files",
    }:
        raise RuntimeError("RhinoForge Python build identity is malformed")
    _require_sha256(
        declared_python.get("tree_sha256"), "python_sources.tree_sha256"
    )
    files = declared_python.get("files")
    if not isinstance(files, dict) or any(
        not isinstance(name, str)
        or not name
        or Path(name).is_absolute()
        or ".." in Path(name).parts
        or _require_sha256(digest, f"python_sources.files[{name!r}]") != digest
        for name, digest in files.items()
    ):
        raise RuntimeError("RhinoForge Python source file identity is malformed")
    if declared_python != packaged_python or packaged_python != source_python:
        raise RuntimeError(
            "candidate packaged Python sources differ from the reviewed worktree"
        )
    return {
        "path": str(manifest_path.resolve(strict=True)),
        "sha256": sha256(manifest_path),
        "schema": manifest["schema"],
        "rhinoforge_source": expected_source,
        "native_extension": native_identity,
        "python_sources": {
            "file_count": packaged_python["file_count"],
            "tree_sha256": packaged_python["tree_sha256"],
        },
    }


def imported_package_identity(
    backend, *, source_root: Path = ROOT, rhinoforge_source: dict | None = None,
) -> dict:
    package_init = Path(backend.__file__).resolve(strict=True)
    package_root = package_init.parent
    forbidden = {"site-packages", "dist-packages"}
    if forbidden & set(package_root.parts):
        raise RuntimeError(
            f"candidate imported rpu_backend from an installed package: {package_root}"
        )
    pythonpath_roots = [
        Path(value).expanduser().resolve()
        for value in os.environ.get("PYTHONPATH", "").split(os.pathsep)
        if value
    ]
    if package_root.parent not in pythonpath_roots:
        raise RuntimeError(
            "candidate rpu_backend package parent is not an explicit PYTHONPATH "
            f"entry: package={package_root}, PYTHONPATH={pythonpath_roots}"
        )
    extension = getattr(backend, "_cpp_ext", None)
    native_raw = getattr(extension, "__file__", None)
    if not native_raw:
        raise RuntimeError("candidate native extension has no filesystem identity")
    native = Path(native_raw).resolve(strict=True)
    if package_root not in native.parents:
        raise RuntimeError(
            f"candidate native extension is outside imported package: {native}"
        )
    if rhinoforge_source is None:
        rhinoforge_source = source_identity(source_root)
    build_identity = validate_rhinoforge_build_identity(
        package_root, native, Path(source_root).resolve(strict=True),
        rhinoforge_source,
    )
    return {
        "package": _tree_identity(package_root),
        "package_init": {"path": str(package_init), "sha256": sha256(package_init)},
        "native_extension": {"path": str(native), "sha256": sha256(native)},
        "build_identity": build_identity,
        "pythonpath_roots": [str(path) for path in pythonpath_roots],
    }


def kernel_asset_identity() -> dict:
    raw = os.environ.get("RPU_KERNEL_LIB_PATH", "")
    if not raw:
        raise RuntimeError("candidate requires RPU_KERNEL_LIB_PATH")
    asset = Path(raw).expanduser().resolve(strict=True)
    if not asset.is_file():
        raise RuntimeError(f"RPU kernel asset is not a file: {asset}")
    manifest = Path(str(asset) + ".kernels").resolve(strict=True)
    if not manifest.is_file():
        raise RuntimeError(f"RPU kernel asset manifest is missing: {manifest}")
    return {
        "asset": {"path": str(asset), "sha256": sha256(asset)},
        "manifest": {"path": str(manifest), "sha256": sha256(manifest)},
    }


def checkpoint_identity(manifest) -> dict:
    return {
        "root": str(manifest.root),
        "file_sha256": dict(manifest.file_sha256),
        "tensor_count": int(manifest.tensor_count),
        "tensor_manifest_sha256": manifest.tensor_manifest_sha256,
        "action_tensor_count": int(manifest.action_tensor_count),
        "action_manifest_sha256": manifest.action_manifest_sha256,
        "base_tensor_count": int(manifest.base_tensor_count),
        "base_manifest_sha256": manifest.base_manifest_sha256,
    }


def reference_dependencies() -> dict:
    import torch
    import transformers
    from transformers.models.qwen3_5 import modeling_qwen3_5
    from rpu_backend.adapters.wall_qwen35 import checkpoint

    fallback_files = {}
    for name in (
        "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule",
        "torch_causal_conv1d_update",
    ):
        value = getattr(modeling_qwen3_5, name)
        path = Path(inspect.getsourcefile(value)).resolve()
        fallback_files[str(path)] = sha256(path)
    return {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "hf_qwen3_5_source_sha256": sha256(inspect.getsourcefile(modeling_qwen3_5)),
        "wall_checkpoint_loader_sha256": sha256(inspect.getsourcefile(checkpoint)),
        "cpu_fallback_source_sha256": fallback_files,
        "torch_num_threads": torch.get_num_threads(),
        "mkldnn_enabled": bool(torch.backends.mkldnn.enabled),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


def parameter_manifest(module) -> dict:
    rows = [
        (name, list(value.shape), str(value.dtype), value.device.type)
        for name, value in module.named_parameters()
    ]
    return {
        "count": len(rows),
        "numel": sum(math.prod(shape) for _, shape, _, _ in rows),
        "sha256": json_hash(rows),
    }


def load_language_model(checkpoint: Path, admitted):
    """Stream exact FP16 base weights and retain only the text backbone."""
    import torch
    from rpu_backend.adapters.wall_qwen35.checkpoint import (
        stream_load_wall_qwen35_base_model,
    )

    model = stream_load_wall_qwen35_base_model(
        None, checkpoint, dtype=torch.float16, manifest=admitted
    )
    top_config = model.config
    text_model = model.model.language_model
    identity = parameter_manifest(text_model)
    # Break parent ownership before releasing Vision and the tied output owner.
    model.model.language_model = None
    del model
    gc.collect()
    if any(
        value.device.type != "cpu" or value.dtype != torch.float16
        for value in text_model.parameters()
    ):
        raise RuntimeError("streamed Wall language weights are not CPU FP16")
    return text_model.eval(), top_config, identity


def make_fixtures(text_model, buckets: tuple[int, ...]):
    import torch

    maximum = max(buckets)
    vocab = int(text_model.config.vocab_size)
    cases = {}
    with torch.inference_mode():
        for name, seed in (("a", 3407), ("b", 93407)):
            generator = torch.Generator(device="cpu").manual_seed(seed)
            ids = torch.randint(
                0, vocab, (1, maximum + 2), generator=generator, dtype=torch.long
            )
            values = text_model.embed_tokens(ids).to(torch.float16).contiguous()
            cases[name] = {
                "ids": ids.contiguous(),
                "prefix": values[:, :maximum].clone(),
                "decode": values[:, maximum:maximum + 2].clone(),
            }
    if torch.equal(cases["a"]["prefix"], cases["b"]["prefix"]):
        raise RuntimeError("deterministic A/B language fixtures unexpectedly match")
    # Direct language validation starts at the already-embedded public boundary.
    # Releasing the 256277x2048 table saves about 2 GiB after FP32 promotion.
    text_model.embed_tokens = torch.nn.Identity()
    gc.collect()
    return cases


def _hook_tensor(output):
    if isinstance(output, (tuple, list)):
        output = output[0]
    if not hasattr(output, "detach"):
        raise TypeError("Qwen3.5 decoder layer hook did not receive a Tensor")
    return output


def cpu_anchor(text_model, prefix, decode) -> dict:
    """Run exact rounded weights/inputs in independent CPU FP32 eager math."""
    import torch
    from transformers.cache_utils import DynamicCache

    rows = int(prefix.shape[1])
    layer_values = torch.empty(
        (NUM_LAYERS, 1, rows, HIDDEN_SIZE), dtype=torch.float32
    )
    capture = {"enabled": True}

    def make_hook(index):
        def hook(_module, _inputs, output):
            if capture["enabled"]:
                layer_values[index].copy_(_hook_tensor(output).detach().float())
        return hook

    hooks = [
        layer.register_forward_hook(make_hook(index))
        for index, layer in enumerate(text_model.layers)
    ]
    try:
        cache = DynamicCache(config=text_model.config)
        with torch.inference_mode():
            prefill = text_model(
                inputs_embeds=prefix.float(), past_key_values=cache,
                use_cache=True, return_dict=True,
            )
            final = prefill.last_hidden_state.detach().float().clone()
            last_decoder = layer_values[-1].clone()
            # Native L23_layer_output is intentionally exported after final norm.
            layer_values[-1].copy_(final)
            capture["enabled"] = False
            decode_outputs = []
            past = prefill.past_key_values
            for step_index in range(2):
                step = text_model(
                    inputs_embeds=decode[:, step_index:step_index + 1].float(),
                    past_key_values=past, use_cache=True, return_dict=True,
                )
                past = step.past_key_values
                decode_outputs.append(
                    step.last_hidden_state.detach().float().clone()
                )
            decode_final = torch.cat(decode_outputs, dim=1)
    finally:
        for hook in hooks:
            hook.remove()
    result = {
        "final": final,
        "layers": layer_values,
        "last_decoder_output": last_decoder,
        "decode_final": decode_final,
    }
    expected = {
        "final": (1, rows, HIDDEN_SIZE),
        "layers": (NUM_LAYERS, 1, rows, HIDDEN_SIZE),
        "last_decoder_output": (1, rows, HIDDEN_SIZE),
        "decode_final": (1, 2, HIDDEN_SIZE),
    }
    for name, value in result.items():
        if tuple(value.shape) != expected[name] or not bool(torch.isfinite(value).all()):
            raise RuntimeError(
                f"CPU FP32 anchor {name} contract failed: shape={tuple(value.shape)}"
            )
    return result


def make_gold(args, output: Path, buckets: tuple[int, ...]) -> dict:
    import torch
    from rpu_backend.adapters.wall_qwen35.checkpoint import (
        preflight_wall_qwen35_checkpoint,
    )

    admitted = preflight_wall_qwen35_checkpoint(args.checkpoint)
    text_model, _top_config, parameters = load_language_model(
        args.checkpoint, admitted
    )
    cases = make_fixtures(text_model, buckets)
    fixture_path = output / "fixtures.pt"
    torch.save(cases, fixture_path)

    # Every parameter was first independently rounded by the exact stream loader.
    # Promote those same bits; never reload checkpoint FP32 into the oracle.
    text_model.float()
    if any(value.dtype != torch.float32 for value in text_model.parameters()):
        raise RuntimeError("CPU anchor language parameters did not promote to FP32")

    manifest = {
        "schema": GOLD_SCHEMA,
        "evidence_version": EVIDENCE_VERSION,
        "verifier_sha256": sha256(__file__),
        "checkpoint": checkpoint_identity(admitted),
        "buckets": list(buckets),
        "logical_lengths": {
            str(bucket): {
                case: case_logical_length(bucket, case)
                for case in ("a", "b")
            }
            for bucket in buckets
        },
        "complete_bucket_envelope": buckets == ALL_BUCKETS,
        "language_parameter_manifest": parameters,
        "fixtures_sha256": sha256(fixture_path),
        "fixture_tensors": {
            case: {name: tensor_metadata(value) for name, value in tensors.items()}
            for case, tensors in cases.items()
        },
        "references": {},
        "thresholds": THRESHOLDS,
        "metric_contract": {
            "accuracy_truth": (
                "HF eager CPU FP32 on the exact FP16-rounded checkpoint weights "
                "and FP16-rounded embedded inputs"
            ),
            "release_reference_role": "none; release operators are never numerical truth",
            "acceptance": (
                "finite shape match; relative_l2 <= sqrt(2*(1-0.999)); "
                "row cosine mean >= 0.999 and minimum >= 0.90; all 24 layer "
                "exports, final prefill, and both post-prefill decode steps must pass"
            ),
            "near_zero_rows": "reference norm <= 1e-8 uses max_abs <= 1e-6",
        },
        "dependencies": reference_dependencies(),
        "component_scope": (
            "Wall Qwen3.5 language backbone from embedded hidden input through "
            "24 decoder layers and two decode steps; Vision, embedding gather, "
            "Action, lm_head, and policy task quality are outside this decision"
        ),
    }
    for bucket in buckets:
        for case in ("a", "b"):
            print(f"CPU FP32 anchor M{bucket}/{case}", flush=True)
            anchor = cpu_anchor(
                text_model,
                cases[case]["prefix"][
                    :, :case_logical_length(bucket, case)
                ],
                cases[case]["decode"],
            )
            path = output / f"anchor-M{bucket}-{case}.pt"
            torch.save(anchor, path)
            manifest["references"][path.name] = {
                "sha256": sha256(path),
                "tensors": {name: tensor_metadata(value) for name, value in anchor.items()},
            }
            del anchor
            gc.collect()
    current = preflight_wall_qwen35_checkpoint(args.checkpoint)
    if checkpoint_identity(current) != manifest["checkpoint"]:
        raise RuntimeError("checkpoint changed while generating language gold")
    write_json(output / "gold.json", manifest)
    return {
        "passed": True,
        "board_used": False,
        "gold": str(output),
        "gold_sha256": sha256(output / "gold.json"),
        "complete_bucket_envelope": buckets == ALL_BUCKETS,
    }


def check_gold(args, buckets: tuple[int, ...]):
    import torch
    from rpu_backend.adapters.wall_qwen35.checkpoint import (
        preflight_wall_qwen35_checkpoint,
    )

    path = args.gold
    try:
        manifest = json.loads((path / "gold.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise RuntimeError("--gold does not contain a valid gold.json") from error
    if manifest.get("schema") != GOLD_SCHEMA or manifest.get("evidence_version") != EVIDENCE_VERSION:
        raise RuntimeError("gold schema/evidence version is incompatible")
    if manifest.get("verifier_sha256") != sha256(__file__):
        raise RuntimeError("verifier changed after language gold was frozen")
    if manifest.get("thresholds") != THRESHOLDS:
        raise RuntimeError("frozen language numerical thresholds changed")
    if tuple(manifest.get("buckets", ())) != buckets:
        raise RuntimeError(
            f"candidate buckets {buckets} differ from frozen gold {manifest.get('buckets')}"
        )
    expected_logical_lengths = {
        str(bucket): {
            case: case_logical_length(bucket, case)
            for case in ("a", "b")
        }
        for bucket in buckets
    }
    if manifest.get("logical_lengths") != expected_logical_lengths:
        raise RuntimeError("frozen language gold has incompatible logical lengths")
    expected_references = {
        f"anchor-M{bucket}-{case}.pt"
        for bucket in buckets for case in ("a", "b")
    }
    if set(manifest.get("references", {})) != expected_references:
        raise RuntimeError("frozen language gold has an incomplete reference set")
    if manifest.get("dependencies") != reference_dependencies():
        raise RuntimeError("CPU anchor dependency identity changed")
    fixtures = path / "fixtures.pt"
    if sha256(fixtures) != manifest.get("fixtures_sha256"):
        raise RuntimeError("frozen language fixtures changed")
    for name, metadata in manifest.get("references", {}).items():
        if sha256(path / name) != metadata.get("sha256"):
            raise RuntimeError(f"frozen language reference changed: {name}")
    admitted = preflight_wall_qwen35_checkpoint(args.checkpoint)
    if checkpoint_identity(admitted) != manifest.get("checkpoint"):
        raise RuntimeError("candidate checkpoint differs from frozen language gold")
    cases = torch.load(fixtures, map_location="cpu", weights_only=True)
    for case in ("a", "b"):
        for name, value in cases[case].items():
            if tensor_metadata(value) != manifest["fixture_tensors"][case][name]:
                raise RuntimeError(f"fixture tensor identity changed: {case}/{name}")
    return manifest, cases, admitted


def metrics(candidate, reference) -> dict:
    import torch

    if tuple(candidate.shape) != tuple(reference.shape):
        return {
            "passed": False,
            "shape_match": False,
            "candidate_shape": list(candidate.shape),
            "reference_shape": list(reference.shape),
        }
    x = candidate.detach().cpu().float()
    y = reference.detach().cpu().float()
    finite = bool(torch.isfinite(x).all() and torch.isfinite(y).all())
    if not finite:
        return {
            "passed": False,
            "shape_match": True,
            "finite": False,
            "candidate_nonfinite": int((~torch.isfinite(x)).sum()),
            "reference_nonfinite": int((~torch.isfinite(y)).sum()),
        }
    delta = x - y
    xr = x.reshape(-1, x.shape[-1])
    yr = y.reshape(-1, y.shape[-1])
    nx, ny = xr.norm(dim=-1), yr.norm(dim=-1)
    active = ny > THRESHOLDS["near_zero_row_norm"]
    cos = (xr * yr).sum(-1) / (nx * ny).clamp_min(1.0e-30)
    cos = cos[active].clamp(-1, 1)
    zero_rows_passed = not bool(
        (delta.reshape_as(xr)[~active].abs() > THRESHOLDS["near_zero_row_max_abs"]).any()
    )
    reference_norm = y.norm()
    l2_applicable = bool(reference_norm > THRESHOLDS["near_zero_row_norm"])
    relative_l2 = float(delta.norm() / reference_norm) if l2_applicable else None
    l2_passed = (
        relative_l2 <= THRESHOLDS["relative_l2_max"]
        if l2_applicable else zero_rows_passed
    )
    legacy = delta.abs() / y.abs().clamp_min(
        THRESHOLDS["legacy_relative_denominator_floor"]
    )
    absolute = delta.abs().reshape(-1)
    result = {
        "shape_match": True,
        "finite": True,
        "max_abs": float(delta.abs().max()),
        "mean_abs": float(delta.abs().mean()),
        "absolute_error_p95": float(torch.quantile(absolute, 0.95)),
        "absolute_error_p99": float(torch.quantile(absolute, 0.99)),
        "relative_l2": relative_l2,
        "relative_l2_gate_applicable": l2_applicable,
        "relative_l2_passed": bool(l2_passed),
        "zero_reference_rows": int((~active).sum()),
        "zero_row_absolute_passed": bool(zero_rows_passed),
        "row_cosine_mean": float(cos.mean()) if cos.numel() else None,
        "row_cosine_p01": float(torch.quantile(cos, 0.01)) if cos.numel() else None,
        "row_cosine_min": float(cos.min()) if cos.numel() else None,
        "max_abs_flat_index": int(delta.abs().argmax()),
        "legacy_global_max_relative": {
            "value": float(legacy.max()),
            "flat_index": int(legacy.argmax()),
            "denominator_floor": THRESHOLDS["legacy_relative_denominator_floor"],
            "gate_eligible": False,
        },
    }
    cosine_passed = (
        not cos.numel()
        or (
            result["row_cosine_mean"] >= THRESHOLDS["row_cosine_mean_min"]
            and result["row_cosine_min"] >= THRESHOLDS["row_cosine_min_min"]
        )
    )
    result["row_cosine_passed"] = bool(cosine_passed)
    result["passed"] = bool(zero_rows_passed and l2_passed and cosine_passed)
    return result


def parse_plan_kernels(plan: str) -> Counter:
    return Counter(re.findall(r"\bkind=Kernel\s+[^\n]*?\bkernel=(\S+)", plan))


def parse_plan_nodes(plan: str) -> dict:
    """Return a pointer-free inventory of replay-plan data-node ordering."""
    kinds = Counter()
    barriers = Counter()
    dma_channels = Counter()
    records = []
    for line in plan.splitlines():
        match = re.match(r"\s*node\[\d+\]\s+kind=(\w+)\b", line)
        if match is None:
            continue
        kind = match.group(1)
        kinds[kind] += 1
        if kind == "Barrier":
            barrier = re.search(
                r"\bself_stream=(\d+)\s+target_stream=(\d+)\b", line
            )
            if barrier is None:
                raise RuntimeError("Barrier replay-plan node lacks stream metadata")
            pair = (int(barrier.group(1)), int(barrier.group(2)))
            barriers[pair] += 1
            records.append((kind, *pair))
        elif kind == "Dma":
            dma = re.search(r"\bchannel=(\d+)\b", line)
            if dma is None:
                raise RuntimeError("DMA replay-plan node lacks channel metadata")
            channel = int(dma.group(1))
            dma_channels[channel] += 1
            records.append((kind, channel))
        elif kind == "Kernel":
            kernel = re.search(r"\bkernel=(\S+)", line)
            records.append((kind, kernel.group(1) if kernel else ""))
        else:
            records.append((kind,))

    fence = tuple(
        [("Barrier", 0, channel * 2) for channel in range(1, DEBUG_DMA_STREAMS)]
        + [("Dma", 0)]
        + [("Barrier", channel * 2, 0) for channel in range(1, DEBUG_DMA_STREAMS)]
    )
    fence_occurrences = sum(
        tuple(records[index:index + len(fence)]) == fence
        for index in range(max(0, len(records) - len(fence) + 1))
    )
    return {
        "kind_counts": dict(sorted(kinds.items())),
        "barrier_pairs": {
            f"{self_stream}->{target_stream}": count
            for (self_stream, target_stream), count in sorted(barriers.items())
        },
        "dma_channels": {
            str(channel): count for channel, count in sorted(dma_channels.items())
        },
        "fenced_tap_sequences": int(fence_occurrences),
    }


def _counter_delta(candidate: dict, baseline: dict) -> dict:
    return {
        key: int(candidate.get(key, 0)) - int(baseline.get(key, 0))
        for key in sorted(set(candidate) | set(baseline))
        if int(candidate.get(key, 0)) != int(baseline.get(key, 0))
    }


def debug_fence_plan_contract(production_plan: str, debug_plan: str) -> dict:
    production = parse_plan_nodes(production_plan)
    debug = parse_plan_nodes(debug_plan)
    expected_barriers = {
        **{
            f"0->{channel * 2}": DEBUG_TAPS_PER_PREFILL
            for channel in range(1, DEBUG_DMA_STREAMS)
        },
        **{
            f"{channel * 2}->0": DEBUG_TAPS_PER_PREFILL
            for channel in range(1, DEBUG_DMA_STREAMS)
        },
    }
    observed = {
        "kind_counts": _counter_delta(
            debug["kind_counts"], production["kind_counts"]
        ),
        "barrier_pairs": _counter_delta(
            debug["barrier_pairs"], production["barrier_pairs"]
        ),
        "dma_channels": _counter_delta(
            debug["dma_channels"], production["dma_channels"]
        ),
        "fenced_tap_sequences": (
            debug["fenced_tap_sequences"]
            - production["fenced_tap_sequences"]
        ),
    }
    expected = {
        "kind_counts": {
            "Barrier": DEBUG_TAPS_PER_PREFILL * DEBUG_FENCE_BARRIERS_PER_TAP,
            "Dma": DEBUG_TAPS_PER_PREFILL,
        },
        "barrier_pairs": dict(sorted(expected_barriers.items())),
        "dma_channels": {"0": DEBUG_TAPS_PER_PREFILL},
        "fenced_tap_sequences": DEBUG_TAPS_PER_PREFILL,
    }
    result = {
        "production": production,
        "debug": debug,
        "expected_delta": expected,
        "observed_delta": observed,
        "kernel_counts_equal": (
            parse_plan_kernels(production_plan) == parse_plan_kernels(debug_plan)
        ),
    }
    result["passed"] = bool(
        result["kernel_counts_equal"] and observed == expected
    )
    return result


def debug_graph_fence_contract(production_state: dict, debug_state: dict) -> dict:
    production = production_state["current"]
    debug = debug_state["current"]
    result = {
        "streams": DEBUG_DMA_STREAMS,
        "taps": DEBUG_TAPS_PER_PREFILL,
        "barriers_per_tap": DEBUG_FENCE_BARRIERS_PER_TAP,
        "nodes_per_tap": DEBUG_FENCE_NODES_PER_TAP,
        "expected_data_node_delta": DEBUG_FENCE_DATA_NODE_DELTA,
        "observed_data_node_delta": (
            debug["data_node_count"] - production["data_node_count"]
        ),
        "expected_kernel_delta": 0,
        "observed_kernel_delta": (
            debug["kernel_count"] - production["kernel_count"]
        ),
        "debug_cache_max_entries": debug_state["max_entries"],
    }
    result["passed"] = bool(
        result["observed_data_node_delta"] == DEBUG_FENCE_DATA_NODE_DELTA
        and result["observed_kernel_delta"] == 0
        and result["debug_cache_max_entries"] == 1
        and debug["segment_count"] == 1
    )
    return result


def _entry_dict(entry) -> dict:
    return {
        "signature": repr(getattr(entry, "signature", None)),
        "replay_count": int(getattr(entry, "replay_count", 0)),
        "recapture_count": int(getattr(entry, "recapture_count", 0)),
        "kernel_count": int(getattr(entry, "kernel_count", 0)),
        "segment_count": int(getattr(entry, "segment_count", 0)),
        "data_node_count": int(getattr(entry, "data_node_count", 0)),
        "local_spm_slot_count": int(getattr(entry, "local_spm_slot_count", 0)),
        "non_replayable_reason": str(getattr(entry, "non_replayable_reason", "")),
    }


def _graph_signature_key(signature) -> tuple:
    native = getattr(signature, "_impl", signature)
    if native is None:
        raise RuntimeError("Graph signature has no native implementation")
    return (
        int(native.op_id), int(native.flags), int(native.branch_key),
        int(native.segment_key), tuple(int(value) for value in native.shapes),
        tuple(int(value) for value in native.dyn_dims),
        tuple(int(value) for value in native.dtypes),
    )


def graph_state(cache, signature, *, expected_size: int, expected_replays: int) -> dict:
    entries = list(cache.snapshot())
    signature_key = _graph_signature_key(signature)
    current = [
        entry for entry in entries
        if _graph_signature_key(getattr(entry, "signature", None)) == signature_key
    ]
    if len(current) != 1:
        raise RuntimeError(
            f"Graph signature has {len(current)} snapshot entries; expected one"
        )
    rows = [_entry_dict(entry) for entry in entries]
    current_row = _entry_dict(current[0])
    result = {
        "size": int(cache.size()),
        "max_entries": int(cache.max_entries()),
        "invariant_ok": bool(cache.cache_invariant_ok()),
        "entries": rows,
        "current": current_row,
    }
    result["passed"] = bool(
        result["size"] == expected_size
        and len(entries) == expected_size
        and result["invariant_ok"]
        and current_row["replay_count"] == expected_replays
        and current_row["recapture_count"] == 0
        and current_row["kernel_count"] > 0
        and current_row["segment_count"] == 1
        and not current_row["non_replayable_reason"]
        and all(
            row["recapture_count"] == 0
            and row["kernel_count"] > 0
            and row["segment_count"] == 1
            and not row["non_replayable_reason"]
            for row in rows
        )
    )
    return result


def dump_plan(cache, signature, path: Path) -> tuple[str, Counter]:
    native_signature = getattr(signature, "_impl", signature)
    native_cache = getattr(cache, "_impl", None)
    if native_cache is None or native_signature is None:
        raise RuntimeError("retained Graph lookup lacks a native cache or signature")
    graph = native_cache.lookup(native_signature)
    if graph is None:
        raise RuntimeError("retained Graph lookup returned no graph")
    plan = graph.dump_replay_plan()
    path.write_text(plan, encoding="utf-8")
    kernels = parse_plan_kernels(plan)
    if not plan or not kernels:
        raise RuntimeError(f"replay plan {path.name} is empty or has no kernels")
    return plan, kernels


def ordinary_sdpa_source_override_disabled(source: str | None = None) -> bool:
    if source is None:
        source = (ROOT / "src/core/rpu_kernel_cache.inc").read_text(
            encoding="utf-8"
        )
    return 'std::make_pair("causal_sdpa_d256_f16"' not in source


def _count_requirement(stage: str, kernel: str, expected: int,
                       observed: Counter) -> dict:
    count = int(observed.get(kernel, 0))
    return {
        "stage": stage,
        "kernel": kernel,
        "expected_count": int(expected),
        "count": count,
        "passed": count == int(expected),
    }


def source_coverage(
    selected: tuple[str, ...], bucket: int,
    prefill_kernels: Counter, decode_kernels: Counter,
    *, ordinary_override_disabled: bool | None = None,
) -> dict:
    """Require exact source topology and prove all unselected routes absent."""
    selected_set = set(selected)
    exact = source_kernel_exact_counts(bucket)
    expected_prefill = {name: 0 for name in ALL_SOURCE_PLAN_KERNELS}
    expected_decode = {name: 0 for name in ALL_SOURCE_PLAN_KERNELS}

    for op in selected:
        if op in {"cache", "resident_attention", "binary"}:
            continue
        for stage, kernels in exact[op].items():
            destination = expected_prefill if stage == "prefill" else expected_decode
            destination.update(kernels)

    # Site ablation deliberately leaves the other 61 RMSNorm sites on the
    # release path. Only the 18 GDN source nodes are required in that mode.
    if (selected_set == {"rmsnorm"} and
            os.environ.get("RPU_QWEN35_DIAG_RMSNORM_GDN_ONLY") == "1"):
        expected_prefill["rmsnorm_f16"] = 0

    cache_selected = "cache" in selected_set
    resident_selected = "resident_attention" in selected_set
    if resident_selected:
        expected_prefill.update({
            "kcache_insert_d256_f16": FULL_ATTENTION_LAYERS,
            "vcache_insert_staged_d256_f16": FULL_ATTENTION_LAYERS,
            "causal_sdpa_prefix_spm_d256_f16": FULL_ATTENTION_LAYERS,
        })
    elif cache_selected:
        expected_prefill.update({
            "kcache_insert_d256_f16": FULL_ATTENTION_LAYERS,
            "vcache_insert_d256_f16": FULL_ATTENTION_LAYERS,
        })

    # Binary operators share four source programs across shape-dependent
    # language sites. Require complete replacement of the release program in
    # both stages, while keeping every source program absent when unselected.
    binary_selected = "binary" in selected_set
    if binary_selected:
        for name in CATALOG_KERNELS["binary"]:
            expected_prefill.pop(name)
            expected_decode.pop(name)
    binary_route = {
        "prefill_source_nodes": sum(
            int(prefill_kernels.get(name, 0)) for name in CATALOG_KERNELS["binary"]
        ),
        "decode_source_nodes": sum(
            int(decode_kernels.get(name, 0)) for name in CATALOG_KERNELS["binary"]
        ),
        "prefill_release_nodes": int(prefill_kernels.get("binary_sameshape", 0)),
        "decode_release_nodes": int(decode_kernels.get("binary_sameshape", 0)),
    }
    binary_route["passed"] = (
        not binary_selected or (
            binary_route["prefill_source_nodes"] > 0
            and binary_route["decode_source_nodes"] > 0
            and binary_route["prefill_release_nodes"] == 0
            and binary_route["decode_release_nodes"] == 0
        )
    )
    scalar_selected = "scalar" in selected_set
    scalar_route = {
        "prefill_release_nodes": int(prefill_kernels.get("binary_scalar", 0)),
        "decode_release_nodes": int(decode_kernels.get("binary_scalar", 0)),
    }
    scalar_route["passed"] = (
        not scalar_selected or (
            scalar_route["prefill_release_nodes"] == 0
            and scalar_route["decode_release_nodes"] == 0
        )
    )
    unary_selected = "unary" in selected_set
    unary_route = {
        "prefill_release_nodes": int(prefill_kernels.get("unary", 0))
        + int(prefill_kernels.get("unary_softplus", 0)),
        "decode_release_nodes": int(decode_kernels.get("unary", 0))
        + int(decode_kernels.get("unary_softplus", 0)),
    }
    unary_route["passed"] = (
        not unary_selected or (
            unary_route["prefill_release_nodes"] == 0
            and unary_route["decode_release_nodes"] == 0
        )
    )

    def release_nodes(kernels: Counter, prefixes: tuple[str, ...]) -> int:
        return sum(int(count) for name, count in kernels.items()
                   if name.startswith(prefixes))

    bcast_selected = "bcast" in selected_set
    bcast_release = (
        "binary_Nx1_NxC", "binary_1xC_NxC", "binary_Bx1xC_BxNxC",
    )
    bcast_route = {
        "prefill_release_nodes": release_nodes(prefill_kernels, bcast_release),
        "decode_release_nodes": release_nodes(decode_kernels, bcast_release),
    }
    bcast_route["passed"] = (
        not bcast_selected or (
            bcast_route["prefill_release_nodes"] == 0
            and bcast_route["decode_release_nodes"] == 0
        )
    )
    l2norm_selected = "l2norm" in selected_set
    l2norm_route = {
        "prefill_release_nodes": int(prefill_kernels.get("l2norm", 0)),
        "decode_release_nodes": int(decode_kernels.get("l2norm", 0)),
    }
    l2norm_route["passed"] = (
        not l2norm_selected or (
            l2norm_route["prefill_release_nodes"] == 0
            and l2norm_route["decode_release_nodes"] == 0
        )
    )

    # Generic BMM is an ABI/catalog probe only and must never enter this exact
    # Wall graph. Every unselected source program also remains exactly absent.
    expected_prefill["bmm_fp16_spm"] = 0
    expected_decode["bmm_fp16_spm"] = 0
    prefill_requirements = [
        _count_requirement("prefill", name, expected_prefill[name], prefill_kernels)
        for name in sorted(expected_prefill)
    ]
    decode_requirements = [
        _count_requirement("decode", name, expected_decode[name], decode_kernels)
        for name in sorted(expected_decode)
    ]

    if ordinary_override_disabled is None:
        ordinary_override_disabled = ordinary_sdpa_source_override_disabled()
    ordinary_plan_count = int(prefill_kernels.get(ORDINARY_SDPA_KERNEL, 0))
    ordinary_route = {
        "kernel": ORDINARY_SDPA_KERNEL,
        "source_kernel_cache_override_disabled": bool(
            ordinary_override_disabled
        ),
        "plan_count": ordinary_plan_count,
        "plan_count_role": (
            "release/reference route; the shared plan name is not source evidence"
        ),
        "passed": bool(ordinary_override_disabled),
    }
    if resident_selected:
        # The resident path bypasses ordinary SDPA entirely, so even the release
        # plan name must be absent for all six full-attention layers.
        ordinary_route["expected_plan_count"] = 0
        ordinary_route["passed"] &= ordinary_plan_count == 0
    # Every physical bucket runs the source K/V chain once cache is selected;
    # resident attention also replaces the release Prefill SDPA.
    attention_release = ("llama_insert_kcache", "llama_insert_vcache")
    if resident_selected:
        attention_release += ("llm_fp16_32b_prefill_flash_attn",)
    attention_route = {
        "prefill_release_nodes": sum(
            int(count) for name, count in prefill_kernels.items()
            if name.startswith(attention_release)),
    }
    attention_route["passed"] = (
        not cache_selected or attention_route["prefill_release_nodes"] == 0
    )

    all_requirements = prefill_requirements + decode_requirements
    passed = bool(
        ordinary_route["passed"] and binary_route["passed"]
        and scalar_route["passed"] and unary_route["passed"]
        and bcast_route["passed"] and l2norm_route["passed"]
        and attention_route["passed"]
        and all(row["passed"] for row in all_requirements)
    )
    report = {
        "passed": passed,
        "topology": {
            "full_attention_layers": FULL_ATTENTION_LAYERS,
            "gdn_layers": GDN_LAYERS,
            "mlp_layers": MLP_LAYERS,
            "gdn_subchunks": bucket // 64,
        },
        "requirements": all_requirements,
        "ordinary_sdpa_route": ordinary_route,
        "binary_route": binary_route,
        "scalar_route": scalar_route,
        "unary_route": unary_route,
        "bcast_route": bcast_route,
        "l2norm_route": l2norm_route,
        "attention_route": attention_route,
        "operators": {},
        "observed_source_kernel_counts": {
            "prefill": {
                name: int(prefill_kernels.get(name, 0))
                for name in sorted(ALL_SOURCE_PLAN_KERNELS)
            },
            "decode": {
                name: int(decode_kernels.get(name, 0))
                for name in sorted(ALL_SOURCE_PLAN_KERNELS)
            },
        },
    }

    for op in selected:
        if op == "binary":
            report["operators"][op] = {
                "decision": "source nodes present and release binary_sameshape absent in both stages",
                "eligible": True,
                "requirements": [],
                "passed": binary_route["passed"],
            }
            continue
        names = set(CATALOG_KERNELS[op])
        rows = [row for row in all_requirements if row["kernel"] in names]
        if op == "cache" and resident_selected:
            decision = "resident attention owns the exact bucket cache chain"
        elif op == "cache":
            decision = "exact bucket K/V inserts; ordinary SDPA stays reference"
        else:
            decision = "exact source route and structural count required"
        report["operators"][op] = {
            "decision": decision,
            "eligible": True,
            "requirements": rows,
            "passed": bool(ordinary_route["passed"] and attention_route["passed"] and all(
                row["passed"] for row in rows
            )),
        }
    return report


def native_selection_identity(backend, selected: tuple[str, ...]) -> dict:
    extension = backend._cpp_ext
    required = (
        "_source_lang_enabled", "_source_lang_selection",
        "_source_lang_selection_mask", "_source_lang_selected",
    )
    missing = [name for name in required if not callable(getattr(extension, name, None))]
    if missing:
        raise RuntimeError("native extension lacks language selector ABI: " + ", ".join(missing))
    if extension._source_lang_enabled() is not True:
        raise RuntimeError(
            "native extension did not freeze language source selection"
        )
    mask = sum(LANG_BITS[name] for name in selected)
    native_selection = int(extension._source_lang_selection())
    native_mask = int(extension._source_lang_selection_mask())
    states = {name: bool(extension._source_lang_selected(name)) for name in LANG_OPS}
    expected = {name: name in set(selected) for name in LANG_OPS}
    if native_selection != mask or native_mask != mask or states != expected:
        raise RuntimeError(
            "native language selector differs from the requested immutable set: "
            f"selection={native_selection}, mask={native_mask}, states={states}, expected={expected}"
        )
    return {
        "source_raw": os.environ.get("RPU_SOURCE_OPS", ""),
        "raw": os.environ.get("RPU_QWEN35_LANG_SOURCE_OPS", ""),
        "expanded": list(selected),
        "mask": mask,
        "native_selection": native_selection,
        "native_selection_mask": native_mask,
        "native_states": states,
    }


def validate_wall_cache_capacity(state, cache, layer_types) -> dict:
    expected_full = (3, 7, 11, 15, 19, 23)
    full_layers = tuple(
        index for index, layer_type in enumerate(layer_types)
        if layer_type == "full_attention"
    )
    shapes = []
    for layer_index in full_layers:
        for kind, tensors in (("k", cache.k_caches), ("v", cache.v_caches)):
            shape = tuple(int(value) for value in tensors[layer_index].shape)
            shapes.append({"layer": layer_index, "kind": kind, "shape": list(shape)})
    shape_ok = bool(shapes) and all(
        len(row["shape"]) == 7
        and row["shape"][0] == 1
        and row["shape"][1] >= MIN_CACHE_BLOCKS
        and row["shape"][2:] == [1, 16, 8, 16, 16]
        for row in shapes
    )
    result = {
        "wall_max_seq_len": WALL_MAX_SEQ_LENGTH,
        "state_max_seq_len": int(state.max_seq_len),
        "cache_max_seq_len": int(cache.max_seq_len),
        "cache_allocated_max_seq_len": int(cache.allocated_max_seq_len),
        "minimum_cache_blocks": MIN_CACHE_BLOCKS,
        "full_attention_layers": list(full_layers),
        "cache_shapes": shapes,
    }
    result["passed"] = bool(
        full_layers == expected_full
        and result["state_max_seq_len"] == WALL_MAX_SEQ_LENGTH
        and result["cache_max_seq_len"] == WALL_MAX_SEQ_LENGTH
        and result["cache_allocated_max_seq_len"] >= WALL_MAX_SEQ_LENGTH
        and shape_ok
    )
    if not result["passed"]:
        raise RuntimeError(
            "Wall language cache capacity contract failed: "
            + json.dumps(result, sort_keys=True)
        )
    return result


def install_candidate(args, admitted, cases, buckets, lifecycle=None):
    import torch
    import rpu_backend as backend
    from rpu_backend.adapters.qwen3_5 import Qwen3_5Cache
    from rpu_backend.adapters.qwen3_5.text import install_qwen3_5_text_for_rpu
    from rpu_backend.adapters.wall_qwen35.preprocessing import MAX_SEQ_LENGTH
    from rpu_backend.adapters.wall_qwen35.runtime import _configure_prefill_chunks

    if MAX_SEQ_LENGTH != WALL_MAX_SEQ_LENGTH:
        raise RuntimeError(
            f"Wall MAX_SEQ_LENGTH changed to {MAX_SEQ_LENGTH}; expected "
            f"{WALL_MAX_SEQ_LENGTH}"
        )

    text_model, top_config, parameters = load_language_model(args.checkpoint, admitted)
    # The frozen fixture already binds the exact embedding output.  The direct
    # component boundary does not need to retain the large vocabulary table.
    text_model.embed_tokens = torch.nn.Identity()
    gc.collect()
    install_qwen3_5_text_for_rpu(
        text_model, top_config, max_seq_len=MAX_SEQ_LENGTH,
        _cpu_stage_weights=True
    )
    state = text_model._rpu_qwen3_5
    if lifecycle is not None:
        # Publish ownership immediately after installation so every later
        # failure, including cache-capacity validation, can release it.
        lifecycle["state"] = state
    _configure_prefill_chunks(state, optimized=True)
    state.prefill_graph_cache = backend.graph.GraphCache(
        max_entries=len(buckets), require_single_segment=True
    )
    state.prefill_graph_sig = None
    state.prefill_bucket_sizes = buckets
    state.prefill_graph_op_id = "rpu_wall_qwen35_lang_e2e"
    state.prefill_rope_cache = None
    cache = Qwen3_5Cache.from_config(
        top_config.text_config, max_seq_len=MAX_SEQ_LENGTH
    )
    cache_contract = validate_wall_cache_capacity(
        state, cache, top_config.text_config.layer_types
    )
    return text_model, top_config, cache, parameters, cache_contract


def _cpu_output(value, shape) -> tuple[object, dict]:
    import torch

    contract = {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "device": value.device.type,
        "contiguous": bool(value.is_contiguous()),
    }
    cpu = value.detach().cpu().clone()
    contract["finite"] = bool(torch.isfinite(cpu).all())
    contract["sha256"] = tensor_hash(cpu)
    contract["passed"] = bool(
        tuple(value.shape) == tuple(shape)
        and value.dtype == torch.float16
        and value.device.type == "rpu"
        and value.is_contiguous()
        and contract["finite"]
    )
    return cpu, contract


def debug_layers(physical_rows: int, logical_rows: int):
    import torch

    layers = torch.empty(
        (NUM_LAYERS, 1, logical_rows, HIDDEN_SIZE), dtype=torch.float16
    )
    norm_inputs = torch.empty_like(layers)
    norm_outputs = torch.empty_like(layers)
    post_norm_inputs = torch.empty_like(layers)
    post_norm_outputs = torch.empty_like(layers)
    gdn_width = HIDDEN_SIZE // 8
    gdn_norm_core0_inputs = torch.zeros(
        (NUM_LAYERS, 1, logical_rows, gdn_width), dtype=torch.float16
    )
    gdn_norm_core0_outputs = torch.zeros_like(gdn_norm_core0_inputs)
    gdn_indices = tuple(index for index in range(NUM_LAYERS) if index % 4 != 3)
    names = set(torch.rpu.list_debug_tensors())
    expected = (
        {f"L{index}_layer_output" for index in range(NUM_LAYERS)}
        | {f"L{index}_norm_input" for index in range(NUM_LAYERS)}
        | {f"L{index}_norm_output" for index in range(NUM_LAYERS)}
        | {f"L{index}_norm_post_{suffix}"
           for index in range(NUM_LAYERS) for suffix in ("input", "output")}
        | {f"L{index}_norm_gdn_{suffix}"
           for index in gdn_indices for suffix in ("input", "output")}
        | {"L23_decoder_output", "L23_final_norm_output"}
    )
    missing = sorted(expected - names)
    if missing:
        raise RuntimeError("language debug export is missing: " + ", ".join(missing))
    for index in range(NUM_LAYERS):
        value = torch.rpu.get_debug_tensor(f"L{index}_layer_output").cpu()
        if tuple(value.shape) != (1, physical_rows, HIDDEN_SIZE):
            raise RuntimeError(f"debug L{index} has shape {tuple(value.shape)}")
        layers[index].copy_(value[:, :logical_rows])
        for suffix, stage in (("input", norm_inputs), ("output", norm_outputs)):
            norm = torch.rpu.get_debug_tensor(
                f"L{index}_norm_{suffix}"
            ).cpu()
            if tuple(norm.shape) != (1, physical_rows, HIDDEN_SIZE):
                raise RuntimeError(
                    f"debug L{index} norm {suffix} has shape {tuple(norm.shape)}"
                )
            stage[index].copy_(norm[:, :logical_rows])
        for suffix, stage in (
            ("input", post_norm_inputs), ("output", post_norm_outputs)
        ):
            norm = torch.rpu.get_debug_tensor(
                f"L{index}_norm_post_{suffix}"
            ).cpu()
            if tuple(norm.shape) != (1, physical_rows, HIDDEN_SIZE):
                raise RuntimeError(
                    f"debug L{index} post norm {suffix} has shape {tuple(norm.shape)}"
                )
            stage[index].copy_(norm[:, :logical_rows])
        if index in gdn_indices:
            for suffix, stage in (
                ("input", gdn_norm_core0_inputs),
                ("output", gdn_norm_core0_outputs),
            ):
                norm = torch.rpu.get_debug_tensor(
                    f"L{index}_norm_gdn_{suffix}"
                ).cpu()
                if tuple(norm.shape) != (1, physical_rows, gdn_width):
                    raise RuntimeError(
                        f"debug L{index} GDN core-0 norm {suffix} "
                        f"has shape {tuple(norm.shape)}"
                    )
                stage[index].copy_(norm[:, :logical_rows])
    decoder = torch.rpu.get_debug_tensor("L23_decoder_output").cpu().clone()
    final = torch.rpu.get_debug_tensor("L23_final_norm_output").cpu().clone()
    if tuple(decoder.shape) != (1, physical_rows, HIDDEN_SIZE):
        raise RuntimeError(
            f"debug L23 decoder output has shape {tuple(decoder.shape)}"
        )
    if tuple(final.shape) != (1, physical_rows, HIDDEN_SIZE):
        raise RuntimeError(f"debug final output has shape {tuple(final.shape)}")
    return {
        "layers": layers,
        "norm_inputs": norm_inputs,
        "norm_outputs": norm_outputs,
        "post_norm_inputs": post_norm_inputs,
        "post_norm_outputs": post_norm_outputs,
        "gdn_norm_core0_inputs": gdn_norm_core0_inputs,
        "gdn_norm_core0_outputs": gdn_norm_core0_outputs,
        "last_decoder_output": decoder[:, :logical_rows].contiguous(),
        "final": final[:, :logical_rows].contiguous(),
    }


def compare_case(anchor, production, debug) -> dict:
    layer_metrics = [
        metrics(debug["layers"][index], anchor["layers"][index])
        for index in range(NUM_LAYERS)
    ]
    result = {
        "production_prefill": [metrics(value, anchor["final"]) for value in production["prefill"]],
        "production_decode": [metrics(value, anchor["decode_final"]) for value in production["decode"]],
        "debug_final": metrics(debug["final"], anchor["final"]),
        "debug_result_final": metrics(debug["result_final"], anchor["final"]),
        "debug_last_decoder_output": metrics(
            debug["last_decoder_output"], anchor["last_decoder_output"]
        ),
        "debug_layers": layer_metrics,
        "first_failing_layer": next(
            (index for index, value in enumerate(layer_metrics) if not value["passed"]),
            None,
        ),
    }
    result["passed"] = bool(
        all(value["passed"] for value in result["production_prefill"])
        and all(value["passed"] for value in result["production_decode"])
        and result["debug_final"]["passed"]
        and result["debug_result_final"]["passed"]
        and result["debug_last_decoder_output"]["passed"]
        and all(value["passed"] for value in layer_metrics)
    )
    return result


def candidate_execution_identity(args, backend, loaded_ops) -> dict:
    import torch

    required_environment = (
        "PYTHONPATH", "LD_LIBRARY_PATH", "MPLCONFIGDIR",
        "RHINO_LAUNCH_LIB_DIR", "RPU_KERNEL_LIB_PATH",
    )
    missing_environment = [
        name for name in required_environment if not os.environ.get(name)
    ]
    if missing_environment:
        raise RuntimeError(
            "candidate identity environment is incomplete: "
            + ", ".join(missing_environment)
        )
    mplconfigdir = Path(os.environ["MPLCONFIGDIR"]).expanduser().resolve()
    ensure_campaign_artifact_path(mplconfigdir)
    ld_roots = [
        Path(value).expanduser().resolve()
        for value in os.environ["LD_LIBRARY_PATH"].split(os.pathsep)
        if value
    ]
    ops_library = Path(
        loaded_ops["loader_identity"]["path"]
    ).resolve(strict=True)
    launch_root = Path(
        os.environ.get("RHINO_LAUNCH_LIB_DIR", "")
    ).expanduser().resolve(strict=True)
    if ops_library.parent not in ld_roots or launch_root not in ld_roots:
        raise RuntimeError(
            "LD_LIBRARY_PATH does not bind the loaded rpu_ops and Rhino Launch "
            f"directories: roots={ld_roots}"
        )
    launch_identity = mapped_rhino_launch_identity(launch_root)
    rhinoforge_identity = source_identity(ROOT)
    package_identity = imported_package_identity(
        backend, source_root=ROOT, rhinoforge_source=rhinoforge_identity,
    )
    environment = {}
    for key in (
        "TMPDIR", "RPU_SOURCE_OPS", "RPU_QWEN35_LANG_SOURCE_OPS",
        "RPU_KERNEL_LIB_PATH", "RPU_OPS_LIBRARY", "RPU_OPS_LIB_PATH",
        "RPU_SOURCE_OPS_LIB_PATH", "RHINO_LAUNCH_LIB_DIR",
        "PYTHONPATH", "LD_LIBRARY_PATH", "MPLCONFIGDIR",
        *REQUIRED_GRAPH_ENV,
    ):
        if key in os.environ:
            environment[key] = os.environ[key]
    return {
        "rhinoforge": rhinoforge_identity,
        "rpu_ops": source_identity(args.rpu_ops_root),
        "loaded_rpu_ops": loaded_ops,
        "loaded_rhino_launch": launch_identity,
        "imported_package": package_identity,
        "kernel_asset": kernel_asset_identity(),
        "runtime_files": runtime_files_identity(),
        "runtime_environment": environment,
        "sys_executable": str(Path(sys.executable).resolve(strict=True)),
        "identity_contract": {
            "site_packages_rejected": True,
            "pythonpath_bound_package": True,
            "ld_library_path_bound_rpu_ops": True,
            "ld_library_path_bound_rhino_launch": True,
            "mapped_rhino_launch_bound_to_directory_and_inode": True,
            "package_native_and_python_bound_to_rhinoforge_source": True,
            "mplconfigdir": str(mplconfigdir),
            "passed": True,
        },
        "torch": torch.__version__,
        "rpu_backend_path": str(Path(backend.__file__).resolve()),
        "verifier_sha256": sha256(__file__),
    }


def _prefix_slot_matches(slot, source, logical_len: int) -> bool:
    import torch

    active_ok = torch.equal(slot[:, :logical_len].cpu(), source[:, :logical_len])
    tail = slot[:, logical_len:].cpu()
    return bool(active_ok and (not tail.numel() or not torch.count_nonzero(tail)))


def _prepare_prefix_slot(slot, source, logical_len: int) -> bool:
    slot.zero_()
    slot[:, :logical_len].copy_(source[:, :logical_len])
    return _prefix_slot_matches(slot, source, logical_len)


def teardown_candidate(state) -> dict:
    import torch

    caches = {}
    errors = []
    debug_cleanup = {"passed": False}
    try:
        torch.rpu.set_debug_export(False)
        torch.rpu.clear_debug_tensors()
        debug_cleanup = {"passed": True}
    except BaseException as error:
        debug_cleanup = {"passed": False, "error": repr(error)}
        errors.append(f"debug_export: {error}")
    for name in ("prefill_debug_graph_cache", "prefill_graph_cache", "graph_cache"):
        value = getattr(state, name, None)
        if value is None:
            caches[name] = {"present": False, "passed": name == "prefill_debug_graph_cache"}
            continue
        try:
            value.clear()
            row = {
                "present": True,
                "size": int(value.size()),
                "invariant_ok": bool(value.cache_invariant_ok()),
            }
            row["passed"] = row["size"] == 0 and row["invariant_ok"]
        except BaseException as error:
            row = {"present": True, "passed": False, "error": repr(error)}
            errors.append(f"{name}: {error}")
        caches[name] = row
    finalizer = getattr(state, "handle_finalizer", None)
    try:
        if finalizer is None:
            raise RuntimeError("candidate handle has no finalizer")
        if finalizer.alive:
            finalizer()
        finalizer_passed = not finalizer.alive
    except BaseException as error:
        finalizer_passed = False
        errors.append(f"handle_finalizer: {error}")
    result = {
        "attempted": True,
        "debug_export_cleanup": debug_cleanup,
        "graph_caches": caches,
        "handle_finalizer_released": finalizer_passed,
        "errors": errors,
    }
    result["passed"] = bool(
        finalizer_passed
        and debug_cleanup["passed"]
        and not errors
        and all(row["passed"] for row in caches.values())
    )
    return result


def _validate_candidate_body(
    args, output, manifest, cases, admitted, buckets, selected, lifecycle,
):
    import torch
    import rpu_backend as backend
    from rpu_backend.adapters.qwen3_5.text import run_qwen3_5_text

    selection = native_selection_identity(backend, selected)
    loaded_ops = source_ops_runtime_identity(args.rpu_ops_root, backend)
    catalog_names = set(loaded_ops["catalog"]["kernel_names"])
    required_catalog = {
        kernel for op in selected for kernel in CATALOG_KERNELS[op]
    }
    missing_catalog = sorted(required_catalog - catalog_names)
    if missing_catalog:
        raise RuntimeError(
            "selected language source kernels are absent from the loaded catalog: "
            + ", ".join(missing_catalog)
        )

    execution_identity = candidate_execution_identity(args, backend, loaded_ops)
    write_json(output / "execution-identity.json", {
        "checkpoint": checkpoint_identity(admitted),
        "selection": selection,
        "execution_identity": execution_identity,
    })

    text_model, _top_config, cache, parameters, cache_contract = install_candidate(
        args, admitted, cases, buckets, lifecycle
    )
    if parameters != manifest["language_parameter_manifest"]:
        raise RuntimeError("candidate language parameter manifest differs from gold")
    state = text_model._rpu_qwen3_5
    decode_slot = cases["a"]["decode"][:, :1].clone().to("rpu")
    report = {
        "selection": selection,
        "catalog_required": sorted(required_catalog),
        "catalog_missing": missing_catalog,
        "cache_capacity_contract": cache_contract,
        "buckets": {},
        "hard_gates_passed": True,
        "numeric_gates_passed": True,
        "graph_gates_passed": True,
        "coverage_gates_passed": True,
        "reference_accuracy_role": "none; CPU FP32 anchor is the only numerical truth",
        "checkpoint": checkpoint_identity(admitted),
        "execution_identity": execution_identity,
    }
    decode_call_index = 0
    decode_plan = ""
    decode_kernels = Counter()
    bucket_data = {}
    for bucket in buckets:
        bucket_data[bucket] = {
            "slot": torch.zeros(
                (1, bucket, HIDDEN_SIZE), dtype=torch.float16, device="rpu"
            ),
            "signature": None,
            "retained": [],
            "graph_states": [],
            "decode_states": [],
            "input_ok": True,
        }

    schedule = (
        ("a1_build_ascending", "a", tuple(buckets), 0),
        ("b_replay_descending", "b", tuple(reversed(buckets)), 1),
        ("a2_replay_ascending", "a", tuple(buckets), 2),
    )
    report["global_prefill_schedule"] = []
    for phase, case_name, phase_buckets, expected_replays in schedule:
        for phase_index, bucket in enumerate(phase_buckets):
            data = bucket_data[bucket]
            logical_len = case_logical_length(bucket, case_name)
            print(
                f"RPU language candidate {phase} M{bucket} "
                f"logical={logical_len}", flush=True,
            )
            before_entries = {
                repr(entry.signature): _entry_dict(entry)
                for entry in state.prefill_graph_cache.snapshot()
            }
            cache.reset()
            data["input_ok"] &= _prepare_prefix_slot(
                data["slot"], cases[case_name]["prefix"], logical_len
            )
            prefill_out = run_qwen3_5_text(
                text_model, data["slot"], cache, valid_input_len=logical_len
            )
            data["input_ok"] &= _prefix_slot_matches(
                data["slot"], cases[case_name]["prefix"], logical_len
            )
            signature = state.prefill_graph_sig
            if data["signature"] is None:
                if phase != "a1_build_ascending":
                    raise RuntimeError(f"M{bucket} replay preceded its BUILD")
                data["signature"] = signature
            elif signature != data["signature"]:
                raise RuntimeError(
                    f"M{bucket} changed Graph signature during {phase}"
                )
            expected_size = (
                phase_index + 1
                if phase == "a1_build_ascending"
                else len(buckets)
            )
            graph_row = graph_state(
                state.prefill_graph_cache, signature,
                expected_size=expected_size,
                expected_replays=expected_replays,
            )
            after_entries = {
                repr(entry.signature): _entry_dict(entry)
                for entry in state.prefill_graph_cache.snapshot()
            }
            signature_key = repr(signature)
            if phase == "a1_build_ascending":
                delta_ok = bool(
                    set(after_entries) == set(before_entries) | {signature_key}
                    and all(
                        after_entries[key]["replay_count"]
                        == before_row["replay_count"]
                        and after_entries[key]["recapture_count"] == 0
                        for key, before_row in before_entries.items()
                    )
                )
            else:
                delta_ok = set(after_entries) == set(before_entries)
                for key, before_row in before_entries.items():
                    increment = 1 if key == signature_key else 0
                    after_row = after_entries.get(key, {})
                    delta_ok &= bool(
                        after_row.get("replay_count")
                        == before_row["replay_count"] + increment
                        and after_row.get("recapture_count") == 0
                    )
            graph_row.update({
                "phase": phase,
                "case": case_name,
                "bucket": bucket,
                "logical_len": logical_len,
                "only_target_changed": bool(delta_ok),
            })
            graph_row["passed"] &= bool(delta_ok)
            data["graph_states"].append(graph_row)

            decode_outputs = []
            for step_index in range(2):
                decode_input = cases[case_name]["decode"][
                    :, step_index:step_index + 1
                ]
                decode_slot.copy_(decode_input)
                decode_out = run_qwen3_5_text(text_model, decode_slot, cache)
                decode_outputs.append(decode_out)
                data["input_ok"] &= torch.equal(decode_slot.cpu(), decode_input)
                expected_position = logical_len + step_index + 1
                if int(cache.position) != expected_position:
                    raise RuntimeError(
                        f"{phase} M{bucket} decode step {step_index} cache "
                        f"position {cache.position} != {expected_position}"
                    )
                decode_entries = list(state.graph_cache.snapshot())
                if len(decode_entries) != 1:
                    raise RuntimeError(
                        "decode GraphCache must retain exactly one signature"
                    )
                decode_row = graph_state(
                    state.graph_cache, decode_entries[0].signature,
                    expected_size=1, expected_replays=decode_call_index,
                )
                decode_row.update({
                    "phase": phase,
                    "case": case_name,
                    "bucket": bucket,
                    "step": step_index,
                    "position": int(cache.position),
                })
                data["decode_states"].append(decode_row)
                decode_call_index += 1
            data["retained"].append({
                "phase": phase,
                "case": case_name,
                "logical_len": logical_len,
                "prefill": prefill_out,
                "decode": decode_outputs,
            })
            report["global_prefill_schedule"].append({
                "phase": phase,
                "case": case_name,
                "bucket": bucket,
                "logical_len": logical_len,
                "graph_state": graph_row,
            })
        write_json(output / "partial.json", report)

    # Delay all CPU copies until A1/B/A2 has completed globally. This is an
    # explicit retained-output ownership test across every cached signature.
    for bucket in buckets:
        data = bucket_data[bucket]
        production = {
            "a": {"prefill": [], "decode": []},
            "b": {"prefill": [], "decode": []},
        }
        output_contracts = []
        for retained in data["retained"]:
            logical_len = retained["logical_len"]
            prefill_cpu, prefill_contract = _cpu_output(
                retained["prefill"], (1, logical_len, HIDDEN_SIZE)
            )
            decode_values = []
            decode_contracts = []
            for value in retained["decode"]:
                cpu_value, contract = _cpu_output(
                    value, (1, 1, HIDDEN_SIZE)
                )
                decode_values.append(cpu_value)
                decode_contracts.append(contract)
            case_name = retained["case"]
            production[case_name]["prefill"].append(prefill_cpu)
            production[case_name]["decode"].append(
                torch.cat(decode_values, dim=1)
            )
            output_contracts.append({
                "phase": retained["phase"],
                "case": case_name,
                "logical_len": logical_len,
                "prefill": prefill_contract,
                "decode": decode_contracts,
            })
        data["production"] = production
        data["output_contracts"] = output_contracts
        data["retained"].clear()

    decode_entries = list(state.graph_cache.snapshot())
    decode_sig = decode_entries[0].signature
    decode_plan, decode_kernels = dump_plan(
        state.graph_cache, decode_sig, output / "decode.replay-plan.txt"
    )

    for bucket in buckets:
        data = bucket_data[bucket]
        production = data["production"]
        output_contracts = data["output_contracts"]
        prefill_plan_path = output / f"M{bucket}.prefill.replay-plan.txt"
        _prefill_plan, prefill_kernels = dump_plan(
            state.prefill_graph_cache, data["signature"], prefill_plan_path
        )

        debug_runs = []
        torch.rpu.set_debug_export(True)
        try:
            debug_cache_states = []
            for local_index, case_name in enumerate(("a", "b", "a")):
                torch.rpu.clear_debug_tensors()
                cache.reset()
                logical_len = case_logical_length(bucket, case_name)
                data["input_ok"] &= _prepare_prefix_slot(
                    data["slot"], cases[case_name]["prefix"], logical_len
                )
                debug_out = run_qwen3_5_text(
                    text_model, data["slot"], cache,
                    valid_input_len=logical_len,
                )
                data["input_ok"] &= _prefix_slot_matches(
                    data["slot"], cases[case_name]["prefix"], logical_len
                )
                debug_cpu, debug_contract = _cpu_output(
                    debug_out, (1, logical_len, HIDDEN_SIZE)
                )
                tensors = debug_layers(bucket, logical_len)
                tensors["result_final"] = debug_cpu
                tensors["output_contract"] = debug_contract
                tensors["case"] = case_name
                debug_runs.append(tensors)
                debug_sig = state.prefill_debug_graph_sig
                debug_state = graph_state(
                    state.prefill_debug_graph_cache, debug_sig,
                    expected_size=1, expected_replays=local_index,
                )
                fence_state = debug_graph_fence_contract(
                    data["graph_states"][local_index], debug_state
                )
                debug_state["debug_fence_contract"] = fence_state
                debug_state["passed"] &= fence_state["passed"]
                debug_cache_states.append(debug_state)
            debug_plan_path = output / f"M{bucket}.debug-prefill.replay-plan.txt"
            debug_plan, debug_kernels = dump_plan(
                state.prefill_debug_graph_cache, debug_sig, debug_plan_path
            )
            debug_plan_contract = debug_fence_plan_contract(
                _prefill_plan, debug_plan
            )
        finally:
            torch.rpu.set_debug_export(False)
            torch.rpu.clear_debug_tensors()

        debug_a_first, debug_b, debug_a_second = debug_runs
        debug_layer_bit_exact = [
            bool(torch.equal(
                debug_a_first["layers"][index],
                debug_a_second["layers"][index],
            ))
            for index in range(NUM_LAYERS)
        ]
        debug_norm_bit_exact = {
            name: [
                bool(torch.equal(
                    debug_a_first[name][index],
                    debug_a_second[name][index],
                ))
                for index in range(NUM_LAYERS)
            ]
            for name in (
                "norm_inputs", "norm_outputs", "post_norm_inputs",
                "post_norm_outputs", "gdn_norm_core0_inputs",
                "gdn_norm_core0_outputs",
            )
        }
        debug_aux_bit_exact = {
            name: bool(torch.equal(debug_a_first[name], debug_a_second[name]))
            for name in ("last_decoder_output", "final", "result_final")
        }
        debug_exact_repeat = bool(
            all(debug_layer_bit_exact)
            and all(all(rows) for rows in debug_norm_bit_exact.values())
            and all(debug_aux_bit_exact.values())
        )

        comparisons = {}
        debug_a2_comparison = None
        debug_first = {"a": debug_a_first, "b": debug_b}
        for case_name in ("a", "b"):
            anchor = torch.load(
                args.gold / f"anchor-M{bucket}-{case_name}.pt",
                map_location="cpu", weights_only=True,
            )
            comparisons[case_name] = compare_case(
                anchor, production[case_name], debug_first[case_name]
            )
            if case_name == "a":
                debug_a2_comparison = compare_case(
                    anchor, production[case_name], debug_a_second
                )
            del anchor
        if debug_a2_comparison is None:
            raise RuntimeError("debug A2 CPU FP32 comparison was not computed")
        debug_a2_passed = bool(debug_a2_comparison["passed"])

        exact_repeat = bool(
            torch.equal(
                production["a"]["prefill"][0],
                production["a"]["prefill"][1],
            )
            and torch.equal(
                production["a"]["decode"][0],
                production["a"]["decode"][1],
            )
        )
        distinct = bool(
            not torch.equal(
                production["a"]["prefill"][0],
                production["b"]["prefill"][0],
            )
            and not torch.equal(
                production["a"]["decode"][0],
                production["b"]["decode"][0],
            )
        )
        debug_matches_production = bool(
            torch.equal(
                debug_a_first["result_final"],
                production["a"]["prefill"][0],
            )
            and torch.equal(
                debug_b["result_final"], production["b"]["prefill"][0]
            )
            and torch.equal(
                debug_a_second["result_final"],
                production["a"]["prefill"][1],
            )
        )
        hard = bool(
            data["input_ok"] and exact_repeat and distinct
            and debug_exact_repeat and debug_matches_production
            and debug_a2_passed
            and all(row["prefill"]["passed"] for row in output_contracts)
            and all(
                contract["passed"]
                for row in output_contracts for contract in row["decode"]
            )
            and all(run["output_contract"]["passed"] for run in debug_runs)
        )
        numeric = bool(
            all(value["passed"] for value in comparisons.values())
            and debug_a2_passed
        )
        graph_ok = bool(debug_plan_contract["passed"] and all(
            value["passed"] for value in (
                data["graph_states"] + data["decode_states"]
                + debug_cache_states
            )
        ))
        coverage = source_coverage(
            selected, bucket, prefill_kernels, decode_kernels
        )
        debug_labels = ("a_first", "b", "a_second")
        bucket_report = {
            "logical_lengths": {
                case: case_logical_length(bucket, case)
                for case in ("a", "b")
            },
            "physical_bucket": bucket,
            "hard_gates_passed": hard,
            "numeric_gates_passed": numeric,
            "graph_gates_passed": graph_ok,
            "coverage_gates_passed": bool(coverage["passed"]),
            "input_immutable_and_padding_zero": bool(data["input_ok"]),
            "rpu_outputs_retained_until_global_a1_b_a2_complete": True,
            "exact_a_b_a_repeatability": exact_repeat,
            "a_b_outputs_distinct": distinct,
            "debug_exact_a_b_a_repeatability": debug_exact_repeat,
            "debug_layer_bit_exact": debug_layer_bit_exact,
            "debug_norm_bit_exact": debug_norm_bit_exact,
            "debug_aux_bit_exact": debug_aux_bit_exact,
            "debug_matches_production": debug_matches_production,
            "debug_a2_cpu_fp32": debug_a2_comparison,
            "output_contracts": output_contracts,
            "comparisons": comparisons,
            "prefill_graph_states": data["graph_states"],
            "decode_graph_states": data["decode_states"],
            "debug_graph_states": debug_cache_states,
            "source_coverage": coverage,
            "debug_tensor_sha256": {
                label: {
                    name: tensor_hash(run[name])
                    for name in (
                        "layers", "norm_inputs", "norm_outputs",
                        "post_norm_inputs", "post_norm_outputs",
                        "gdn_norm_core0_inputs", "gdn_norm_core0_outputs",
                        "last_decoder_output", "final", "result_final"
                    )
                }
                for label, run in zip(debug_labels, debug_runs)
            },
            "prefill_plan": {
                "path": str(prefill_plan_path),
                "sha256": sha256(prefill_plan_path),
                "kernel_counts": dict(prefill_kernels),
            },
            "debug_prefill_plan": {
                "path": str(debug_plan_path),
                "sha256": sha256(debug_plan_path),
                "kernel_counts": dict(debug_kernels),
                "fence_contract": debug_plan_contract,
            },
        }
        report["buckets"][str(bucket)] = bucket_report
        report["hard_gates_passed"] &= hard
        report["numeric_gates_passed"] &= numeric
        report["graph_gates_passed"] &= graph_ok
        report["coverage_gates_passed"] &= bool(coverage["passed"])
        write_json(output / "partial.json", report)
        del production, debug_runs, comparisons
        gc.collect()

    decode_path = output / "decode.replay-plan.txt"
    report["decode_plan"] = {
        "path": str(decode_path),
        "sha256": sha256(decode_path),
        "kernel_counts": dict(decode_kernels),
        "bytes": len(decode_plan.encode()),
    }
    report["passed"] = all(
        report[name]
        for name in (
            "hard_gates_passed", "numeric_gates_passed",
            "graph_gates_passed", "coverage_gates_passed",
        )
    )
    return report


def validate_candidate(args, output, manifest, cases, admitted, buckets, selected):
    """Validate and always release live RPU ownership before returning."""
    lifecycle = {}
    report = None
    primary_error = None
    try:
        report = _validate_candidate_body(
            args, output, manifest, cases, admitted, buckets, selected,
            lifecycle,
        )
    except BaseException as error:
        primary_error = error

    state = lifecycle.get("state")
    if state is None:
        teardown = {
            "attempted": False,
            "passed": True,
            "reason": "candidate installation did not publish live ownership",
        }
    else:
        try:
            teardown = teardown_candidate(state)
        except BaseException as error:
            teardown = {
                "attempted": True,
                "passed": False,
                "fatal_error": repr(error),
            }
    write_json(output / "teardown.json", teardown)

    if primary_error is not None:
        if not teardown["passed"]:
            raise RuntimeError(
                "candidate validation failed and teardown also failed: "
                f"validation={primary_error!r}, teardown={teardown!r}"
            ) from primary_error
        raise primary_error.with_traceback(primary_error.__traceback__)

    report["teardown"] = teardown
    report["hard_gates_passed"] &= bool(teardown["passed"])
    report["passed"] = all(
        report[name]
        for name in (
            "hard_gates_passed", "numeric_gates_passed",
            "graph_gates_passed", "coverage_gates_passed",
        )
    )
    return report


def ensure_campaign_artifact_path(path: Path) -> None:
    root = CAMPAIGN_TMP_ROOT.resolve(strict=True)
    resolved = Path(path).expanduser().resolve()
    source_root = ROOT.resolve()
    if (
        resolved == root
        or root not in resolved.parents
        or resolved == source_root
        or source_root in resolved.parents
    ):
        raise ValueError(
            "--gold and --output must resolve to strict subdirectories of "
            f"{root} outside the source tree; got {resolved}"
        )


def validate_campaign_artifact_paths(
    command: str, output: Path, gold: Path | None,
) -> None:
    ensure_campaign_artifact_path(output)
    if gold is not None:
        ensure_campaign_artifact_path(gold)
    if command != "candidate":
        return
    if gold is None or not gold.is_dir():
        raise ValueError("candidate --gold must already exist as a directory")
    if output == gold or output in gold.parents or gold in output.parents:
        raise ValueError(
            "candidate --gold and --output must be distinct, non-nested "
            "directories"
        )


def main() -> int:
    os.umask(0o077)
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=("gold", "candidate"))
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--gold", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--buckets", default=",".join(map(str, ALL_BUCKETS)))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--rpu-ops-root", type=Path,
        default=Path(os.environ.get("RPU_OPS_SOURCE_ROOT", ROOT.parent / "rpu_ops")),
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.command == "candidate" and args.gold is None:
        parser.error("candidate requires --gold")
    try:
        buckets = parse_buckets(args.buckets)
        selected = require_canonical_selector(args.command)
        require_campaign_tmp()
        if args.command == "candidate":
            require_graph_environment()
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    for name in ("checkpoint", "gold", "output", "rpu_ops_root"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.expanduser().resolve())
    try:
        validate_campaign_artifact_paths(args.command, args.output, args.gold)
    except ValueError as error:
        parser.error(str(error))
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)

    import torch

    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(3407)
    receipt = {
        "schema": RECEIPT_SCHEMA,
        "evidence_version": EVIDENCE_VERSION,
        "command": args.command,
        "run_id": uuid.uuid4().hex,
        "pid": os.getpid(),
        "boot_id": boot_id(),
        "board_used": args.command == "candidate",
        "argv": sys.argv,
        "started_unix_ns": time.time_ns(),
        "buckets": list(buckets),
        "thresholds": THRESHOLDS,
        "source_operator_selection": {
            "RPU_SOURCE_OPS": os.environ.get("RPU_SOURCE_OPS", ""),
            "RPU_QWEN35_LANG_SOURCE_OPS": os.environ.get(
                "RPU_QWEN35_LANG_SOURCE_OPS", ""
            ),
            "expanded": list(selected),
        },
        "accuracy_truth": "independent CPU FP32; never the release reference",
    }
    started = time.monotonic()
    try:
        if args.command == "gold":
            receipt.update(make_gold(args, args.output, buckets))
        else:
            manifest, cases, admitted = check_gold(args, buckets)
            receipt["gold_sha256"] = sha256(args.gold / "gold.json")
            receipt.update(validate_candidate(
                args, args.output, manifest, cases, admitted, buckets, selected
            ))
    except BaseException as error:
        teardown_path = args.output / "teardown.json"
        if teardown_path.is_file():
            try:
                receipt["teardown"] = json.loads(
                    teardown_path.read_text(encoding="utf-8")
                )
            except (OSError, UnicodeError, json.JSONDecodeError) as teardown_error:
                receipt["teardown"] = {
                    "passed": False,
                    "receipt_error": repr(teardown_error),
                }
        receipt.update({
            "passed": False,
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
        })
        receipt["duration_seconds"] = time.monotonic() - started
        write_json(args.output / "receipt.json", receipt)
        raise
    receipt["duration_seconds"] = time.monotonic() - started
    write_json(args.output / "receipt.json", receipt)
    print(json.dumps({
        "passed": receipt.get("passed", False),
        "receipt": str(args.output / "receipt.json"),
    }, sort_keys=True), flush=True)
    return 0 if receipt.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
