"""MXINT8 W8A16 Action and vision GEMMs for the Wall Qwen3.5 H16 profile.

Activations stay FP16 in the fusion programs' SPM buffers; only the GEMM
weights are MXINT8. Weights are quantized on the device during installation:
once the FP16
Action weights are in DDR, ``qwen3_5_quantize_action_mxint8_weights`` runs the
rpu_ops weight quantizers (FP16 production tiles in, MXINT8 tiles and E8M0
scales out). No quantized weights are stored on disk.

``RPU_WALL_QWEN35_ACTION_MXINT8_VERIFY=1`` additionally compares every
device-quantized byte with the CPU reference (``rpu_backend.quant.mxint8``) at
installation; it costs several seconds of host time and is meant for
validation runs.

The language prefill GEMMs have no MXINT8 path: W8A16 lost at every bucket the
serving profile reaches once the FP16 kernels ran K128 (25-27% on the three
GEMMs at 448/512 rows) and the routing was removed. The rpu_ops programs
remain in the library for a future shape.

The vision tower + merger GEMMs (fused QKV+RoPE, up+GELU, o, down, merger
fc1+GELU, merger fc2) follow the same pattern through
``qwen3_5_quantize_vision_mxint8_weights`` inside the vision install, selected
by ``RPU_WALL_QWEN35_VISION_PRECISION`` (which also defaults to
``RPU_WALL_QWEN35_ACTION_PRECISION``). ``RPU_WALL_QWEN35_VISION_MXINT8_VERIFY=1``
compares the device bytes with the CPU reference at installation.

FP16 is the served default. rpu_ops does not compile the MXINT8 programs
unless ``-DRPU_OPS_BUILD_MXINT8=ON`` builds them (hxcc 1.1.0 miscompiles
several of them), so a requested MXINT8 profile falls back to fp16 with a
warning instead of failing. ``RPU_WALL_QWEN35_MXINT8_STRICT=1`` turns that
fallback back into an error, so a validation run cannot silently record FP16
numbers under an MXINT8 label.
"""
from __future__ import annotations

import os
import warnings

import torch

from rpu_backend.quant import mxint8 as mx

PRECISIONS = ("fp16", "mxint8")
ACTION_PRECISIONS = PRECISIONS
VISION_PRECISIONS = ("fp16", "mxint8", "fp8_w8a8")
LANG_PRECISIONS = ("fp16", "fp8_w8a8")
PRECISION_ENV = "RPU_WALL_QWEN35_ACTION_PRECISION"
LANG_PRECISION_ENV = "RPU_WALL_QWEN35_LANG_PRECISION"
VERIFY_ENV = "RPU_WALL_QWEN35_ACTION_MXINT8_VERIFY"
STRICT_ENV = "RPU_WALL_QWEN35_MXINT8_STRICT"
ACTION_SPM_W_ENV = "RPU_WALL_QWEN35_ACTION_SPM_W"
ACTION_SPM_W_IDENTITY_BYTES = 3 * (256 + 8) * 1024   # 811,008 B (gate+up+down)
ACTION_SPM_W_FULL_BYTES = 8 * (256 + 8) * 1024       # 2,162,688 B (+qkvg+o)
ACTION_SPM_W_CEILING_BYTES = 6 * 1024 * 1024         # 6 MiB native staging ceiling
SUPPORTED_PROFILES = ("ces-v1010-h16", "yicheng-v1116-h16")

_LAYERS = 24
_FULL_LAYERS = (3, 7, 11, 15, 19, 23)
_NUM_Q_HEADS = 8
_NUM_KV_HEADS = 2
_HEAD_DIM = 256
_KV_REPEAT = 8 // _NUM_KV_HEADS
# Order of the per-layer tensors returned by the native quantizer.
DEVICE_KEYS = ("gate", "gate_scale", "up", "up_scale", "down", "down_scale",
               "o", "o_scale", "qkvg", "qkvg_scale")


def _mxint8_programs_available(kind: str) -> bool:
    """Whether the loaded extension and rpu_ops expose the MXINT8 programs."""
    import rpu_backend

    probe = getattr(getattr(rpu_backend, "_cpp_ext", None),
                    f"_source_{kind}_mxint8_available", None)
    return callable(probe) and bool(probe())


def _fp8_w8a8_programs_available(kind: str) -> bool:
    """Whether the loaded extension and rpu_ops expose the FP8 W8A8 programs."""
    import rpu_backend

    probe = getattr(getattr(rpu_backend, "_cpp_ext", None),
                    f"_source_{kind}_fp8_w8a8_available", None)
    return callable(probe) and bool(probe())


def _fall_back_fp8_to_fp16(kind: str) -> str:
    """fp16 fallback when FP8 W8A8 kernels are missing; strict mode raises."""
    message = (
        f"Wall {kind} FP8 W8A8 was requested but rpu_ops carries no FP8 W8A8 "
        "programs. Falling back to fp16; "
        f"set {STRICT_ENV}=1 to fail instead.")
    if os.environ.get(STRICT_ENV, "0") == "1":
        raise RuntimeError(message)
    warnings.warn(message, RuntimeWarning, stacklevel=3)
    return "fp16"


def _fall_back_to_fp16(kind: str) -> str:
    """fp16, after saying why; strict mode keeps the hard failure."""
    message = (
        f"Wall {kind} MXINT8 was requested but rpu_ops carries no MXINT8 "
        "programs (they are not compiled by default; see RPU_OPS_BUILD_MXINT8). "
        f"Falling back to fp16; set {STRICT_ENV}=1 to fail instead.")
    if os.environ.get(STRICT_ENV, "0") == "1":
        raise RuntimeError(message)
    warnings.warn(message, RuntimeWarning, stacklevel=3)
    return "fp16"


def resolve_precision(value: str | None = None) -> str:
    """Explicit argument, else ``RPU_WALL_QWEN35_ACTION_PRECISION``, else fp16."""
    if value is None:
        value = os.environ.get(PRECISION_ENV, "") or "fp16"
    if value not in PRECISIONS:
        raise ValueError(f"Wall Action precision must be one of {PRECISIONS}, got {value!r}")
    if value == "mxint8" and not _mxint8_programs_available("action"):
        return _fall_back_to_fp16("Action")
    return value


def verify_requested() -> bool:
    value = os.environ.get(VERIFY_ENV, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{VERIFY_ENV} accepts only 0 or 1")
    return value == "1"


def action_w_spm_bytes(layers) -> int:
    """Per-core SPM bytes needed to stage the given MXINT8 Action layers."""
    total = 0
    for idx in layers:
        total += ACTION_SPM_W_FULL_BYTES if idx in _FULL_LAYERS else ACTION_SPM_W_IDENTITY_BYTES
    return total


def resolve_action_w_spm_layers(value: str | None = None) -> tuple[int, ...]:
    """Parse ``RPU_WALL_QWEN35_ACTION_SPM_W`` into sorted unique layer indices.

    - Unset / ``""`` / ``"0"``: disabled (``()``), deny-by-default.
    - ``"1"``: safe co-resident default ``(0,)`` (1 identity layer = 811,008 B,
      fits alongside Vision + Language Prefill M464/M448 with >112 KiB headroom).
    - Comma-separated layer indices (e.g. ``"0,1,2,4,5"`` or ``"0,1,2,3,4"``):
      validated in ``0..23`` and capped by the 6 MiB native staging ceiling.
    """
    raw = os.environ.get(ACTION_SPM_W_ENV, "0") if value is None else value
    raw = raw.strip()
    if raw in ("", "0"):
        return ()
    if raw == "1":
        return (0,)
    parts = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if not parts:
        raise ValueError(f"{ACTION_SPM_W_ENV} must be 0, 1, or comma-separated layer indices")
    layers: list[int] = []
    for tok in parts:
        if not tok.isdigit():
            raise ValueError(f"{ACTION_SPM_W_ENV} invalid layer index: {tok!r}")
        idx = int(tok)
        if idx < 0 or idx >= _LAYERS:
            raise ValueError(f"{ACTION_SPM_W_ENV} layer index out of range 0..{_LAYERS - 1}: {idx}")
        layers.append(idx)
    out = tuple(sorted(set(layers)))
    if action_w_spm_bytes(out) > ACTION_SPM_W_CEILING_BYTES:
        raise ValueError(
            f"{ACTION_SPM_W_ENV}={raw!r} requires {action_w_spm_bytes(out)} B/core, "
            f"exceeding the {ACTION_SPM_W_CEILING_BYTES} B staging ceiling"
        )
    return out


def sources_from_expert(expert) -> list[dict[str, torch.Tensor]]:
    """Logical FP16 GEMM operands per layer of a loaded, not yet installed shell."""
    from rpu_backend.adapters.qwen3_5.text import split_q_gate

    layers = list(expert.layers)
    if len(layers) != _LAYERS:
        raise ValueError("Wall Action MXINT8 expects 24 Action layers")
    out = []
    for index, layer in enumerate(layers):
        def half(tensor):
            return tensor.detach().to("cpu", torch.float16).contiguous().clone()

        entry = {"gate": half(layer.mlp.gate_proj.weight), "up": half(layer.mlp.up_proj.weight),
                 "down": half(layer.mlp.down_proj.weight)}
        if index in _FULL_LAYERS:
            attention = layer.self_attn
            query, gate = split_q_gate(attention.q_proj.weight, _NUM_Q_HEADS, _HEAD_DIM)
            entry.update(q=half(query), k=half(attention.k_proj.weight),
                         v=half(attention.v_proj.weight), g=half(gate),
                         o=half(attention.o_proj.weight))
        out.append(entry)
    return out


def expected_device_bytes(entry: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """CPU reference of one layer's device tensors (flat uint8, DEVICE_KEYS)."""
    from rpu_backend.adapters.qwen3_5.text import _replicate_kv_heads

    def col(weight):
        q, e8m0 = mx.quantize_rows(weight)
        return mx.col_tiles(q).reshape(-1), mx.col_scales(e8m0).reshape(-1)

    def row(weight):
        q, e8m0 = mx.quantize_rows(weight)
        return mx.row_tiles(q).reshape(-1), mx.row_scales(e8m0).reshape(-1)

    out = {}
    out["gate"], out["gate_scale"] = col(entry["gate"])
    out["up"], out["up_scale"] = col(entry["up"])
    out["down"], out["down_scale"] = row(entry["down"])
    if "q" in entry:
        # Quantization is per row, so replicating KV heads commutes with it.
        planes = [col(entry["q"]),
                  col(_replicate_kv_heads(entry["k"], _NUM_KV_HEADS, _HEAD_DIM, _KV_REPEAT)),
                  col(_replicate_kv_heads(entry["v"], _NUM_KV_HEADS, _HEAD_DIM, _KV_REPEAT)),
                  col(entry["g"])]
        out["qkvg"] = torch.cat([tiles for tiles, _ in planes])
        out["qkvg_scale"] = torch.cat([scales for _, scales in planes])
        out["o"], out["o_scale"] = row(entry["o"])
    return out


def verify_device_weights(sources: list[dict[str, torch.Tensor]],
                          device: list[torch.Tensor]) -> None:
    """Require the device-quantized bytes to equal the CPU reference."""
    if len(device) != len(DEVICE_KEYS) * len(sources):
        raise RuntimeError("unexpected MXINT8 device weight list")
    for index, entry in enumerate(sources):
        expected = expected_device_bytes(entry)
        for slot, key in enumerate(DEVICE_KEYS):
            got = device[index * len(DEVICE_KEYS) + slot]
            want = expected.get(key)
            if want is None:
                if got.numel():
                    raise RuntimeError(f"layer {index} {key}: unexpected MXINT8 weight")
                continue
            got = got.to("cpu").reshape(-1)
            if got.shape != want.shape or not torch.equal(got, want):
                bad = int((got != want).sum()) if got.shape == want.shape else -1
                raise RuntimeError(
                    f"layer {index} {key}: device MXINT8 bytes differ from the CPU "
                    f"reference ({bad} of {want.numel()} bytes)")


# ── Vision tower + merger GEMMs ─────────────────────────────────────────────
VISION_PRECISION_ENV = "RPU_WALL_QWEN35_VISION_PRECISION"
VISION_VERIFY_ENV = "RPU_WALL_QWEN35_VISION_MXINT8_VERIFY"
VISION_SUPPORTED_PROFILES = ("ces-v1010-h16", "yicheng-v1116-h16")
# Per-layer tensors of the native vision quantizer, then the four merger
# tensors appended once after the layer loop.
VISION_DEVICE_KEYS = ("qkv", "qkv_scale", "up", "up_scale",
                      "o", "o_scale", "down", "down_scale")
MERGER_DEVICE_KEYS = ("fc1", "fc1_scale", "fc2", "fc2_scale")


def resolve_vision_precision(value: str | None = None) -> str:
    """Explicit argument, else ``RPU_WALL_QWEN35_VISION_PRECISION``, else fp16.

    Decoupled from ``RPU_WALL_QWEN35_ACTION_PRECISION`` so Action-only MXINT8
    W8A16 does not silently switch the vision tower."""
    if value is None:
        value = os.environ.get(VISION_PRECISION_ENV, "") or "fp16"
    if value not in VISION_PRECISIONS:
        raise ValueError(
            f"Wall vision precision must be one of {VISION_PRECISIONS}, got {value!r}")
    if value == "mxint8" and not _mxint8_programs_available("vision"):
        return _fall_back_to_fp16("vision tower")
    if value == "fp8_w8a8" and not _fp8_w8a8_programs_available("vision"):
        return _fall_back_fp8_to_fp16("vision tower")
    return value


def resolve_lang_precision(value: str | None = None) -> str:
    """Explicit argument, else ``RPU_WALL_QWEN35_LANG_PRECISION``, else fp16."""
    if value is None:
        value = os.environ.get(LANG_PRECISION_ENV, "") or "fp16"
    if value not in LANG_PRECISIONS:
        raise ValueError(
            f"Wall language precision must be one of {LANG_PRECISIONS}, got {value!r}")
    if value == "fp8_w8a8" and not _fp8_w8a8_programs_available("lang"):
        return _fall_back_fp8_to_fp16("language prefill")
    return value


def vision_verify_requested() -> bool:
    value = os.environ.get(VISION_VERIFY_ENV, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{VISION_VERIFY_ENV} accepts only 0 or 1")
    return value == "1"


def _vision_qkv_full(snapshot: dict) -> torch.Tensor:
    """Logical [3072, 1024] matrix of the concatenated source Q/K/V weight.

    The production column lattice concatenates the per-projection tiles along
    the N-block axis, so each core's 384 rows hold its Q128, K128 then V128
    slice (the same interleave as the per-core [8, 384] QKV bias)."""
    q, k, v = snapshot["q"], snapshot["k"], snapshot["v"]
    return (torch.stack([q.view(8, 128, 1024), k.view(8, 128, 1024),
                         v.view(8, 128, 1024)], dim=1)
            .reshape(3072, 1024))


def expected_vision_device_bytes(snapshot: dict) -> dict[str, torch.Tensor]:
    """CPU reference of one layer's device tensors (flat uint8, VISION_DEVICE_KEYS).

    ``snapshot`` holds the layer's pre-swizzle logical FP16 weights: q/k/v
    [1024, 1024], up [4096, 1024], o [1024, 1024] and down [1024, 4096]."""
    def col(weight, stride):
        q, e8m0 = mx.quantize_rows(weight)
        return (mx.col_tiles(q).reshape(-1),
                mx.col_scales_strided(e8m0, stride).reshape(-1))

    def row(weight, stride):
        q, e8m0 = mx.quantize_rows(weight)
        return (mx.row_tiles(q).reshape(-1),
                mx.row_scales_strided(e8m0, stride).reshape(-1))

    out = {}
    out["qkv"], out["qkv_scale"] = col(_vision_qkv_full(snapshot), 32)
    out["up"], out["up_scale"] = col(snapshot["up"], 32)
    out["o"], out["o_scale"] = row(snapshot["o"], 16)
    out["down"], out["down_scale"] = row(snapshot["down"], 32)
    return out


def expected_merger_device_bytes(snapshot: dict) -> dict[str, torch.Tensor]:
    """CPU reference of the merger device tensors (flat uint8, MERGER_DEVICE_KEYS).

    ``snapshot`` holds the pre-swizzle logical FP16 merger weights: fc1
    [4096, 4096] and fc2 [2048, 4096]."""
    def col(weight, stride):
        q, e8m0 = mx.quantize_rows(weight)
        return (mx.col_tiles(q).reshape(-1),
                mx.col_scales_strided(e8m0, stride).reshape(-1))

    def row(weight, stride):
        q, e8m0 = mx.quantize_rows(weight)
        return (mx.row_tiles(q).reshape(-1),
                mx.row_scales_strided(e8m0, stride).reshape(-1))

    out = {}
    out["fc1"], out["fc1_scale"] = col(snapshot["fc1"], 128)
    out["fc2"], out["fc2_scale"] = row(snapshot["fc2"], 32)
    return out


def verify_vision_device_weights(snapshots, merger_snapshot,
                                 device: list[torch.Tensor]) -> None:
    """Require the device-quantized vision bytes to equal the CPU reference.

    ``snapshots`` are the per-layer pre-swizzle weight dicts captured while
    building the vision source tensors; expected tensors are materialized one
    layer at a time."""
    if len(device) != len(VISION_DEVICE_KEYS) * len(snapshots) + len(MERGER_DEVICE_KEYS):
        raise RuntimeError("unexpected vision MXINT8 device weight list")
    for index, snapshot in enumerate(snapshots):
        expected = expected_vision_device_bytes(snapshot)
        for slot, key in enumerate(VISION_DEVICE_KEYS):
            got = device[index * len(VISION_DEVICE_KEYS) + slot]
            want = expected[key]
            got = got.to("cpu").reshape(-1)
            if got.shape != want.shape or not torch.equal(got, want):
                bad = int((got != want).sum()) if got.shape == want.shape else -1
                raise RuntimeError(
                    f"vision layer {index} {key}: device MXINT8 bytes differ from "
                    f"the CPU reference ({bad} of {want.numel()} bytes)")
    base = len(VISION_DEVICE_KEYS) * len(snapshots)
    expected = expected_merger_device_bytes(merger_snapshot)
    for slot, key in enumerate(MERGER_DEVICE_KEYS):
        got = device[base + slot].to("cpu").reshape(-1)
        want = expected[key]
        if got.shape != want.shape or not torch.equal(got, want):
            bad = int((got != want).sum()) if got.shape == want.shape else -1
            raise RuntimeError(
                f"vision merger {key}: device MXINT8 bytes differ from the CPU "
                f"reference ({bad} of {want.numel()} bytes)")
