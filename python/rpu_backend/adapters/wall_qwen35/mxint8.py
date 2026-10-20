"""MXINT8 W8A16 Action and language prefill GEMMs for the Wall Qwen3.5 H16 profile.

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

The language prefill GEMMs (qkv / qkv_zba / gateup / o / down) follow the same
pattern through ``qwen3_5_quantize_lang_mxint8_weights`` inside the base text
install, selected by ``RPU_WALL_QWEN35_LANG_PRECISION`` (which defaults to
``RPU_WALL_QWEN35_ACTION_PRECISION``, so one environment turns everything on).
``RPU_WALL_QWEN35_LANG_MXINT8_VERIFY=1`` compares the device bytes with the
CPU reference at installation.

The vision tower + merger GEMMs (fused QKV+RoPE, up+GELU, o, down, merger
fc1+GELU, merger fc2) follow the same pattern through
``qwen3_5_quantize_vision_mxint8_weights`` inside the vision install, selected
by ``RPU_WALL_QWEN35_VISION_PRECISION`` (which also defaults to
``RPU_WALL_QWEN35_ACTION_PRECISION``). ``RPU_WALL_QWEN35_VISION_MXINT8_VERIFY=1``
compares the device bytes with the CPU reference at installation.
"""
from __future__ import annotations

import os

import torch

from rpu_backend.quant import mxint8 as mx

PRECISIONS = ("fp16", "mxint8")
PRECISION_ENV = "RPU_WALL_QWEN35_ACTION_PRECISION"
VERIFY_ENV = "RPU_WALL_QWEN35_ACTION_MXINT8_VERIFY"
SUPPORTED_PROFILES = ("ces-v1010-h16",)
LANG_PRECISION_ENV = "RPU_WALL_QWEN35_LANG_PRECISION"
LANG_VERIFY_ENV = "RPU_WALL_QWEN35_LANG_MXINT8_VERIFY"
LANG_SUPPORTED_PROFILES = ("ces-v1010-h16",)

_LAYERS = 24
_FULL_LAYERS = (3, 7, 11, 15, 19, 23)
_NUM_Q_HEADS = 8
_NUM_KV_HEADS = 2
_HEAD_DIM = 256
_KV_REPEAT = 8 // _NUM_KV_HEADS
# Order of the per-layer tensors returned by the native quantizer.
DEVICE_KEYS = ("gate", "gate_scale", "up", "up_scale", "down", "down_scale",
               "o", "o_scale", "qkvg", "qkvg_scale")


def resolve_precision(value: str | None = None) -> str:
    """Explicit argument, else ``RPU_WALL_QWEN35_ACTION_PRECISION``, else fp16."""
    if value is None:
        value = os.environ.get(PRECISION_ENV, "") or "fp16"
    if value not in PRECISIONS:
        raise ValueError(f"Wall Action precision must be one of {PRECISIONS}, got {value!r}")
    return value


def verify_requested() -> bool:
    value = os.environ.get(VERIFY_ENV, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{VERIFY_ENV} accepts only 0 or 1")
    return value == "1"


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


# ── Language prefill GEMMs ────────────────────────────────────────────────
# Order of the per-layer tensors returned by the native lang quantizer.
LANG_DEVICE_KEYS = ("qkv", "qkv_scale", "qkv_zba", "qkv_zba_scale",
                    "gateup", "gateup_scale", "down", "down_scale",
                    "o", "o_scale")


def resolve_lang_precision(value: str | None = None) -> str:
    """Explicit argument, else ``RPU_WALL_QWEN35_LANG_PRECISION``, else the
    Action precision environment, else fp16 (one env turns everything on)."""
    if value is None:
        value = (os.environ.get(LANG_PRECISION_ENV, "")
                 or os.environ.get(PRECISION_ENV, "") or "fp16")
    if value not in PRECISIONS:
        raise ValueError(f"Wall language precision must be one of {PRECISIONS}, got {value!r}")
    return value


def lang_verify_requested() -> bool:
    value = os.environ.get(LANG_VERIFY_ENV, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{LANG_VERIFY_ENV} accepts only 0 or 1")
    return value == "1"


def expected_lang_device_bytes(snapshot: dict) -> dict[str, torch.Tensor]:
    """CPU reference of one layer's device tensors (flat uint8, LANG_DEVICE_KEYS).

    ``snapshot`` holds the layer's pre-conversion FP16 weights: the assembled
    packed qkv (or GDN qkv_zba) and gateup plus the raw o/down projections.
    They must be captured before the adapter's in-place swizzle."""
    def col(weight):
        q, e8m0 = mx.quantize_rows(weight)
        return (mx.col_tiles(q).reshape(-1),
                mx.col_scales_strided(e8m0, 64).reshape(-1))

    def row(weight, stride):
        q, e8m0 = mx.quantize_rows(weight)
        return (mx.row_tiles(q).reshape(-1),
                mx.row_scales_strided(e8m0, stride).reshape(-1))

    out = {}
    if snapshot.get("qkv") is not None:
        out["qkv"], out["qkv_scale"] = col(snapshot["qkv"])
    if snapshot.get("qkv_zba") is not None:
        out["qkv_zba"], out["qkv_zba_scale"] = col(snapshot["qkv_zba"])
    out["gateup"], out["gateup_scale"] = col(snapshot["gateup"])
    out["down"], out["down_scale"] = row(snapshot["down"], 64)
    if snapshot.get("o") is not None:
        out["o"], out["o_scale"] = row(snapshot["o"], 16)
    return out


def verify_lang_device_weights(snapshots, device: list[torch.Tensor]) -> None:
    """Require the device-quantized lang bytes to equal the CPU reference.

    ``snapshots`` are the per-layer pre-conversion weight references captured
    while building the source tensors; expected tensors are materialized one
    layer at a time."""
    if len(device) != len(LANG_DEVICE_KEYS) * len(snapshots):
        raise RuntimeError("unexpected language MXINT8 device weight list")
    for index, snapshot in enumerate(snapshots):
        expected = expected_lang_device_bytes(snapshot)
        for slot, key in enumerate(LANG_DEVICE_KEYS):
            got = device[index * len(LANG_DEVICE_KEYS) + slot]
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
VISION_SUPPORTED_PROFILES = ("ces-v1010-h16",)
# Per-layer tensors of the native vision quantizer, then the four merger
# tensors appended once after the layer loop.
VISION_DEVICE_KEYS = ("qkv", "qkv_scale", "up", "up_scale",
                      "o", "o_scale", "down", "down_scale")
MERGER_DEVICE_KEYS = ("fc1", "fc1_scale", "fc2", "fc2_scale")


def resolve_vision_precision(value: str | None = None) -> str:
    """Explicit argument, else ``RPU_WALL_QWEN35_VISION_PRECISION``, else the
    Action precision environment, else fp16 (one env turns everything on)."""
    if value is None:
        value = (os.environ.get(VISION_PRECISION_ENV, "")
                 or os.environ.get(PRECISION_ENV, "") or "fp16")
    if value not in PRECISIONS:
        raise ValueError(f"Wall vision precision must be one of {PRECISIONS}, got {value!r}")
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
