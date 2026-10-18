"""MXINT8 W8A16 Action GEMMs for the exact Wall Qwen3.5 H16 profile.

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
"""
from __future__ import annotations

import os

import torch

from rpu_backend.quant import mxint8 as mx

PRECISIONS = ("fp16", "mxint8")
PRECISION_ENV = "RPU_WALL_QWEN35_ACTION_PRECISION"
VERIFY_ENV = "RPU_WALL_QWEN35_ACTION_MXINT8_VERIFY"
SUPPORTED_PROFILES = ("ces-v1010-h16",)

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
