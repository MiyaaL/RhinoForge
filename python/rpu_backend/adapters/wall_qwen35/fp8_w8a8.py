"""Per-Token x Per-Channel FP8 E4M3FN W8A8 (RPU_C3 route) for Wall Qwen3.5.

Supports both Vision Tower + Merger (``RPU_WALL_QWEN35_VISION_PRECISION=fp8_w8a8``)
and Language Prefill (``RPU_WALL_QWEN35_LANG_PRECISION=fp8_w8a8``).
Weights are quantized on-device during installation from the already-swizzled
FP16 DDR tensors; optional ``*_FP8_VERIFY=1`` flags verify every quantized byte
and scale byte against ``rpu_backend.quant.fp8_w8a8``.
"""
from __future__ import annotations

import os
import torch

from rpu_backend.quant import fp8_w8a8 as fp8

VISION_VERIFY_ENV = "RPU_WALL_QWEN35_VISION_FP8_VERIFY"
LANG_VERIFY_ENV = "RPU_WALL_QWEN35_LANG_FP8_VERIFY"

VISION_DEVICE_KEYS = ("qkv", "qkv_scale", "up", "up_scale",
                      "o", "o_scale", "down", "down_scale")
MERGER_DEVICE_KEYS = ("fc1", "fc1_scale", "fc2", "fc2_scale")
LANG_DEVICE_KEYS = ("qkv_or_zba", "qkv_or_zba_scale", "o", "o_scale",
                    "gateup", "gateup_scale", "down", "down_scale")


def vision_verify_requested() -> bool:
    value = os.environ.get(VISION_VERIFY_ENV, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{VISION_VERIFY_ENV} accepts only 0 or 1")
    return value == "1"


def lang_verify_requested() -> bool:
    value = os.environ.get(LANG_VERIFY_ENV, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{LANG_VERIFY_ENV} accepts only 0 or 1")
    return value == "1"


def _vision_qkv_full(snapshot: dict[str, torch.Tensor]) -> torch.Tensor:
    q, k, v = snapshot["q"], snapshot["k"], snapshot["v"]
    return (
        torch.stack([q.view(8, 128, 1024), k.view(8, 128, 1024),
                     v.view(8, 128, 1024)], dim=1)
        .reshape(3072, 1024)
    )


def expected_vision_device_bytes(snapshot: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """CPU reference of one vision layer's FP8 DDR tensors (flat uint8)."""
    out: dict[str, torch.Tensor] = {}
    out["qkv"], out["qkv_scale"] = fp8.quantize_col_weight(_vision_qkv_full(snapshot))
    out["up"], out["up_scale"] = fp8.quantize_col_weight(snapshot["up"])
    out["o"], out["o_scale"] = fp8.quantize_row_weight(snapshot["o"])
    out["down"], out["down_scale"] = fp8.quantize_row_weight(snapshot["down"])
    return out


def expected_merger_device_bytes(snapshot: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """CPU reference of the merger FP8 DDR tensors (flat uint8)."""
    out: dict[str, torch.Tensor] = {}
    out["fc1"], out["fc1_scale"] = fp8.quantize_col_weight(snapshot["fc1"])
    out["fc2"], out["fc2_scale"] = fp8.quantize_row_weight(snapshot["fc2"])
    return out


def expected_lang_device_bytes(snapshot: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """CPU reference of one language layer's FP8 DDR tensors (flat uint8).

    ``snapshot`` holds the pre-swizzle logical FP16 tensors:
      - ``qkv_or_zba``: [8192, 2048] (full-attn) or [8448, 2048] (GDN)
      - ``o``:          [2048, 2048] (self_attn.o_proj or linear_attn.out_proj)
      - ``gateup``:     [12288, 2048] (assembled core-wise [gate(768)|up(768)])
      - ``down``:       [2048, 6144] (mlp.down_proj)
    """
    out: dict[str, torch.Tensor] = {}
    out["qkv_or_zba"], out["qkv_or_zba_scale"] = fp8.quantize_col_weight(snapshot["qkv_or_zba"])
    out["o"], out["o_scale"] = fp8.quantize_row_weight(snapshot["o"])
    out["gateup"], out["gateup_scale"] = fp8.quantize_col_weight(snapshot["gateup"])
    out["down"], out["down_scale"] = fp8.quantize_row_weight(snapshot["down"])
    return out


def _compare_bytes(label: str, got: torch.Tensor, want: torch.Tensor) -> None:
    got_cpu = got.to("cpu").reshape(-1)
    if got_cpu.shape != want.shape or not torch.equal(got_cpu, want):
        bad = int((got_cpu != want).sum()) if got_cpu.shape == want.shape else -1
        raise RuntimeError(
            f"{label}: device FP8 bytes differ from CPU reference "
            f"({bad} of {want.numel()} bytes)"
        )


def verify_vision_device_weights(
    snapshots: list[dict[str, torch.Tensor]],
    merger_snapshot: dict[str, torch.Tensor],
    device: list[torch.Tensor],
) -> None:
    """Require device-quantized vision + merger FP8 bytes to equal CPU reference."""
    expected_len = len(VISION_DEVICE_KEYS) * len(snapshots) + len(MERGER_DEVICE_KEYS)
    if len(device) != expected_len:
        raise RuntimeError(
            f"unexpected vision FP8 device weight list: got {len(device)}, expected {expected_len}"
        )
    for index, snapshot in enumerate(snapshots):
        expected = expected_vision_device_bytes(snapshot)
        for slot, key in enumerate(VISION_DEVICE_KEYS):
            _compare_bytes(
                f"vision layer {index} {key}",
                device[index * len(VISION_DEVICE_KEYS) + slot],
                expected[key],
            )
    base = len(VISION_DEVICE_KEYS) * len(snapshots)
    expected = expected_merger_device_bytes(merger_snapshot)
    for slot, key in enumerate(MERGER_DEVICE_KEYS):
        _compare_bytes(f"vision merger {key}", device[base + slot], expected[key])


def verify_lang_device_weights(
    snapshots: list[dict[str, torch.Tensor]],
    device: list[torch.Tensor],
) -> None:
    """Require device-quantized language FP8 bytes to equal CPU reference."""
    expected_len = len(LANG_DEVICE_KEYS) * len(snapshots)
    if len(device) != expected_len:
        raise RuntimeError(
            f"unexpected language FP8 device weight list: got {len(device)}, expected {expected_len}"
        )
    for index, snapshot in enumerate(snapshots):
        expected = expected_lang_device_bytes(snapshot)
        for slot, key in enumerate(LANG_DEVICE_KEYS):
            _compare_bytes(
                f"lang layer {index} {key}",
                device[index * len(LANG_DEVICE_KEYS) + slot],
                expected[key],
            )
