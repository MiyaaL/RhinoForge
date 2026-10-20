"""MXINT8 CPU reference for the rpu_ops MXINT8 programs (W8A16, OCP MX format).

Format: signed INT8 elements in ``[-127, 127]`` and one E8M0 power-of-two
scale per 32 contiguous reduction (K) elements of a row. The quantization rule
is the device quantizer's (rpu_ops ``kernels/quant/mxint8_common.h``) bit for
bit:

* ``e = ceil(log2(amax / 127))`` from the FP16 block maximum, in ``[-30, 10]``
  (``-30`` for an all-zero block): the smallest scale that keeps every
  ``|x| / 2^e`` within 127, so nothing saturates;
* ``x / 2^e`` rounded once to FP16, then to the nearest integer, ties to even;
* stored as OCP MXINT8: the element ``q`` reads as ``q * 2^-6``, so the block's
  E8M0 scale is ``X = 2^(e + 6)``, byte ``e + 133`` (``SCALE_BIAS``).

The device quantizes the installed FP16 weights itself (rpu_ops
``kernels/quant``); this module reproduces its bytes for verification. The
kernels read weights as TP8 tiles: the production column/row swizzles with
one-byte elements, plus the E8M0 scale layouts below.
"""
from __future__ import annotations

import torch

from rpu_backend.runtime.weights import (
    tp_col_swizzle_mc_weight,
    tp_row_swizzle_mc_weight,
)

BLOCK = 32
E8M0_BIAS = 127
ELEMENT_EXPONENT = -6  # OCP MXINT8 element value q * 2^-6
SCALE_BIAS = E8M0_BIAS - ELEMENT_EXPONENT  # stored byte of a block q * 2^e: e + 133
MIN_EXPONENT = -30
MAX_EXPONENT = 10
NUM_CORES = 8
RULE = "ceil-amax-over-127"


def quantize_rows(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FP16 ``[N, K]`` -> (INT8 bytes ``uint8 [N, K]``, E8M0 bytes ``uint8 [N, K/32]``)."""
    if not isinstance(weight, torch.Tensor) or weight.dtype != torch.float16:
        raise TypeError("MXINT8 quantization expects an FP16 tensor")
    if weight.dim() != 2 or weight.shape[1] % BLOCK or weight.numel() == 0:
        raise ValueError(f"MXINT8 rows need a non-empty [N, K] tensor with K % {BLOCK} == 0")
    x = weight.detach().to("cpu").contiguous()
    if not torch.isfinite(x).all():
        raise ValueError("MXINT8 quantization expects finite weights")
    rows, k = x.shape
    blocks = x.view(rows, k // BLOCK, BLOCK).double()
    amax = blocks.abs().amax(-1)
    # amax = mantissa * 2^exponent with mantissa in [0.5, 1): floor(log2) =
    # exponent - 1, and the 127 = 1.984375 * 2^6 boundary is mantissa > 0.9921875.
    mantissa, exponent = torch.frexp(amax)
    e = exponent.to(torch.int32) - 1 - 6 + (mantissa > 0.9921875).to(torch.int32)
    e = torch.where(amax > 0, e, torch.full_like(e, MIN_EXPONENT))
    scaled = (blocks * torch.exp2(-e.double()).unsqueeze(-1)).to(torch.float16)
    q = torch.round(scaled.double()).to(torch.int8).view(torch.uint8).reshape(rows, k)
    return q.contiguous(), (e + SCALE_BIAS).to(torch.uint8).contiguous()


def dequantize_rows(q: torch.Tensor, e8m0: torch.Tensor) -> torch.Tensor:
    """Exact FP32 values of ``quantize_rows`` output."""
    rows, k = q.shape
    values = q.view(torch.int8).float().view(rows, k // BLOCK, BLOCK)
    scale = torch.exp2(e8m0.to(torch.float32) - SCALE_BIAS).unsqueeze(-1)
    return (values * scale).reshape(rows, k)


def col_tiles(q: torch.Tensor) -> torch.Tensor:
    """INT8 [N, K] -> column-parallel tiles [N/16/8][K/32][core][16 n][32 k]."""
    return tp_col_swizzle_mc_weight(q, NUM_CORES, dwidth=1)


def row_tiles(q: torch.Tensor) -> torch.Tensor:
    """INT8 [N, K] -> row-parallel tiles [N/16][K/32/8][core][16 n][32 k]."""
    return tp_row_swizzle_mc_weight(q, NUM_CORES, dwidth=1)


def col_scales(e8m0: torch.Tensor) -> torch.Tensor:
    """E8M0 [N, 32] -> [local nblock][core][16 n][32 kblock] (column GEMMs, K=1024)."""
    rows, blocks = e8m0.shape
    if blocks != 32 or rows % (16 * NUM_CORES):
        raise ValueError("column MXINT8 scales need K=1024 and N % 128 == 0")
    return (e8m0.reshape(NUM_CORES, rows // 16 // NUM_CORES, 16, blocks)
            .permute(1, 0, 2, 3).contiguous().reshape(rows, blocks))


def row_scales(e8m0: torch.Tensor) -> torch.Tensor:
    """E8M0 [N, 64] -> [nblock pair][core][16 n][nblock parity][8 kblock] (row GEMMs, K=2048)."""
    rows, blocks = e8m0.shape
    if blocks != 8 * NUM_CORES or rows % 32:
        raise ValueError("row MXINT8 scales need K=2048 and N % 32 == 0")
    return (e8m0.reshape(rows // 32, 2, 16, NUM_CORES, blocks // NUM_CORES)
            .permute(0, 3, 2, 1, 4).contiguous().reshape(rows, blocks))


def col_scales_strided(e8m0: torch.Tensor, stride: int) -> torch.Tensor:
    """E8M0 [N, K/32] -> [N/128][core][16 n][stride] with zero padding.

    The fixed-K quantizers pad the column E8M0 row stride to a multiple of 16
    bytes covering K/32 (K2048 -> stride 64)."""
    rows, blocks = e8m0.shape
    if not isinstance(stride, int) or blocks > stride or stride % 16 or rows % (16 * NUM_CORES):
        raise ValueError(
            "column MXINT8 scales need an int stride >= K/32, a multiple of "
            "16, and N % 128 == 0"
        )
    out = (e8m0.reshape(NUM_CORES, rows // 16 // NUM_CORES, 16, blocks)
           .permute(1, 0, 2, 3).contiguous().reshape(rows, blocks))
    if stride == blocks:
        return out
    padded = torch.zeros(rows, stride, dtype=torch.uint8)
    padded[:, :blocks] = out
    return padded


def row_scales_strided(e8m0: torch.Tensor, stride: int) -> torch.Tensor:
    """E8M0 [N, K/32] -> [N/32][core][16 n][stride] with zero padding.

    The fixed-K quantizers pad the row E8M0 stride to a multiple of 16 bytes
    covering K/128 (row K2048 -> 16, K6144 -> 64)."""
    rows, blocks = e8m0.shape
    kb = blocks // NUM_CORES
    if (not isinstance(stride, int) or 2 * kb > stride or stride % 16
            or blocks % NUM_CORES or rows % 32):
        raise ValueError(
            "row MXINT8 scales need an int stride >= K/128, a multiple of 16, "
            "and N % 32 == 0"
        )
    out = torch.zeros(rows // 32, NUM_CORES, 16, 2, kb, dtype=torch.uint8)
    out[:] = (e8m0.reshape(rows // 32, 2, 16, NUM_CORES, kb)
              .permute(0, 3, 2, 1, 4))
    out = out.reshape(rows // 32, NUM_CORES, 16, 2 * kb)
    if stride == 2 * kb:
        return out.reshape(rows, blocks)
    padded = torch.zeros(rows // 32, NUM_CORES, 16, stride, dtype=torch.uint8)
    padded[:, :, :, :2 * kb] = out
    return padded.reshape(-1)
