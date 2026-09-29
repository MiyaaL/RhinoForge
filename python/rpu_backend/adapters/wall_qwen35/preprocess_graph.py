"""Known-failing diagnostic source Graph for Wall image preprocessing.

CPU work here is image decoding, byte upload, and cached sampling metadata.
The RPU performs both resampling passes, clipping, normalization and patch pack.
This class is not installed by the normal policy; device correctness is pending.
"""
from __future__ import annotations

import math
from numbers import Integral
import os
from pathlib import Path
import threading

import numpy as np
import torch
from PIL import Image

DIAGNOSTIC_ENV = "RPU_WALL_QWEN35_PREPROCESS_DIAGNOSTIC"


def _require_diagnostic():
    if os.environ.get(DIAGNOSTIC_ENV) != "1":
        raise RuntimeError(
            "Wall RPU preprocessing is a known-failing diagnostic; "
            f"explicit {DIAGNOSTIC_ENV}=1 is required"
        )


def _positive_dimension(value):
    return isinstance(value, Integral) and not isinstance(value, bool) and 1 <= value <= 4096


def _resample_coefficients(source: int, target: int) -> torch.Tensor:
    """Pillow-compatible clipped cubic sampling metadata, signed Q22.

    Sample centers and double-precision normalization follow Pillow 12.3's
    public Resample.c contract. These tables depend only on image geometry.
    """
    if not _positive_dimension(source) or not _positive_dimension(target):
        raise ValueError("Resampling dimensions must be integers in [1,4096]")
    source, target = int(source), int(target)
    scale = source / target
    width = max(1.0, scale)
    support = 2.0 * width
    taps = math.ceil(support) * 2 + 1
    stride = ((taps + 2 + 7) // 8) * 8
    table = np.zeros((target, stride), dtype=np.int32)
    inverse = 1.0 / width
    for row in range(target):
        center = (row + 0.5) * scale
        first = max(0, int(center - support + 0.5))
        end = min(source, int(center + support + 0.5))
        weights = []
        for index in range(first, end):
            distance = abs((index - center + 0.5) * inverse)
            if distance < 1:
                value = ((1.5 * distance - 2.5) * distance * distance + 1.0)
            elif distance < 2:
                value = (((distance - 5.0) * distance + 8.0) * distance - 4.0) * -0.5
            else:
                value = 0.0
            weights.append(value)
        total = sum(weights)
        table[row, :2] = first, end - first
        for index, value in enumerate(weights):
            scaled = (value / total if total else value) * (1 << 22)
            table[row, index + 2] = int(scaled + (0.5 if scaled >= 0 else -0.5))
    return torch.from_numpy(table)


def _aligned_empty(shape, dtype):
    count = math.prod(shape)
    itemsize = torch.empty((), dtype=dtype).element_size()
    storage = torch.empty(count + 256 // itemsize, device="rpu", dtype=dtype)
    offset = (-storage.data_ptr() % 256) // itemsize
    return storage.narrow(0, offset, count).view(shape)


class WallImagePreprocessGraph:
    """One bounded geometry cache, isolated from the Vision Graph and its SPM."""

    def __init__(self):
        _require_diagnostic()
        import rpu_backend
        available = getattr(torch.ops.rpu, "wall_qwen35_preprocess_available", None)
        operation = getattr(torch.ops.rpu, "wall_qwen35_preprocess", None)
        if not callable(available) or not callable(operation) or not available():
            raise RuntimeError("Wall source preprocessing requires rebuilt rpu_ops and RhinoForge")
        self._lock = threading.Lock()
        self.cache = rpu_backend.graph.GraphCache(max_entries=1, require_single_segment=True)
        self.key = None
        self.signature = None
        self.buffers = []
        # Preserve the existing FP32 arithmetic followed by FP16 rounding once.
        from .preprocessing import _UINT8_TO_FP16
        self.lut = None
        try:
            self.lut = _aligned_empty((256,), torch.float16)
            self.lut.copy_(torch.from_numpy(_UINT8_TO_FP16.copy()))
        except BaseException:
            self.cache.clear()
            self.lut = None
            raise

    def __call__(self, images, sizes):
        with self._lock:
            return self._run(images, sizes)

    def _run(self, images, sizes):
        import rpu_backend
        if self.lut is None:
            raise RuntimeError("Wall image preprocessing Graph is closed")
        _require_diagnostic()
        if len(images) != 3 or len(sizes) != 3:
            raise ValueError("Wall preprocessing requires exactly three images and sizes")
        normalized_sizes = []
        for size in sizes:
            if (not isinstance(size, (tuple, list)) or len(size) != 2
                    or any(not _positive_dimension(value) or value > 224
                           or value % 32 for value in size)):
                raise ValueError("Wall preprocessing output sizes must be integer 32-pixel grids in [32,224]")
            normalized_sizes.append(tuple(int(value) for value in size))
        decoded = []
        for image in images:
            if isinstance(image, (str, Path)):
                with Image.open(image) as source:
                    if not all(_positive_dimension(value) for value in source.size):
                        raise ValueError("Wall source images must have dimensions in [1,4096]")
                    decoded.append(source.convert("RGB"))
            elif isinstance(image, Image.Image):
                if not all(_positive_dimension(value) for value in image.size):
                    raise ValueError("Wall source images must have dimensions in [1,4096]")
                decoded.append(image if image.mode == "RGB" else image.convert("RGB"))
            else:
                raise TypeError("Wall preprocess requires PIL images or image paths")
        key = tuple((image.height, image.width, *size)
                    for image, size in zip(decoded, normalized_sizes))
        if key != self.key:
            # Construct replacement ownership before retiring the old geometry.
            # Allocation/upload failure leaves its previous cache usable.
            buffers = []
            for h, w, oh, ow in key:
                horizontal = _resample_coefficients(w, ow)
                vertical = _resample_coefficients(h, oh)
                hc = _aligned_empty(horizontal.shape, torch.int32)
                vc = _aligned_empty(vertical.shape, torch.int32)
                hc.copy_(horizontal)
                vc.copy_(vertical)
                buffers.append((
                    _aligned_empty((h*w*3 + 256,), torch.uint8),
                    _aligned_empty((3,h,ow), torch.int16), hc, vc))
            signature = rpu_backend.graph.GraphSignature(
                op_id="rpu_wall_qwen35_preprocess", shapes=[n for row in key for n in row],
                dyn_dims=[1], dtypes=[torch.uint8, torch.int16, torch.int32, torch.float16])
            self.cache.clear()
            self.buffers = buffers
            self.signature = signature
            self.key = key
        for image, (raw, _, _, _) in zip(decoded, self.buffers):
            data = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
            raw[:data.numel()].copy_(data)
            raw[data.numel():].zero_()
        output = _aligned_empty((sum(oh*ow//256 for _,_,oh,ow in key),1536), torch.float16)
        try:
            with torch.profiler.record_function("rpu_wall_qwen35_preprocess"):
                with self.cache.capture(self.signature):
                    torch.ops.rpu.wall_qwen35_preprocess(
                        [b[0] for b in self.buffers], [b[1] for b in self.buffers],
                        [b[2] for b in self.buffers], [b[3] for b in self.buffers],
                        self.lut, output, [n for row in key for n in row])
        except BaseException:
            # The capture context aborts first. Do not retain an aborted entry
            # or the failed request's fresh output through the owner's cache.
            self.cache.clear()
            raise
        return output

    def close(self):
        with self._lock:
            self.cache.clear()
            self.buffers.clear()
            self.key = self.signature = self.lut = None
