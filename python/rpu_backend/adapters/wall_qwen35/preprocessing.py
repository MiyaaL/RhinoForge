"""Self-contained input preparation for the exact Wall Qwen3.5 profile.

This module intentionally does not import Wall-X, Harrix, x2robot_utils, or
qwen_vl_utils.  It reproduces the Dataset-V2 inference branch used to train the
checkpoint: three ordered camera placeholders, right padding without
truncation, 256-bin state strings, and one PIL BICUBIC resize before the Qwen
image processor.
"""

from __future__ import annotations

import os

import contextlib
import math
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import Executor, Future, wait
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from types import SimpleNamespace
import numpy as np
import torch
from PIL import Image


DEFAULT_CAMERAS = ("face_view", "left_wrist_view", "right_wrist_view")
CAMERA_LABELS = {
    "face_view": "front view",
    "left_wrist_view": "left wrist view",
    "right_wrist_view": "right wrist view",
}
ACTION_HORIZON = 32
MAX_ACTION_PREFIX_LENGTH = 384
# Fixed execution shapes used by the controlled prefix-bucket runtime.  Every
# admitted real prefix is at most 63 rows below its selected bucket.
WALL_PREFIX_BUCKETS = (64, 128, 192, 256, 320, 384)
# Each execution bucket can produce three native GDN tail envelopes: one real
# row, 2..31 unsegmented rows, or 32+ segmented rows. Graph identity must retain
# that topology class in addition to the physical bucket shape.
WALL_PREFILL_GRAPH_MAX_ENTRIES = 3 * len(WALL_PREFIX_BUCKETS)
STATE_DIM = 26
STATE_BINS = 256
MAX_SEQ_LENGTH = 780
CHECKPOINT_VOCAB_SIZE = 256277
DEFAULT_ROBOT_ID = "10070"
_ROBOT_EMBODIMENTS = {
    ("x2_normal", DEFAULT_ROBOT_ID): "X2 ex001_desktop",
}
PROFILE_MASK = (1.0,) * 20 + (0.0,) * 6
_PROFILE_MASK_NP = np.asarray(PROFILE_MASK, dtype=np.float32)
_PROFILE_MASK_NP.setflags(write=False)
_PROFILE_MASK_3D = _PROFILE_MASK_NP.reshape(1, 1, STATE_DIM)
_PROFILE_MASK_3D.setflags(write=False)
_QWEN35_PRETOKENIZER_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
_WALL_PROMPT_TAIL = "\n<|im_end|>\n<|im_start|>assistant\n"
_WALL_STATE_HEADER_SUFFIX = "\nProprioception: "
_WALL_TOKEN_CACHE_MAX = 64
_WALL_MROPE_CACHE_MAX = 64
_QWEN35_MODEL_CLS = None
# Exact per-byte conversion for the fixed mean/std profile. Conversion before
# patch permutation/temporal duplication is identical and avoids strided casts.
_UINT8_TO_FP16 = ((np.arange(256, dtype=np.float32) - np.float32(127.5))
                 / np.float32(127.5)).astype(np.float16)
_UINT8_TO_FP16.setflags(write=False)
SPECIAL_TOKENS = (
    "<|propri|>",
    "<|action|>",
    "<point>",
    "</point>",
    "<box>",
    "</box>",
)


def _profile_scope(name: str):
    """Create one stable nested range inside ``wall_qwen35_preprocess``."""

    return torch.profiler.record_function(name)


@dataclass(frozen=True)
class WallQwen35PreparedInput:
    """A single, unpadded Wall Qwen3.5 request and its action suffix."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    mm_token_type_ids: torch.Tensor
    pixel_values: torch.Tensor
    image_grid_thw: torch.Tensor
    full_position_ids: torch.Tensor | None
    prefix_length: int
    action_position_ids: torch.Tensor | None
    normalized_state: torch.Tensor
    agent_pos_mask: torch.Tensor
    dof_mask: torch.Tensor
    dataset_key: str

    @property
    def prefix_input_ids(self) -> torch.Tensor:
        return self.input_ids[:, : self.prefix_length].contiguous()

    @property
    def prefix_attention_mask(self) -> torch.Tensor:
        return self.attention_mask[:, : self.prefix_length].contiguous()

    @property
    def prefix_mm_token_type_ids(self) -> torch.Tensor:
        return self.mm_token_type_ids[:, : self.prefix_length].contiguous()

    @property
    def prefix_position_ids(self) -> torch.Tensor | None:
        if self.full_position_ids is None:
            return None
        return self.full_position_ids[..., : self.prefix_length].contiguous()


def smart_resize(
    height: int,
    width: int,
    *,
    factor: int = 32,
    min_pixels: int = 4 * 32 * 32,
    max_pixels: int = 4096 * 4096,
) -> tuple[int, int]:
    """Official Qwen-VL resize rule, kept local to avoid qwen_vl_utils."""

    height, width, factor = int(height), int(width), int(factor)
    if height <= 0 or width <= 0 or factor <= 0:
        raise ValueError("image dimensions and resize factor must be positive")
    if max(height, width) / min(height, width) > 200:
        raise ValueError("image aspect ratio must not exceed 200")
    h = max(factor, round(height / factor) * factor)
    w = max(factor, round(width / factor) * factor)
    if h * w > max_pixels:
        scale = math.sqrt(max_pixels / (height * width))
        h = max(factor, round(height * scale / factor) * factor)
        w = max(factor, round(width * scale / factor) * factor)
    if h * w < min_pixels:
        scale = math.sqrt(min_pixels / (height * width))
        h = max(factor, round(height * scale / factor) * factor)
        w = max(factor, round(width * scale / factor) * factor)
    return int(h), int(w)


def resize_dataset_v2_image(
    image: Image.Image,
    *,
    target: int = 224,
    factor: int = 32,
    min_pixels: int = 4 * 32 * 32,
    max_pixels: int = 4096 * 4096,
) -> Image.Image:
    """One BICUBIC resize matching Dataset-V2 validation."""

    if not isinstance(image, Image.Image):
        raise TypeError(f"expected PIL.Image.Image, got {type(image).__name__}")
    if image.mode != "RGB":
        image = image.convert("RGB")
    out_h, out_w = _dataset_v2_size(
        image.size, target=target, factor=factor,
        min_pixels=min_pixels, max_pixels=max_pixels,
    )
    return image.resize((out_w, out_h), Image.Resampling.BICUBIC)


def _dataset_v2_size(size, *, target=224, factor=32,
                     min_pixels=4 * 32 * 32, max_pixels=4096 * 4096):
    width, height = size
    if target > 0:
        if width > height:
            width, height = target, max(1, int(target * height / width))
        else:
            width, height = max(1, int(target * width / height)), target
    return smart_resize(
        height, width, factor=factor,
        min_pixels=min_pixels, max_pixels=max_pixels,
    )


def extend_flow_tokenizer(tokenizer, *, target_vocab: int = CHECKPOINT_VOCAB_SIZE) -> None:
    """Delegate to the package's single exact flow-token ABI owner."""

    from .checkpoint import extend_wall_qwen35_tokenizer

    extend_wall_qwen35_tokenizer(tokenizer, target_vocab=target_vocab)


def normalize_vector(
    value: Any,
    minimum: torch.Tensor,
    delta: torch.Tensor,
    *,
    name: str,
    clamp: bool = True,
) -> torch.Tensor:
    fast_value = None
    if isinstance(value, torch.Tensor):
        if (
            value.device.type == "cpu"
            and value.dtype == torch.float32
            and not value.requires_grad
            and not value.is_neg()
        ):
            fast_value = value.numpy()
    elif isinstance(value, np.ndarray) and (
        np.issubdtype(value.dtype, np.number) or value.dtype == np.bool_
    ):
        fast_value = np.asarray(value, dtype=np.float32)
    if fast_value is not None and all(
        isinstance(item, torch.Tensor)
        and item.device.type == "cpu"
        and item.dtype == torch.float32
        and not item.requires_grad
        and not item.is_neg()
        for item in (minimum, delta)
    ):
        if fast_value.shape not in ((STATE_DIM,), (1, STATE_DIM), (1, 1, STATE_DIM)):
            raise ValueError(f"{name} must have shape [26], [1,26], or [1,1,26]")
        array = fast_value.reshape(1, 1, STATE_DIM)
        low, span = minimum.numpy().reshape(1, 1, -1), delta.numpy().reshape(1, 1, -1)
        if low.shape[-1] != STATE_DIM or span.shape[-1] != STATE_DIM:
            raise ValueError(f"{name} normalizer must contain 26 values")
        if not np.isfinite(array).all():
            raise ValueError(f"{name} must contain only finite values")
        if (span <= 0).any():
            raise ValueError(f"{name} normalizer delta must be positive")
        normalized = np.subtract(array, low)
        normalized /= span
        normalized *= np.float32(2.0)
        normalized -= np.float32(1.0)
        if clamp:
            np.clip(normalized, -1.0, 1.0, out=normalized)
        return torch.from_numpy(normalized)
    tensor = torch.as_tensor(value, dtype=torch.float32, device="cpu")
    if tuple(tensor.shape) == (STATE_DIM,):
        tensor = tensor.view(1, 1, STATE_DIM)
    elif tuple(tensor.shape) == (1, STATE_DIM):
        tensor = tensor.unsqueeze(1)
    if tuple(tensor.shape) != (1, 1, STATE_DIM):
        raise ValueError(f"{name} must have shape [26], [1,26], or [1,1,26]")
    if not bool(np.isfinite(tensor.detach().resolve_neg().numpy()).all()):
        raise ValueError(f"{name} must contain only finite values")
    minimum = minimum.detach().to(device="cpu", dtype=torch.float32).reshape(1, 1, -1)
    delta = delta.detach().to(device="cpu", dtype=torch.float32).reshape(1, 1, -1)
    if tuple(minimum.shape[-1:]) != (STATE_DIM,) or tuple(delta.shape[-1:]) != (STATE_DIM,):
        raise ValueError(f"{name} normalizer must contain 26 values")
    if bool((delta.resolve_neg().numpy() <= 0).any()):
        raise ValueError(f"{name} normalizer delta must be positive")
    if tensor.requires_grad:
        normalized = ((tensor - minimum) / delta) * 2.0 - 1.0
        return normalized.clamp(-1.0, 1.0) if clamp else normalized
    normalized = tensor.resolve_neg().numpy() - minimum.resolve_neg().numpy()
    normalized /= delta.resolve_neg().numpy()
    normalized *= np.float32(2.0)
    normalized -= np.float32(1.0)
    if clamp:
        np.clip(normalized, -1.0, 1.0, out=normalized)
    return torch.from_numpy(normalized)


@lru_cache(maxsize=16)
def _state_bin_boundaries(bins: int) -> np.ndarray:
    """Cached immutable float32 bin boundaries matching torch.linspace(-1, 1, bins+1)[:-1]."""
    bins = int(bins)
    if bins == STATE_BINS:
        boundaries = (
            np.arange(STATE_BINS, dtype=np.float32) / np.float32(128.0)
            - np.float32(1.0)
        )
    else:
        boundaries = torch.linspace(-1.0, 1.0, bins + 1)[:-1].numpy().copy()
    boundaries.setflags(write=False)
    return boundaries


def _digitize_state_bins(
    normalized_state: torch.Tensor,
    agent_pos_mask: torch.Tensor,
    *,
    bins: int = STATE_BINS,
) -> list[int]:
    """Return digitized integer bin indices for active state dimensions."""
    state = (
        normalized_state
        if (
            normalized_state.device.type == "cpu"
            and normalized_state.dtype == torch.float32
            and not normalized_state.requires_grad
            and not normalized_state.is_neg()
        )
        else normalized_state.detach().to(device="cpu", dtype=torch.float32).resolve_neg()
    )
    mask = (
        agent_pos_mask
        if (
            agent_pos_mask.device.type == "cpu"
            and not agent_pos_mask.requires_grad
            and not agent_pos_mask.is_neg()
        )
        else agent_pos_mask.detach().to(device="cpu").resolve_neg()
    )
    if tuple(state.shape) != (1, 1, STATE_DIM) or tuple(mask.shape) != (1, 1, STATE_DIM):
        raise ValueError("normalized state and agent_pos_mask must be [1,1,26]")
    boundaries = _state_bin_boundaries(int(bins))
    # np.digitize(..., right=False) is np.searchsorted(..., side="right") - 1,
    # which is what torch.bucketize(..., right=True) computes above.
    selected = state.numpy()[0, 0, mask.numpy()[0, 0].astype(bool)]
    discretized = np.searchsorted(boundaries, selected, side="right") - 1
    return discretized.tolist()


def digitize_state(
    normalized_state: torch.Tensor,
    agent_pos_mask: torch.Tensor,
    *,
    bins: int = STATE_BINS,
) -> str:
    """Exact np.digitize branch used by x2robot_utils.preprocesser_call."""

    return " ".join(map(str, _digitize_state_bins(normalized_state, agent_pos_mask, bins=bins)))


@lru_cache(maxsize=8)
def _prompt_scaffold(
    embodiment: str,
    frequency_hz: int,
    camera_names: tuple[str, ...],
) -> str:
    camera_setup = "".join(f" {CAMERA_LABELS[name]}," for name in camera_names)
    prologue = (
        "<|im_start|>system\n"
        "You are an embodied vision-language-action (VLA) model controlling "
        "the robot with language instructions."
        f"\n Embodiment: {embodiment}"
        f"\n Camera Setup:{camera_setup}"
        f"\n Frequency: {frequency_hz}HZ"
        "\n Action Space: Rel EEF"
        "\n<|im_end|>\n"
    )
    observation = "<|im_start|>user\nObservation:"
    for name in camera_names:
        observation += (
            f" {CAMERA_LABELS[name]}: "
            "<|vision_start|><|image_pad|><|vision_end|>"
        )
    return prologue + observation


def build_prompt(
    instruction: str | Mapping[str, Any],
    camera_names: Sequence[str] = DEFAULT_CAMERAS,
    *,
    state_string: str,
    dataset_key: str = "x2_normal",
    robot_id: str | int = DEFAULT_ROBOT_ID,
    action_horizon: int = ACTION_HORIZON,
    embodiment_name: str | None = None,
    frequency_hz: int = 32,
) -> tuple[str, str]:
    if tuple(camera_names) != DEFAULT_CAMERAS:
        raise ValueError(f"Wall Qwen3.5 requires camera order {DEFAULT_CAMERAS!r}")
    if isinstance(action_horizon, bool) or action_horizon not in (16, 32):
        raise ValueError("Wall Qwen3.5 action horizon must be 16 or 32")
    def _sanitize(value: Any) -> str:
        words = str(value or "").strip().split()
        if len(words) > 256:
            raise ValueError("runtime instruction exceeds the 256-word profile")
        return " ".join(words)

    if isinstance(instruction, Mapping):
        task = _sanitize(instruction.get("task", ""))
        detail = _sanitize(instruction.get("detail", ""))
        lines = ([f"Task: {task}"] if task else []) + (
            [f"Instruction: {detail}"] if detail else []
        )
        instruction_text = "\n".join(lines)
    else:
        instruction_text = f"Task: {_sanitize(instruction)}"
    if isinstance(robot_id, bool):
        raise ValueError("robot_id must be the admitted decimal ID 10070")
    robot_id = str(robot_id)
    embodiment = _ROBOT_EMBODIMENTS.get((dataset_key, robot_id))
    if embodiment is None:
        if dataset_key != "x2_normal":
            raise ValueError(
                "initial Wall Qwen3.5 profile requires dataset_key='x2_normal'"
            )
        raise ValueError(
            "initial Wall Qwen3.5 profile admits only robot_id='10070'"
        )
    if embodiment_name is not None:
        expected_embodiment = {
            16: "X2 EX001 Desktop", 32: "X2 ex001_desktop",
        }[action_horizon]
        if embodiment_name != expected_embodiment:
            raise ValueError("Wall embodied prompt must match the checkpoint profile")
        embodiment = embodiment_name
    if isinstance(frequency_hz, bool) or frequency_hz != 32:
        raise ValueError("Wall embodied prompt requires the frozen 32HZ frequency")
    scaffold = _prompt_scaffold(embodiment, frequency_hz, DEFAULT_CAMERAS)
    prefix = (
        f"{scaffold}\n{instruction_text}\n"
        "Predict the next action in robot action.\n"
        f"Proprioception: {state_string}{_WALL_PROMPT_TAIL}"
    )
    return prefix, "<|action|>" * action_horizon


def _mask26(value: Any | None, *, name: str) -> torch.Tensor:
    if value is None:
        return torch.from_numpy(_PROFILE_MASK_3D.copy())
    fast_arr = None
    if isinstance(value, np.ndarray) and (
        np.issubdtype(value.dtype, np.number) or value.dtype == np.bool_
    ):
        fast_arr = value
    elif (
        isinstance(value, torch.Tensor)
        and value.device.type == "cpu"
        and not value.requires_grad
        and not value.is_neg()
    ):
        fast_arr = value.numpy()
    if fast_arr is not None:
        if fast_arr.shape not in ((STATE_DIM,), (1, STATE_DIM), (1, 1, STATE_DIM)):
            raise ValueError(f"{name} must have 26 entries")
        flat = fast_arr.reshape(-1)
        if np.array_equal(flat, _PROFILE_MASK_NP):
            return torch.from_numpy(_PROFILE_MASK_3D.copy())
        if not bool(((flat == 0) | (flat == 1)).all()):
            raise ValueError(f"{name} entries must be zero or one")
        raise ValueError(
            f"{name} must match the exact X2 profile [1]*20 + [0]*6"
        )
    tensor = torch.as_tensor(value, dtype=torch.float32, device="cpu")
    if tuple(tensor.shape) == (STATE_DIM,):
        tensor = tensor.view(1, 1, STATE_DIM)
    elif tuple(tensor.shape) == (1, STATE_DIM):
        tensor = tensor.unsqueeze(1)
    if tuple(tensor.shape) != (1, 1, STATE_DIM):
        raise ValueError(f"{name} must have 26 entries")
    array = tensor.detach().resolve_neg().numpy()
    if not bool(((array == 0) | (array == 1)).all()):
        raise ValueError(f"{name} entries must be zero or one")
    if not np.array_equal(array.reshape(-1), _PROFILE_MASK_NP):
        raise ValueError(
            f"{name} must match the exact X2 profile [1]*20 + [0]*6"
        )
    return tensor.contiguous()


def _resize_camera(value: Image.Image | str | Path) -> Image.Image:
    if isinstance(value, (str, Path)):
        with Image.open(value) as opened:
            return resize_dataset_v2_image(opened)
    return resize_dataset_v2_image(value)




class _WallTokenizerPlan:
    """Cold tokenizer plan and bounded template-split cache for one fast tokenizer."""

    __slots__ = (
        "tokenizer",
        "backend_tokenizer",
        "image_id",
        "action_id",
        "scaffolds",
        "digit_split_ready",
        "char_to_id",
        "tail_ids",
        "tail_arrays",
        "bin_first",
        "bin_next",
        "_lock",
        "_leading_cache",
        "_head_cache",
    )

    def __init__(
        self,
        *,
        tokenizer,
        backend_tokenizer,
        image_id: int,
        action_id: int | None,
        scaffolds: dict[str, tuple[tuple[int, ...], ...]],
        digit_split_ready: bool,
        char_to_id: dict[str, int] | None,
        tail_ids: tuple[int, ...] | None,
    ) -> None:
        self.tokenizer = tokenizer
        self.backend_tokenizer = backend_tokenizer
        self.image_id = image_id
        self.action_id = action_id
        self.scaffolds = scaffolds
        self.digit_split_ready = digit_split_ready
        self.char_to_id = char_to_id
        self.tail_ids = tail_ids
        self.tail_arrays: dict[int, np.ndarray] = {}
        self.bin_first: tuple[tuple[int, ...], ...] = ()
        self.bin_next: tuple[tuple[int, ...], ...] = ()
        if digit_split_ready and char_to_id is not None and tail_ids is not None and action_id is not None:
            for horizon in (16, 32):
                arr = np.asarray(tail_ids + (action_id,) * horizon, dtype=np.int64)
                arr.setflags(write=False)
                self.tail_arrays[horizon] = arr
            space_id = char_to_id[" "]
            first_list = []
            next_list = []
            for value in range(1024):
                digits = tuple(char_to_id[ch] for ch in str(value))
                first_list.append(digits)
                next_list.append((space_id, *digits))
            self.bin_first = tuple(first_list)
            self.bin_next = tuple(next_list)
        self._lock = threading.Lock()
        self._leading_cache: dict[
            tuple[str, tuple[tuple[int, int, int], ...], int],
            tuple[tuple[int, ...], tuple[tuple[int, int], ...]],
        ] = {}
        self._head_cache: dict[
            tuple[str, tuple[tuple[int, int, int], ...], int, str],
            tuple[np.ndarray, tuple[tuple[int, int], ...], bool],
        ] = {}

    def get_leading(
        self,
        scaffold: str,
        chunks: tuple[tuple[int, ...], ...],
        grids_tuple: tuple[tuple[int, int, int], ...],
        merge_length: int,
    ) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
        key = (scaffold, grids_tuple, merge_length)
        cached = self._leading_cache.get(key)
        if cached is not None:
            return cached
        leading: list[int] = []
        spans: list[tuple[int, int]] = []
        for chunk, (grid_t, grid_h, grid_w) in zip(chunks, grids_tuple):
            leading.extend(chunk)
            count = grid_t * grid_h * grid_w // merge_length
            span_start = len(leading)
            leading.extend([self.image_id] * count)
            spans.append((span_start, span_start + count))
        leading.extend(chunks[-1])
        value = (tuple(leading), tuple(spans))
        with self._lock:
            if len(self._leading_cache) >= _WALL_TOKEN_CACHE_MAX:
                self._leading_cache.pop(next(iter(self._leading_cache)))
            self._leading_cache[key] = value
        return value

    def get_head(
        self,
        scaffold: str,
        chunks: tuple[tuple[int, ...], ...],
        grids_tuple: tuple[tuple[int, int, int], ...],
        merge_length: int,
        inst_header: str,
    ) -> tuple[np.ndarray, tuple[tuple[int, int], ...], bool]:
        key = (scaffold, grids_tuple, merge_length, inst_header)
        cached = self._head_cache.get(key)
        if cached is not None:
            return cached
        leading, spans = self.get_leading(scaffold, chunks, grids_tuple, merge_length)
        inst_ids = self.tokenizer.backend_tokenizer.encode(
            inst_header, add_special_tokens=False
        ).ids
        extra_image_id = self.image_id in inst_ids
        head_arr = np.empty(len(leading) + len(inst_ids), dtype=np.int64)
        head_arr[: len(leading)] = leading
        head_arr[len(leading) :] = inst_ids
        head_arr.setflags(write=False)
        value = (head_arr, spans, extra_image_id)
        with self._lock:
            if len(self._head_cache) >= _WALL_TOKEN_CACHE_MAX:
                self._head_cache.pop(next(iter(self._head_cache)))
            self._head_cache[key] = value
        return value


def _configure_atomic_action_suffix(processor):
    """Cold tokenizer metadata and template-split scaffold plan."""
    tokenizer = processor.tokenizer
    action_id = tokenizer.convert_tokens_to_ids("<|action|>")
    token = getattr(tokenizer, "added_tokens_decoder", {}).get(action_id)
    processor._wall_atomic_action_id = (
        action_id if getattr(tokenizer, "is_fast", False)
        and token is not None and str(token) == "<|action|>"
        and token.special and not token.lstrip and not token.rstrip
        and not token.normalized and not token.single_word else None
    )
    _configure_prefix_scaffold(processor)


def _configure_prefix_scaffold(processor):
    """Compile immutable H32/H16 system/camera scaffolds and BPE-safe digit split metadata."""
    import json
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase
    tokenizer = processor.tokenizer
    processor._wall_prefix_plan = None
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if (not getattr(tokenizer, "is_fast", False) or backend is None
            or getattr(tokenizer.__call__, "__func__", None) is not PreTrainedTokenizerBase.__call__):
        return
    normalizer = backend.normalizer
    if normalizer is not None and json.loads(normalizer.__getstate__()) != {"type": "NFC"}:
        return
    # The immutable ASCII scaffold ends at an atomic token and the live tail
    # starts with a newline; NFC cannot compose across this boundary.
    post = backend.post_processor
    post_state = None if post is None else json.loads(post.__getstate__())
    byte_level = post_state == {
        "type": "ByteLevel", "add_prefix_space": False,
        "trim_offsets": False, "use_regex": False,
    }
    identity_template = (isinstance(post_state, dict)
        and post_state.get("type") == "TemplateProcessing"
        and post_state.get("single") == [{"Sequence": {"id": "A", "type_id": 0}}]
        and post_state.get("special_tokens") == {})
    if post_state is not None and not byte_level and not identity_template:
        return
    pre = backend.pre_tokenizer
    pre_state = None if pre is None else json.loads(pre.__getstate__())
    def admissible(state):
        if not isinstance(state, dict):
            return False
        if state.get("type") == "Sequence":
            return all(admissible(item) for item in state.get("pretokenizers", []))
        return (state.get("type") == "Split" or
                state.get("type") == "ByteLevel" and not state.get("add_prefix_space", True))
    if not admissible(pre_state):
        return
    decoder = tokenizer.added_tokens_decoder
    for text in ("<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>"):
        token = decoder.get(tokenizer.convert_tokens_to_ids(text))
        if (token is None or str(token) != text or not token.special or token.lstrip
                or token.rstrip or token.normalized or token.single_word):
            return
    image_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    scaffolds: dict[str, tuple[tuple[int, ...], ...]] = {}
    for horizon, embodiment in ((32, "X2 ex001_desktop"), (16, "X2 EX001 Desktop")):
        prefix, _ = build_prompt(
            "", state_string="", action_horizon=horizon,
            embodiment_name=embodiment, frequency_hz=32,
        )
        end = prefix.rfind("<|vision_end|>") + len("<|vision_end|>")
        scaffold = prefix[:end]
        ids = backend.encode(scaffold, add_special_tokens=False).ids
        chunks = []
        start = 0
        for index, token_id in enumerate(ids):
            if token_id == image_id:
                chunks.append(tuple(ids[start:index]))
                start = index + 1
        chunks.append(tuple(ids[start:]))
        if len(chunks) == 4:
            scaffolds[scaffold] = tuple(chunks)
    if not scaffolds:
        return

    action_id = getattr(processor, "_wall_atomic_action_id", None)
    digit_split_ready = False
    char_to_id: dict[str, int] | None = None
    tail_ids: tuple[int, ...] | None = None
    # Exact Qwen3.5 digit-isolating Split regex + ByteLevel proof:
    # each ASCII digit matches \p{N} as a 1-char isolated pre-token, each space
    # before a digit matches \s+ as a 1-char isolated pre-token, and the tail
    # starts at \n followed immediately by atomic <|im_end|>.
    is_qwen_digit_isolated = (
        action_id is not None
        and isinstance(pre_state, dict)
        and pre_state.get("type") == "Sequence"
        and isinstance(pre_state.get("pretokenizers"), list)
        and len(pre_state["pretokenizers"]) == 2
        and pre_state["pretokenizers"][0] == {
            "type": "Split",
            "pattern": {"Regex": _QWEN35_PRETOKENIZER_REGEX},
            "behavior": "Isolated",
            "invert": False,
        }
        and pre_state["pretokenizers"][1] == {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        }
    )
    if is_qwen_digit_isolated:
        cmap: dict[str, int] = {}
        ok = True
        for ch in "0123456789 ":
            cids = backend.encode(ch, add_special_tokens=False).ids
            if (
                len(cids) != 1
                or cids[0] in decoder
                or cids[0] == image_id
                or cids[0] == action_id
            ):
                ok = False
                break
            cmap[ch] = int(cids[0])
        if ok:
            tids = tuple(backend.encode(_WALL_PROMPT_TAIL, add_special_tokens=False).ids)
            if image_id not in tids and action_id not in tids:
                probe_header = (
                    "\nTask: probe\nPredict the next action in robot action."
                    f"{_WALL_STATE_HEADER_SUFFIX}"
                )
                probe_state = "0 1 23 456 789 511"
                probe_full = backend.encode(
                    probe_header + probe_state + _WALL_PROMPT_TAIL + "<|action|><|action|>",
                    add_special_tokens=False,
                ).ids
                probe_expected = (
                    backend.encode(probe_header, add_special_tokens=False).ids
                    + [cmap[ch] for ch in probe_state]
                    + list(tids)
                    + [action_id, action_id]
                )
                if probe_full == probe_expected:
                    digit_split_ready = True
                    char_to_id = cmap
                    tail_ids = tids

    processor._wall_prefix_plan = _WallTokenizerPlan(
        tokenizer=tokenizer,
        backend_tokenizer=backend,
        image_id=int(image_id),
        action_id=None if action_id is None else int(action_id),
        scaffolds=scaffolds,
        digit_split_ready=digit_split_ready,
        char_to_id=char_to_id,
        tail_ids=tail_ids,
    )


def _pack_image_array(image, dtype, output=None):
    """Normalize and patch-pack one RGB image (PIL or uint8 HWC array)."""
    if isinstance(image, np.ndarray):
        height, width = image.shape[:2]
        if dtype == np.float16:
            array = _UINT8_TO_FP16[image]
        else:
            array = image.astype(np.float32)
            array -= np.float32(127.5)
            array /= np.float32(127.5)
    else:
        height, width = image.height, image.width
        if dtype == np.float16:
            array = np.take(_UINT8_TO_FP16, np.frombuffer(image.tobytes(), dtype=np.uint8),
                            mode="clip").reshape(height, width, 3)
        else:
            array = np.asarray(image, dtype=np.float32)
            array -= np.float32(127.5)
            array /= np.float32(127.5)
    h, w = height // 16, width // 16
    spatial = array.reshape(h // 2, 2, 16, w // 2, 2, 16, 3)
    spatial = spatial.transpose(0, 3, 1, 4, 6, 2, 5)
    pixels = np.empty((h * w, 1536), dtype=dtype) if output is None else output
    pixels.reshape(h // 2, w // 2, 2, 2, 3, 2, 16, 16)[...] = spatial[..., None, :, :]
    return pixels


def _worker_profile_scope(name: str):
    """Profile range for image-pool jobs, skipped when this thread is not recording.

    The pool can start before the profiler session, leaving worker threads
    unrecorded. Avoid record_function overhead unless this thread is recording.
    """

    if not torch.autograd._profiler_enabled():
        return contextlib.nullcontext()
    return _profile_scope(name)


def _resize_and_pack(image, size, box, dtype, output=None):
    with _worker_profile_scope("wall_qwen35_preprocess_resize"):
        resized = (_resize_camera(image) if box is None else
                   image.resize(size, Image.Resampling.BICUBIC, box))
    with _worker_profile_scope("wall_qwen35_preprocess_fp16_normalize_patch_pack"):
        return _pack_image_array(resized, dtype, output)



_PIL_CAPSULE_LOCK = threading.Lock()
_PIL_CAPSULE_PROBED = False
_PIL_CAPSULE_RGB_MODE = None
_PIL_CAPSULE_IS_VALID = None
_PIL_CAPSULE_GET_PTR = None


def _probe_pillow_imaging_layout():
    """Self-test Pillow's 'Pillow Imaging' PyCapsule struct layout once.

    Returns the verified C ``mode`` enum int for RGB images, or ``None`` if the
    installed Pillow ABI differs in any field (fail-closed to standard fallback).
    """
    global _PIL_CAPSULE_PROBED, _PIL_CAPSULE_RGB_MODE
    global _PIL_CAPSULE_IS_VALID, _PIL_CAPSULE_GET_PTR
    if _PIL_CAPSULE_PROBED:
        return _PIL_CAPSULE_RGB_MODE
    with _PIL_CAPSULE_LOCK:
        if _PIL_CAPSULE_PROBED:
            return _PIL_CAPSULE_RGB_MODE
        try:
            import ctypes
            import struct

            is_valid = ctypes.pythonapi.PyCapsule_IsValid
            is_valid.argtypes = [ctypes.py_object, ctypes.c_char_p]
            is_valid.restype = ctypes.c_int
            get_ptr = ctypes.pythonapi.PyCapsule_GetPointer
            get_ptr.argtypes = [ctypes.py_object, ctypes.c_char_p]
            get_ptr.restype = ctypes.c_void_p

            probe = Image.new("RGB", (8, 4), (0x12, 0x34, 0x56))
            probe.putpixel((7, 3), (0x9A, 0xBC, 0xDE))
            cap = probe.im.ptr
            if not is_valid(cap, b"Pillow Imaging"):
                _PIL_CAPSULE_PROBED = True
                return None
            ptr = get_ptr(cap, b"Pillow Imaging")
            if not ptr:
                _PIL_CAPSULE_PROBED = True
                return None
            raw = ctypes.string_at(ptr, 80)
            mode, _typ, _depth, bands, xsize, ysize = struct.unpack_from("<iiiiii", raw, 0)
            image32, image = struct.unpack_from("<QQ", raw, 40)
            pixelsize, linesize = struct.unpack_from("<ii", raw, 72)
            if (
                bands != 3
                or xsize != 8
                or ysize != 4
                or pixelsize != 4
                or linesize != 32
                or image32 == 0
                or image32 != image
            ):
                _PIL_CAPSULE_PROBED = True
                return None
            row_ptrs = (ctypes.c_uint64 * 4).from_address(image32)
            p0 = ctypes.string_at(row_ptrs[0], 3)
            p1 = ctypes.string_at(row_ptrs[3] + 7 * 4, 3)
            if p0 != bytes((0x12, 0x34, 0x56)) or p1 != bytes((0x9A, 0xBC, 0xDE)):
                _PIL_CAPSULE_PROBED = True
                return None
            _PIL_CAPSULE_IS_VALID = is_valid
            _PIL_CAPSULE_GET_PTR = get_ptr
            _PIL_CAPSULE_RGB_MODE = int(mode)
        except Exception:
            _PIL_CAPSULE_RGB_MODE = None
        _PIL_CAPSULE_PROBED = True
        return _PIL_CAPSULE_RGB_MODE


def _extract_pil_rowptr_table(image: Image.Image) -> int | None:
    """Return Pillow's verified ``uint8_t**`` RGBX row pointer table, or None."""
    rgb_mode = _probe_pillow_imaging_layout()
    if rgb_mode is None:
        return None
    if not isinstance(image, Image.Image) or image.mode != "RGB":
        return None
    im_core = getattr(image, "im", None)
    if im_core is None:
        return None
    cap = getattr(im_core, "ptr", None)
    if cap is None:
        return None
    try:
        import ctypes
        import struct

        if not _PIL_CAPSULE_IS_VALID(cap, b"Pillow Imaging"):
            return None
        ptr = _PIL_CAPSULE_GET_PTR(cap, b"Pillow Imaging")
        if not ptr:
            return None
        raw = ctypes.string_at(ptr, 80)
        mode, _typ, _depth, bands, xsize, ysize = struct.unpack_from("<iiiiii", raw, 0)
        image32, image_arr = struct.unpack_from("<QQ", raw, 40)
        pixelsize, linesize = struct.unpack_from("<ii", raw, 72)
        w, h = image.size
        if (
            mode == rgb_mode
            and bands == 3
            and xsize == w
            and ysize == h
            and pixelsize == 4
            and linesize == w * 4
            and image32 != 0
            and image32 == image_arr
        ):
            return int(image32)
    except Exception:
        return None
    return None


def _is_pil_lazy(image: Any) -> bool:
    img_dict = getattr(image, "__dict__", None)
    if img_dict is not None and "_im" in img_dict:
        return img_dict["_im"] is None
    return getattr(image, "im", True) is None


def _use_neon_preprocess() -> bool:
    return (
        os.environ.get("WALL_QWEN35_NEON_PREPROCESS", "1") != "0"
        and hasattr(torch.ops, "rpu")
        and hasattr(torch.ops.rpu, "wall_qwen35_resize_pack_rowptrs_fp16")
        and hasattr(torch.ops.rpu, "wall_qwen35_resize_pack_fp16")
    )


def _neon_num_threads() -> int:
    raw = os.environ.get("WALL_QWEN35_NEON_THREADS", "0")
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def _try_submit_neon_patches(values, mid_sizes, dst_sizes, executor, dtype, output, *, stage2_mode: int):
    """Dispatch bit-exact ARM64 C++ NEON two-stage/single-stage resize+pack.

    Returns a list of Futures if dispatched, or None to fall back to PIL/TV.
    """
    if not _use_neon_preprocess():
        return None
    if dtype not in (torch.float16, torch.float32):
        return None
    if not values or not all(isinstance(v, Image.Image) and v.mode == "RGB" for v in values):
        return None
    if any(h <= 0 or w <= 0 or (h % 32) != 0 or (w % 32) != 0 for h, w in dst_sizes):
        return None
    if _probe_pillow_imaging_layout() is None:
        return None

    num_threads = _neon_num_threads()
    any_lazy = any(_is_pil_lazy(im) for im in values)

    if not any_lazy:
        rowptrs = []
        src_hw = []
        mid_hw = []
        dst_hw = []
        for im, (mh, mw), (dh, dw) in zip(values, mid_sizes, dst_sizes):
            im.load()
            tbl = _extract_pil_rowptr_table(im)
            if tbl is None:
                return None
            rowptrs.append(tbl)
            src_hw.extend((int(im.height), int(im.width)))
            mid_hw.extend((int(mh), int(mw)))
            dst_hw.extend((int(dh), int(dw)))
        pixel_strides = [4] * len(values)
        out_t = torch.from_numpy(output)
        # Capture `values` to guarantee Pillow ImagingCore lifetimes span C++ execution.
        keepalive = tuple(values)

        def _run_batch():
            _ = keepalive
            with _worker_profile_scope("wall_qwen35_preprocess_resize"):
                torch.ops.rpu.wall_qwen35_resize_pack_rowptrs_fp16(
                    rowptrs, src_hw, pixel_strides, mid_hw, dst_hw,
                    out_t, num_threads, int(stage2_mode),
                )

        return [executor.submit(_run_batch)]

    # Lazy JPEG/PNG path (live server): decode each camera in parallel on the pool,
    # immediately running C++ NEON resize+pack per camera as soon as its decode finishes
    # so smaller 640x480 cameras finish completely while 1280x720 is still decoding.
    futures = []
    offset = 0
    try:
        for im, (mh, mw), (dh, dw) in zip(values, mid_sizes, dst_sizes):
            count = (int(dh) // 16) * (int(dw) // 16)
            cam_out = output[offset:offset + count]
            offset += count

            def _decode_and_neon(img=im, mh_i=int(mh), mw_i=int(mw),
                                 dh_i=int(dh), dw_i=int(dw), out_slice=cam_out):
                img.load()
                out_t = torch.from_numpy(out_slice)
                with _worker_profile_scope("wall_qwen35_preprocess_resize"):
                    tbl = _extract_pil_rowptr_table(img)
                    if tbl is not None:
                        torch.ops.rpu.wall_qwen35_resize_pack_rowptrs_fp16(
                            [tbl], [int(img.height), int(img.width)], [4],
                            [mh_i, mw_i], [dh_i, dw_i],
                            out_t, num_threads, int(stage2_mode),
                        )
                    else:
                        rgb = np.ascontiguousarray(np.asarray(img.convert("RGB"), dtype=np.uint8))
                        torch.ops.rpu.wall_qwen35_resize_pack_fp16(
                            [torch.from_numpy(rgb)],
                            [mh_i, mw_i], [dh_i, dw_i],
                            out_t, num_threads, int(stage2_mode),
                        )

            futures.append(executor.submit(_decode_and_neon))
        return futures
    except BaseException:
        for fut in futures:
            fut.cancel()
        if futures:
            wait(futures)
        raise


def _submit_image_patches(values, sizes, executor, dtype, output=None):
    """Fuse resize and packing; bands end on complete 32-pixel merge rows."""
    if dtype not in (torch.float16, torch.float32):
        raise ValueError("Wall pixel dtype must be float32 or float16")
    numpy_dtype = np.float16 if dtype == torch.float16 else np.float32
    if output is None:
        output = np.empty((sum(h * w // 256 for h, w in sizes), 1536), dtype=numpy_dtype)
    neon_futures = _try_submit_neon_patches(
        values, sizes, sizes, executor, dtype, output, stage2_mode=0
    )
    if neon_futures is not None:
        return neon_futures
    offset = 0
    futures = []
    try:
        for image, (height, width) in zip(values, sizes):
            split = (image.mode == "RGB" and image.height >= 512
                     and image.height % 4 == 0 and height >= 128
                     and height & (height - 1) == 0)
            if split or (image.mode == "RGB" and height >= 128
                         and image.height % height == 0):
                image.load()
                # Integer source/output scale also preserves exact sample
                # centers. Two uneven wrist bands align on 32-pixel merge rows.
                boundaries = ([0, height // 2, height]
                              if split else [0, (height // 64) * 32, height])
                for start, end in zip(boundaries, boundaries[1:]):
                    box = (0, start * image.height // height, image.width,
                           end * image.height // height)
                    count = width * (end - start) // 256
                    futures.append(executor.submit(
                        _resize_and_pack, image, (width, end - start), box, numpy_dtype,
                        output[offset:offset + count]))
                    offset += count
            else:
                count = width * height // 256
                futures.append(executor.submit(
                    _resize_and_pack, image, (width, height), None, numpy_dtype,
                    output[offset:offset + count]))
                offset += count
        return futures
    except BaseException:
        for future in futures:
            future.cancel()
        wait(futures)
        raise


def _processor_size(height, width, *, factor=32, min_pixels, max_pixels):
    """Transformers 5.5 Qwen2-VL image-processor size rule (ceil up, floor down)."""
    height, width = int(height), int(width)
    if max(height, width) / min(height, width) > 200:
        raise ValueError("image aspect ratio must not exceed 200")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return int(h_bar), int(w_bar)


def _processor_bounds(image_processor):
    size = image_processor.size
    get = size.get if isinstance(size, Mapping) else lambda key: getattr(size, key, None)
    return int(get("shortest_edge") or 0), int(get("longest_edge") or 0)


def _processor_resize(image: Image.Image, size) -> np.ndarray:
    """The image processor's Torchvision resize on ``pil_to_tensor`` input, uint8 HWC."""
    import torchvision.transforms.v2.functional as tvF
    from torchvision.transforms import InterpolationMode

    resized = tvF.resize(
        tvF.pil_to_tensor(image), [int(size[0]), int(size[1])],
        interpolation=InterpolationMode.BICUBIC, antialias=True,
    )
    return resized.permute(1, 2, 0).contiguous().numpy()


_STAGE2_RESIZE_LOCK = threading.Lock()


def _stage1_bands(image, height):
    """Output-row bands that reproduce one full Dataset-V2 PIL resize.

    PIL samples the whole source image around each box. With band boundaries
    on integral source rows and a scale with at most four binary fraction
    digits, each band row has the same sample center and filter window as the
    full resize (verified bit-identical for 4 and 8 bands).
    """
    if image.mode == "RGB" and (16 * image.height) % height == 0:
        if image.height >= 720 and height % 8 == 0 and image.height % 8 == 0:
            return [(index * height // 8, (index + 1) * height // 8) for index in range(8)]
        if height % 4 == 0 and image.height % 4 == 0:
            return [(index * height // 4, (index + 1) * height // 4) for index in range(4)]
    return [(0, height)]


def _resize_band(image, width, height, start, end):
    if (start, end) == (0, height):
        return _resize_camera(image)
    return image.resize(
        (width, end - start), Image.Resampling.BICUBIC,
        (0, start * image.height // height, image.width, end * image.height // height),
    )


def _processor_pack_split(processor_size):
    """Two-way split of one camera's packed patch rows, or None.

    Packed rows are laid out per merge block (2x2 patches) with row index
    ``4 * (merge_row * merge_columns + merge_col) + 2 * a + b`` for patch row
    ``2*merge_row+a`` and patch column ``2*merge_col+b``, so any whole
    16-pixel output-row band owns a fixed set of packed rows and the two
    halves can be packed by independent pool jobs. Returns the pixel-row
    split point, or None when the processor height does not admit one.
    """
    height = processor_size[0]
    if height < 64 or height % 2:
        return None
    half = height // 2
    return half if half % 16 == 0 else None


def _pack_image_rows(array, dtype, output, patch_row0):
    """Pack consecutive 16-pixel patch rows into a camera patch buffer.

    Same per-patch content as :func:`_pack_image_array`, restricted to whole
    patch rows starting at camera patch row ``patch_row0``; the rows scatter
    to their merge-block positions. Pure data movement.
    """
    height, width = array.shape[:2]
    patch_rows = height // 16
    patch_columns = width // 16
    channels = array.shape[2]
    if dtype == np.float16:
        # np.take is the same gather as _UINT8_TO_FP16[array] but about 2.4x
        # faster: fancy indexing on a 256-entry LUT buffers byte by byte.
        values = np.take(_UINT8_TO_FP16, array, mode="clip")
    else:
        values = array.astype(np.float32)
        values -= np.float32(127.5)
        values /= np.float32(127.5)
    patches = values.reshape(patch_rows, 16, patch_columns, 16, channels)
    # (patch_row, patch_col, channel, row, col); the packed row duplicates
    # each patch across the merge sub-axis exactly as the full pack does, so
    # the duplicate is broadcast into the destination instead of materialized.
    patches = patches.transpose(0, 2, 4, 1, 3)
    patch = patch_row0 + np.arange(patch_rows)[:, None]
    column = np.arange(patch_columns)[None, :]
    targets = (
        4 * ((patch // 2) * (width // 32) + column // 2)
        + (patch % 2) * 2 + column % 2
    ).ravel()
    output.reshape(-1, channels, 2, 16, 16)[targets] = patches.reshape(
        patch_rows * patch_columns, channels, 1, 16, 16)


def _processor_resize_image(parts, size, processor_size):
    """Compose the Dataset-V2 bands and run the processor resize (no pack)."""
    with _worker_profile_scope("wall_qwen35_preprocess_resize"):
        if len(parts) == 1:
            image = parts[0]
        else:
            image = Image.new("RGB", size)
            top = 0
            for part in parts:
                image.paste(part, (0, top))
                top += part.height
        return _processor_resize(image, processor_size)


def _chain_camera(executor, bands, size, processor_size, dtype, output):
    """Future for one camera: after its last band, resize and pack it.

    The band that completes the camera schedules the processor resize and
    packing, so no pool thread blocks on another pool job. When the packed
    height admits an exact two-way split, the pack runs as two patch-row
    jobs with disjoint output rows after the single resize, instead of one
    serial resize+pack chain.
    """
    camera = Future()
    remaining = [len(bands)]
    lock = threading.Lock()

    def finish(jobs):
        for job in jobs:
            if job.cancelled():
                camera.set_exception(
                    RuntimeError("Wall image job was cancelled"))
                return
            if job.exception() is not None:
                camera.set_exception(job.exception())
                return
        camera.set_result(None)

    def run_packs(resized):
        half = _processor_pack_split(processor_size)
        if half is None:
            return [executor.submit(
                _pack_image_array, resized, dtype, output)]
        return [executor.submit(
            _pack_image_rows, resized[start:stop], dtype, output,
            start // 16)
            for start, stop in ((0, half), (half, 2 * half))]

    def resized_done(job):
        if job.cancelled() or job.exception() is not None:
            finish([job])
            return
        try:
            jobs = run_packs(job.result())
        except BaseException as exc:
            camera.set_exception(exc)
            return
        pending = [len(jobs)]

        def pack_done(_):
            with lock:
                pending[0] -= 1
                if pending[0]:
                    return
            finish(jobs)

        for job in jobs:
            job.add_done_callback(pack_done)

    def band_done(_):
        with lock:
            remaining[0] -= 1
            if remaining[0]:
                return
        if not camera.set_running_or_notify_cancel():
            return
        try:
            parts = [band.result() for band in bands]
            job = executor.submit(
                _processor_resize_image, parts, size, processor_size)
        except BaseException as exc:
            camera.set_exception(exc)
            return
        job.add_done_callback(resized_done)

    for band in bands:
        band.add_done_callback(band_done)
    return camera


def _parts_to_chw_uint8(parts, height, width):
    """Convert Stage-1 PIL band images directly into contiguous uint8 [3, H, W]."""
    band_tensors = [torch.from_numpy(np.array(p)) for p in parts]
    if hasattr(torch.ops, "rpu") and hasattr(torch.ops.rpu, "wall_qwen35_hwc_bands_to_chw"):
        chw = torch.empty((3, height, width), dtype=torch.uint8)
        torch.ops.rpu.wall_qwen35_hwc_bands_to_chw(band_tensors, chw)
        return chw
    hwc = band_tensors[0] if len(band_tensors) == 1 else torch.cat(band_tensors, dim=0)
    return hwc.permute(2, 0, 1).contiguous()


def _pack_chw_tensor(res_chw, dtype, output_np):
    """Pack contiguous uint8 [3, H, W] directly into merge-block patch rows."""
    _, height, width = res_chw.shape
    if (dtype == torch.float16 and height % 32 == 0 and width % 32 == 0
            and hasattr(torch.ops, "rpu")
            and hasattr(torch.ops.rpu, "wall_qwen35_pack_chw_fp16")):
        out_t = torch.from_numpy(output_np)
        torch.ops.rpu.wall_qwen35_pack_chw_fp16(res_chw, out_t, 0, int(height))
        return
    res_np = res_chw.numpy()
    pr, pc = height // 16, width // 16
    if dtype == torch.float16:
        vals_f = np.take(_UINT8_TO_FP16, res_np, mode="clip")
    else:
        vals_f = res_np.astype(np.float32)
        vals_f -= np.float32(127.5)
        vals_f /= np.float32(127.5)
    patches = vals_f.reshape(3, pr // 2, 2, 16, pc // 2, 2, 16).transpose(1, 4, 2, 5, 0, 3, 6)
    output_np.reshape(pr * pc, 3, 2, 16, 16)[:, :, :, :, :] = patches.reshape(
        pr * pc, 3, 1, 16, 16
    )


class _WallFuture(Future):
    def cancel(self):
        ok = super().cancel()
        if ok:
            self.set_running_or_notify_cancel()
        return ok


_TV_RESIZE_FN = None
_TV_BICUBIC = None


def _resize_chw_single(chw, processor_size):
    """Run Torchvision bicubic antialias on one contiguous uint8 [3, H, W] tensor."""
    global _TV_RESIZE_FN, _TV_BICUBIC
    if _TV_RESIZE_FN is None:
        import torchvision.transforms.v2.functional as tvF
        from torchvision.transforms import InterpolationMode
        _TV_RESIZE_FN = tvF.resize
        _TV_BICUBIC = InterpolationMode.BICUBIC
    target = [int(processor_size[0]), int(processor_size[1])]
    return _TV_RESIZE_FN(
        chw, target, interpolation=_TV_BICUBIC, antialias=True
    ).contiguous()


def _submit_processor_resized_patches(values, sizes, processor_sizes, executor, dtype, output):
    """Both training resizes plus packing on the pool; returns all futures.

    Uses the bit-exact ARM64 C++ NEON two-stage resize+pack op when available
    (zero-copy Pillow row pointers + per-camera lazy JPEG decode overlap), with
    automatic fallback to PIL Stage-1 + Torchvision Stage-2 + C++ FP16 LUT pack.
    """
    if dtype not in (torch.float16, torch.float32):
        raise ValueError("Wall pixel dtype must be float32 or float16")
    neon_futures = _try_submit_neon_patches(
        values, sizes, processor_sizes, executor, dtype, output, stage2_mode=1
    )
    if neon_futures is not None:
        return neon_futures
    futures = []
    cam_futures = []
    submitted_futures = []
    offset = 0
    try:
        for image, (height, width), processor_size in zip(values, sizes, processor_sizes):
            count = processor_size[0] * processor_size[1] // 256
            cam_out = output[offset:offset + count]
            offset += count
            cam_future = _WallFuture()
            cam_futures.append(cam_future)
            futures.append(cam_future)

            def finish_camera(band_futs, h=height, w=width, psize=processor_size,
                              out_slice=cam_out, cfut=cam_future):
                try:
                    parts = [bf.result() for bf in band_futs]
                    with _worker_profile_scope("wall_qwen35_preprocess_resize"):
                        chw = _parts_to_chw_uint8(parts, h, w)
                        res_chw = _resize_chw_single(chw, psize)
                    _pack_chw_tensor(res_chw, dtype, out_slice)
                    cfut.set_result(None)
                except BaseException as exc:
                    if not cfut.done():
                        cfut.set_exception(exc)

            def launch_bands(img=image, h=height, w=width, finisher=finish_camera, cfut=cam_future):
                try:
                    band_ranges = _stage1_bands(img, h)
                    bfuts = [executor.submit(_resize_band, img, w, h, s, e)
                             for s, e in band_ranges]
                    rem = [len(bfuts)]
                    block = threading.Lock()

                    def _one_done(_, b_list=bfuts, r=rem, lk=block):
                        with lk:
                            r[0] -= 1
                            done_now = (r[0] == 0)
                        if done_now and not cfut.done():
                            try:
                                job = executor.submit(finisher, b_list)
                                def _prop(f, cf=cfut):
                                    if f.cancelled() and not cf.done():
                                        cf.set_exception(RuntimeError("Wall Stage-2 job cancelled"))
                                    elif f.exception() is not None and not cf.done():
                                        cf.set_exception(f.exception())
                                job.add_done_callback(_prop)
                            except BaseException as exc:
                                if not cfut.done():
                                    cfut.set_exception(exc)

                    for bf in bfuts:
                        bf.add_done_callback(_one_done)
                except BaseException as exc:
                    if not cfut.done():
                        cfut.set_exception(exc)

            img_dict = getattr(image, "__dict__", None)
            if img_dict is not None and "_im" in img_dict:
                is_lazy = img_dict["_im"] is None
            else:
                is_lazy = getattr(image, "im", True) is None
            if is_lazy:
                def decode_then_launch(img=image, starter=launch_bands, cfut=cam_future):
                    try:
                        img.load()
                    except BaseException as exc:
                        if not cfut.done():
                            cfut.set_exception(exc)
                        return
                    starter()
                dfut = executor.submit(decode_then_launch)
                submitted_futures.append(dfut)
                futures.append(dfut)
            else:
                image.load()
                launch_bands()

        return futures
    except BaseException as exc:
        for cf in cam_futures:
            if not cf.done():
                cf.set_exception(exc)
        for sf in submitted_futures:
            sf.cancel()
        if submitted_futures:
            wait(submitted_futures)
        raise

def _submit_image_resizes(values, sizes, executor):
    jobs = []
    futures = []
    try:
        for image, (height, width) in zip(values, sizes):
            # A power-of-two output height and integral quarter boundaries
            # preserve PIL's vertical sample centers exactly. Each resize
            # receives the FULL source image/halo: never crop the input.
            split = (
                image.mode == "RGB" and image.height >= 512
                and image.height % 4 == 0 and height >= 32
                and height & (height - 1) == 0
            )
            group = []
            if split:
                image.load()  # finish lazy decoding before concurrent reads
                for index in range(4):
                    future = executor.submit(
                        image.resize, (width, height // 4),
                        Image.Resampling.BICUBIC,
                        (0, index * (image.height // 4), image.width,
                         (index + 1) * (image.height // 4)),
                    )
                    group.append(future)
                    futures.append(future)
            else:
                future = executor.submit(_resize_camera, image)
                group.append(future)
                futures.append(future)
            jobs.append(((width, height), group))
        return jobs, futures
    except BaseException:
        for future in futures:
            future.cancel()
        wait(futures)
        raise


def _collect_image_resizes(jobs):
    images = []
    for size, group in jobs:
        if len(group) == 1:
            images.append(group[0].result())
        else:
            image = Image.new("RGB", size)
            for index, future in enumerate(group):
                image.paste(future.result(), (0, index * (size[1] // 4)))
            images.append(image)
    return images



@lru_cache(maxsize=64)
def _vision_position_template(height, width):
    # Shape-only immutable metadata, never an observation or request output.
    template = np.empty((3, height * width), dtype=np.int64)
    template[0] = 0
    template[1] = np.repeat(np.arange(height), width)
    template[2] = np.tile(np.arange(width), height)
    template.setflags(write=False)
    return template


@lru_cache(maxsize=_WALL_MROPE_CACHE_MAX)
def _cached_wall_mm_base(
    image_spans: tuple[tuple[int, int], ...],
    base_len: int,
) -> np.ndarray:
    """Immutable [1, base_len] int32 mm_token_type_ids base for fixed image spans."""
    arr = np.zeros((1, base_len), dtype=np.int32)
    for start, end in image_spans:
        arr[0, start:end] = 1
    arr.setflags(write=False)
    return arr


@lru_cache(maxsize=_WALL_MROPE_CACHE_MAX)
def _cached_wall_positions_base(
    image_spans: tuple[tuple[int, int], ...],
    grids_tuple: tuple[tuple[int, int, int], ...],
    base_len: int,
) -> tuple[np.ndarray, int]:
    """Immutable [3, 1, base_len] int64 M-RoPE base and constant rope_delta.

    Because every token after the final image span is a text/action token
    (type 0), slicing ``base[:, :, :seq_len]`` for any ``seq_len`` in
    ``[last_image_end, base_len]`` is bit-exact and ``rope_delta`` is invariant
    to the trailing text length.
    """
    if any(t != 1 or h % 2 or w % 2 for t, h, w in grids_tuple):
        raise ValueError("Wall M-RoPE requires single-frame even image grids")
    if len(image_spans) != len(grids_tuple):
        raise ValueError("Wall M-RoPE image/grid count mismatch")
    positions = np.empty((3, 1, base_len), dtype=np.int64)
    cursor = 0
    current = 0
    for (start, end), (_, grid_h, grid_w) in zip(image_spans, grids_tuple):
        if start < cursor or end <= start or end > base_len:
            raise ValueError("Wall M-RoPE image/grid count mismatch")
        if start > cursor:
            text_len = start - cursor
            positions[:, 0, cursor:start] = np.arange(current, current + text_len)
            current += text_len
        height, width = grid_h // 2, grid_w // 2
        span_len = end - start
        if span_len != height * width:
            raise ValueError("Wall image token/grid length mismatch")
        positions[:, 0, start:end] = _vision_position_template(height, width) + current
        current += max(height, width)
        cursor = end
    if cursor < base_len:
        tail_len = base_len - cursor
        positions[:, 0, cursor:base_len] = np.arange(current, current + tail_len)
        current += tail_len
    positions.setflags(write=False)
    return positions, int(current - base_len)


def _compute_wall_positions(
    fusion,
    compute,
    full,
    mm,
    grids,
    *,
    image_spans: tuple[tuple[int, int], ...] | None = None,
    grids_tuple: tuple[tuple[int, int, int], ...] | None = None,
    all_ones_mask: bool = False,
):
    """Equivalent batch-one image-only M-RoPE; preserve HF rope_deltas."""
    global _QWEN35_MODEL_CLS
    if _QWEN35_MODEL_CLS is None:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model
        _QWEN35_MODEL_CLS = Qwen3_5Model
    qwen_cls = _QWEN35_MODEL_CLS

    fusion_dict = getattr(fusion, "__dict__", ())
    fusion_type = type(fusion)
    if (
        getattr(compute, "__func__", None) is not qwen_cls.compute_3d_position_ids
        or getattr(compute, "__self__", None) is not fusion
        or "get_rope_index" in fusion_dict
        or "get_vision_position_ids" in fusion_dict
        or getattr(fusion_type, "get_rope_index", None) is not qwen_cls.get_rope_index
        or getattr(fusion_type, "get_vision_position_ids", None) is not qwen_cls.get_vision_position_ids
        or fusion.config.vision_config.spatial_merge_size != 2
        or full.input_ids.shape[0] != 1
        or (not all_ones_mask and not bool(full.attention_mask.numpy().all()))
    ):
        return compute(
            input_ids=full.input_ids, inputs_embeds=None,
            image_grid_thw=grids, video_grid_thw=None,
            attention_mask=full.attention_mask, past_key_values=None,
            mm_token_type_ids=mm,
        )
    if grids_tuple is None:
        grids_tuple = tuple(tuple(int(v) for v in row) for row in grids.tolist())
    if any(t != 1 or h % 2 or w % 2 for t, h, w in grids_tuple):
        raise ValueError("Wall M-RoPE requires single-frame even image grids")
    seq_len = int(mm.shape[1])
    if image_spans is None:
        types = mm.numpy()[0]
        if seq_len == 0:
            image_spans = ()
        else:
            boundaries = [0, *(np.flatnonzero(types[1:] != types[:-1]) + 1).tolist(), seq_len]
            found_spans: list[tuple[int, int]] = []
            for start, end in zip(boundaries, boundaries[1:]):
                token_type = int(types[start])
                if token_type == 1:
                    found_spans.append((start, end))
                elif token_type != 0:
                    raise ValueError("Wall M-RoPE image/grid count mismatch")
            image_spans = tuple(found_spans)
    last_img_end = image_spans[-1][1] if image_spans else 0
    if seq_len < last_img_end:
        raise ValueError("Wall M-RoPE image/grid count mismatch")
    base_len = MAX_SEQ_LENGTH if seq_len <= MAX_SEQ_LENGTH else seq_len
    base_positions, rope_delta = _cached_wall_positions_base(
        image_spans, grids_tuple, base_len
    )
    fusion.rope_deltas = torch.from_numpy(np.asarray([[rope_delta]], dtype=np.int64))
    return torch.from_numpy(base_positions[:, :, :seq_len].copy(order="C"))

def _use_numpy_image_inputs(image_processor):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
        Qwen2VLImageProcessor,
    )

    return (
        type(image_processor) is Qwen2VLImageProcessor
        and image_processor.patch_size == 16
        and image_processor.merge_size == 2
        and image_processor.temporal_patch_size == 2
        and image_processor.do_rescale
        and image_processor.do_normalize
        and image_processor.rescale_factor == 1.0 / 255.0
        and isinstance(image_processor.image_mean, (list, tuple))
        and isinstance(image_processor.image_std, (list, tuple))
        and tuple(image_processor.image_mean) == (0.5, 0.5, 0.5)
        and tuple(image_processor.image_std) == (0.5, 0.5, 0.5)
    )


def _numpy_image_inputs(image_processor, images, *, dtype=torch.float32, executor=None):
    """Exact CPU specialization of the admitted Torchvision image profile.

    Keep PIL's single BICUBIC resize. Normalize before duplicating the static
    frame's temporal plane, and materialize the final patch order just once.
    Unknown processors/settings retain their own reference implementation.
    """
    if dtype not in (torch.float32, torch.float16):
        raise ValueError("Wall pixel dtype must be float32 or float16")
    if not _use_numpy_image_inputs(image_processor):
        result = image_processor(images=images, return_tensors="pt")
        result["pixel_values"] = result["pixel_values"].to(dtype=dtype)
        return result

    if executor is not None and len(images) > 1:
        # Resizes have completed; reuse the same bounded pool for independent
        # camera packing. Include joins and final materialization in this call.
        futures = []
        try:
            for image in images:
                futures.append(executor.submit(
                    _numpy_image_inputs, image_processor, [image], dtype=dtype))
            parts = [future.result() for future in futures]
            return {
                "pixel_values": torch.from_numpy(np.concatenate(
                    [part["pixel_values"].numpy() for part in parts], axis=0)),
                "image_grid_thw": torch.from_numpy(np.concatenate(
                    [part["image_grid_thw"].numpy() for part in parts], axis=0)),
            }
        finally:
            for future in futures:
                future.cancel()
            wait(futures)

    grids = [(1, image.height // 16, image.width // 16) for image in images]
    pixels = np.empty((sum(h * w for _, h, w in grids), 1536),
                      dtype=np.float16 if dtype == torch.float16 else np.float32)
    offset = 0
    for image, (_, h, w) in zip(images, grids):
        # Torchvision fuses mean/std with 1/rescale_factor: (u8-127.5)/127.5.
        # Preserve the two FP32 operations; u8/255*2-1 rounds differently.
        if dtype == torch.float16:
            array = _UINT8_TO_FP16[np.asarray(image)]
        else:
            array = np.asarray(image, dtype=np.float32)
            array -= np.float32(127.5)
            array /= np.float32(127.5)
        spatial = array.reshape(h // 2, 2, 16, w // 2, 2, 16, 3)
        spatial = spatial.transpose(0, 3, 1, 4, 6, 2, 5)
        target = pixels[offset:offset + h * w].reshape(h // 2, w // 2, 2, 2, 3, 2, 16, 16)
        target[...] = spatial[..., None, :, :]
        offset += h * w
    return {
        "pixel_values": torch.from_numpy(pixels),
        "image_grid_thw": torch.tensor(grids, dtype=torch.int64),
    }


def _expand_wall_prefix(
    prefix: str,
    grids_tuple: tuple[tuple[int, int, int], ...],
    merge_length: int,
) -> str:
    expanded_prefix = prefix
    for grid_t, grid_h, grid_w in grids_tuple:
        count = grid_t * grid_h * grid_w // merge_length
        expanded_prefix = expanded_prefix.replace(
            "<|image_pad|>", "<|placeholder|>" * count, 1
        )
    # Keep expanded rows inert until every original camera placeholder has
    # been consumed; otherwise the next ``replace(..., 1)`` expands the first
    # image run again and shifts all following camera spans.
    return expanded_prefix.replace("<|placeholder|>", "<|image_pad|>")


def _is_ascii_space_separated_digits(text: str) -> bool:
    if not text or text[0] == " " or text[-1] == " " or "  " in text:
        return False
    for ch in text:
        if not ("0" <= ch <= "9" or ch == " "):
            return False
    return True


def _tokenize_wall_prompt(
    processor,
    *,
    prefix: str,
    expanded_prefix: str | None,
    postfix: str,
    grids: torch.Tensor,
    merge_length: int,
    action_horizon: int = ACTION_HORIZON,
    state_string: str | None = None,
    state_bins_values: list[int] | None = None,
    grids_tuple: tuple[tuple[int, int, int], ...] | None = None,
    return_fast_meta: bool = False,
):
    """Tokenize the live prompt with template-split incremental caching when admitted."""

    tokenizer = processor.tokenizer
    is_fast = bool(getattr(tokenizer, "is_fast", False))
    tensor_type = None if is_fast else "pt"
    if is_fast and not hasattr(processor, "_wall_prefix_plan"):
        _configure_atomic_action_suffix(processor)
    plan = getattr(processor, "_wall_prefix_plan", None)
    if grids_tuple is None:
        grids_tuple = tuple(tuple(int(v) for v in row) for row in grids.tolist())

    fast_meta = None
    if (
        tensor_type is None
        and isinstance(plan, _WallTokenizerPlan)
        and plan.tokenizer is tokenizer
        and plan.backend_tokenizer is tokenizer.backend_tokenizer
        and tokenizer.backend_tokenizer.padding is None
        and tokenizer.backend_tokenizer.truncation is None
    ):
        matched_scaffold = None
        matched_chunks = None
        for scaffold_str, chunks in plan.scaffolds.items():
            if prefix.startswith(scaffold_str):
                matched_scaffold = scaffold_str
                matched_chunks = chunks
                break
        if matched_scaffold is not None and matched_chunks is not None:
            # Level-2: exact Qwen3.5 digit-isolated template-split cache.
            if (
                plan.digit_split_ready
                and getattr(processor, "_wall_atomic_action_id", None) == plan.action_id
                and postfix == "<|action|>" * action_horizon
                and state_string is not None
                and (
                    (
                        state_bins_values is not None
                        and len(state_bins_values) > 0
                        and all(b >= 0 for b in state_bins_values)
                    )
                    or _is_ascii_space_separated_digits(state_string)
                )
            ):
                tail_len = len(_WALL_PROMPT_TAIL)
                state_end = len(prefix) - tail_len
                state_start = state_end - len(state_string)
                header_min = len(matched_scaffold) + len(_WALL_STATE_HEADER_SUFFIX)
                if (
                    state_start >= header_min
                    and prefix[state_end:] == _WALL_PROMPT_TAIL
                    and prefix[state_start:state_end] == state_string
                    and prefix[state_start - len(_WALL_STATE_HEADER_SUFFIX) : state_start]
                    == _WALL_STATE_HEADER_SUFFIX
                ):
                    inst_header = prefix[len(matched_scaffold) : state_start]
                    head_arr, image_spans, extra_image_id = plan.get_head(
                        matched_scaffold, matched_chunks, grids_tuple, merge_length, inst_header
                    )
                    if (
                        state_bins_values is not None
                        and all(0 <= b < 1024 for b in state_bins_values)
                    ):
                        bin_first = plan.bin_first
                        bin_next = plan.bin_next
                        state_ids = list(bin_first[state_bins_values[0]])
                        for bin_val in state_bins_values[1:]:
                            state_ids.extend(bin_next[bin_val])
                    else:
                        cmap = plan.char_to_id
                        state_ids = [cmap[ch] for ch in state_string]
                    tail_arr = plan.tail_arrays.get(action_horizon)
                    if tail_arr is None:
                        tail_arr = np.asarray(
                            plan.tail_ids + (plan.action_id,) * action_horizon,
                            dtype=np.int64,
                        )
                    head_len = int(head_arr.shape[0])
                    state_len = len(state_ids)
                    total_len = head_len + state_len + int(tail_arr.shape[0])
                    input_ids_np = np.empty((1, total_len), dtype=np.int64)
                    row = input_ids_np[0]
                    row[:head_len] = head_arr
                    row[head_len : head_len + state_len] = state_ids
                    row[head_len + state_len :] = tail_arr
                    attention_mask_np = np.ones((1, total_len), dtype=np.int64)
                    full = SimpleNamespace(
                        input_ids=torch.from_numpy(input_ids_np),
                        attention_mask=torch.from_numpy(attention_mask_np),
                    )
                    prefix_length = total_len - action_horizon
                    if not extra_image_id:
                        fast_meta = (image_spans, plan.image_id)
                    if return_fast_meta:
                        return full, prefix_length, fast_meta
                    return full, prefix_length

            # Level-1: scaffold-split fallback for non-Qwen fast tokenizers or
            # edge-case state strings (empty mask, negative bins, etc.).
            encoded = tokenizer.backend_tokenizer.encode_batch(
                [prefix[len(matched_scaffold) :] + postfix], add_special_tokens=False
            )[0]
            leading, _ = plan.get_leading(
                matched_scaffold, matched_chunks, grids_tuple, merge_length
            )
            full = SimpleNamespace(
                input_ids=[list(leading) + encoded.ids],
                attention_mask=[[1] * len(leading) + encoded.attention_mask],
            )
        else:
            if expanded_prefix is None:
                expanded_prefix = _expand_wall_prefix(prefix, grids_tuple, merge_length)
            full = tokenizer(
                [expanded_prefix + postfix],
                return_tensors=tensor_type,
                padding=True,
                padding_side="right",
                truncation=False,
            )
    else:
        if expanded_prefix is None:
            expanded_prefix = _expand_wall_prefix(prefix, grids_tuple, merge_length)
        full = tokenizer(
            [expanded_prefix + postfix],
            return_tensors=tensor_type,
            padding=True,
            padding_side="right",
            truncation=False,
        )
    atomic_id = getattr(processor, "_wall_atomic_action_id", None)
    if (
        tensor_type is None
        and atomic_id is not None
        and full.input_ids[0][-action_horizon:] == [atomic_id] * action_horizon
    ):
        # Cold admission proves the suffix tokens cannot consume prefix
        # whitespace or merge across the boundary. Check all action IDs live.
        prefix_length = len(full.input_ids[0]) - action_horizon
    else:
        if expanded_prefix is None:
            expanded_prefix = _expand_wall_prefix(prefix, grids_tuple, merge_length)
        prefix_tokens = tokenizer(
            [expanded_prefix],
            return_tensors=tensor_type,
            padding=False,
            truncation=False,
        )
        prefix_length = (
            len(prefix_tokens.input_ids[0])
            if tensor_type is None
            else int(prefix_tokens.input_ids.shape[1])
        )
    if tensor_type is None:
        # Materialize known batch-one int64 arrays without recursive Python
        # flatten/dispatch in HF's generic conversion.
        full = SimpleNamespace(
            input_ids=torch.from_numpy(np.asarray(full.input_ids, dtype=np.int64)),
            attention_mask=torch.from_numpy(
                np.asarray(full.attention_mask, dtype=np.int64)
            ),
        )
    if return_fast_meta:
        return full, prefix_length, fast_meta
    return full, prefix_length


def prepare_wall_qwen35_input(
    processor,
    model,
    *,
    images: Mapping[str, Image.Image | str | Path],
    instruction: str | Mapping[str, Any],
    state: Any,
    state_min: torch.Tensor,
    state_delta: torch.Tensor,
    dataset_key: str,
    robot_id: str | int = DEFAULT_ROBOT_ID,
    agent_pos_mask: Any | None = None,
    dof_mask: Any | None = None,
    camera_names: Sequence[str] = DEFAULT_CAMERAS,
    max_seq_length: int = MAX_SEQ_LENGTH,
    image_executor: Executor | None = None,
    pixel_dtype: torch.dtype = torch.float32,
    image_preprocessor=None,
    action_horizon: int = ACTION_HORIZON,
    state_bins: int = STATE_BINS,
    image_targets: tuple[int, int, int] = (224, 224, 224),
    normalizer_clamp: bool | None = None,
    profile=None,
) -> WallQwen35PreparedInput:
    """Prepare one exact-profile request; policy image processing uses CPU.

    ``image_preprocessor`` is an explicit injection point for standalone
    diagnostics. The Wall policy does not install the quarantined RPU prototype.
    """

    if dataset_key != "x2_normal":
        raise ValueError(
            "initial Wall Qwen3.5 profile requires dataset_key='x2_normal'"
        )

    if profile is not None:
        action_horizon, state_bins, image_targets = (
            profile.action_horizon, profile.state_bins, profile.image_targets
        )
    embodiment_name = None if profile is None else profile.embodiment_name
    frequency_hz = 32 if profile is None else profile.frequency_hz
    if normalizer_clamp is None:
        resolved_clamp = (
            True if profile is None else bool(getattr(profile, "normalizer_clamp", True))
        )
    else:
        resolved_clamp = bool(normalizer_clamp)
    if tuple(image_targets) != (224, 224, 224):
        raise ValueError("Wall image execution admits three 224-long-edge targets")

    values = []
    for name in camera_names:
        if name not in images:
            raise KeyError(f"missing camera image {name!r}")
        values.append(images[name])

    image_processor = processor.image_processor
    patch_size = int(getattr(image_processor, "patch_size", 0) or 0)
    merge_size = int(getattr(image_processor, "merge_size", 0) or 0)
    if patch_size * merge_size != 32:
        raise ValueError(
            "Wall Qwen3.5 image processor requires patch_size * merge_size = 32, "
            f"got {patch_size} * {merge_size}"
        )
    if not hasattr(image_processor, "do_resize"):
        raise ValueError(
            "Wall Qwen3.5 image processor has no do_resize switch; cannot "
            "enforce Dataset-V2 single-stage image resampling"
        )
    second_resize = bool(getattr(profile, "image_processor_resize", False))
    if not second_resize:
        image_processor.do_resize = False
    image_futures = None
    _restore_torch_threads = None
    if second_resize:
        if not getattr(profile, "uses_v1010_envelope", False) or image_preprocessor is not None:
            raise ValueError("second-stage image resize is private to the exact CES v1010 CPU pipeline")
        if getattr(image_processor, "do_resize", None) is not True:
            raise ValueError("CES v1010 image processor must retain do_resize=True")
        expected_grids = [[1, 14, 22], [1, 14, 20], [1, 14, 20]]
        if (image_executor is not None
                and all(isinstance(value, Image.Image) for value in values)
                and int(getattr(image_processor, "resample", Image.Resampling.BICUBIC))
                == int(Image.Resampling.BICUBIC)):
            # Same two resizes as the processor (Dataset-V2 PIL bands, then its
            # Torchvision bicubic antialias in uint8), packed on the pool while
            # text and M-RoPE run. Grid metadata depends only on dimensions.
            min_pixels, max_pixels = _processor_bounds(image_processor)
            sizes = [_dataset_v2_size(value.size) for value in values]
            processor_sizes = [_processor_size(h, w, min_pixels=min_pixels, max_pixels=max_pixels)
                               for h, w in sizes]
            grids = torch.tensor([(1, h // patch_size, w // patch_size)
                                  for h, w in processor_sizes], dtype=torch.int64)
            if grids.tolist() != expected_grids:
                raise ValueError("CES v1010 source envelope requires camera grids 14x22,14x20,14x20 in canonical order")
            pixel_tensor = torch.empty(
                (sum(h * w // 256 for h, w in processor_sizes), 1536), dtype=pixel_dtype)
            if not _use_neon_preprocess():
                _cur_threads = torch.get_num_threads()
                _cap_threads = min(8, os.cpu_count() or 8)
                if _cur_threads > _cap_threads:
                    torch.set_num_threads(_cap_threads)
                    _restore_torch_threads = _cur_threads
            image_futures = _submit_processor_resized_patches(
                values, sizes, processor_sizes, image_executor, pixel_dtype, pixel_tensor.numpy())
        else:
            # Reference: the checkpoint-owned HF processor, serial.
            with _profile_scope("wall_qwen35_preprocess_resize"):
                ordered_images = [_resize_camera(value) for value in values]
            with _profile_scope("wall_qwen35_preprocess_processor_second_resize"):
                image_inputs = image_processor(
                    images=ordered_images, do_resize=True, return_tensors="pt"
                )
                image_inputs["pixel_values"] = image_inputs["pixel_values"].to(dtype=pixel_dtype)
            grids = image_inputs["image_grid_thw"]
            if grids.tolist() != expected_grids:
                raise ValueError("CES v1010 source envelope requires camera grids 14x22,14x20,14x20 in canonical order")
    elif image_preprocessor is not None:
        sizes = []
        for value in values:
            if isinstance(value, (str, Path)):
                with Image.open(value) as image:
                    sizes.append(_dataset_v2_size(image.size))
            else:
                sizes.append(_dataset_v2_size(value.size))
        grids = torch.tensor([(1, h // patch_size, w // patch_size)
                              for h, w in sizes], dtype=torch.int64)
        image_inputs = {"pixel_values": image_preprocessor(values, sizes)}
    elif (
        image_executor is not None
        and _use_numpy_image_inputs(image_processor)
        and all(isinstance(value, Image.Image) for value in values)
    ):
        # Grid metadata depends only on dimensions, so text and M-RoPE can run
        # while PIL releases the GIL for the three independent resizes.
        sizes = [_dataset_v2_size(value.size) for value in values]
        grids = torch.tensor([(1, h // patch_size, w // patch_size)
                              for h, w in sizes], dtype=torch.int64)
        pixel_tensor = torch.empty((sum(h * w // 256 for h, w in sizes), 1536), dtype=pixel_dtype)
        image_futures = _submit_image_patches(
            values, sizes, image_executor, pixel_dtype, pixel_tensor.numpy())
    else:
        with _profile_scope("wall_qwen35_preprocess_resize"):
            ordered_images = [_resize_camera(value) for value in values]
        with _profile_scope("wall_qwen35_preprocess_fp16_normalize_patch_pack"):
            image_inputs = _numpy_image_inputs(
                image_processor,
                ordered_images,
                dtype=pixel_dtype,
                executor=image_executor,
            )
        grids = image_inputs["image_grid_thw"]

    # State preparation runs after the image jobs are submitted: the pool is
    # already busy with band resizes while text and M-RoPE work proceeds here.
    with _profile_scope("wall_qwen35_preprocess_state_preparation"):
        apos_mask = _mask26(agent_pos_mask, name="agent_pos_mask")
        action_mask = _mask26(dof_mask, name="dof_mask")
        normalized = normalize_vector(
            state, state_min, state_delta, name="state", clamp=resolved_clamp
        )
        state_bins_values = _digitize_state_bins(normalized, apos_mask, bins=state_bins)
        state_string = " ".join(map(str, state_bins_values))
        prefix, postfix = build_prompt(
            instruction, camera_names, state_string=state_string,
            dataset_key=dataset_key, robot_id=robot_id, action_horizon=action_horizon,
            embodiment_name=embodiment_name, frequency_hz=frequency_hz,
        )

    try:
        if prefix.count("<|image_pad|>") != len(grids):
            raise ValueError("image placeholder/grid count mismatch")
        merge_length = merge_size ** 2
        grids_tuple = tuple(tuple(int(v) for v in row) for row in grids.tolist())
        with _profile_scope("wall_qwen35_preprocess_tokenizer"):
            full, prefix_length, fast_meta = _tokenize_wall_prompt(
                processor,
                prefix=prefix,
                expanded_prefix=None,
                postfix=postfix,
                grids=grids,
                merge_length=merge_length,
                action_horizon=action_horizon,
                state_string=state_string,
                state_bins_values=state_bins_values,
                grids_tuple=grids_tuple,
                return_fast_meta=True,
            )
        prefix_limit = int(getattr(profile, "max_prefix_length", MAX_ACTION_PREFIX_LENGTH))
        if prefix_length > prefix_limit:
            raise ValueError(
                "Wall Qwen3.5 initial RPU action profile admits at most "
                f"{prefix_limit} prefix tokens, got {prefix_length}"
            )
        total_len = int(full.input_ids.shape[1])
        logical_len = total_len if fast_meta is not None else int(full.attention_mask.numpy().sum())
        if logical_len > int(max_seq_length):
            raise ValueError(
                f"inference input length {logical_len} exceeds profile {max_seq_length}"
            )
        if total_len - prefix_length != action_horizon:
            raise ValueError("tokenizer did not encode each <|action|> as one token")

        if fast_meta is not None:
            image_spans, _ = fast_meta
            mm_base_len = MAX_SEQ_LENGTH if total_len <= MAX_SEQ_LENGTH else total_len
            mm = torch.from_numpy(
                _cached_wall_mm_base(image_spans, mm_base_len)[:, :total_len].copy(order="C")
            )
        else:
            image_spans = None
            tokenizer = processor.tokenizer
            image_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
            mm = torch.from_numpy((full.input_ids.numpy() == image_id).astype(np.int32))
        position_ids = None
        fusion = getattr(model, "model", model)
        compute = getattr(fusion, "compute_3d_position_ids", None)
        with _profile_scope("wall_qwen35_preprocess_mrope"):
            if callable(compute):
                position_ids = _compute_wall_positions(
                    fusion,
                    compute,
                    full,
                    mm,
                    grids,
                    image_spans=image_spans,
                    grids_tuple=grids_tuple,
                    all_ones_mask=(fast_meta is not None),
                )
        if image_futures is not None:
            # Future order is camera then merge-row band, exactly the flattened
            # spatial patch order. No intermediate image assembly or second pool.
            for future in image_futures:
                future.result()
            image_inputs = {"pixel_values": pixel_tensor}
        action_pos = None if position_ids is None else position_ids[..., prefix_length:]
        return WallQwen35PreparedInput(
            input_ids=full.input_ids.contiguous(),
            attention_mask=full.attention_mask.contiguous(),
            mm_token_type_ids=mm.contiguous(),
            pixel_values=image_inputs["pixel_values"].contiguous(),
            image_grid_thw=grids.contiguous(),
            full_position_ids=position_ids,
            prefix_length=prefix_length,
            action_position_ids=action_pos,
            normalized_state=normalized.contiguous(),
            agent_pos_mask=apos_mask,
            dof_mask=action_mask,
            dataset_key=dataset_key,
        )
    finally:
        # On rejection, finish outstanding reads before returning control to a
        # caller that may immediately reuse/mutate its image buffers.
        if image_futures is not None:
            for future in image_futures:
                future.cancel()
            wait(image_futures)
        if _restore_torch_threads is not None:
            torch.set_num_threads(_restore_torch_threads)



__all__ = [
    "ACTION_HORIZON",
    "CHECKPOINT_VOCAB_SIZE",
    "DEFAULT_CAMERAS",
    "DEFAULT_ROBOT_ID",
    "MAX_ACTION_PREFIX_LENGTH",
    "WALL_PREFILL_GRAPH_MAX_ENTRIES",
    "WALL_PREFIX_BUCKETS",
    "MAX_SEQ_LENGTH",
    "PROFILE_MASK",
    "STATE_DIM",
    "WallQwen35PreparedInput",
    "build_prompt",
    "digitize_state",
    "extend_flow_tokenizer",
    "normalize_vector",
    "prepare_wall_qwen35_input",
    "resize_dataset_v2_image",
    "smart_resize",
]
