"""Public controlled-evaluation facade for the private Wall Qwen3.5 policy.

This entry point is intentionally bound to one checkpoint profile.  It is not
an architecture-wide Qwen3.5 support claim: the vision tower remains
numeric-blocked and requires an explicit controlled-evaluation opt-in.
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Mapping, Sequence
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np
import torch


_CAMERA_NAMES = (
    "face_view",
    "left_wrist_view",
    "right_wrist_view",
)
_DATASET_KEYS = frozenset({"x2_normal"})
_ACTION_DIM = 26
_ACTION_HORIZON = 32
_MAX_SEQ_LEN = 780
_ROBOT_ID = "10070"
_PROFILE_MASK = (1.0,) * 20 + (0.0,) * 6


def _finite_vector(value: Any, *, name: str, binary: bool = False) -> torch.Tensor:
    try:
        tensor = (value if isinstance(value, torch.Tensor) and value.dtype == torch.float32
                  else torch.as_tensor(value, dtype=torch.float32))
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"WallQwen35Policy {name} must be tensor-like") from exc
    if tensor.device.type != "cpu":
        raise ValueError(f"WallQwen35Policy {name} must be on CPU")
    tensor = tensor if tensor.ndim == 1 and tensor.is_contiguous() else tensor.reshape(-1).contiguous()
    if tensor.numel() != _ACTION_DIM:
        raise ValueError(
            f"WallQwen35Policy {name} must contain {_ACTION_DIM} values, "
            f"got {tensor.numel()}"
        )
    array = (tensor.detach().resolve_neg().numpy() if tensor.requires_grad or tensor.is_neg() else tensor.numpy())
    if not bool(np.isfinite(array).all()):
        raise ValueError(f"WallQwen35Policy {name} must contain only finite values")
    if binary and not bool(((array == 0) | (array == 1)).all()):
        raise ValueError(f"WallQwen35Policy {name} must contain only 0 or 1")
    return tensor


def _finite_initial_noise(value: Any, action_horizon: int = _ACTION_HORIZON) -> torch.Tensor:
    try:
        tensor = (value if isinstance(value, torch.Tensor) and value.dtype == torch.float32
                  else torch.as_tensor(value, dtype=torch.float32))
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(
            "WallQwen35Policy initial_noise must be tensor-like"
        ) from exc
    if tensor.device.type != "cpu":
        raise ValueError("WallQwen35Policy initial_noise must be on CPU")
    if tuple(tensor.shape) == (action_horizon, _ACTION_DIM):
        tensor = tensor.unsqueeze(0)
    if tuple(tensor.shape) != (1, action_horizon, _ACTION_DIM):
        raise ValueError(
            f"WallQwen35Policy initial_noise must have shape [{action_horizon},26] or "
            f"[1,{action_horizon},26], got {tuple(tensor.shape)}"
        )
    array = (tensor.detach().resolve_neg().numpy() if tensor.requires_grad or tensor.is_neg() else tensor.numpy())
    if not bool(np.isfinite(array).all()):
        raise ValueError(
            "WallQwen35Policy initial_noise must contain only finite values"
        )
    return (tensor.contiguous().clone() if tensor.requires_grad else
            torch.from_numpy(np.array(array, copy=True, order="C")))


def _camera_mapping(images: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(images, Mapping):
        raise ValueError(
            "WallQwen35Policy images must be a mapping keyed by the three "
            "canonical camera names"
        )
    missing = [name for name in _CAMERA_NAMES if name not in images]
    extra = sorted(set(images) - set(_CAMERA_NAMES))
    if missing or extra:
        raise ValueError(
            "WallQwen35Policy images must contain exactly "
            f"{list(_CAMERA_NAMES)}; missing={missing}, extra={extra}"
        )
    return {name: images[name] for name in _CAMERA_NAMES}


@dataclasses.dataclass(frozen=True)
class WallQwen35ActionOutput:
    """One physical-unit action chunk returned on CPU.

    ``actions`` is contiguous FP32 with shape ``[1, action_horizon, 26]``.  It has already
    been de-normalized with the checkpoint's selected dataset statistics.
    """

    actions: torch.Tensor
    actions_norm: torch.Tensor | None = None
    prefix_length: int | None = None
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)


class WallQwen35Policy:
    """Exact-checkpoint Wall Qwen3.5 flow policy for controlled RPU evaluation."""

    def __init__(self) -> None:
        raise RuntimeError(
            "WallQwen35Policy() is not a public constructor; use "
            "WallQwen35Policy.from_checkpoint(...).to('rpu')"
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | os.PathLike[str],
        *,
        dataset_key: str = "x2_normal",
        robot_id: str | int = _ROBOT_ID,
        camera_names: Sequence[str] = _CAMERA_NAMES,
        max_seq_len: int = _MAX_SEQ_LEN,
        allow_numeric_blocked_vision: bool = False,
        rtc_enabled: bool = False,
        num_flow_steps: int | None = None,
        action_precision: str | None = None,
        vision_precision: str | None = None,
        lang_precision: str | None = None,
    ) -> "WallQwen35Policy":
        """Validate and bind an admitted checkpoint without loading weights.

        ``action_precision`` (default: ``RPU_WALL_QWEN35_ACTION_PRECISION`` or
        ``"fp16"``) selects ``"mxint8"`` W8A16 Action GEMMs (FP16 activations,
        MXINT8 weights); the device quantizes the installed FP16 weights during
        ``to('rpu')``. The language prefill GEMMs have no MXINT8 path and stay
        FP16 regardless of this setting.

        ``vision_precision`` (default: ``RPU_WALL_QWEN35_VISION_PRECISION``,
        else the Action precision environment, else ``"fp16"``) does the same
        for the vision tower + merger GEMMs (fused QKV+RoPE, up+GELU, o, down,
        merger fc1+GELU, merger fc2).
        """
        if not isinstance(dataset_key, str) or dataset_key not in _DATASET_KEYS:
            raise ValueError(
                "WallQwen35Policy initial profile requires dataset_key='x2_normal'"
            )
        if isinstance(robot_id, bool) or not isinstance(robot_id, (str, Integral)):
            raise ValueError("WallQwen35Policy robot_id must be '10070'")
        robot_id = str(robot_id)
        if robot_id != _ROBOT_ID:
            raise ValueError(
                f"WallQwen35Policy initial profile requires robot_id={_ROBOT_ID!r}"
            )
        if isinstance(camera_names, (str, bytes)) or tuple(camera_names) != _CAMERA_NAMES:
            raise ValueError(
                "WallQwen35Policy initial profile requires camera_names="
                f"{_CAMERA_NAMES!r}"
            )
        if (
            isinstance(max_seq_len, bool)
            or not isinstance(max_seq_len, Integral)
            or int(max_seq_len) != _MAX_SEQ_LEN
        ):
            raise ValueError(
                f"WallQwen35Policy initial profile requires max_seq_len={_MAX_SEQ_LEN}"
            )
        if not isinstance(allow_numeric_blocked_vision, bool):
            raise ValueError(
                "WallQwen35Policy allow_numeric_blocked_vision must be bool"
            )
        from rpu_backend.adapters.wall_qwen35.execution import resolve_wall_qwen35_opt
        opt = resolve_wall_qwen35_opt()
        if type(rtc_enabled) is not bool:
            raise ValueError("rtc_enabled must be bool")
        if rtc_enabled and not opt:
            raise ValueError("RTC requires WALL_QWEN35_OPT=1")
        from rpu_backend.adapters.wall_qwen35.action import validate_wall_num_flow_steps
        if num_flow_steps is not None:
            num_flow_steps = validate_wall_num_flow_steps(num_flow_steps)

        checkpoint_path = Path(checkpoint).expanduser().resolve()
        from rpu_backend.adapters.wall_qwen35.checkpoint import (
            preflight_wall_qwen35_checkpoint,
        )

        profile = preflight_wall_qwen35_checkpoint(checkpoint_path)
        if getattr(profile, "profile", None) is not None and profile.profile.action_horizon == 16 and not opt:
            raise ValueError("Wall horizon 16 requires WALL_QWEN35_OPT=1")
        from rpu_backend.adapters.wall_qwen35 import mxint8 as action_mxint8
        action_precision = action_mxint8.resolve_precision(action_precision)
        if (action_precision == "mxint8" and getattr(getattr(profile, "profile", None), "name", "")
                not in action_mxint8.SUPPORTED_PROFILES):
            raise ValueError(f"MXINT8 Action supports only {action_mxint8.SUPPORTED_PROFILES}")
        vision_precision = action_mxint8.resolve_vision_precision(vision_precision)
        if (vision_precision == "mxint8" and getattr(getattr(profile, "profile", None), "name", "")
                not in action_mxint8.VISION_SUPPORTED_PROFILES):
            raise ValueError(
                "MXINT8 vision tower supports only "
                f"{action_mxint8.VISION_SUPPORTED_PROFILES}")
        lang_precision = action_mxint8.resolve_lang_precision(lang_precision)
        instance = cls.__new__(cls)
        instance._checkpoint = checkpoint_path
        instance._profile = profile
        instance._dataset_key = dataset_key
        instance._robot_id = robot_id
        instance._camera_names = _CAMERA_NAMES
        instance._max_seq_len = _MAX_SEQ_LEN
        instance._allow_numeric_blocked_vision = allow_numeric_blocked_vision
        instance._wall_qwen35_opt = opt
        instance._rtc_enabled = rtc_enabled
        instance._action_precision = action_precision
        instance._vision_precision = vision_precision
        instance._lang_precision = lang_precision
        instance._num_flow_steps = (num_flow_steps if num_flow_steps is not None
                                   else getattr(getattr(profile, "profile", None), "default_num_flow_steps", 10))
        instance._runtime = None
        instance._install_started = False
        instance._closed = False
        return instance

    @property
    def camera_names(self) -> tuple[str, str, str]:
        return self._camera_names

    @property
    def action_dim(self) -> int:
        return _ACTION_DIM

    @property
    def action_horizon(self) -> int:
        return self.checkpoint_profile.action_horizon

    @property
    def num_flow_steps(self) -> int:
        return getattr(self, "_num_flow_steps", self.checkpoint_profile.inference_steps)

    @property
    def checkpoint_profile(self):
        from rpu_backend.adapters.wall_qwen35.profile import LEGACY_PROFILE
        return getattr(self._profile, "profile", LEGACY_PROFILE)

    @property
    def robot_id(self) -> str:
        return self._robot_id

    @property
    def action_precision(self) -> str:
        """Resolved Action GEMM precision, after any MXINT8 fallback."""
        return self._action_precision

    @property
    def vision_precision(self) -> str:
        """Resolved vision GEMM precision, after any MXINT8 fallback."""
        return self._vision_precision

    @property
    def lang_precision(self) -> str:
        """Resolved language prefill GEMM precision."""
        return getattr(self, "_lang_precision", "fp16")

    def to(self, device: str | torch.device) -> "WallQwen35Policy":
        if str(device) != "rpu":
            raise ValueError("WallQwen35Policy supports only .to('rpu')")
        if self._closed:
            raise RuntimeError("WallQwen35Policy is closed")
        if self._runtime is not None:
            return self
        if self._install_started:
            raise RuntimeError(
                "WallQwen35Policy installation was already attempted; create a "
                "fresh policy after a failed irreversible weight transform"
            )
        if not self._allow_numeric_blocked_vision:
            raise RuntimeError(
                "Wall Qwen3.5 uses the experimental/numeric-blocked Qwen3.5 "
                "vision path. Recreate the policy with "
                "allow_numeric_blocked_vision=True for controlled evaluation."
            )

        from rpu_backend.adapters.wall_qwen35.execution import configure_wall_qwen35_execution
        from rpu_backend.adapters.wall_qwen35.action import require_wall_fp16_loop_runtime
        configure_wall_qwen35_execution(
            self._wall_qwen35_opt,
            **({"rtc_enabled": True} if self._rtc_enabled else {}),
        )
        require_wall_fp16_loop_runtime(self.action_horizon, **(
            {"num_flow_steps": self.num_flow_steps} if self.num_flow_steps != 10 else {}
        ))
        rtc_options = {}
        if self.num_flow_steps != 10:
            rtc_options["num_flow_steps"] = self.num_flow_steps
        if self._rtc_enabled:
            from rpu_backend.adapters.wall_qwen35.action import require_wall_rtc_runtime
            require_wall_rtc_runtime(self.action_horizon)
            rtc_options["rtc_enabled"] = True
        if getattr(self, "_action_precision", "fp16") == "mxint8":
            rtc_options["action_precision"] = "mxint8"
        if getattr(self, "_vision_precision", "fp16") != "fp16":
            rtc_options["vision_precision"] = self._vision_precision
        if getattr(self, "_lang_precision", "fp16") != "fp16":
            rtc_options["lang_precision"] = self._lang_precision
        self._install_started = True
        from rpu_backend.adapters.wall_qwen35.runtime import WallQwen35Runtime

        runtime = WallQwen35Runtime.from_checkpoint(
            self._checkpoint,
            profile=self._profile,
            dataset_key=self._dataset_key,
            robot_id=self._robot_id,
            camera_names=self._camera_names,
            max_seq_len=self._max_seq_len,
            allow_numeric_blocked_vision=True,
            wall_qwen35_opt=self._wall_qwen35_opt,
            **rtc_options,
        )
        self._runtime = runtime.to("rpu")
        return self

    def predict_action_chunk(
        self,
        *,
        images: Mapping[str, Any],
        instruction: str | Mapping[str, str],
        proprioception: Any,
        agent_pos_mask: Any | None = None,
        dof_mask: Any | None = None,
        noise_seed: int | None = None,
        initial_noise: Any | None = None,
        rtc_prefix_actions: Any | None = None,
        inference_delay: int = 0,
    ) -> WallQwen35ActionOutput:
        if self._runtime is None or self._closed:
            raise RuntimeError(
                "WallQwen35Policy must be live; call .to('rpu') before inference"
            )
        ordered_images = _camera_mapping(images)
        state = _finite_vector(proprioception, name="proprioception")
        state_mask = (
            torch.from_numpy(np.asarray(_PROFILE_MASK, dtype=np.float32))
            if agent_pos_mask is None
            else _finite_vector(agent_pos_mask, name="agent_pos_mask", binary=True)
        )
        action_mask = (
            torch.from_numpy(np.asarray(_PROFILE_MASK, dtype=np.float32))
            if dof_mask is None
            else _finite_vector(dof_mask, name="dof_mask", binary=True)
        )
        if not np.array_equal(state_mask.numpy(force=True), _PROFILE_MASK):
            raise ValueError(
                "WallQwen35Policy agent_pos_mask must be [1]*20 + [0]*6"
            )
        if not np.array_equal(action_mask.numpy(force=True), _PROFILE_MASK):
            raise ValueError("WallQwen35Policy dof_mask must be [1]*20 + [0]*6")
        if noise_seed is not None and (
            isinstance(noise_seed, bool) or not isinstance(noise_seed, Integral)
        ):
            raise ValueError("WallQwen35Policy noise_seed must be an integer or None")
        if initial_noise is not None and noise_seed is not None:
            raise ValueError(
                "WallQwen35Policy accepts either noise_seed or initial_noise, not both"
            )
        explicit_noise = (
            None if initial_noise is None else _finite_initial_noise(initial_noise, self.action_horizon)
        )
        resolved_noise_seed = (
            0 if initial_noise is None and noise_seed is None else noise_seed
        )
        if not isinstance(instruction, (str, Mapping)):
            raise ValueError(
                "WallQwen35Policy instruction must be a string or task/detail mapping"
            )
        from rpu_backend.adapters.wall_qwen35.rtc import validate_rtc_prefix
        rtc_prefix, delay = validate_rtc_prefix(
            rtc_prefix_actions, inference_delay, enabled=self._rtc_enabled, action_horizon=self.action_horizon,
            max_delay=self.checkpoint_profile.rtc_max_delay,
        )
        rtc_options = ({"rtc_prefix_actions": rtc_prefix, "inference_delay": delay}
                       if delay else {})

        result = self._runtime.predict_action_chunk(
            images=ordered_images,
            instruction=instruction,
            proprioception=state,
            agent_pos_mask=state_mask,
            dof_mask=action_mask,
            noise_seed=(
                None
                if resolved_noise_seed is None
                else int(resolved_noise_seed)
            ),
            initial_noise=explicit_noise,
            **rtc_options,
        )
        if isinstance(result, WallQwen35ActionOutput):
            output = result
        elif isinstance(result, Mapping):
            output = WallQwen35ActionOutput(**result)
        else:
            output = WallQwen35ActionOutput(actions=result)
        actions = output.actions.detach().to(device="cpu", dtype=torch.float32)
        if tuple(actions.shape) != (1, self.action_horizon, _ACTION_DIM):
            raise RuntimeError(
                "Wall Qwen3.5 runtime returned an invalid action shape: "
                f"{tuple(actions.shape)}"
            )
        if not bool(torch.isfinite(actions).all()):
            raise RuntimeError("Wall Qwen3.5 runtime returned non-finite actions")
        actions_norm = output.actions_norm
        if actions_norm is not None:
            actions_norm = actions_norm.detach().to(
                device="cpu", dtype=torch.float32
            ).contiguous().clone()
        return dataclasses.replace(
            output,
            actions=actions.contiguous().clone(),
            actions_norm=actions_norm,
        )

    infer = predict_action_chunk

    def close(self) -> None:
        if self._closed:
            return
        runtime = self._runtime
        close = getattr(runtime, "close", None)
        if callable(close):
            close()
        self._runtime = None
        self._closed = True

    def __enter__(self) -> "WallQwen35Policy":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        del exc_type, exc, traceback
        self.close()


__all__ = ["WallQwen35ActionOutput", "WallQwen35Policy"]
