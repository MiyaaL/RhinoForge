"""Checkpoint-owned inference semantics for the exact admitted Wall profiles.

Reading configuration does not admit weights; checkpoint.py owns exact asset
hashes and the process-local admission capability.
"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import yaml


@dataclass(frozen=True, slots=True)
class WallQwen35Profile:
    name: str = "tr038-h32"
    action_horizon: int = 32
    action_dim: int = 26
    state_bins: int = 256
    inference_steps: int = 10
    image_targets: tuple[int, int, int] = (224, 224, 224)
    rtc_rope_gap: int = 0
    rtc_max_delay: int = 8
    action_normalizer_per_step: bool = False
    use_state_string_representation: bool = True
    has_propri_projection: bool = True
    max_seq_length: int = 780
    embodiment_name: str = "X2 ex001_desktop"
    frequency_hz: int = 32
    # The two historical profiles retain their original single-resize contract.
    image_processor_resize: bool = False
    max_prefix_length: int = 384
    normalizer_clamp: bool = True

    @property
    def prefix_buckets(self) -> tuple[int, ...]:
        buckets = list(range(64, self.max_prefix_length + 1, 64))
        if self.max_prefix_length >= 512 and 464 not in buckets:
            buckets.insert(buckets.index(512), 464)
        return tuple(buckets)

    @property
    def uses_v1010_envelope(self) -> bool:
        """True for H16 profiles sharing the 868-patch / 512-prefix v1010 runtime envelope."""
        return self.name in ("ces-v1010-h16", "yicheng-v1116-h16")

    @property
    def default_num_flow_steps(self) -> int:
        # CES and Yicheng keep saved scheduler steps at ten; serving overrides it to eight.
        return 8 if self.uses_v1010_envelope else self.inference_steps

    @property
    def fp16_residual_scale(self) -> int:
        """Backend FP16 layout choice, not a saved training hyperparameter.

        The admitted mid-training weights exceed FP16 range with the legacy
        residual /4 representation. Checkpoint semantics stay unchanged.
        """
        return 256 if self.action_horizon == 16 else 4

    @property
    def fp16_action_down_scale(self) -> int:
        """Backend FP16 layout choice: Action down_proj stored /D, MLP gate *D.

        The TP8 reduce writes the full down_proj sum in FP16 before the residual
        gate. CES v1010 reaches about 96k there in FP32 (layer 23), above the
        FP16 maximum. Historical profiles keep their certified layout.
        """
        return 4 if self.uses_v1010_envelope else 1

    @property
    def fp16_action_up_scale(self) -> int:
        """Backend FP16 layout choice: Action up_proj stored /U, MLP gate *U.

        Yicheng v1116 layer 23 silu(gate)*up reaches ~77k (> FP16 max 65504)
        and down_proj reaches ~377k (> 4*65504). Scaling up_proj /4 alongside
        down_proj /4 brings silu*up to ~19k and down_proj to ~24k via exact
        power-of-two exponent shifts; historical profiles keep 1.
        """
        return 4 if self.name == "yicheng-v1116-h16" else 1

    @property
    def fp16_residual_extra_scale(self) -> int:
        """Additional power-of-two residual stream divisor for wide-norm checkpoints.

        Yicheng v1116 layer 23 residual reaches ~47M (~185k after S256 > FP16
        max 65504). Dividing W1 and residual gates by an extra 8 (effective
        S2048) keeps the native S256 kernel intact and brings layer 23 residual
        to ~23k while mean(x^2) >> eps*64 across layers; historical profiles
        keep 1.
        """
        return 8 if self.name == "yicheng-v1116-h16" else 1


LEGACY_PROFILE = WallQwen35Profile()
MIDTRAIN_PROFILE = WallQwen35Profile(
    name="v0929-h16", action_horizon=16, state_bins=512,
    rtc_rope_gap=10, action_normalizer_per_step=True,
    has_propri_projection=False,
    embodiment_name="X2 EX001 Desktop",
)
CES_V1010_CONFIG_SHA256 = "e9afe295772145f0132caeee80a73b24c8fb6977cdcc56a3eb13547e2c3f795b"
CES_V1010_PROFILE = WallQwen35Profile(
    name="ces-v1010-h16", action_horizon=16, state_bins=512,
    rtc_rope_gap=10, action_normalizer_per_step=True,
    has_propri_projection=False, embodiment_name="X2 EX001 Desktop",
    image_processor_resize=True, max_prefix_length=512,
)
YICHENG_V1116_CONFIG_SHA256 = "de9bff1075940aa3d81567598e6fbfdac69e6dd7b0956f6a02e561a8a6a7dd72"
YICHENG_V1116_PROFILE = WallQwen35Profile(
    name="yicheng-v1116-h16", action_horizon=16, state_bins=512,
    rtc_rope_gap=10, rtc_max_delay=6, action_normalizer_per_step=True,
    has_propri_projection=False, embodiment_name="X2 EX001 Desktop",
    image_processor_resize=True, max_prefix_length=512,
    normalizer_clamp=False,
)


def require_ces_v1010_runtime() -> None:
    """Reject an incompatible native/source build before full weight loading.

    This is a controlled diagnostic profile. Its 868-row Vision needs the SDK
    v4 flash_attention_varlen fix in either arm; the SDK pin is the launcher's.
    """
    import os
    import rpu_backend

    native = getattr(rpu_backend, "_cpp_ext", None)
    if (getattr(native, "wall_v1010_vision_abi", 0) != 1
            or getattr(native, "wall_v1010_envelope_abi", 0) != 1):
        raise RuntimeError("CES v1010 requires a rebuilt native extension with the ABI 11 868/512 source envelope")
    if os.environ.get("RPU_SOURCE_OPS") != "1":
        raise RuntimeError("CES v1010 requires RPU_SOURCE_OPS=1 before backend import")
    if os.environ.get("RPU_QWEN35_VISION_FUSION") not in ("0", "1"):
        raise RuntimeError("CES v1010 requires an explicit RPU_QWEN35_VISION_FUSION=0|1 before backend import")
    if os.environ.get("RPU_QWEN35_LANG_FUSION", "1") != "1":
        raise RuntimeError("CES v1010 requires RPU_QWEN35_LANG_FUSION=1 for the co-resident 512-row SPM plan")
    ready = getattr(native, "_wall_v1010_ready", None)
    if not callable(ready) or not ready():
        raise RuntimeError("CES v1010 requires the matching ABI 11 SDK and source/fusion controls selected before native import")


def _resolve_normalizer_clamp(config: dict) -> bool:
    """Resolve whether normalized proprioception and padding actions clamp to [-1, 1].

    Follows the saved effective Dataset-V2 snapshot first
    (``data.dataset_config_effective.dataset.globals.normalizer_config.clip``),
    then ``data.normalizer_config.clip``, then ``disable_normalizer_clamp``
    (under effective globals, ``data.normalizer_config``, or top-level
    ``config``), defaulting to ``True``.
    """
    data = config.get("data")
    data = data if isinstance(data, dict) else {}
    effective = data.get("dataset_config_effective")
    effective = effective if isinstance(effective, dict) else {}
    dataset = effective.get("dataset")
    dataset = dataset if isinstance(dataset, dict) else {}
    globals_cfg = dataset.get("globals")
    globals_cfg = globals_cfg if isinstance(globals_cfg, dict) else {}
    eff_norm = globals_cfg.get("normalizer_config")
    eff_norm = eff_norm if isinstance(eff_norm, dict) else {}
    data_norm = data.get("normalizer_config")
    data_norm = data_norm if isinstance(data_norm, dict) else {}
    for cfg in (eff_norm, data_norm):
        clip = cfg.get("clip")
        if clip is not None:
            return bool(clip)
    for cfg in (eff_norm, data_norm, config):
        disable = cfg.get("disable_normalizer_clamp")
        if disable is not None:
            return not bool(disable)
    return True


def read_wall_qwen35_profile(checkpoint: str | Path) -> WallQwen35Profile:
    """Read effective inference settings and reject unsupported combinations.

The saved effective pipeline overrides the top-level training data resolution.
``num_flow_samples`` is a training option, not the Euler inference step count.
"""
    root = Path(checkpoint)
    config = yaml.safe_load((root / "config.yml").read_text())
    model = json.loads((root / "config.json").read_text())
    try:
        task = config["task"]
        dataset = config["data"]["dataset_config_effective"]["dataset"]
        processors = dataset["processors"]
        epilogue = processors["epilogue"]["params"]
        rtc = epilogue["rtc_train"]
        resolution = processors["vision"]["params"]["resolution"]
        text = processors["text"]["params"]
        embodiment_type = (dataset.get("globals") or {}).get("embodiment_type")
        # Dataset-V2's embodied prologue resolves the physical type before the
        # canonical dataset name. The H32 checkpoint has no type override;
        # retain the frozen x2_normal display/frequency constants as fallback.
        embodiment_name = (text.get("embodiment_type_to_name") or {}).get(
            embodiment_type,
            (text.get("robot_name_mapping") or {}).get("x2_normal", "X2 ex001_desktop"),
        )
        frequency_hz = (text.get("freq_mapping") or {}).get("x2_normal", 32)
        horizon = int(task["action_horizon_flow"])
        config_sha256 = hashlib.sha256((root / "config.yml").read_bytes()).hexdigest()
        if config_sha256 == CES_V1010_CONFIG_SHA256:
            expected = CES_V1010_PROFILE
        elif config_sha256 == YICHENG_V1116_CONFIG_SHA256:
            expected = YICHENG_V1116_PROFILE
        else:
            expected = {16: MIDTRAIN_PROFILE, 32: LEGACY_PROFILE}.get(horizon)
        if expected is None:
            raise ValueError(f"unsupported Wall action horizon {horizon}; expected 16 or 32")
        profile = WallQwen35Profile(
            name=expected.name, action_horizon=horizon,
            action_dim=sum(task["dof_config"].values()),
            state_bins=int(epilogue["state_bins"]),
            inference_steps=int(model["vla_config"]["noise_scheduler"]["num_inference_timesteps"]),
            image_targets=tuple(int(resolution[name]) for name in
                                ("face_view", "left_wrist_view", "right_wrist_view")),
            rtc_rope_gap=int(rtc["rope_gap"]),
            rtc_max_delay=int(rtc["max_delay"]),
            action_normalizer_per_step=expected.action_normalizer_per_step,
            has_propri_projection=expected.has_propri_projection,
            use_state_string_representation=bool(task["use_state_string_representation"]),
            max_seq_length=int(epilogue["max_seq_length"]),
            embodiment_name=embodiment_name,
            frequency_hz=int(frequency_hz),
            image_processor_resize=expected.image_processor_resize,
            max_prefix_length=expected.max_prefix_length,
            normalizer_clamp=_resolve_normalizer_clamp(config),
        )
        if (int(task["action_horizon"]) != horizon
                or int(dataset["window"]["action_horizon"]) != horizon
                or not epilogue["use_state_string_representation"]):
            raise ValueError("Wall checkpoint effective task/window/state settings disagree")
        if profile != expected:
            raise ValueError(f"unsupported Wall inference configuration: {profile}")
        return profile
    except (KeyError, TypeError) as error:
        raise ValueError(f"incomplete Wall effective inference configuration: {error}") from error
