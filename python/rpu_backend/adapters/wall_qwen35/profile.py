"""Checkpoint-owned inference semantics for the two admitted Wall profiles.

Reading configuration does not admit weights; checkpoint.py owns exact asset
hashes and the process-local admission capability.
"""

from dataclasses import dataclass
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

    @property
    def fp16_residual_scale(self) -> int:
        """Backend FP16 layout choice, not a saved training hyperparameter.

        The admitted mid-training weights exceed FP16 range with the legacy
        residual /4 representation. Checkpoint semantics stay unchanged.
        """
        return 256 if self.action_horizon == 16 else 4


LEGACY_PROFILE = WallQwen35Profile()
MIDTRAIN_PROFILE = WallQwen35Profile(
    name="v0929-h16", action_horizon=16, state_bins=512,
    rtc_rope_gap=10, action_normalizer_per_step=True,
    has_propri_projection=False,
    embodiment_name="X2 EX001 Desktop",
)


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
