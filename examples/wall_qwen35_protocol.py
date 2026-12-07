"""Board-free x2robot wire and geometry for the controlled Wall server.

The wire uses msgpack-numpy's numeric/string array representation. Its
object-array pickle decoder is replaced by a whitelist that rebuilds only the
client's one-string instruction array. Geometry follows the existing open-loop runner:
ZYX roll/pitch/yaw, row-based rotation6D, and R_abs = R_delta @ R_sensor.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping
from dataclasses import dataclass
from io import BytesIO
import math
from numbers import Integral
import pickle
import sys
from typing import Any

if __name__ == "__main__" and "--check-config" in sys.argv[1:]:
    # Configuration probe: answer before NumPy (unavailable under python -S).
    print("configuration OK: wall_qwen35_protocol x2robot wire and geometry")
    raise SystemExit(0)

import numpy as np


DEFAULT_INSTRUCTION = "Pick a package, flip it to show the barcode, then pass it."
CAMERAS = ("face_view", "left_wrist_view", "right_wrist_view")
CAMERA_ALIASES = ("camera_front", "camera_left", "camera_right")
ACTION_HORIZON = 32
ACTION_DIM = 26
MAX_RTC_DELAY = 8
NUM_FLOW_STEPS = 10
MASK26 = np.asarray([1] * 20 + [0] * 6, dtype=np.float32)
MAX_MESSAGE_BYTES = 64 * 1024 * 1024
MAX_IMAGE_PIXELS = 4096 * 4096


@dataclass(frozen=True)
class WireProfile:
    """Host wire settings bound after exact policy checkpoint admission.

    This shape contract does not admit a checkpoint or certify execution.
    Legacy helpers retain their H32/10-step defaults.
    """

    action_horizon: int = ACTION_HORIZON
    num_flow_steps: int = NUM_FLOW_STEPS
    max_inference_delay: int = MAX_RTC_DELAY

    def __post_init__(self):
        for name, choices in (("action_horizon", (16, 32)),
                              ("num_flow_steps", tuple(range(1, 11))),
                              ("max_inference_delay", (6, 8))):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value not in choices:
                raise ValueError(f"WRC {name} must be one of {choices}")


LEGACY_WIRE_PROFILE = WireProfile()


def _wire_dtype(value: Any) -> np.dtype:
    if isinstance(value, bytes):
        value = value.decode("ascii")
    if not isinstance(value, str) or len(value) > 64:
        raise ValueError("array dtype must be a primitive numeric/string dtype")
    dtype = np.dtype(value)
    if dtype.hasobject or dtype.fields is not None or dtype.subdtype is not None:
        raise ValueError("object, structured and subarray dtypes are forbidden")
    if dtype.kind not in "biufcSU" or dtype.itemsize <= 0:
        raise ValueError("array dtype must be a primitive numeric/string dtype")
    return dtype


def _array_encode(value: Any) -> dict:
    if not isinstance(value, (np.ndarray, np.generic)):
        raise TypeError(f"cannot encode {type(value).__name__}")
    array = np.asarray(value)
    _wire_dtype(array.dtype.str)
    payload = {b"nd": isinstance(value, np.ndarray), b"type": array.dtype.str,
               b"data": array.tobytes(order="C")}
    if isinstance(value, np.ndarray):
        payload.update({b"kind": b"", b"shape": array.shape})
    return payload


_TEXT_PICKLE_GLOBALS = frozenset({
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"), ("numpy", "dtype"), ("_codecs", "encode"),
})
MAX_TEXT_PICKLE_BYTES = 64 * 1024


class _TextArrayUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in _TEXT_PICKLE_GLOBALS:
            raise ValueError("object ndarray payloads may contain only text")
        return super().find_class(module, name)


def _text_object_array(data: Any, shape: Any) -> np.ndarray:
    """Decode the x2robot client's pickled one-string object array.

    msgpack-numpy pickles object arrays; the deployed client sends its
    instruction that way. Only the four globals needed to rebuild a 1-D
    object array are resolvable, and the result must be exactly one str.
    """
    if (not isinstance(data, bytes) or len(data) > MAX_TEXT_PICKLE_BYTES
            or list(shape) != [1]):
        raise ValueError("object ndarray payloads must be one bounded text item")
    try:
        value = _TextArrayUnpickler(BytesIO(data)).load()
    except ValueError:
        raise
    except Exception as exc:  # malformed opcode streams raise many types
        raise ValueError("object ndarray payload is not a valid text array") from exc
    if (not isinstance(value, np.ndarray) or value.dtype != object
            or value.shape != (1,) or not isinstance(value[0], str)):
        raise ValueError("object ndarray payloads must contain exactly one str")
    return np.asarray([value[0]])


def _array_decode(value: dict) -> Any:
    if b"nd" not in value and "nd" not in value:
        return value
    # Mixing binary and text spellings is ambiguous and never emitted by the
    # legacy codec. Reject it before interpreting attacker-controlled metadata.
    def field(name: str, default=None):
        if name in value and name.encode() in value:
            raise ValueError("duplicate ndarray metadata field")
        return value.get(name.encode(), value.get(name, default))

    is_array = field("nd")
    if not isinstance(is_array, bool):
        raise ValueError("ndarray nd marker must be bool")
    if field("kind", b"") in (b"O", "O") and is_array:
        return _text_object_array(field("data"), field("shape", ()))
    if field("kind", b"") not in (b"", ""):
        raise ValueError("object/pickle and structured ndarray payloads are forbidden")
    dtype = _wire_dtype(field("type"))
    shape = field("shape", ()) if is_array else ()
    if not isinstance(shape, (tuple, list)) or len(shape) > 8:
        raise ValueError("invalid ndarray shape")
    if any(isinstance(n, bool) or not isinstance(n, Integral) or n < 0 for n in shape):
        raise ValueError("invalid ndarray dimension")
    data = field("data")
    expected = math.prod(shape) * dtype.itemsize
    if not isinstance(data, bytes) or expected != len(data) or expected > MAX_MESSAGE_BYTES:
        raise ValueError("ndarray shape/dtype does not match its bounded byte payload")
    result = np.frombuffer(data, dtype=dtype).reshape(shape).copy()
    return result if is_array else result[()]


def pack_message(value: Any) -> bytes:
    import msgpack

    return msgpack.packb(value, default=_array_encode, use_bin_type=True)


def unpack_message(payload: bytes) -> Any:
    import msgpack

    if not isinstance(payload, bytes) or len(payload) > MAX_MESSAGE_BYTES:
        raise ValueError("request must be a bounded binary msgpack message")

    def reject_extension(code, data):
        raise ValueError("msgpack extension objects are not supported")

    return msgpack.unpackb(
        payload, raw=False, strict_map_key=True, object_hook=_array_decode,
        ext_hook=reject_extension, max_bin_len=MAX_MESSAGE_BYTES,
        max_str_len=MAX_MESSAGE_BYTES, max_array_len=65536,
        max_map_len=4096,
    )


def _finite_array(value: Any, name: str) -> np.ndarray:
    raw = np.asarray(value)
    if raw.dtype.kind not in "biuf":
        raise ValueError(f"{name} must contain real numbers")
    with np.errstate(over="ignore", invalid="ignore"):
        result = raw.astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite FP32 values")
    return result


def euler_to_matrix(value: Any) -> np.ndarray:
    """[roll,pitch,yaw] -> Rz(yaw) Ry(pitch) Rx(roll)."""
    value = np.asarray(value, dtype=np.float64)
    roll, pitch, yaw = np.moveaxis(value, -1, 0)
    cr, sr, cp, sp, cy, sy = (np.cos(roll), np.sin(roll), np.cos(pitch),
                             np.sin(pitch), np.cos(yaw), np.sin(yaw))
    result = np.empty(value.shape[:-1] + (3, 3), dtype=np.float64)
    result[..., 0, 0] = cy * cp
    result[..., 0, 1] = cy * sp * sr - sy * cr
    result[..., 0, 2] = cy * sp * cr + sy * sr
    result[..., 1, 0] = sy * cp
    result[..., 1, 1] = sy * sp * sr + cy * cr
    result[..., 1, 2] = sy * sp * cr - cy * sr
    result[..., 2, 0] = -sp
    result[..., 2, 1] = cp * sr
    result[..., 2, 2] = cp * cr
    return result


def _rows6_to_matrix(value: Any) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    row0, row1 = value[..., :3], value[..., 3:]
    norm0 = np.linalg.norm(row0, axis=-1, keepdims=True)
    if np.any(norm0 < 1e-9):
        raise ValueError("rotation6D first row is degenerate")
    row0 = row0 / norm0
    row1 = row1 - np.sum(row0 * row1, axis=-1, keepdims=True) * row0
    norm1 = np.linalg.norm(row1, axis=-1, keepdims=True)
    if np.any(norm1 < 1e-9):
        raise ValueError("rotation6D rows are collinear")
    row1 = row1 / norm1
    return np.stack((row0, row1, np.cross(row0, row1)), axis=-2)


def _matrix_to_euler(matrix: np.ndarray) -> np.ndarray:
    roll = np.arctan2(matrix[..., 2, 1], matrix[..., 2, 2])
    pitch = np.arctan2(-matrix[..., 2, 0], np.hypot(matrix[..., 0, 0], matrix[..., 1, 0]))
    yaw = np.arctan2(matrix[..., 1, 0], matrix[..., 0, 0])
    return np.stack((roll, pitch, yaw), axis=-1).astype(np.float32)


def sensor_state(value: Any) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(value, Mapping):
        raise ValueError("state must contain follow1_pos and follow2_pos")
    arms = []
    for name in ("follow1_pos", "follow2_pos"):
        arm = _finite_array(value.get(name), f"state.{name}")
        if arm.shape not in ((7,), (1, 7)):
            raise ValueError(f"state.{name} must contain xyz/rpy/gripper as [7]")
        arms.append(arm.reshape(7))
    ee14 = np.concatenate(arms)
    state26 = np.zeros(26, dtype=np.float32)
    for offset, arm in zip((0, 10), arms):
        state26[offset:offset + 3] = arm[:3]
        state26[offset + 3:offset + 9] = euler_to_matrix(arm[3:6])[:2].reshape(6)
        state26[offset + 9] = arm[6]
    return ee14, state26


def absolute14_to_relative26(actions: Any, sensor_ee14: Any) -> np.ndarray:
    absolute = _finite_array(actions, "absolute action prefix")
    sensor = _finite_array(sensor_ee14, "sensor state")
    if absolute.ndim != 2 or absolute.shape[1] != 14 or sensor.shape != (14,):
        raise ValueError("absolute actions and sensor must have shapes [T,14] and [14]")
    result = np.zeros((absolute.shape[0], 26), dtype=np.float32)
    for src, dst in ((0, 0), (7, 10)):
        result[:, dst:dst + 3] = absolute[:, src:src + 3] - sensor[src:src + 3]
        delta = euler_to_matrix(absolute[:, src + 3:src + 6]) @ euler_to_matrix(sensor[src + 3:src + 6]).T
        result[:, dst + 3:dst + 9] = delta[:, :2, :].reshape(-1, 6)
        result[:, dst + 9] = absolute[:, src + 6]
    return result


def relative26_to_absolute14(actions: Any, state26: Any) -> np.ndarray:
    relative = _finite_array(actions, "relative model actions")
    state = _finite_array(state26, "state26")
    if relative.ndim != 2 or relative.shape[1] != 26 or state.shape != (26,):
        raise ValueError("relative actions and state must have shapes [T,26] and [26]")
    result = np.empty((relative.shape[0], 14), dtype=np.float32)
    for src, dst in ((0, 0), (10, 7)):
        result[:, dst:dst + 3] = relative[:, src:src + 3] + state[src:src + 3]
        rotation = _rows6_to_matrix(relative[:, src + 3:src + 9]) @ _rows6_to_matrix(state[src + 3:src + 9])
        result[:, dst + 3:dst + 6] = _matrix_to_euler(rotation)
        result[:, dst + 6] = relative[:, src + 9]
    return result


def _single(value: Any, name: str) -> Any:
    if isinstance(value, np.ndarray) and value.dtype.kind in "SU":
        if value.size != 1:
            raise ValueError(f"{name} must contain exactly one item")
        value = value.reshape(-1)[0]
    elif isinstance(value, (tuple, list)):
        if len(value) != 1:
            raise ValueError(f"{name} must contain exactly one item")
        value = value[0]
    return value


def instruction_text(value: Any, default: str | None = None) -> str:
    """Client task text; like Harrix serving, a blank task uses the default."""
    value = _single(value, "instruction")
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, str) and not value.strip() and default is not None:
        value = default
    if not isinstance(value, str) or not value.strip():
        raise ValueError("instruction must contain one non-empty string")
    return value.strip()


def decode_image(value: Any):
    from PIL import Image

    value = _single(value, "camera image")
    if isinstance(value, np.ndarray):
        if value.dtype != np.uint8 or value.ndim != 3 or value.shape[2] != 3:
            raise ValueError("camera ndarray must be uint8 HWC RGB")
        if not 0 < value.shape[0] * value.shape[1] <= MAX_IMAGE_PIXELS:
            raise ValueError("camera image exceeds pixel limit")
        return Image.fromarray(value.copy(), "RGB")
    if isinstance(value, str):
        value = value.encode("ascii")
    if not isinstance(value, bytes):
        raise ValueError("camera image must be a base64 JPEG, image bytes or RGB ndarray")
    if not value.startswith((b"\xff\xd8", b"\x89PNG\r\n\x1a\n")):
        value = base64.b64decode(value, validate=True)
    with Image.open(BytesIO(value)) as image:
        if image.format not in ("JPEG", "PNG"):
            raise ValueError("camera image must be JPEG or PNG")
        if not 0 < image.width * image.height <= MAX_IMAGE_PIXELS:
            raise ValueError("camera image exceeds pixel limit")
        # convert() returns an owned copy even for RGB input.
        return image.convert("RGB")


def decode_image_lazy(value: Any):
    """Validate image header without blocking on pixel decode for RGB JPEG/PNG."""
    from PIL import Image

    value = _single(value, "camera image")
    if isinstance(value, np.ndarray):
        return decode_image(value)
    if isinstance(value, str):
        value = value.encode("ascii")
    if not isinstance(value, bytes):
        raise ValueError("camera image must be a base64 JPEG, image bytes or RGB ndarray")
    if not value.startswith((b"\xff\xd8", b"\x89PNG\r\n\x1a\n")):
        value = base64.b64decode(value, validate=True)
    image = Image.open(BytesIO(value))
    if image.format not in ("JPEG", "PNG"):
        image.close()
        raise ValueError("camera image must be JPEG or PNG")
    if not 0 < image.width * image.height <= MAX_IMAGE_PIXELS:
        image.close()
        raise ValueError("camera image exceeds pixel limit")
    if image.mode == "RGB":
        return image
    with image:
        return image.convert("RGB")


_DECODE_POOL = None


def _decode_pool():
    """Three JPEG decodes in parallel; PIL releases the GIL while decoding."""
    global _DECODE_POOL
    if _DECODE_POOL is None:
        from concurrent.futures import ThreadPoolExecutor

        _DECODE_POOL = ThreadPoolExecutor(max_workers=len(CAMERAS), thread_name_prefix="wall-decode")
    return _DECODE_POOL


def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def rtc_prefix(request: Mapping, sensor_ee14: np.ndarray, *, enabled: bool,
               profile: WireProfile = LEGACY_WIRE_PROFILE):
    if request.get("rtc_mode", "training_time") != "training_time":
        raise ValueError("only rtc_mode='training_time' is supported")
    for key in ("num_flow_steps", "num_steps"):
        if key in request and _integer(request[key], key) != profile.num_flow_steps:
            raise ValueError(f"Wall Qwen3.5 server requires exactly {profile.num_flow_steps} flow steps")
    use_rtc = request.get("use_rtc", False)
    if not isinstance(use_rtc, (bool, np.bool_)):
        raise ValueError("use_rtc must be bool")
    delay = _integer(request.get("inference_delay", 0), "inference_delay")
    if delay < 0:
        raise ValueError("inference_delay must be nonnegative")
    if use_rtc and not enabled:
        raise ValueError("RTC requests require server --rtc")
    if delay > 0 and not use_rtc:
        raise ValueError("positive inference_delay requires use_rtc=true")
    if "prev_action_chunk" in request and "rtc_prefix_actions" in request:
        raise ValueError("provide only one RTC prefix representation")
    if delay == 0:
        return None, 0, 0
    if "rtc_prefix_actions" in request:
        prefix = _finite_array(request["rtc_prefix_actions"], "rtc_prefix_actions")
        if prefix.ndim == 3 and prefix.shape[0] == 1:
            prefix = prefix[0]
        if prefix.ndim != 2 or prefix.shape[1] != 26 or len(prefix) == 0:
            raise ValueError("rtc_prefix_actions must be physical relative [T,26]")
    elif "prev_action_chunk" in request:
        previous = _finite_array(request["prev_action_chunk"], "prev_action_chunk")
        if previous.ndim == 3 and previous.shape[0] == 1:
            previous = previous[0]
        if previous.ndim != 2 or previous.shape[1] != 14 or len(previous) < 2:
            raise ValueError("prev_action_chunk must be [N,14] with N>=2 including its anchor")
        if "s_model" in request:
            # Desktop H+1 wire (Harrix legacy_fixed_shift): the client shifts
            # its last reply left by s_model rows and pads the tail. Only the
            # unshifted rows after the anchor are real actions; never pin padding.
            if len(previous) != profile.action_horizon + 1:
                raise ValueError(f"desktop RTC history must have {profile.action_horizon + 1} rows")
            shift = _integer(request["s_model"], "s_model")
            if not 0 <= shift <= len(previous) - 1:
                raise ValueError(f"s_model must be in [0,{len(previous) - 1}]")
            previous = previous[:len(previous) - shift]
            if len(previous) < 2:
                # The chunk was fully executed: serve one plain step.
                return None, 0, delay
        prefix = absolute14_to_relative26(previous[1:], sensor_ee14)
    else:
        raise ValueError("positive inference_delay requires an RTC prefix")
    actual = min(delay, len(prefix), profile.action_horizon, profile.max_inference_delay)
    return prefix[:actual].copy(), actual, delay


@dataclass(frozen=True)
class PreparedRequest:
    images: dict
    instruction: str
    sensor_ee14: np.ndarray
    state26: np.ndarray
    prefix: np.ndarray | None
    delay: int
    requested_delay: int
    request_id: Any
    capture_timestamp_ns: int | None
    noise_seed: int | None
    profile: WireProfile = LEGACY_WIRE_PROFILE


def prepare_request(request: Any, *, rtc_enabled: bool, default_instruction=DEFAULT_INSTRUCTION,
                    profile: WireProfile = LEGACY_WIRE_PROFILE, defer_image_decode: bool = False):
    if not isinstance(request, Mapping):
        raise ValueError("request must be a mapping")
    sensor, state = sensor_state(request.get("state"))
    prefix, delay, requested_delay = rtc_prefix(request, sensor, enabled=rtc_enabled, profile=profile)
    views = request.get("views")
    if not isinstance(views, Mapping):
        raise ValueError("request.views must contain the three camera images")
    encoded = []
    for canonical, legacy in zip(CAMERAS, CAMERA_ALIASES):
        if canonical in views and legacy in views:
            raise ValueError(f"duplicate camera aliases for {canonical}")
        name = canonical if canonical in views else legacy
        if name not in views:
            raise ValueError(f"missing camera {canonical} / {legacy}")
        encoded.append(views[name])
    if defer_image_decode:
        images = dict(zip(CAMERAS, (decode_image_lazy(item) for item in encoded)))
    else:
        images = dict(zip(CAMERAS, _decode_pool().map(decode_image, encoded)))
    request_id = request.get("request_id", request.get("requestid"))
    if request_id is not None and (isinstance(request_id, bool) or not isinstance(request_id, (str, Integral))):
        raise ValueError("request_id must be a string or integer")
    timestamp = request.get("capture_timestamp_ns")
    if timestamp is not None:
        timestamp = _integer(timestamp, "capture_timestamp_ns")
        if timestamp < 0:
            raise ValueError("capture_timestamp_ns must be nonnegative")
    noise_seed = request.get("noise_seed")
    if noise_seed is not None:
        noise_seed = _integer(noise_seed, "noise_seed")
        if not 0 <= noise_seed < 2**63:
            raise ValueError("noise_seed must be in [0,2**63)")
    if "noise" in request or "initial_noise" in request:
        raise ValueError("server accepts noise_seed; external noise arrays are not a wire option")
    return PreparedRequest(images, instruction_text(request.get("instruction", default_instruction), default_instruction),
                           sensor, state, prefix, delay, requested_delay, request_id, timestamp, noise_seed, profile)


def action_response(actions: Any, prepared: PreparedRequest, *, infer_ms: float) -> dict:
    physical = _finite_array(actions, "policy output")
    horizon = prepared.profile.action_horizon
    if physical.shape == (1, horizon, ACTION_DIM):
        physical = physical[0]
    if physical.shape != (horizon, ACTION_DIM):
        raise ValueError(f"policy output must be physical actions [1,{horizon},{ACTION_DIM}]")
    prediction = relative26_to_absolute14(physical, prepared.state26)
    anchored = np.concatenate((prepared.sensor_ee14[None], prediction), axis=0)
    return {
        "follow1_pos": anchored[:, :7].copy(), "follow2_pos": anchored[:, 7:].copy(),
        "action_pred": anchored.copy(), "request_id": prepared.request_id,
        "capture_timestamp_ns": prepared.capture_timestamp_ns,
        "actual_delay": prepared.delay, "inference_delay": prepared.delay,
        "server_timing": {"infer_ms": float(infer_ms)},
        "action_meta": {"physical_units": True, "already_denormalized": True,
                        "absolute_ee": True, "prepend_observation_state": True,
                        "rtc": prepared.delay > 0, "requested_delay": prepared.requested_delay,
                        "actual_delay": prepared.delay, "action_horizon": horizon,
                        "backend_latency_ms": float(infer_ms)},
    }


def server_metadata(*, rtc_enabled: bool, profile: WireProfile = LEGACY_WIRE_PROFILE) -> dict:
    return {
        "model": "wall-qwen3.5", "env": "x2robot", "backend": "RhinoForge RPU",
        # Legacy clients use this flag for singleton observation dimensions;
        # inference still admits exactly one robot observation per request.
        "precision": "fp16", "batch_enabled": True, "max_batch_size": 1, "robot_id": "10070",
        "dataset_key": "x2_normal", "camera_names": list(CAMERAS),
        "action_horizon": profile.action_horizon, "action_dim": ACTION_DIM,
        "wire_action_dim": 14, "response_rows": profile.action_horizon + 1,
        "num_flow_steps": profile.num_flow_steps, "action_hz": 32.0, "delta_action": False,
        "response_format": "harrix-follow-pos", "prepend_observation_state": True,
        "physical_units": True, "already_denormalized": True,
        "rtc": rtc_enabled, "rtc_mode": "training_time", "max_inference_delay": profile.max_inference_delay,
        "transport": "websocket-msgpack-numpy", "support_status": "controlled-evaluation",
        "task_quality_validated": False,
    }
