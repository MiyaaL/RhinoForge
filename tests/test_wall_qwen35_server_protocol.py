"""Board-free wire, geometry and wire_request-boundary tests for the Wall server."""

from __future__ import annotations

import base64
import importlib.util
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import msgpack
import numpy as np
from PIL import Image
import pytest


ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "examples" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


protocol = _load("wall_qwen35_protocol")
server = _load("wall_qwen35_server")


@pytest.fixture
def wire_request():
    image = Image.new("RGB", (64, 48), (80, 120, 170))
    stream = BytesIO()
    image.save(stream, format="JPEG")
    encoded = base64.b64encode(stream.getvalue()).decode("ascii")
    return {
        "state": {"follow1_pos": [0.2, -0.1, 0.35, 0.4, -0.3, 0.7, 0.02],
                  "follow2_pos": [-0.2, 0.3, 0.4, -0.5, 0.2, -0.6, 0.04]},
        "views": {name: [encoded] for name in protocol.CAMERA_ALIASES},
        "instruction": [protocol.DEFAULT_INSTRUCTION], "request_id": "wire_request-1",
        "capture_timestamp_ns": 123456,
    }


def test_noncommuting_rotation_roundtrip_and_sensor_reference(wire_request):
    sensor, state = protocol.sensor_state(wire_request["state"])
    actions = np.repeat(sensor[None], 32, axis=0)
    actions[:, :3] += [0.03, 0.02, -0.04]
    actions[:, 7:10] += [-0.02, 0.05, 0.01]
    actions[:, 3:6] = [-0.9, 0.6, -0.1]
    actions[:, 10:13] = [0.8, -0.4, 0.5]
    relative = protocol.absolute14_to_relative26(actions, sensor)
    expected = protocol.euler_to_matrix(actions[:, 3:6]) @ protocol.euler_to_matrix(sensor[3:6]).T
    wrong_order = protocol.euler_to_matrix(sensor[3:6]).T @ protocol.euler_to_matrix(actions[:, 3:6])
    assert not np.allclose(expected, wrong_order)
    np.testing.assert_allclose(relative[:, 3:9], expected[:, :2].reshape(32, 6), atol=1e-7)
    decoded = protocol.relative26_to_absolute14(relative, state)
    np.testing.assert_allclose(decoded, actions, atol=2e-7)
    assert np.count_nonzero(relative[:, 20:]) == 0


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64, np.uint8, np.bool_, "U5", "S5", np.complex64])
def test_safe_array_codec_roundtrip(dtype):
    array = np.asarray([[1, 2], [3, 4]], dtype=dtype)
    decoded = protocol.unpack_message(protocol.pack_message({"value": array}))["value"]
    assert decoded.dtype == array.dtype
    np.testing.assert_array_equal(decoded, array)
    decoded.flat[0] = 0
    assert array.flat[0] != 0


def test_safe_codec_matches_unmodified_legacy_client():
    legacy = pytest.importorskip("msgpack_numpy")
    sample = {"state": np.arange(14, dtype=np.float32), "instruction": np.array(["sort"])}
    old_wire = msgpack.packb(sample, default=legacy.encode, use_bin_type=True)
    decoded = protocol.unpack_message(old_wire)
    np.testing.assert_array_equal(decoded["state"], sample["state"])
    assert decoded["instruction"][0] == "sort"
    response = msgpack.unpackb(protocol.pack_message(sample), object_hook=legacy.decode, raw=False)
    np.testing.assert_array_equal(response["state"], sample["state"])


@pytest.mark.parametrize("dtype,kind", [("|O", b"O"), ("|O", b""), ("|V8", b"V"), ("|V8", b"")])
def test_object_and_structured_array_payloads_never_unpickle(dtype, kind, monkeypatch):
    import pickle

    def forbidden(*args, **kwargs):
        pytest.fail("wire decoding must not execute pickle")

    monkeypatch.setattr(pickle, "loads", forbidden)
    payload = {b"nd": True, b"type": dtype, b"kind": kind,
               b"shape": [1], b"data": b"\x80\x04dangerous-pickle"}
    with pytest.raises(ValueError):
        protocol.unpack_message(msgpack.packb(payload, use_bin_type=True))
    with pytest.raises(ValueError):
        protocol.pack_message(np.asarray(["unsafe"], dtype=object))


def _object_array_wire(value):
    import pickle

    return {b"nd": True, b"type": [["", "|O"]], b"kind": b"O", b"shape": [len(value)],
            b"data": pickle.dumps(np.asarray(value, dtype=object), protocol=2)}


def test_client_pickled_instruction_array_decodes_to_text(wire_request):
    # The deployed x2robot client (msgpack-numpy) pickles its instruction as a
    # one-element object array; it must decode without arbitrary unpickling.
    wire_request["instruction"] = _object_array_wire(["Pick a package."])
    raw = msgpack.packb(wire_request, default=protocol._array_encode, use_bin_type=True)
    decoded = protocol.unpack_message(raw)
    assert decoded["instruction"].dtype.kind == "U"
    prepared = protocol.prepare_request(decoded, rtc_enabled=False)
    assert prepared.instruction == "Pick a package."


class _Exploit:
    def __reduce__(self):
        return (os.system, ("touch /tmp/rhinoforge-wire-pickle-pwned",))


@pytest.mark.parametrize("value", [
    [_Exploit()], ["one", "two"], [b"bytes"], [3],
])
def test_object_array_whitelist_rejects_non_text_and_foreign_globals(value):
    import pickle

    payload = {b"nd": True, b"type": [["", "|O"]], b"kind": b"O", b"shape": [len(value)],
               b"data": pickle.dumps(np.asarray(value + [None], dtype=object)[:-1], protocol=2)}
    with pytest.raises(ValueError):
        protocol.unpack_message(msgpack.packb({"instruction": payload}, use_bin_type=True))
    assert not Path("/tmp/rhinoforge-wire-pickle-pwned").exists()


@pytest.mark.parametrize("payload", [
    {b"nd": True, b"type": "<f4", b"shape": [-1], b"data": b""},
    {b"nd": True, b"type": "<f4", b"shape": [1024], b"data": b"bad"},
    {b"nd": True, "nd": False, b"type": "<f4", b"shape": [0], b"data": b""},
    msgpack.ExtType(1, b"unsupported"),
])
def test_malformed_array_and_extension_rejected(payload):
    with pytest.raises(ValueError):
        protocol.unpack_message(msgpack.packb(payload, use_bin_type=True))


def test_legacy_request_uses_default_geometry_without_old_resize(wire_request):
    prepared = protocol.prepare_request(protocol.unpack_message(protocol.pack_message(wire_request)), rtc_enabled=False)
    assert prepared.instruction == protocol.DEFAULT_INSTRUCTION
    assert tuple(prepared.images) == protocol.CAMERAS
    assert all(image.size == (64, 48) for image in prepared.images.values())
    assert prepared.state26.shape == (26,)
    assert prepared.delay == 0 and prepared.prefix is None
    assert prepared.capture_timestamp_ns == 123456
    assert prepared.request_id == "wire_request-1"


@pytest.mark.parametrize("blank", ["", "   ", [""], np.asarray([" "])])
def test_blank_client_instruction_uses_server_default(wire_request, blank):
    wire_request["instruction"] = blank
    prepared = protocol.prepare_request(wire_request, rtc_enabled=False, default_instruction="Sort it.")
    assert prepared.instruction == "Sort it."
    with pytest.raises(ValueError, match="non-empty"):
        protocol.instruction_text(blank)


def test_canonical_camera_alias_and_single_string_array(wire_request):
    wire_request["views"] = {name: value for name, value in zip(protocol.CAMERAS, wire_request["views"].values())}
    wire_request["instruction"] = np.asarray(["Pick a package."])
    prepared = protocol.prepare_request(wire_request, rtc_enabled=False)
    assert prepared.instruction == "Pick a package."


@pytest.mark.parametrize("horizon,steps", [(32, 10), (16, 8)])
def test_rtc_discards_anchor_clamps_and_uses_live_sensor(wire_request, horizon, steps):
    sensor, _ = protocol.sensor_state(wire_request["state"])
    previous = np.repeat(sensor[None], 12, axis=0)
    previous[:, 0] += np.arange(12) / 100
    previous[0, :3] = 999  # Not a valid sensor reference; must be discarded.
    wire_request.update(use_rtc=True, inference_delay=20, prev_action_chunk=previous, num_flow_steps=steps)
    profile = protocol.WireProfile(action_horizon=horizon, num_flow_steps=steps)
    prepared = protocol.prepare_request(wire_request, rtc_enabled=True, profile=profile)
    assert prepared.delay == 8 and prepared.requested_delay == 20
    assert prepared.prefix.shape == (8, 26)
    np.testing.assert_allclose(prepared.prefix[:, 0], np.arange(1, 9) / 100, atol=1e-7)
    previous[1:, 0] = 800
    assert prepared.prefix[0, 0] < 1  # Own the prefix independently.


def test_rtc_short_chunk_clamp_and_direct_prefix_no_anchor(wire_request):
    sensor, _ = protocol.sensor_state(wire_request["state"])
    wire_request.update(use_rtc=True, inference_delay=7, prev_action_chunk=np.repeat(sensor[None], 3, axis=0))
    prepared = protocol.prepare_request(wire_request, rtc_enabled=True)
    assert prepared.delay == 2
    wire_request.pop("prev_action_chunk")
    direct = np.zeros((1, 4, 26), dtype=np.float32)
    direct[0, :, 0] = [10, 20, 30, 40]
    wire_request["rtc_prefix_actions"] = direct
    prepared = protocol.prepare_request(wire_request, rtc_enabled=True)
    assert prepared.delay == 4
    np.testing.assert_array_equal(prepared.prefix[:, 0], [10, 20, 30, 40])


@pytest.mark.parametrize("shift,delay,expected", [(8, 4, 4), (13, 4, 3), (15, 4, 1), (16, 4, 0)])
def test_desktop_rtc_s_model_never_pins_shifted_padding(wire_request, shift, delay, expected):
    # Harrix legacy_fixed_shift: H+1 rows, the last s_model rows are padding.
    sensor, _ = protocol.sensor_state(wire_request["state"])
    previous = np.repeat(sensor[None], 17, axis=0)
    previous[:, 0] += np.arange(17) / 100
    wire_request.update(use_rtc=True, inference_delay=delay, prev_action_chunk=previous,
                        s_model=shift, num_flow_steps=8)
    profile = protocol.WireProfile(action_horizon=16, num_flow_steps=8)
    prepared = protocol.prepare_request(wire_request, rtc_enabled=True, profile=profile)
    assert prepared.delay == expected and prepared.requested_delay == delay
    if expected:
        np.testing.assert_allclose(prepared.prefix[:, 0], np.arange(1, expected + 1) / 100, atol=1e-7)
    else:
        assert prepared.prefix is None
    wire_request["prev_action_chunk"] = previous[:16]
    with pytest.raises(ValueError, match="17 rows"):
        protocol.prepare_request(wire_request, rtc_enabled=True, profile=profile)


@pytest.mark.parametrize("fields,enabled", [
    ({"use_rtc": True}, False),
    ({"use_rtc": True, "inference_delay": 1}, True),
    ({"inference_delay": 1}, True),
    ({"rtc_mode": "inference_time"}, True),
    ({"num_flow_steps": 6}, True),
    ({"num_steps": True}, True),
    ({"inference_delay": 1.5}, True),
    ({"inference_delay": -1}, True),
    ({"use_rtc": "false"}, True),
])
def test_invalid_rtc_and_step_contracts_fail_before_policy(wire_request, fields, enabled):
    wire_request.update(fields)
    with pytest.raises(ValueError):
        protocol.prepare_request(wire_request, rtc_enabled=enabled)


@pytest.mark.parametrize("horizon,steps", [(32, 10), (16, 10), (16, 8)])
def test_response_has_exact_sensor_anchor_and_owned_physical_arrays(wire_request, horizon, steps):
    profile = protocol.WireProfile(action_horizon=horizon, num_flow_steps=steps)
    prepared = protocol.prepare_request(wire_request, rtc_enabled=False, profile=profile)
    absolute = np.repeat(prepared.sensor_ee14[None], horizon, axis=0)
    absolute[:, 0] += 0.05
    physical = protocol.absolute14_to_relative26(absolute, prepared.sensor_ee14)
    response = protocol.action_response(physical[None], prepared, infer_ms=25)
    assert response["action_pred"].shape == (horizon + 1, 14)
    np.testing.assert_array_equal(response["action_pred"][0], prepared.sensor_ee14)
    np.testing.assert_allclose(response["action_pred"][1:], absolute, atol=1e-7)
    assert response["action_meta"]["already_denormalized"] is True
    assert response["actual_delay"] == 0
    assert response["action_meta"]["action_horizon"] == horizon
    response["follow1_pos"][:] = 100
    assert response["action_pred"][0, 0] != 100
    metadata = protocol.server_metadata(rtc_enabled=True, profile=profile)
    assert metadata["action_horizon"] == horizon
    assert metadata["response_rows"] == horizon + 1
    assert metadata["num_flow_steps"] == steps
    other_horizon = 16 if horizon == 32 else 32
    with pytest.raises(ValueError, match="policy output"):
        protocol.action_response(np.zeros((1, other_horizon, 26)), prepared, infer_ms=0)


@pytest.mark.parametrize("horizon,steps", [(32, 10), (16, 8)])
def test_predict_boundary_forwards_physical_prefix_and_d0_omits_it(wire_request, horizon, steps):
    calls = []

    class FakeActions:
        def __init__(self, value):
            self.value = value
        def detach(self):
            return self
        def cpu(self):
            return self
        def numpy(self):
            return self.value

    class FakePolicy:
        action_horizon = horizon
        action_dim = 26
        num_flow_steps = steps
        checkpoint_profile = SimpleNamespace(rtc_max_delay=8)

        def predict_action_chunk(self, **kwargs):
            calls.append(kwargs)
            sensor, _ = protocol.sensor_state(wire_request["state"])
            result = protocol.absolute14_to_relative26(np.repeat(sensor[None], horizon, axis=0), sensor)
            if "rtc_prefix_actions" in kwargs:
                result[:kwargs["inference_delay"]] = kwargs["rtc_prefix_actions"]
            return SimpleNamespace(actions=FakeActions(result[None]))

    policy = FakePolicy()
    wire_request["num_flow_steps"] = steps
    server.predict_response(policy, wire_request, rtc_enabled=False, default_instruction=protocol.DEFAULT_INSTRUCTION)
    assert "rtc_prefix_actions" not in calls[0] and "inference_delay" not in calls[0]
    sensor, _ = protocol.sensor_state(wire_request["state"])
    previous = np.repeat(sensor[None], 5, axis=0)
    previous[1:, 0] += 0.02
    wire_request.update(use_rtc=True, inference_delay=3, prev_action_chunk=previous)
    response = server.predict_response(policy, wire_request, rtc_enabled=True, default_instruction=protocol.DEFAULT_INSTRUCTION)
    assert calls[-1]["inference_delay"] == 3
    np.testing.assert_allclose(calls[-1]["rtc_prefix_actions"][:, 0], .02, atol=1e-7)
    np.testing.assert_allclose(response["action_pred"][1:4], previous[1:4], atol=1e-7)
    count = len(calls)
    wire_request["num_flow_steps"] = 10 if steps == 8 else 8
    with pytest.raises(ValueError, match=f"exactly {steps}"):
        server.predict_response(policy, wire_request, rtc_enabled=True,
                                default_instruction=protocol.DEFAULT_INSTRUCTION)
    assert len(calls) == count


def test_check_config_never_imports_backend_or_torch(tmp_path):
    code = '''
import importlib.abc, json, runpy, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split(".")[0] in ("torch", "rpu_backend"):
            raise AssertionError("check-config touched model/backend")
sys.meta_path.insert(0, Block())
sys.argv = [sys.argv[1], "--check-config", "--checkpoint", sys.argv[2], "--rtc"]
runpy.run_path(sys.argv[0], run_name="__main__")
'''
    result = subprocess.run([sys.executable, "-c", code, str(ROOT / "examples/wall_qwen35_server.py"), str(tmp_path)],
                            capture_output=True, text=True, check=True)
    report = json.loads(result.stdout)
    assert report["rtc"] is True
    assert report["required_wire_profile"] == {
        "action_horizons": [16, 32], "action_dim": 26, "response_rows": [17, 33],
    }
    assert report["profile_validation"].startswith("not checked;")
    assert "action_horizon" not in report  # The checkpoint has not been inspected.
    assert report["weights_loaded"] is False and report["board_accessed"] is False
    assert all(item["available"] for item in report["dependencies"].values())


@pytest.mark.parametrize("fail_install", [False, True])
@pytest.mark.parametrize("horizon,steps", [(32, 10), (16, 8)])
def test_single_policy_install_precedes_listener_and_always_closes(tmp_path, monkeypatch, fail_install, horizon, steps):
    events = []
    monkeypatch.delenv("WALL_QWEN35_SERVER_PYTHON_ROOT", raising=False)

    class Policy:
        action_horizon = horizon
        action_dim = 26
        num_flow_steps = steps
        checkpoint_profile = SimpleNamespace(rtc_max_delay=8)

        @classmethod
        def from_checkpoint(cls, checkpoint, **kwargs):
            assert kwargs["rtc_enabled"] is True
            assert kwargs["num_flow_steps"] == steps
            events.append("bind")
            return cls()

        def to(self, device):
            assert device == "rpu"
            events.append("install")
            if fail_install:
                raise RuntimeError("installation failed")
            return self

        def close(self):
            events.append("close")

    async def fake_serve(policy, args):
        assert events == ["bind", "install"]
        events.append("serve")

    package = ModuleType("rpu_backend")
    api = ModuleType("rpu_backend.api")
    api.WallQwen35Policy = Policy
    monkeypatch.setitem(sys.modules, "rpu_backend", package)
    monkeypatch.setitem(sys.modules, "rpu_backend.api", api)
    monkeypatch.setattr(server, "dependency_status", lambda: {"test": {"available": True}})
    monkeypatch.setattr(server, "serve_policy", fake_serve)
    if fail_install:
        with pytest.raises(RuntimeError, match="installation failed"):
            server.main(["--checkpoint", str(tmp_path), "--rtc", "--num-flow-steps", str(steps)])
        assert events == ["bind", "install", "close"]
    else:
        assert server.main(["--checkpoint", str(tmp_path), "--rtc", "--num-flow-steps", str(steps)]) == 0
        assert events == ["bind", "install", "serve", "close"]


@pytest.mark.parametrize("horizon,dimension", [(20, 26), (32, 14)])
def test_incompatible_wire_profile_rejected_before_weight_load_or_listener(
    tmp_path, monkeypatch, horizon, dimension,
):
    events = []
    monkeypatch.delenv("WALL_QWEN35_SERVER_PYTHON_ROOT", raising=False)

    class Policy:
        action_horizon = horizon
        action_dim = dimension
        num_flow_steps = 10
        checkpoint_profile = SimpleNamespace(rtc_max_delay=8)

        @classmethod
        def from_checkpoint(cls, checkpoint, **kwargs):
            events.append("admit")
            return cls()

        def to(self, device):
            pytest.fail("incompatible wire profile must fail before weight loading")

        def close(self):
            events.append("close")

    async def forbidden_serve(policy, args):
        pytest.fail("incompatible wire profile must never become ready")

    api = ModuleType("rpu_backend.api")
    api.WallQwen35Policy = Policy
    monkeypatch.setitem(sys.modules, "rpu_backend", ModuleType("rpu_backend"))
    monkeypatch.setitem(sys.modules, "rpu_backend.api", api)
    monkeypatch.setattr(server, "dependency_status", lambda: {"test": {"available": True}})
    monkeypatch.setattr(server, "serve_policy", forbidden_serve)
    with pytest.raises(ValueError, match="WRC"):
        server.main(["--checkpoint", str(tmp_path)])
    assert events == ["admit", "close"]


def test_backend_stage_static_check_requires_native_and_identity(tmp_path):
    package = tmp_path / "rpu_backend"
    package.mkdir()
    (package / "__init__.py").write_text("raise AssertionError('must not import')\n")
    assert server.backend_stage_status(str(tmp_path))["valid"] is False
    (package / "rpu_backend.so").write_bytes(b"\x7fELFplaceholder-not-loaded")
    (package / "rpu_ops_identity.json").write_text(json.dumps({
        "schema": "rhinoforge-rpu-ops-identity-v1", "abi_version": 10,
        "soname": "librpu_ops.so.10", "sha256": "a" * 64,
    }))
    assert server.backend_stage_status(str(tmp_path))["valid"] is True
    (package / "rpu_ops_identity.json").write_text("{}")
    assert server.backend_stage_status(str(tmp_path))["valid"] is False


def test_backend_stage_router_beats_editable_and_refuses_missing_fallback(tmp_path):
    package = tmp_path / "rpu_backend"
    package.mkdir()
    (package / "__init__.py").write_text("from . import api\nORIGIN = 'stage'\n")
    (package / "api.py").write_text("ORIGIN = 'stage-api'\n")
    code = '''
import importlib, importlib.util, sys
spec = importlib.util.spec_from_file_location("server", sys.argv[1])
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)
class OldEditableFinder:
    def find_spec(self, name, path=None, target=None):
        if name == "rpu_backend" or name.startswith("rpu_backend."):
            raise AssertionError("old editable finder was consulted: " + name)
sys.meta_path.insert(0, OldEditableFinder())
server.install_backend_import_root(sys.argv[2])
import rpu_backend
assert rpu_backend.ORIGIN == "stage"
assert rpu_backend.api.ORIGIN == "stage-api"
try:
    importlib.import_module("rpu_backend.missing")
except ModuleNotFoundError as exc:
    assert exc.name == "rpu_backend.missing"
else:
    raise AssertionError("missing staged module silently fell back")
import fractions
assert fractions.Fraction(1, 2).numerator == 1
'''
    subprocess.run([sys.executable, "-c", code, str(ROOT / "examples/wall_qwen35_server.py"), str(tmp_path)],
                   capture_output=True, text=True, check=True)


def test_warmup_argument_parsing():
    assert server.parse_warmup_buckets(" AUTO ") == "auto"
    assert server.parse_warmup_buckets("512, 448,448") == (448, 512)
    assert server.parse_image_sizes(server.DEFAULT_WARMUP_IMAGE_SIZES) == ((1280, 720), (640, 480), (640, 480))
    for bad in ("448,x", ""):
        with pytest.raises(Exception, match="warmup-buckets"):
            server.parse_warmup_buckets(bad)
    for bad in ("1280x720,640x480", "1280x720,640x0,640x480", "1280*720,640x480,640x480"):
        with pytest.raises(Exception):
            server.parse_image_sizes(bad)


def test_warmup_selects_every_reachable_bucket():
    buckets = (64, 128, 192, 256, 320, 384, 448, 512)
    assert server.select_warmup_buckets("none", buckets, 375) == ()
    assert server.select_warmup_buckets("auto", buckets, 375) == (384, 448, 512)
    assert server.select_warmup_buckets("auto", buckets, 385) == (448, 512)
    assert server.select_warmup_buckets((448, 512), buckets, 375) == (448, 512)
    with pytest.raises(ValueError, match=r"\[320\]"):
        server.select_warmup_buckets((320, 448), buckets, 375)


@pytest.mark.parametrize("tokens_per_word", [1, 2, 3])
def test_warmup_instruction_lands_inside_each_bucket(tokens_per_word):
    def prefix_length(instruction):
        return 372 + tokens_per_word * len(instruction.split())

    for bucket in (384, 448, 512):
        instruction, length = server.warmup_instruction(prefix_length, bucket)
        assert set(instruction.split()) == {"x"}
        assert bucket - 64 < length <= bucket == ((length + 63) // 64) * 64
        assert length == prefix_length(instruction)
    with pytest.raises(RuntimeError, match="bucket 320"):
        server.warmup_instruction(prefix_length, 320)


class _WarmCache:
    def __init__(self, limit):
        self.limit, self.entries = limit, {}

    def hit(self, signature):
        if signature in self.entries:
            self.entries[signature].replay_count += 1
            return
        if len(self.entries) >= self.limit:
            self.entries.pop(next(iter(self.entries)))
        self.entries[signature] = SimpleNamespace(replay_count=0, recapture_count=0)

    def snapshot(self):
        return list(self.entries.values())

    def size(self):
        return len(self.entries)

    def max_entries(self):
        return self.limit

    def cache_invariant_ok(self):
        return True


def _warm_policy_fake(*, vision_limit=8, action_limit=72):
    caches = {"vision": _WarmCache(vision_limit), "prefill": _WarmCache(24), "action": _WarmCache(action_limit)}
    calls = []

    def prepare(*, images, instruction, state, agent_pos_mask, dof_mask):
        assert [image.size for image in images.values()] == [(1280, 720), (640, 480), (640, 480)]
        assert state.shape == (26,) and agent_pos_mask is None and dof_mask is None
        return SimpleNamespace(prefix_length=374 + len(instruction.split()))

    class Policy:
        camera_names = ("face_view", "left_wrist_view", "right_wrist_view")
        checkpoint_profile = SimpleNamespace(prefix_buckets=(64, 128, 192, 256, 320, 384, 448, 512),
                                             rtc_max_delay=8)
        _runtime = SimpleNamespace(
            _prepare=prepare, _state_min=np.zeros(26, dtype=np.float32),
            base_model=SimpleNamespace(model=SimpleNamespace(
                visual=SimpleNamespace(_rpu_vision_graph_cache=caches["vision"]),
                language_model=SimpleNamespace(_rpu_qwen3_5=SimpleNamespace(
                    prefill_graph_cache=caches["prefill"])))),
            action_expert=SimpleNamespace(_rpu_qwen3_5=SimpleNamespace(action_graph_cache=caches["action"])))

        def predict_action_chunk(self, *, images, instruction, proprioception, noise_seed,
                                 rtc_prefix_actions=None, inference_delay=0):
            length = prepare(images=images, instruction=instruction, state=proprioception,
                             agent_pos_mask=None, dof_mask=None).prefix_length
            bucket = ((length + 63) // 64) * 64
            for name, signature in (("vision", bucket), ("prefill", bucket), ("action", (bucket, inference_delay))):
                caches[name].hit(signature)
            calls.append((bucket, inference_delay, rtc_prefix_actions))
            return SimpleNamespace(actions=("chunk", bucket, inference_delay), prefix_length=length)

    return Policy(), caches, calls


def test_warm_policy_builds_every_bucket_and_delay_then_replays():
    policy, caches, calls = _warm_policy_fake()
    server.warm_policy(policy, requested="auto", rtc_enabled=True,
                       image_sizes=server.parse_image_sizes(server.DEFAULT_WARMUP_IMAGE_SIZES))
    combos = [(bucket, delay) for bucket in (384, 448, 512) for delay in range(9)]
    assert [(bucket, delay) for bucket, delay, _ in calls] == combos * 2
    # RTC delays pin the bucket's own delay-0 chunk, like a real follow-up request.
    assert all(prefix == (None if delay == 0 else ("chunk", bucket, 0)) for bucket, delay, prefix in calls)
    assert {name: cache.size() for name, cache in caches.items()} == {"vision": 3, "prefill": 3, "action": 27}
    assert all(entry.replay_count >= 1 for cache in caches.values() for entry in cache.snapshot())


def test_warm_policy_without_rtc_runs_only_delay_zero():
    policy, caches, calls = _warm_policy_fake()
    server.warm_policy(policy, requested=(448,), rtc_enabled=False,
                       image_sizes=server.parse_image_sizes(server.DEFAULT_WARMUP_IMAGE_SIZES))
    assert [(bucket, delay) for bucket, delay, _ in calls] == [(448, 0), (448, 0)]


def test_warm_policy_rejects_vision_cache_smaller_than_bucket_set():
    policy, _, calls = _warm_policy_fake(vision_limit=1)
    with pytest.raises(RuntimeError, match="QWEN3_5_VISION_GRAPH_MAX_ENTRIES >= 3"):
        server.warm_policy(policy, requested="auto", rtc_enabled=True,
                           image_sizes=server.parse_image_sizes(server.DEFAULT_WARMUP_IMAGE_SIZES))
    assert len(calls) == 3 * 9  # Vision installs lazily: checked after the build pass, before verifying.


def test_warm_policy_fails_when_a_cache_evicts_warm_signatures():
    policy, _, _ = _warm_policy_fake(action_limit=20)
    with pytest.raises(RuntimeError, match="action GraphCache did not retain"):
        server.warm_policy(policy, requested="auto", rtc_enabled=True,
                           image_sizes=server.parse_image_sizes(server.DEFAULT_WARMUP_IMAGE_SIZES))
