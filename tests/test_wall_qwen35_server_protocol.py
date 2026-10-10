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


def test_canonical_camera_alias_and_single_string_array(wire_request):
    wire_request["views"] = {name: value for name, value in zip(protocol.CAMERAS, wire_request["views"].values())}
    wire_request["instruction"] = np.asarray(["Pick a package."])
    prepared = protocol.prepare_request(wire_request, rtc_enabled=False)
    assert prepared.instruction == "Pick a package."


def test_rtc_discards_anchor_clamps_and_uses_live_sensor(wire_request):
    sensor, _ = protocol.sensor_state(wire_request["state"])
    previous = np.repeat(sensor[None], 12, axis=0)
    previous[:, 0] += np.arange(12) / 100
    previous[0, :3] = 999  # Not a valid sensor reference; must be discarded.
    wire_request.update(use_rtc=True, inference_delay=20, prev_action_chunk=previous)
    prepared = protocol.prepare_request(wire_request, rtc_enabled=True)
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


def test_response_has_exact_sensor_anchor_and_owned_physical_arrays(wire_request):
    prepared = protocol.prepare_request(wire_request, rtc_enabled=False)
    absolute = np.repeat(prepared.sensor_ee14[None], 32, axis=0)
    absolute[:, 0] += 0.05
    physical = protocol.absolute14_to_relative26(absolute, prepared.sensor_ee14)
    response = protocol.action_response(physical[None], prepared, infer_ms=25)
    assert response["action_pred"].shape == (33, 14)
    np.testing.assert_array_equal(response["action_pred"][0], prepared.sensor_ee14)
    np.testing.assert_allclose(response["action_pred"][1:], absolute, atol=1e-7)
    assert response["action_meta"]["already_denormalized"] is True
    assert response["actual_delay"] == 0
    response["follow1_pos"][:] = 100
    assert response["action_pred"][0, 0] != 100


def test_predict_boundary_forwards_physical_prefix_and_d0_omits_it(wire_request):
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
        def predict_action_chunk(self, **kwargs):
            calls.append(kwargs)
            sensor, _ = protocol.sensor_state(wire_request["state"])
            result = protocol.absolute14_to_relative26(np.repeat(sensor[None], 32, axis=0), sensor)
            if "rtc_prefix_actions" in kwargs:
                result[:kwargs["inference_delay"]] = kwargs["rtc_prefix_actions"]
            return SimpleNamespace(actions=FakeActions(result[None]))

    policy = FakePolicy()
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
        "action_horizon": 32, "action_dim": 26, "response_rows": 33,
    }
    assert report["profile_validation"].startswith("not checked;")
    assert "action_horizon" not in report  # The checkpoint has not been inspected.
    assert report["weights_loaded"] is False and report["board_accessed"] is False
    assert all(item["available"] for item in report["dependencies"].values())


@pytest.mark.parametrize("fail_install", [False, True])
def test_single_policy_install_precedes_listener_and_always_closes(tmp_path, monkeypatch, fail_install):
    events = []
    monkeypatch.delenv("WALL_QWEN35_SERVER_PYTHON_ROOT", raising=False)

    class Policy:
        action_horizon = 32
        action_dim = 26

        @classmethod
        def from_checkpoint(cls, checkpoint, **kwargs):
            assert kwargs["rtc_enabled"] is True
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
            server.main(["--checkpoint", str(tmp_path), "--rtc"])
        assert events == ["bind", "install", "close"]
    else:
        assert server.main(["--checkpoint", str(tmp_path), "--rtc"]) == 0
        assert events == ["bind", "install", "serve", "close"]


@pytest.mark.parametrize("horizon,dimension", [(16, 26), (32, 14)])
def test_incompatible_wire_profile_rejected_before_weight_load_or_listener(
    tmp_path, monkeypatch, horizon, dimension,
):
    events = []
    monkeypatch.delenv("WALL_QWEN35_SERVER_PYTHON_ROOT", raising=False)

    class Policy:
        action_horizon = horizon
        action_dim = dimension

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
    with pytest.raises(ValueError, match="WRC server requires H32"):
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
