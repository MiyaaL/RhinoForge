"""Local WebSocket integration with a deterministic fake policy, never a board.

The child process explicitly forbids Torch/backend imports. It runs only the
real transport and host protocol on loopback, and is reaped on every test path.
"""

from __future__ import annotations

import asyncio
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import msgpack
import numpy as np
from PIL import Image
import pytest


ROOT = Path(__file__).resolve().parents[1]


CHILD_PROGRAM = r'''
import asyncio
import importlib.abc
import sys
from types import SimpleNamespace

class BlockDeviceImports(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("torch", "rpu_backend"):
            raise AssertionError("fake server attempted a device import: " + name)
sys.meta_path.insert(0, BlockDeviceImports())
sys.path.insert(0, sys.argv[1])
import numpy as np
from wall_qwen35_server import serve_policy

class FakeActions:
    def __init__(self, value): self.value = value
    def detach(self): return self
    def cpu(self): return self
    def numpy(self): return self.value

class FakePolicy:
    action_horizon = int(sys.argv[3])
    action_dim = 26
    num_flow_steps = int(sys.argv[4])
    checkpoint_profile = SimpleNamespace(rtc_max_delay=8)

    def predict_action_chunk(self, **kwargs):
        assert tuple(kwargs["images"]) == ("face_view", "left_wrist_view", "right_wrist_view")
        assert all(image.mode == "RGB" and image.size == (64, 48)
                   for image in kwargs["images"].values())
        assert kwargs["instruction"] == "Pick a package, flip it to show the barcode, then pass it."
        result = np.zeros((1, self.action_horizon, 26), dtype=np.float32)
        result[0, :, 0] = np.arange(1, self.action_horizon + 1, dtype=np.float32) / 1000
        result[0, :, 10] = -np.arange(1, self.action_horizon + 1, dtype=np.float32) / 1000
        result[0, :, 3:9] = [1, 0, 0, 0, 1, 0]
        result[0, :, 13:19] = [1, 0, 0, 0, 1, 0]
        result[0, :, 9] = kwargs["proprioception"][9]
        result[0, :, 19] = kwargs["proprioception"][19]
        delay = kwargs.get("inference_delay", 0)
        if delay:
            result[0, :delay] = kwargs["rtc_prefix_actions"]
        return SimpleNamespace(actions=FakeActions(result))

args = SimpleNamespace(host="127.0.0.1", port=int(sys.argv[2]), rtc=True,
                       instruction="Pick a package, flip it to show the barcode, then pass it.")
asyncio.run(serve_policy(FakePolicy(), args))
'''


def _request():
    image = Image.new("RGB", (64, 48), (40, 130, 190))
    stream = BytesIO()
    image.save(stream, format="JPEG")
    encoded = base64.b64encode(stream.getvalue()).decode("ascii")
    return {
        "views": {name: [encoded] for name in ("camera_front", "camera_left", "camera_right")},
        "state": {"follow1_pos": [.2, -.1, .4, .35, -.2, .7, .04],
                  "follow2_pos": [-.3, .1, .5, -.6, .3, -.4, .06]},
        "instruction": ["Pick a package, flip it to show the barcode, then pass it."],
        "request_id": "ordinary-1", "capture_timestamp_ns": 123456789,
    }


def _decode_array(value):
    """Independent legacy numeric-array reader for inspecting server replies."""
    if b"nd" not in value:
        return value
    dtype = np.dtype(value[b"type"])
    assert not dtype.hasobject and dtype.fields is None
    result = np.frombuffer(value[b"data"], dtype=dtype).copy()
    return result.reshape(value[b"shape"]) if value[b"nd"] else result[0]


def _decode(payload):
    return msgpack.unpackb(payload, raw=False, object_hook=_decode_array)


async def _exercise_client(port, horizon, steps):
    from websockets.asyncio.client import connect

    async with connect(f"ws://127.0.0.1:{port}", proxy=None, open_timeout=5) as websocket:
        metadata = _decode(await asyncio.wait_for(websocket.recv(), timeout=5))
        assert metadata["action_horizon"] == horizon
        assert metadata["response_rows"] == horizon + 1
        assert metadata["num_flow_steps"] == steps
        assert metadata["dataset_key"] == "x2_normal" and metadata["robot_id"] == "10070"
        assert metadata["rtc"] is True and metadata["max_inference_delay"] == 8

        async def exchange(request):
            await websocket.send(msgpack.packb(request, use_bin_type=True))
            return _decode(await asyncio.wait_for(websocket.recv(), timeout=5))

        request = _request()
        ordinary = await exchange(request)
        assert "error" not in ordinary, ordinary
        predicted = ordinary["action_pred"]
        assert predicted.shape == (horizon + 1, 14)
        assert ordinary["follow1_pos"].shape == ordinary["follow2_pos"].shape == (horizon + 1, 7)
        sensor = np.concatenate((request["state"]["follow1_pos"], request["state"]["follow2_pos"])).astype(np.float32)
        np.testing.assert_array_equal(predicted[0], sensor)
        np.testing.assert_array_equal(np.concatenate((ordinary["follow1_pos"], ordinary["follow2_pos"]), axis=1), predicted)
        assert ordinary["actual_delay"] == 0
        assert ordinary["request_id"] == "ordinary-1"
        assert ordinary["capture_timestamp_ns"] == 123456789
        assert ordinary["action_meta"]["physical_units"] is True
        assert ordinary["server_timing"]["infer_ms"] >= 0

        # Mimic client execution/shift. The old current-time action is row 0,
        # while this new live sensor differs from that commanded old action.
        shifted_previous = predicted[3:].copy()
        request["state"]["follow1_pos"][0] += .017
        request["state"]["follow1_pos"][3:6] = [-.4, .1, -.6]
        request.update(use_rtc=True, inference_delay=20, rtc_mode="training_time",
                       num_flow_steps=steps, prev_action_chunk=shifted_previous.tolist(),
                       request_id="rtc-2", capture_timestamp_ns=123456999)
        rtc = await exchange(request)
        assert "error" not in rtc, rtc
        assert rtc["actual_delay"] == rtc["inference_delay"] == 8
        assert rtc["action_meta"]["requested_delay"] == 20
        assert rtc["action_meta"]["rtc"] is True
        np.testing.assert_allclose(rtc["action_pred"][1:9], shifted_previous[1:9], atol=3e-7)
        np.testing.assert_array_equal(rtc["action_pred"][0, :7], np.asarray(request["state"]["follow1_pos"], dtype=np.float32))
        assert rtc["request_id"] == "rtc-2" and rtc["capture_timestamp_ns"] == 123456999

        request["rtc_mode"] = "inference_time"
        request["request_id"] = "invalid-mode-3"
        failure = await exchange(request)
        assert failure["error"]["type"] == "ValueError"
        assert "training_time" in failure["error"]["message"]
        assert failure["request_id"] == "invalid-mode-3"

        recovered = await exchange(_request())
        assert "error" not in recovered, recovered
        np.testing.assert_array_equal(recovered["action_pred"], predicted)


@pytest.mark.parametrize("horizon,steps", [(32, 10), (16, 8)])
def test_real_websocket_fake_policy_rtc_error_recovery_and_health(horizon, steps):
    # No sudo or RPU access. The bound socket is only a loopback ephemeral-port
    # reservation; close it before the child opens its actual listener.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    environment = dict(os.environ)
    environment.pop("WALL_QWEN35_SERVER_PYTHON_ROOT", None)
    child = subprocess.Popen([sys.executable, "-c", CHILD_PROGRAM, str(ROOT / "examples"), str(port),
                              str(horizon), str(steps)],
                             env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 10
        health = None
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        while time.monotonic() < deadline:
            if child.poll() is not None:
                stdout, stderr = child.communicate()
                raise AssertionError(f"fake server exited: {child.returncode}\n{stdout}\n{stderr}")
            try:
                with opener.open(f"http://127.0.0.1:{port}/healthz", timeout=.5) as response:
                    assert response.status == 200
                    assert response.headers.get_content_type() == "application/json"
                    health = json.load(response)
                break
            except (urllib.error.URLError, TimeoutError):
                time.sleep(.05)
        assert health is not None, "fake server did not become ready"
        assert health["ready"] is True and health["pid"] == child.pid
        assert health["readiness"] == "policy-installed"
        asyncio.run(_exercise_client(port, horizon, steps))
    finally:
        if child.poll() is None:
            child.terminate()
        try:
            child.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.communicate(timeout=5)
    assert child.returncode == 0
