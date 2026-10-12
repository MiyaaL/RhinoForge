"""Board-free report fixtures exercise frame alignment and independent errors."""

from __future__ import annotations

import base64
from html.parser import HTMLParser
import json
from pathlib import Path
import runpy
import subprocess
import sys

import numpy as np
import pytest


_MODULE = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/wall_openloop_html.py"))
load_report = _MODULE["load_report"]
render_html = _MODULE["render_html"]
write_html = _MODULE["write_html"]
build_openloop_report = _MODULE["build_openloop_report"]


def _fixture(tmp_path, *, gap=True):
    meta = {
        "status": "complete", "episode": "parcel_sorting", "checkpoint": "weights/1_76693",
        "action_horizon": 4, "action_dim": 26, "prediction_frame_offset": 1,
        "evaluated_steps": 6, "model_requests": 2, "recorded_frames": 20,
        "dof_mask": [1] * 20 + [0] * 6,
        "metrics": {"position_mae": .25, "rotation_geodesic_deg": 10, "gripper_mae": .5},
        "provenance": {"private_device_address": "do-not-include", "extension": {"sha256": "abc"}},
    }
    def graph(replays):
        return {name: {"size": 1, "invariant_ok": True, "replays": replays, "recaptures": 0,
                       "entries": [{"signature": f"{name}:A", "replay_count": replays,
                                    "recapture_count": 0, "kernel_count": 307, "segment_count": 1}]}
                for name in ("action", "vision", "base_prefill")}
    next_start = 10 if gap else 4
    segments = [
        {"request_idx": 0, "event_idx": 0, "start": 0, "stop": 4, "gt_start": 1,
         "gt_stop": 5, "eval_steps": 4, "prediction_steps": 4, "seconds": 2,
         "position_mae": .125, "rotation_geodesic_deg": 2, "gripper_mae": .75, "graph": graph(0)},
        {"request_idx": 1, "event_idx": 1 if gap else 0, "start": next_start, "stop": next_start + 2,
         "gt_start": next_start + 1, "gt_stop": next_start + 3, "eval_steps": 2,
         "prediction_steps": 2, "seconds": .1, "position_mae": .5,
         "rotation_geodesic_deg": 12, "gripper_mae": .25, "graph": graph(1)},
    ]
    gt = np.zeros((6, 14), dtype=np.float32)
    pred = np.arange(1, 7, dtype=np.float32)[:, None] * np.arange(1, 15, dtype=np.float32)[None, :]
    raw = np.arange(2 * 4 * 26, dtype=np.float32).reshape(2, 4, 26)
    raw[1, 2:] = 999  # Tail predictions were generated but never evaluated.
    for name, value in (("meta.json", meta), ("segments.json", segments),
                        ("report.json", build_openloop_report(meta, segments))):
        (tmp_path / name).write_text(json.dumps(value), encoding="utf-8")
    for name, value in (("pred_abs14.npy", pred), ("gt_abs14.npy", gt),
                        ("pred_relative26.npy", raw),
                        ("time.npy", np.array([1, 2, 3, 4, next_start + 1, next_start + 2], dtype=np.int64))):
        np.save(tmp_path / name, value)
    return meta, segments


def test_tail_crop_frame_gaps_and_independent_action_statistics(tmp_path):
    _fixture(tmp_path)
    data = load_report(tmp_path)
    assert data["frames"] == [1, 2, 3, 4, 11, 12]
    assert data["breaks"] == [0, 4]
    assert data["raw"][0] == [0, 26, 52, 78, 104, 130]
    assert all(len(channel) == 6 and 999 not in channel for channel in data["raw"])
    assert len(data["statistics"]) == 14
    assert data["statistics"][0] == {"label": "left_x", "mae": 3.5,
                                      "rmse": pytest.approx(np.sqrt(91 / 6)), "max_abs": 6}
    assert data["statistics"][13]["mae"] == 49
    assert data["requests"][0]["phase"] == "capture"
    assert data["requests"][1]["phase"] == "replay"
    assert data["requests"][1]["steps"] == 2
    assert data["requests"][1]["milliseconds"] == 100
    assert data["requests"][1]["rotation_geodesic_deg"] == 12
    assert data["mask"] == [1] * 20 + [0] * 6
    assert "do-not-include" not in json.dumps(data)


def test_contiguous_frames_break_only_when_event_changes(tmp_path):
    _, segments = _fixture(tmp_path, gap=False)
    assert load_report(tmp_path)["breaks"] == [0]
    segments[1]["event_idx"] = 1
    (tmp_path / "segments.json").write_text(json.dumps(segments))
    assert load_report(tmp_path)["breaks"] == [0, 4]


@pytest.mark.parametrize("change,match", [
    ("misaligned_frame", "align"), ("floating_frame", "integer"),
    ("wrong_shape", "shape"), ("nan", "finite"),
    ("request_order", "sequential"), ("gt_offset", "offset"),
    ("outside_recording", "frame count"), ("raw_wrong_horizon", "shape"),
    ("mask", "binary"), ("phase", "phases"), ("incomplete", "complete"),
])
def test_invalid_artifacts_fail_before_publish(tmp_path, change, match):
    meta, segments = _fixture(tmp_path)
    if change in ("misaligned_frame", "floating_frame"):
        frames = np.load(tmp_path / "time.npy")
        if change == "misaligned_frame":
            frames[-1] = 18
        else:
            frames = frames.astype(np.float64)
        np.save(tmp_path / "time.npy", frames)
    elif change in ("wrong_shape", "nan"):
        pred = np.load(tmp_path / "pred_abs14.npy")
        if change == "wrong_shape":
            pred = pred[:, :13]
        else:
            pred[0, 0] = np.nan
        np.save(tmp_path / "pred_abs14.npy", pred)
    elif change == "raw_wrong_horizon":
        np.save(tmp_path / "pred_relative26.npy", np.zeros((2, 3, 26)))
    elif change == "request_order":
        segments[1]["request_idx"] = 5
    elif change == "gt_offset":
        segments[1]["gt_start"] = 10
    elif change == "outside_recording":
        meta["recorded_frames"] = 10
    elif change == "mask":
        meta["dof_mask"][3] = .5
    elif change == "incomplete":
        meta["status"] = "running"
    elif change == "phase":
        report = json.loads((tmp_path / "report.json").read_text())
        report["performance"]["request_phases"] = ["replay", "replay"]
        (tmp_path / "report.json").write_text(json.dumps(report))
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    (tmp_path / "segments.json").write_text(json.dumps(segments))
    output = tmp_path / "output.html"
    with pytest.raises(ValueError, match=match):
        write_html(tmp_path, output)
    assert not output.exists()


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.external = []
        self.script_count = 0

    def handle_starttag(self, tag, attrs):
        if tag == "script":
            self.script_count += 1
        for name, value in attrs:
            if name in ("href", "src") and value and not value.startswith(("data:", "#")):
                self.external.append(value)


def test_standalone_untrusted_metadata_cannot_terminate_script(tmp_path):
    meta, _ = _fixture(tmp_path)
    malicious = '</script><script>alert("bad")</script>&<img src=x onerror=alert(1)>__DATA____EPISODE__'
    meta["episode"] = malicious
    meta["checkpoint"] = malicious
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    data = load_report(tmp_path)
    document = render_html(data)
    parser = _Links()
    parser.feed(document)
    assert parser.external == []
    assert parser.script_count == 2
    assert '<script>alert("bad")' not in document
    assert "&lt;img src=x" in document
    json_data = document.split('<script id="report-data" type="application/json">', 1)[1].split('</script>', 1)[0]
    assert json.loads(json_data)["receipt"]["episode"] == malicious
    assert "无该空间 GT" in document
    assert "6D 表示" in document
    assert "Euler 分量误差是未包裹的数值差" in document


def test_optional_standard_png_and_overwrite_are_explicit(tmp_path):
    _fixture(tmp_path)
    assert load_report(tmp_path)["standard_plot"] is None
    # A known tiny PNG keeps fixture independent of matplotlib/device imports.
    encoded = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a5l8AAAAASUVORK5CYII=')
    (tmp_path / "openloop_abs14.png").write_bytes(encoded)
    data = load_report(tmp_path)
    assert base64.b64decode(data["standard_plot"].split(',', 1)[1]) == encoded
    output = write_html(tmp_path)
    initial = output.read_text()
    with pytest.raises(FileExistsError):
        write_html(tmp_path)
    write_html(tmp_path, force=True)
    assert output.read_text() == initial
    assert "data:image/png;base64," in initial


def test_cli_generates_without_loading_torch_or_backend(tmp_path):
    _fixture(tmp_path)
    script = Path(__file__).resolve().parents[1] / "examples/wall_openloop_html.py"
    boot = tmp_path / "boot"
    boot.mkdir()
    # Fail the subprocess if any optional backend is even imported.
    (boot / "sitecustomize.py").write_text(
        "import sys\n"
        "class Block:\n"
        " def find_spec(self, name, *args):\n"
        "  if name.split('.')[0] in ('torch','rpu_backend'): raise RuntimeError('device import forbidden')\n"
        "sys.meta_path.insert(0,Block())\n"
    )
    import os
    env = dict(os.environ, PYTHONPATH=str(boot))
    result = subprocess.run([sys.executable, str(script), "--run-dir", str(tmp_path)],
                            env=env, text=True, capture_output=True, check=True)
    assert "Open-loop HTML:" in result.stdout
    assert (tmp_path / "openloop_report.html").is_file()
