from pathlib import Path
import json
import runpy

import numpy as np
import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def runner():
    return runpy.run_path(str(ROOT / "examples/wall_qwen35_openloop.py"))


@pytest.fixture
def recording(tmp_path, runner, monkeypatch):
    episode = tmp_path / "sorting_episode"
    checkpoint = tmp_path / "checkpoint"
    episode.mkdir()
    checkpoint.mkdir()
    rows = []
    for frame in range(19):
        row = {}
        for role in ("follow", "master"):
            for side in ("left", "right"):
                row[f"{role}_{side}_position"] = [frame, frame + 100, frame + 200]
                row[f"{role}_{side}_rotation"] = [0, 0, 0]
                row[f"{role}_{side}_gripper"] = frame
        rows.append(row)
    (episode / "sorting_episode.json").write_text(json.dumps({"data": rows}))
    (episode / "instruction.json").write_text(json.dumps({
        "sorting_episode": {"instruction": "Flip the package.", "distribute": {"0 19": "show barcode"}}
    }))
    (checkpoint / "config.yml").write_text(yaml.safe_dump({
        "model_type": "qwen3_5", "task": {
            "action_horizon_flow": 16,
            "agent_pos_config": runner["EXPECTED_AGENT_POS_CONFIG"],
            "dof_config": runner["EXPECTED_DOF_CONFIG"],
        }
    }))
    meta = {
        "schema_version": 1, "episode": "sorting_episode", "raw_frames": 19,
        "action_horizon": 16, "base_instruction": "Pick, flip and pass.",
        "frame_axis": "raw", "prediction_frame_offset": 1,
        "frame_meta_blocks": [f" [collector: silver; dir: r2l; quality: good{frame}]" for frame in range(19)],
    }
    (episode / "openloop_meta.json").write_text(json.dumps(meta))
    for name in runner["CAMERA_FILES"].values():
        (episode / name).touch()
    monkeypatch.setitem(runner["_parse_episode"].__globals__, "_video_metadata", lambda path: {
        "frames": 19, "fps": 20,
        "width": 1280 if path.name == "faceImg.mp4" else 640,
        "height": 720 if path.name == "faceImg.mp4" else 480,
    })
    monkeypatch.setitem(runner["_parse_episode"].__globals__, "_decode_selected_frames",
                        lambda path, requested: {frame: object() for frame in requested})
    return episode, checkpoint, meta


def test_sorting_future_window_covers_each_future_frame_once(runner, recording):
    episode, checkpoint, _ = recording
    # The real parcel episode has no event annotation; keep it that way.
    (episode / "instruction.json").write_text(json.dumps({"sorting_episode": {"instruction": "Flip."}}))
    original = (episode / "instruction.json").read_bytes()
    parsed = runner["_parse_episode"](episode, checkpoint, instruction_source="distribute",
                                     max_requests=0, evaluation_protocol="sorting_raw_future")
    assert [(s["start"], s["eval_steps"]) for s in parsed["segments"]] == [(0, 16), (16, 2)]
    targets = [runner["_segment_ground_truth"](parsed, segment) for segment in parsed["segments"]]
    np.testing.assert_array_equal(np.concatenate([frames for _, frames in targets]), np.arange(1, 19))
    np.testing.assert_array_equal(np.concatenate([target[:, 0] for target, _ in targets]), np.arange(1, 19))
    assert (episode / "instruction.json").read_bytes() == original
    assert runner["_segment_instruction"](parsed, parsed["segments"][1]) == {
        "task": "Pick, flip and pass. [collector: silver; dir: r2l; quality: good16]", "detail": ""
    }


def test_legacy_event_alignment_is_unchanged(runner, recording):
    episode, checkpoint, _ = recording
    parsed = runner["_parse_episode"](episode, checkpoint, instruction_source="distribute", max_requests=0)
    targets = [runner["_segment_ground_truth"](parsed, segment) for segment in parsed["segments"]]
    np.testing.assert_array_equal(np.concatenate([frames for _, frames in targets]), np.arange(19))
    assert runner["_segment_instruction"](parsed, parsed["segments"][0]) == {
        "task": "Flip the package.", "detail": "show barcode"
    }


@pytest.mark.parametrize("key,value", [("action_horizon", 32), ("raw_frames", 18),
                                       ("prediction_frame_offset", 0), ("frame_axis", "filtered")])
def test_sorting_rejects_mismatched_metadata_before_video_decode(runner, recording, key, value):
    episode, checkpoint, meta = recording
    meta[key] = value
    (episode / "openloop_meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="sorting episode metadata"):
        runner["_parse_episode"](episode, checkpoint, instruction_source="distribute", max_requests=0,
                                 evaluation_protocol="sorting_raw_future")


def test_board_check_detects_closed_fd_mappings(tmp_path):
    board = runpy.run_path(str(ROOT / "examples/wall_openloop_board.py"))
    for pid in (12345671, 12345672, 12345673):
        process = tmp_path / str(pid)
        (process / "fd").mkdir(parents=True)
        (process / "comm").write_text("other-worker\n")
        (process / "maps").write_text("")
    (tmp_path / "12345671/fd/9").symlink_to('/dev/rpu')
    (tmp_path / "12345672/maps").write_text("0000-1000 rw-s 00000000 01:01 1 /dev/mem\n")
    (tmp_path / "12345673/fd/9").symlink_to('/dev/null')
    assert board["board_occupants"](tmp_path) == [
        {"pid": 12345671, "comm": "other-worker", "devices": ["/dev/rpu"]},
        {"pid": 12345672, "comm": "other-worker", "devices": ["/dev/mem"]},
    ]
