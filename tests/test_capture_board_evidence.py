import importlib.util
import json
from pathlib import Path
import stat
import tempfile
from datetime import datetime, timedelta, timezone


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "capture_board_evidence.py"
SPEC = importlib.util.spec_from_file_location("capture_board_evidence", MODULE_PATH)
capture = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(capture)


def test_dmesg_bounds_use_supported_whole_seconds_and_cover_padded_run():
    start = datetime(2026, 9, 21, 17, 50, 47, 365381,
                     tzinfo=timezone(timedelta(hours=8)))
    end = datetime(2026, 9, 21, 17, 50, 53, 1,
                   tzinfo=timezone(timedelta(hours=8)))
    since, until = capture.dmesg_bounds(start, end)
    assert since <= start - timedelta(seconds=2)
    assert until >= end + timedelta(seconds=2)
    assert since.microsecond == 0 and until.microsecond == 0
    assert "." not in capture.dmesg_timestamp(since)
    assert "." not in capture.dmesg_timestamp(until)


def test_capture_persists_raw_boot_command_and_dmesg_evidence():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        boot = root / "boot-id"
        boot.write_text("11111111-2222-3333-4444-555555555555\n")
        dmesg = root / "fake-dmesg"
        dmesg.write_text(
            "#!/bin/sh\n"
            "printf 'ordinary line\\nRPU driver probe line\\n'\n"
        )
        dmesg.chmod(dmesg.stat().st_mode | stat.S_IXUSR)
        output = root / "receipt"
        rc = capture.main([
            "--output-dir", str(output),
            "--boot-id-path", str(boot),
            "--dmesg-executable", str(dmesg),
            "--", "/bin/sh", "-c", "printf 'payload output\\n'",
        ])
        assert rc == 0
        manifest = json.loads((output / "capture-manifest.json").read_text())
        assert manifest["command_argv"] == [
            "/bin/sh", "-c", "printf 'payload output\\n'"
        ]
        assert manifest["command_exit_code"] == 0
        assert manifest["dmesg_exit_code"] == 0
        assert manifest["boot_id_unchanged"] is True
        assert (output / "boot-id-before.txt").read_bytes() == boot.read_bytes()
        assert (output / "boot-id-after.txt").read_bytes() == boot.read_bytes()
        assert (output / "board.log").read_text() == "payload output\n"
        assert (output / "dmesg-driver-filtered.raw.txt").read_text() == (
            "RPU driver probe line\n"
        )
        for name, digest in manifest["files"].items():
            assert capture.sha256(output / name) == digest
