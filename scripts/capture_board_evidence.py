#!/usr/bin/env python3
"""Capture one bounded board command with raw boot and kernel-log evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path


DEFAULT_DRIVER_PATTERN = r"(?i)(rpu|rhino|hx_mem|hxmem|hxil)"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_bytes(path: Path, payload: bytes) -> None:
    path.write_bytes(payload)
    os.chmod(path, 0o644)


def write_text(path: Path, payload: str) -> None:
    write_bytes(path, payload.encode("utf-8"))


def wall_time() -> datetime:
    return datetime.now().astimezone()


def dmesg_timestamp(value: datetime) -> str:
    # util-linux dmesg parses local wall time. The UTC offset and exact padded
    # interval remain recorded in the manifest for independent reconstruction.
    return value.strftime("%Y-%m-%d %H:%M:%S")


def dmesg_bounds(start: datetime, end: datetime) -> tuple[datetime, datetime]:
    since = (start - timedelta(seconds=2)).replace(microsecond=0)
    until_unrounded = end + timedelta(seconds=2)
    until = until_unrounded.replace(microsecond=0)
    if until < until_unrounded:
        until += timedelta(seconds=1)
    return since, until


def parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--boot-id-path",
        type=Path,
        default=Path("/proc/sys/kernel/random/boot_id"),
    )
    parser.add_argument(
        "--dmesg-executable", type=Path, default=Path("/usr/bin/dmesg")
    )
    parser.add_argument("--driver-pattern", default=DEFAULT_DRIVER_PATTERN)
    parser.add_argument("--owner-uid", type=int)
    parser.add_argument("--owner-gid", type=int)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.command and args.command[0] == "--":
        args.command = args.command[1:]
    if not args.command:
        parser.error("a command is required after --")
    if args.output_dir.exists():
        parser.error("--output-dir must not already exist")
    re.compile(args.driver_pattern)
    if args.owner_uid is None and "SUDO_UID" in os.environ:
        args.owner_uid = int(os.environ["SUDO_UID"])
    if args.owner_gid is None and "SUDO_GID" in os.environ:
        args.owner_gid = int(os.environ["SUDO_GID"])
    if (args.owner_uid is None) != (args.owner_gid is None):
        parser.error("--owner-uid and --owner-gid must be supplied together")
    if ((args.owner_uid is not None and args.owner_uid < 0) or
            (args.owner_gid is not None and args.owner_gid < 0)):
        parser.error("evidence owner ids must be non-negative")
    return args


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse(raw_argv)
    args.output_dir.mkdir(mode=0o755, parents=True, exist_ok=False)

    boot_before = args.boot_id_path.read_bytes()
    write_bytes(args.output_dir / "boot-id-before.txt", boot_before)
    start = wall_time()
    start_monotonic_ns = __import__("time").monotonic_ns()

    board_log = args.output_dir / "board.log"
    with board_log.open("wb") as stream:
        command_result = subprocess.run(
            args.command,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        )
    os.chmod(board_log, 0o644)

    end_monotonic_ns = __import__("time").monotonic_ns()
    end = wall_time()
    boot_after = args.boot_id_path.read_bytes()
    write_bytes(args.output_dir / "boot-id-after.txt", boot_after)
    write_text(args.output_dir / "command-exit-code.txt", f"{command_result.returncode}\n")
    write_text(
        args.output_dir / "command-argv.json",
        json.dumps(args.command, ensure_ascii=False, indent=2) + "\n",
    )

    dmesg_start, dmesg_end = dmesg_bounds(start, end)
    dmesg_argv = [
        str(args.dmesg_executable),
        "--color=never",
        "--time-format",
        "iso",
        "--since",
        dmesg_timestamp(dmesg_start),
        "--until",
        dmesg_timestamp(dmesg_end),
    ]
    dmesg_result = subprocess.run(
        dmesg_argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    write_bytes(args.output_dir / "dmesg-window.raw.txt", dmesg_result.stdout)
    write_bytes(args.output_dir / "dmesg-stderr.raw.txt", dmesg_result.stderr)
    write_text(args.output_dir / "dmesg-exit-code.txt", f"{dmesg_result.returncode}\n")
    write_text(
        args.output_dir / "dmesg-argv.json",
        json.dumps(dmesg_argv, ensure_ascii=False, indent=2) + "\n",
    )
    pattern = re.compile(args.driver_pattern)
    decoded = dmesg_result.stdout.decode("utf-8", errors="surrogateescape")
    filtered = "".join(line for line in decoded.splitlines(keepends=True)
                       if pattern.search(line))
    write_bytes(
        args.output_dir / "dmesg-driver-filtered.raw.txt",
        filtered.encode("utf-8", errors="surrogateescape"),
    )

    evidence_names = [
        "boot-id-before.txt",
        "boot-id-after.txt",
        "board.log",
        "command-exit-code.txt",
        "command-argv.json",
        "dmesg-window.raw.txt",
        "dmesg-stderr.raw.txt",
        "dmesg-exit-code.txt",
        "dmesg-argv.json",
        "dmesg-driver-filtered.raw.txt",
    ]
    manifest = {
        "schema": "rhinoforge-board-evidence-v1",
        "capture_argv": [sys.executable, str(Path(__file__).resolve()), *raw_argv],
        "command_argv": args.command,
        "command_exit_code": command_result.returncode,
        "command_started_at": start.isoformat(),
        "command_finished_at": end.isoformat(),
        "command_started_monotonic_ns": start_monotonic_ns,
        "command_finished_monotonic_ns": end_monotonic_ns,
        "boot_id_path": str(args.boot_id_path),
        "boot_id_unchanged": boot_before == boot_after,
        "dmesg_argv": dmesg_argv,
        "dmesg_exit_code": dmesg_result.returncode,
        "dmesg_window": {
            "since_local": dmesg_timestamp(dmesg_start),
            "until_local": dmesg_timestamp(dmesg_end),
            "timezone": start.strftime("%z"),
            "padding_seconds": 2,
        },
        "driver_pattern": args.driver_pattern,
        "evidence_owner": (
            {"uid": args.owner_uid, "gid": args.owner_gid}
            if args.owner_uid is not None else None
        ),
        "files": {name: sha256(args.output_dir / name) for name in evidence_names},
    }
    write_text(
        args.output_dir / "capture-manifest.json",
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )

    if args.owner_uid is not None:
        for path in args.output_dir.iterdir():
            os.chown(path, args.owner_uid, args.owner_gid)
        os.chown(args.output_dir, args.owner_uid, args.owner_gid)

    sys.stdout.buffer.write(board_log.read_bytes())
    print(
        json.dumps(
            {
                "capture_manifest": str(args.output_dir / "capture-manifest.json"),
                "command_exit_code": command_result.returncode,
                "dmesg_exit_code": dmesg_result.returncode,
                "boot_id_unchanged": boot_before == boot_after,
            },
            sort_keys=True,
        )
    )
    if dmesg_result.returncode != 0 or boot_before != boot_after:
        return 125
    return command_result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
