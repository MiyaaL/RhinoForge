#!/usr/bin/env python3
"""Linux process ownership for the local Wall Qwen3.5 service (no backend imports)."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request


def identity(pid: int) -> dict | None:
    """Read the kernel start identity; a zombie is already stopped."""
    try:
        proc = Path(f"/proc/{pid}")
        stat = (proc / "stat").read_text().rsplit(")", 1)[1].split()
        if stat[0] == "Z":
            return None
        return {
            "pid": pid,
            "start_ticks": int(stat[19]),
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "argv": (proc / "cmdline").read_bytes().rstrip(b"\0").split(b"\0"),
        }
    except FileNotFoundError:
        return None


def serializable_identity(pid: int) -> dict | None:
    value = identity(pid)
    if value is not None:
        value["argv"] = [os.fsdecode(arg) for arg in value["argv"]]
    return value


def matches(record: dict) -> bool:
    current = serializable_identity(record["pid"])
    return current is not None and all(current[key] == record[key] for key in current)


def load_record(path: Path) -> dict | None:
    if not path.exists():
        return None
    value = json.loads(path.read_text())
    if not isinstance(value, dict) or not isinstance(value.get("pid"), int) or value["pid"] <= 1:
        raise RuntimeError(f"invalid process identity: {path}")
    if not all(key in value for key in ("start_ticks", "boot_id", "argv")):
        raise RuntimeError(f"incomplete process identity: {path}")
    return value


@contextlib.contextmanager
def process_lock(directory: Path, port: int):
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (directory / f"server_{port}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"another start/stop operation owns port {port}") from exc
        yield directory / f"server_{port}.json"


def signal_owned(record: dict, sig: signal.Signals, timeout: float) -> bool:
    """Pin the process before checking identity, then signal through the pidfd."""
    try:
        descriptor = os.pidfd_open(record["pid"])
    except ProcessLookupError:
        return True
    try:
        if not matches(record):
            return True  # stale marker: never signal the new occupant of this PID
        try:
            signal.pidfd_send_signal(descriptor, sig)
        except ProcessLookupError:
            return True
        poll = select.poll()
        poll.register(descriptor, select.POLLIN)
        return bool(poll.poll(max(1, int(timeout * 1000))))
    finally:
        os.close(descriptor)


def stop_owned(record: dict, timeout: float, force: bool = False) -> None:
    if signal_owned(record, signal.SIGTERM, timeout):
        return
    if force and signal_owned(record, signal.SIGKILL, 5):
        return
    raise RuntimeError(
        f"server pid={record['pid']} did not stop; identity retained. "
        "Retry stop with --force to permit SIGKILL."
    )


def require_free_port(host: str, port: int) -> None:
    # This is a preflight only. Readiness also checks the serving PID to reject
    # an unrelated process that wins the bind race after this socket closes.
    address = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)[0]
    with socket.socket(address[0], address[1], address[2]) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(address[4])


def ready(host: str, port: int, pid: int) -> bool:
    host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    if ":" in host:
        host = f"[{host}]"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://{host}:{port}/healthz", timeout=0.5) as response:
            value = json.load(response)
        return isinstance(value, dict) and value.get("ready") is True and value.get("pid") == pid
    except (OSError, ValueError, urllib.error.URLError):
        return False


def start(args: argparse.Namespace, state_file: Path) -> tuple | None:
    previous = load_record(state_file)
    if previous is not None and matches(previous):
        raise RuntimeError(f"server already running: pid={previous['pid']}, log={previous.get('log')}")
    require_free_port(args.host, args.port)
    if not args.command:
        raise RuntimeError("missing server command after --")
    log = state_file.parent / f"server_{args.port}_{time.time_ns()}.log"
    process = None
    record = None
    try:
        with log.open("x") as output:
            process = subprocess.Popen(
                args.command, stdin=subprocess.DEVNULL, stdout=output,
                stderr=subprocess.STDOUT, start_new_session=True,
            )
        record = serializable_identity(process.pid)
        if record is None:
            raise RuntimeError(f"server exited during startup (status={process.poll()}); log={log}")
        record.update(log=str(log), port=args.port, host=args.host)
        temporary = state_file.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(state_file)
        print(f"[wrc-qwen35-server] starting pid={process.pid}; log={log}", flush=True)
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"server exited (status={process.returncode}); log={log}")
            if ready(args.host, args.port, process.pid):
                print(f"[wrc-qwen35-server] ready pid={process.pid} port={args.port}; log={log}", flush=True)
                break
            time.sleep(0.1)
        else:
            raise RuntimeError(f"readiness timeout after {args.timeout:g}s; log={log}")
    except BaseException:
        if record is not None:
            stop_owned(record, 5, force=True)
        elif process is not None and process.poll() is None:
            # Popen still owns this unreaped child, so PID reuse is impossible.
            process.terminate()
            process.wait(timeout=5)
        if process is not None:
            process.wait(timeout=5)
        state_file.unlink(missing_ok=True)
        raise
    if args.foreground:
        # Release the lock so the separate stop command remains usable.
        return process, record
    return None


def main(argv: list[str] | None = None) -> int:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="operation", required=True)
    for name in ("start", "stop"):
        subparser = subparsers.add_parser(name)
        subparser.add_argument("--state-dir", required=True, type=Path)
        subparser.add_argument("--port", type=int, default=43009)
        subparser.add_argument("--timeout", type=float, default=600 if name == "start" else 30)
        if name == "start":
            subparser.add_argument("--host", default="0.0.0.0")
            subparser.add_argument("--foreground", action="store_true")
            subparser.add_argument("command", nargs=argparse.REMAINDER)
        else:
            subparser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535 or not 0 < args.timeout < float("inf"):
        parser.error("port must be 1..65535 and timeout must be finite and positive")
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        parser.error("Linux pidfd support is required to stop only the owned process")
    args.state_dir = args.state_dir.resolve()
    if args.operation == "start" and args.command[:1] == ["--"]:
        args.command.pop(0)
    attached = None
    try:
        with process_lock(args.state_dir, args.port) as state_file:
            if args.operation == "start":
                attached = start(args, state_file)
            else:
                record = load_record(state_file)
                if record is None:
                    print("[wrc-qwen35-server] no managed server recorded")
                else:
                    owned = matches(record)
                    stop_owned(record, args.timeout, args.force)
                    state_file.unlink(missing_ok=True)
                    print("[wrc-qwen35-server] " + ("stopped owned server" if owned else "removed stale identity; no process signaled"))
        if attached is not None:
            process, record = attached
            try:
                returncode = process.wait()
            except KeyboardInterrupt:
                stop_owned(record, 30)
                returncode = process.wait()
            finally:
                with process_lock(args.state_dir, args.port) as state_file:
                    if load_record(state_file) == record and not matches(record):
                        state_file.unlink(missing_ok=True)
            return 0 if returncode == -signal.SIGTERM else returncode
        return 0
    except KeyboardInterrupt:
        print("[wrc-qwen35-server] startup interrupted", file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        print(f"[wrc-qwen35-server] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
