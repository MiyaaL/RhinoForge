"""Board-free subprocess ownership tests using a tiny HTTP service."""

import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
MANAGER = ROOT / "scripts/wall_qwen35_server_process.py"
spec = importlib.util.spec_from_file_location("wall_server_process", MANAGER)
manager = importlib.util.module_from_spec(spec)
spec.loader.exec_module(manager)


@pytest.fixture
def service(tmp_path):
    script = tmp_path / "fake_server.py"
    script.write_text('''
import http.server, json, os, signal, sys, time
from pathlib import Path
port = int(sys.argv[1])
mode = sys.argv[2]
Path(sys.argv[3]).write_text(str(os.getpid()))
if mode == "exit":
    print("deliberate startup failure", flush=True)
    raise SystemExit(7)
if mode == "hang":
    time.sleep(60)
if mode == "ignore-term":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        pid = os.getpid() + (1 if mode == "wrong-pid" else 0)
        self.wfile.write(json.dumps({"ready": True, "pid": pid}).encode())
    def log_message(self, *args):
        pass
http.server.HTTPServer(("127.0.0.1", port), Handler).serve_forever()
''')
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    state = tmp_path / "state"
    child_pid = tmp_path / "child.pid"

    def call(operation, mode="ready", timeout="3", extra=()):
        command = ["/usr/bin/python3", str(MANAGER), operation,
                   "--state-dir", str(state), "--port", str(port), "--timeout", timeout]
        command.extend(extra)
        if operation == "start":
            command.extend(["--host", "127.0.0.1", "--", sys.executable,
                            str(script), str(port), mode, str(child_pid)])
        return subprocess.run(command, text=True, capture_output=True, timeout=10)

    yield call, state, port, child_pid
    if state.exists():
        for path in state.glob("server_*.json"):
                call("stop", timeout="1", extra=("--force",))


def test_ready_duplicate_stop_restart_preserves_unique_logs(service):
    call, state, port, _ = service
    first = call("start")
    assert first.returncode == 0, first.stderr
    assert "ready pid=" in first.stdout
    record = json.loads((state / f"server_{port}.json").read_text())
    assert manager.matches(record)
    duplicate = call("start")
    assert duplicate.returncode == 1
    assert "already running" in duplicate.stderr
    assert call("stop").returncode == 0
    assert not manager.matches(record)
    assert not (state / f"server_{port}.json").exists()
    assert call("start").returncode == 0
    assert len(list(state.glob("*.log"))) == 2
    assert call("stop").returncode == 0


def test_reused_pid_marker_never_signals_unrelated_process(service):
    call, state, port, _ = service
    victim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        record = manager.serializable_identity(victim.pid)
        record["start_ticks"] -= 1  # PID now belongs to another process.
        state.mkdir()
        marker = state / f"server_{port}.json"
        marker.write_text(json.dumps(record))
        result = call("stop")
        assert result.returncode == 0, result.stderr
        assert "no process signaled" in result.stdout
        assert victim.poll() is None
        assert not marker.exists()
    finally:
        victim.terminate()
        victim.wait(timeout=5)


@pytest.mark.parametrize("mode, message", [
    ("exit", "server exited"), ("hang", "readiness timeout"),
    ("wrong-pid", "readiness timeout"),
])
def test_failed_start_reaps_child_and_keeps_diagnostic_log(service, mode, message):
    call, state, _, child_pid = service
    result = call("start", mode=mode, timeout="0.5")
    assert result.returncode == 1
    assert message in result.stderr
    assert not list(state.glob("*.json"))
    assert len(list(state.glob("*.log"))) == 1
    assert manager.identity(int(child_pid.read_text())) is None


def test_stop_timeout_retains_identity_until_explicit_force(service):
    call, state, port, _ = service
    result = call("start", mode="ignore-term")
    assert result.returncode == 0, result.stderr
    marker = state / f"server_{port}.json"
    record = json.loads(marker.read_text())
    result = call("stop", timeout="0.1")
    assert result.returncode == 1
    assert "did not stop; identity retained" in result.stderr
    assert marker.exists() and manager.matches(record)
    result = call("stop", timeout="0.1", extra=("--force",))
    assert result.returncode == 0, result.stderr
    assert not marker.exists() and not manager.matches(record)


def test_occupied_port_fails_without_spawning_or_stopping_its_owner(service):
    call, state, port, child_pid = service
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", port))
        listener.listen()
        result = call("start")
        assert result.returncode == 1
        assert "Address already in use" in result.stderr
        assert not child_pid.exists()
        assert not list(state.glob("*.json"))


@pytest.mark.parametrize("rtc,opt,steps", [(False, "0", 10), (False, "1", 8), (True, "1", 8)])
def test_shell_check_preserves_explicit_runtime_and_never_uses_sudo(tmp_path, rtc, opt, steps):
    env_file = tmp_path / "env.sh"
    prefix = tmp_path / "env"
    (prefix / "bin").mkdir(parents=True)
    env_file.write_text(
        f'export CONDA_PREFIX="{prefix}"\n'
        'export RPU_SOURCE_OPS=0\nexport WALL_QWEN35_OPT=0\n'
        'export RPU_QWEN35_VISION_FUSION=1\n'
        'export RPU_KERNEL_LIB_PATH=/incorrect/from/activation.ref\n'
        'export PYTHONPATH=/activation/python\n'
    )
    fake_python = prefix / "bin/python"
    output = tmp_path / "check.json"
    fake_python.write_text(f'''#!{sys.executable}
import json, os, sys
if sys.argv[1] == "-c":
    print("/fake/torch/lib")
else:
    from pathlib import Path
    Path({str(output)!r}).write_text(json.dumps({{"argv": sys.argv[1:], "env": dict(os.environ)}}))
''')
    fake_python.chmod(0o755)
    assets = tmp_path / "assets"
    assets.mkdir()
    ref = assets / "operator.ref"
    ref.touch()
    Path(str(ref) + ".kernels").touch()
    (assets / "librhino_launch.so").touch()
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    stage = tmp_path / "staged-python"
    (stage / "rpu_backend").mkdir(parents=True)
    for name in ("__init__.py", "rpu_backend.so", "rpu_ops_identity.json"):
        (stage / "rpu_backend" / name).touch()
    env = dict(os.environ, ENV_SH=str(env_file), RPU_KERNEL_LIB_PATH=str(ref),
               RHINO_LAUNCH_LIB_DIR=str(assets), PYTHONPATH="/caller/python",
               RPU_SOURCE_OPS="1", WALL_QWEN35_OPT=opt, RUN_WITH_SUDO="1",
               WALL_QWEN35_SERVER_PYTHON_ROOT=str(stage),
               RPU_QWEN35_VISION_FUSION="0",
               RPU_QWEN35_ACTION_FUSION="1", RPU_QWEN35_WALL_PREREDUCE_RESIDUAL_GATE="1")
    command = ["bash", str(ROOT / "start_server_wrc_qwen35_2B.sh"), "--check",
               "--checkpoint", str(checkpoint), "--num-flow-steps", str(steps)]
    if rtc:
        command.append("--rtc")
    result = subprocess.run(
        command, env=env, text=True, capture_output=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
    captured = json.loads(output.read_text())
    assert ("--rtc" in captured["argv"]) == rtc
    assert "--check-config" in captured["argv"]
    assert captured["argv"][captured["argv"].index("--num-flow-steps") + 1] == str(steps)
    assert captured["env"]["RPU_SOURCE_OPS"] == "1"
    assert captured["env"]["WALL_QWEN35_OPT"] == opt
    assert captured["env"]["RPU_KERNEL_LIB_PATH"] == str(ref)
    assert captured["env"]["PYTHONPATH"] == f"{stage}:/caller/python:/activation/python"
    assert captured["env"]["WALL_QWEN35_SERVER_PYTHON_ROOT"] == str(stage)
    expected_budgets = ("32768", "8", "64", "131072", "32", "256") if rtc else (
        ("32768", "8", "64", "65536", "16", "128") if opt == "1" else
        ("8192", "4", "32", "65536", "8", "64")
    )
    names = ("RPU_GRAPH_MAX_SEGMENT_ENTRIES", "RPU_GRAPH_MAX_SEGMENT_COMMAND_MB",
             "RPU_GRAPH_MAX_SEGMENT_INSTRUCTION_MB", "LKN_MAX_BATCH_ENTRIES",
             "LKN_KD_BUF_MB", "LKN_INSTR_BUF_MB")
    assert tuple(captured["env"][name] for name in names) == expected_budgets
    assert captured["env"]["RPU_QWEN35_ACTION_FUSION"] == ("0" if rtc else "1")
    assert captured["env"]["RPU_QWEN35_VISION_FUSION"] == "0"
    assert captured["env"]["RPU_QWEN35_WALL_PREREDUCE_RESIDUAL_GATE"] == ("0" if rtc else "1")


def test_shell_rejects_rtc_without_optimization_before_environment_loading(tmp_path):
    result = subprocess.run(
        ["bash", str(ROOT / "start_server_wrc_qwen35_2B.sh"), "--rtc", "--check"],
        env=dict(os.environ, WALL_QWEN35_OPT="0", ENV_SH=str(tmp_path / "absent.sh")),
        text=True, capture_output=True, timeout=5,
    )
    assert result.returncode == 2
    assert "--rtc requires WALL_QWEN35_OPT=1" in result.stderr
