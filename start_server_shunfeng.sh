#!/usr/bin/env bash
# SF package-sorting service on RPU: local twin of the 5090
# /home/miyaa/work/openloop/v1010_20261013/start_server.sh.
# Same deployment: CES v1010 midtrain 1_30000, H16, 8 flow steps,
# training-time RTC, desktop H+1 wire (s_model shift), client task with the
# same default, port 43001, optional alignment dump in the 5090 format.
set -Eeuo pipefail
umask 077

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
RUN_ROOT="${RUN_ROOT:-/mnt/nvme/miyaa/work/openloop/v1010_shunfeng_rpu}"
SERVER_PORT="${PORT:-43001}"
SERVER_HOST="${BIND_HOST:-0.0.0.0}"
CHECKPOINT="${CHECKPOINT_PATH:-/mnt/nvme/miyaa/work/ckpt/qwen35_2B_v1010_midtrain_30k}"
STAGE="${WALL_QWEN35_SERVER_PYTHON_ROOT:-$SCRIPT_DIR/artifacts/openloop_v1010_20261014/python_v4}"
SDK_ROOT="${SDK_ROOT:-/mnt/nvme/miyaa/work/prof/wall_tf_input_20261012/sdk/v4}"
ENV_SH="${ENV_SH:-/mnt/nvme/miyaa/work/env.sh}"
# Fused Vision (868 rows, fixed SDK) and deferred Vision/Prefill completion both
# replay the recorded 170 requests byte-identically to the unfused synchronous arm.
VISION_FUSION="${RPU_QWEN35_VISION_FUSION:-1}"
DEFERRED_GRAPHS="${RPU_WALL_QWEN35_DEFERRED_GRAPHS:-1}"
START_TIMEOUT="${START_TIMEOUT:-600}"
INSTRUCTION='Pick a package, flip it to show the barcode, then pass it. [dir: r2l; speed: fast; quality: good; control_mode: model-base]'
STATE_DIR="$RUN_ROOT/server_$SERVER_PORT"
SERVER_DUMP_ENABLED=0
SERVER_DUMP_DIR="$RUN_ROOT/dumps/server_$SERVER_PORT"
ACTION=start

usage() {
    cat <<'EOF'
Usage: start_server_shunfeng.sh [--dump] [--dump-dir DIRECTORY] [--stop] [--check]

Start the RPU SF package-sorting service exactly like the 5090 start_server.sh
(ws://0.0.0.0:43001, health http://127.0.0.1:43001/healthz).
Default: dump disabled; --dump-dir also enables dump.
Dump directory must be under /mnt/nvme/miyaa/work/openloop.
An already-running server must be stopped before changing dump settings.

Local additions (the server needs root for /dev/rpu):
  --stop    Stop the owned server, then hand its logs and dumps back to you.
  --check   Board-free configuration check; loads no weights.
Environment: PORT, BIND_HOST, DUMP_QUEUE_SIZE (8), DUMP_MIN_FREE_GIB (1),
START_TIMEOUT (600 s, includes waiting for another board owner).
EOF
}

while (( $# )); do
    case "$1" in
        --dump) SERVER_DUMP_ENABLED=1; shift ;;
        --dump-dir)
            [[ $# -ge 2 && -n "$2" ]] || { echo '--dump-dir requires a directory' >&2; exit 2; }
            SERVER_DUMP_ENABLED=1; SERVER_DUMP_DIR="$2"; shift 2 ;;
        --stop) ACTION=stop; shift ;;
        --check) ACTION=check; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

MANAGER=(/usr/bin/python3 "$SCRIPT_DIR/scripts/wall_qwen35_server_process.py")
STATE_FILE="$STATE_DIR/server_$SERVER_PORT.json"
OWNER="$(id -u):$(id -g)"

if [[ "$ACTION" == stop ]]; then
    sudo "${MANAGER[@]}" stop --state-dir "$STATE_DIR" --port "$SERVER_PORT"
    for owned in "$STATE_DIR" "$SERVER_DUMP_DIR"; do
        [[ -e "$owned" ]] && sudo chown -R "$OWNER" -- "$owned"
    done
    exit 0
fi

SERVER_DUMP_DIR="$(realpath -m -- "$SERVER_DUMP_DIR")"
if (( SERVER_DUMP_ENABLED )) && [[ "$SERVER_DUMP_DIR" != /mnt/nvme/miyaa/work/openloop/* ]]; then
    echo 'Dump directory must be under /mnt/nvme/miyaa/work/openloop' >&2
    exit 2
fi
for required in "$RUN_ROOT/server_shunfeng.py" "$RUN_ROOT/alignment_dump_storage.py" \
    "$CHECKPOINT/model.safetensors" "$STAGE/rpu_backend/rpu_backend.so" \
    "$SDK_ROOT/lib/librpu_ops.so" "$SDK_ROOT/lib/rhinoOpLib_rhinoforge_v1.0.0.ref"; do
    [[ -r "$required" ]] || { echo "missing: $required" >&2; exit 1; }
done

set +u
# shellcheck disable=SC1090
source "$ENV_SH" >/dev/null
set -u
PYTHON_BIN="$CONDA_PREFIX/bin/python"
TORCH_LIB_DIR="$("$PYTHON_BIN" -c 'from pathlib import Path; import torch; print(Path(torch.__file__).resolve().parent / "lib")')"
DUMP_ARGS=()
if (( SERVER_DUMP_ENABLED )); then
    DUMP_ARGS=(--dump --dump-dir "$SERVER_DUMP_DIR"
               --dump-queue-size "${DUMP_QUEUE_SIZE:-8}"
               --dump-min-free-gib "${DUMP_MIN_FREE_GIB:-1}")
fi
# RPU runtime of the CES v1010 profile with RTC: source ops, Language fusion,
# unfused Vision (868 rows), Action fusion and pre-reduce gate off, RTC budgets.
ENV_ARGS=(
    "PATH=$CONDA_PREFIX/bin:$PATH" "CONDA_PREFIX=$CONDA_PREFIX" "TZ=Asia/Shanghai"
    "LD_LIBRARY_PATH=$SDK_ROOT/lib:$CONDA_PREFIX/lib:$TORCH_LIB_DIR"
    "PYTHONPATH=$STAGE" "WALL_QWEN35_SERVER_PYTHON_ROOT=$STAGE" "RHINOFORGE_ROOT=$SCRIPT_DIR"
    "RPU_OPS_LIBRARY=$SDK_ROOT/lib/librpu_ops.so"
    "RPU_KERNEL_LIB_PATH=$SDK_ROOT/lib/rhinoOpLib_rhinoforge_v1.0.0.ref"
    "RHINO_LAUNCH_LIB_DIR=$SDK_ROOT/lib"
    "RPU_SOURCE_OPS=1" "WALL_QWEN35_OPT=1" "RPU_FUSED_COEXIST_KEEP_PERSISTENT_GEN=1"
    "RPU_QWEN35_LANG_FUSION=1" "RPU_QWEN35_VISION_FUSION=$VISION_FUSION" "RPU_QWEN35_ACTION_FUSION=0"
    "RPU_WALL_QWEN35_DEFERRED_GRAPHS=$DEFERRED_GRAPHS"
    "RPU_QWEN35_WALL_FUSED_SILU_MUL=0" "RPU_QWEN35_WALL_PREREDUCE_RESIDUAL_GATE=0"
    "RPU_GRAPH_MAX_SEGMENT_ENTRIES=32768" "RPU_GRAPH_MAX_SEGMENT_COMMAND_MB=8"
    "RPU_GRAPH_MAX_SEGMENT_INSTRUCTION_MB=64"
    "LKN_MAX_BATCH_ENTRIES=131072" "LKN_KD_BUF_MB=32" "LKN_INSTR_BUF_MB=256"
    "WALL_QWEN35_WAIT_BOARD_IDLE=1"
    "PYTHONDONTWRITEBYTECODE=1" "PYTHONUNBUFFERED=1" "TOKENIZERS_PARALLELISM=false"
    "HF_HUB_OFFLINE=1" "TRANSFORMERS_OFFLINE=1" "HF_DATASETS_OFFLINE=1"
)
SERVER_ARGS=("$PYTHON_BIN" -u "$RUN_ROOT/server_shunfeng.py"
    --checkpoint "$CHECKPOINT" --host "$SERVER_HOST" --port "$SERVER_PORT"
    --instruction "$INSTRUCTION" --num-flow-steps 8 --rtc "${DUMP_ARGS[@]}")

if [[ "$ACTION" == check ]]; then
    exec /usr/bin/env "${ENV_ARGS[@]}" "${SERVER_ARGS[@]}" --check-config
fi

mkdir -p "$STATE_DIR"
# Like the 5090 script: an owned live server is reported, not restarted.
if sudo test -f "$STATE_FILE"; then
    if sudo /usr/bin/python3 - "$STATE_FILE" "$SERVER_DUMP_ENABLED" "$SERVER_DUMP_DIR" "$SCRIPT_DIR/scripts" <<'PY'
from pathlib import Path
import sys
state, dump, directory, scripts = sys.argv[1], sys.argv[2] == "1", sys.argv[3], sys.argv[4]
sys.path.insert(0, scripts)
from wall_qwen35_server_process import load_record, matches
record = load_record(Path(state))
if record is None or not matches(record):
    raise SystemExit(1)
argv = record["argv"]
if dump:
    if "--dump" not in argv:
        print("Server already running; dump is NOT enabled. Stop it after the current test, then restart with --dump.")
        raise SystemExit(3)
    if argv[argv.index("--dump-dir") + 1] != directory:
        print("Server already dumping to another directory; restart after the current test to change it.")
        raise SystemExit(3)
print(f"Already running: PID={record['pid']} ws://127.0.0.1:{record['port']}; log={record['log']}")
PY
    then exit 0
    elif [[ $? -eq 3 ]]; then exit 1
    fi
fi

sudo /usr/bin/env "${ENV_ARGS[@]}" "${MANAGER[@]}" start --state-dir "$STATE_DIR" \
    --host "$SERVER_HOST" --port "$SERVER_PORT" --timeout "$START_TIMEOUT" -- "${SERVER_ARGS[@]}"
SERVER_LOG="$(sudo /usr/bin/python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["log"])' "$STATE_FILE")"
sudo chown "$OWNER" -- "$SERVER_LOG"
ln -sfn -- "$SERVER_LOG" "$STATE_DIR/server.log"
echo "Ready: ws://$SERVER_HOST:$SERVER_PORT; health http://127.0.0.1:$SERVER_PORT/healthz"
echo "Log: $STATE_DIR/server.log"
(( SERVER_DUMP_ENABLED )) && echo "Dump: $SERVER_DUMP_DIR (root-owned until --stop)"
exit 0
