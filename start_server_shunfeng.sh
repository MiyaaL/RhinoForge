#!/usr/bin/env bash
# SF package-sorting service on RPU: local twin of the 5090
# /home/miyaa/work/openloop/v1010_20261013/start_server.sh.
# Same deployment: CES v1010 midtrain 1_30000, H16, 8 flow steps,
# training-time RTC, desktop H+1 wire (s_model shift), client task with the
# same default, port 43001, optional alignment dump in the 5090 format.
set -Eeuo pipefail
umask 077

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
# The deployment (checkpoint, steps, RPU switches, code and runtime sources) is
# shared with run_wall_qwen35_shunfeng_openloop.sh.
# shellcheck source=scripts/shunfeng_profile.sh
source "$SCRIPT_DIR/scripts/shunfeng_profile.sh"
APP_DIR="$SHUNFENG_RUNTIME_DIR/shunfeng"
# RUN_ROOT only receives logs, process state and dumps.
RUN_ROOT="${RUN_ROOT:-/mnt/nvme/miyaa/work/openloop/v1010_shunfeng_rpu}"
SERVER_PORT="${PORT:-43001}"
SERVER_HOST="${BIND_HOST:-0.0.0.0}"
CHECKPOINT="$SHUNFENG_CHECKPOINT"
ENV_SH="$SHUNFENG_ENV_SH"
START_TIMEOUT="${START_TIMEOUT:-600}"
INSTRUCTION='Pick a package, flip it to show the barcode, then pass it. [dir: r2l; speed: fast; quality: good; control_mode: model-base]'
STATE_DIR="$RUN_ROOT/server_$SERVER_PORT"
SERVER_DUMP_ENABLED=0
SERVER_DUMP_DIR="$RUN_ROOT/dumps/server_$SERVER_PORT"
PRECISION="${PREC:-fp16}"
NFE="${NFE:-}"
ACTION=start

usage() {
    cat <<'EOF'
Usage: start_server_shunfeng.sh [--prec fp16|action_mxint8|mxint8|w8] [--nfe N] [--dump] [--dump-dir DIRECTORY] [--stop] [--check]

Start the RPU SF package-sorting service exactly like the 5090 start_server.sh
(ws://0.0.0.0:43001, health http://127.0.0.1:43001/healthz).
Default: dump disabled; --dump-dir also enables dump.
Dump directory must be under /mnt/nvme/miyaa/work/openloop.
An already-running server must be stopped before changing dump, precision or NFE.

--prec fp16 (default) or mxint8: MXINT8 W8A16 for every module with an MXINT8
path (today the Action GEMMs; the device quantizes their weights at startup).
--nfe N: cold Euler step count 1..10 (default: the profile's 8). The frozen
checkpoint serves any count; the saved scheduler files stay unchanged.

Local additions (the server needs root for /dev/rpu):
  --stop    Stop the owned server, then hand its logs and dumps back to you.
  --check   Board-free configuration check; loads no weights.
Environment: PORT, BIND_HOST, DUMP_QUEUE_SIZE (8), DUMP_MIN_FREE_GIB (1),
START_TIMEOUT (600 s, includes waiting for another board owner and Graph warmup),
WARMUP_BUCKETS (auto = every reachable prefix bucket; none; or e.g. 448,512).
EOF
}

while (( $# )); do
    case "$1" in
        --dump) SERVER_DUMP_ENABLED=1; shift ;;
        --dump-dir)
            [[ $# -ge 2 && -n "$2" ]] || { echo '--dump-dir requires a directory' >&2; exit 2; }
            SERVER_DUMP_ENABLED=1; SERVER_DUMP_DIR="$2"; shift 2 ;;
        --prec)
            [[ $# -ge 2 && -n "$2" ]] || { echo '--prec requires fp16, action_mxint8, mxint8 or w8' >&2; exit 2; }
            PRECISION="$2"; shift 2 ;;
        --prec=*) PRECISION="${1#--prec=}"; shift ;;
        --nfe)
            [[ $# -ge 2 && -n "$2" ]] || { echo '--nfe requires an integer in 1..10' >&2; exit 2; }
            NFE="$2"; shift 2 ;;
        --nfe=*) NFE="${1#--nfe=}"; shift ;;
        --stop) ACTION=stop; shift ;;
        --check) ACTION=check; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

if [[ -n "$NFE" ]]; then
    [[ "$NFE" =~ ^[1-9][0-9]*$ && "$NFE" -le 10 ]] \
        || { echo "--nfe must be an integer in 1..10, got: $NFE" >&2; exit 2; }
else
    NFE="$SHUNFENG_FLOW_STEPS"
fi

shunfeng_precision "$PRECISION" || exit 2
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
set +u
# shellcheck disable=SC1090
source "$ENV_SH" >/dev/null
set -u
PYTHON_BIN="$CONDA_PREFIX/bin/python"
TORCH_LIB_DIR="$("$PYTHON_BIN" -c 'from pathlib import Path; import torch; print(Path(torch.__file__).resolve().parent / "lib")')"
RPU_OPS_PREFIX="$(shunfeng_rpu_ops_prefix "$PYTHON_BIN")" || exit 1
for required in "$APP_DIR/server_shunfeng.py" "$APP_DIR/alignment_dump_storage.py" \
    "$CHECKPOINT/model.safetensors" \
    "$RPU_OPS_PREFIX/lib/librpu_ops.so" "$RPU_OPS_PREFIX/lib/rhinoOpLib_rhinoforge_v1.0.0.ref"; do
    [[ -r "$required" ]] || { echo "missing: $required" >&2; exit 1; }
done
DUMP_ARGS=()
if (( SERVER_DUMP_ENABLED )); then
    DUMP_ARGS=(--dump --dump-dir "$SERVER_DUMP_DIR"
               --dump-queue-size "${DUMP_QUEUE_SIZE:-8}"
               --dump-min-free-gib "${DUMP_MIN_FREE_GIB:-1}")
fi
# The shared RPU switches plus the RTC Graph/SDK budgets, which Rhino Launch
# fixes when the native extension loads.
ENV_ARGS=(
    "PATH=$CONDA_PREFIX/bin:$PATH" "CONDA_PREFIX=$CONDA_PREFIX" "TZ=Asia/Shanghai"
    "LD_LIBRARY_PATH=$RPU_OPS_PREFIX/lib:$CONDA_PREFIX/lib:$TORCH_LIB_DIR"
    "RHINOFORGE_ROOT=$SCRIPT_DIR"
    "RPU_OPS_LIBRARY=$RPU_OPS_PREFIX/lib/librpu_ops.so"
    "RPU_KERNEL_LIB_PATH=$RPU_OPS_PREFIX/lib/rhinoOpLib_rhinoforge_v1.0.0.ref"
    "RHINO_LAUNCH_LIB_DIR=$RPU_OPS_PREFIX/lib"
    "${SHUNFENG_RPU_ENV[@]}" "${SHUNFENG_PRECISION_ENV[@]}"
    "RPU_WALL_QWEN35_ACTION_MXINT8_VERIFY=${RPU_WALL_QWEN35_ACTION_MXINT8_VERIFY:-0}"
    "RPU_WALL_QWEN35_ACTION_SPM_W=${RPU_WALL_QWEN35_ACTION_SPM_W:-0}"
    "RPU_WALL_QWEN35_VISION_FP8_VERIFY=${RPU_WALL_QWEN35_VISION_FP8_VERIFY:-0}"
    "RPU_WALL_QWEN35_LANG_FP8_VERIFY=${RPU_WALL_QWEN35_LANG_FP8_VERIFY:-0}"
    "RPU_WALL_QWEN35_MXINT8_STRICT=${RPU_WALL_QWEN35_MXINT8_STRICT:-0}"
    "RPU_GRAPH_MAX_SEGMENT_ENTRIES=32768" "RPU_GRAPH_MAX_SEGMENT_COMMAND_MB=8"
    "RPU_GRAPH_MAX_SEGMENT_INSTRUCTION_MB=64"
    # Launch 1.2.0 reserves one arena per live Graph up front. The auto warmup
    # keeps every bucket's Vision, Prefill and nine Action Graphs: 3 buckets x
    # 11 = 33 today (space for the 384/448/512 request envelope). The default 8
    # fails the next bucket transition with "graph arena pool capacity exhausted".
    "RPU_GRAPH_ARENA_COUNT=${RPU_GRAPH_ARENA_COUNT:-48}"
    "LKN_MAX_BATCH_ENTRIES=131072" "LKN_KD_BUF_MB=32" "LKN_INSTR_BUF_MB=256"
    "WALL_QWEN35_WAIT_BOARD_IDLE=1"
    "PYTHONDONTWRITEBYTECODE=1" "PYTHONUNBUFFERED=1" "TOKENIZERS_PARALLELISM=false"
    "HF_HUB_OFFLINE=1" "TRANSFORMERS_OFFLINE=1" "HF_DATASETS_OFFLINE=1"
)
SERVER_ARGS=("$PYTHON_BIN" -u "$APP_DIR/server_shunfeng.py"
    --checkpoint "$CHECKPOINT" --host "$SERVER_HOST" --port "$SERVER_PORT"
    --instruction "$INSTRUCTION" --num-flow-steps "$NFE" --rtc "${DUMP_ARGS[@]}"
    "${SHUNFENG_PRECISION_ARGS[@]}"
    # Build every reachable prefix bucket x RTC delay before listening; the
    # client may send a longer instruction than the default and cross 448.
    --warmup-buckets "${WARMUP_BUCKETS:-auto}")

if [[ "$ACTION" == check ]]; then
    exec /usr/bin/env "${ENV_ARGS[@]}" "${SERVER_ARGS[@]}" --check-config
fi

mkdir -p "$STATE_DIR"
# Like the 5090 script: an owned live server is reported, not restarted.
if sudo test -f "$STATE_FILE"; then
    if sudo /usr/bin/python3 - "$STATE_FILE" "$SERVER_DUMP_ENABLED" "$SERVER_DUMP_DIR" "$SCRIPT_DIR/scripts" "$PRECISION" "$NFE" <<'PY'
from pathlib import Path
import sys
state, dump, directory, scripts = sys.argv[1], sys.argv[2] == "1", sys.argv[3], sys.argv[4]
sys.path.insert(0, scripts)
from wall_qwen35_server_process import load_record, matches
record = load_record(Path(state))
if record is None or not matches(record):
    raise SystemExit(1)
argv = record["argv"]
act_running = argv[argv.index("--action-precision") + 1] if "--action-precision" in argv else "fp16"
proc_env = {}
try:
    raw = Path(f"/proc/{record['pid']}/environ").read_bytes()
    for item in raw.split(b"\0"):
        if b"=" in item:
            k, v = item.split(b"=", 1)
            proc_env[k.decode("utf-8", "ignore")] = v.decode("utf-8", "ignore")
except OSError:
    pass
vis_running = proc_env.get("RPU_WALL_QWEN35_VISION_PRECISION", "fp16")
lang_running = proc_env.get("RPU_WALL_QWEN35_LANG_PRECISION", "fp16")
if act_running == "fp16" and vis_running == "fp16" and lang_running == "fp16":
    running = "fp16"
elif act_running == "mxint8" and vis_running == "fp16" and lang_running == "fp16":
    running = "action_mxint8"
elif act_running == "mxint8" and vis_running == "mxint8" and lang_running == "fp16":
    running = "mxint8"
elif act_running == "mxint8" and vis_running == "fp8_w8a8" and lang_running == "fp8_w8a8":
    running = "w8"
else:
    running = f"act={act_running},vis={vis_running},lang={lang_running}"
want_prec = "w8" if sys.argv[5] == "rpu_c3" else sys.argv[5]
if running != want_prec:
    print(f"Server already running with --prec {running}; stop it after the current test, then restart with --prec {sys.argv[5]}.")
    raise SystemExit(3)
steps = argv[argv.index("--num-flow-steps") + 1] if "--num-flow-steps" in argv else "8"
if steps != sys.argv[6]:
    print(f"Server already running with NFE {steps}; stop it after the current test, then restart with --nfe {sys.argv[6]}.")
    raise SystemExit(3)
if dump:
    if "--dump" not in argv:
        print("Server already running; dump is NOT enabled. Stop it after the current test, then restart with --dump.")
        raise SystemExit(3)
    if argv[argv.index("--dump-dir") + 1] != directory:
        print("Server already dumping to another directory; restart after the current test to change it.")
        raise SystemExit(3)
print(f"Already running: PID={record['pid']} ws://127.0.0.1:{record['port']} --prec {running} --nfe {steps}; log={record['log']}")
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
echo "Ready: ws://$SERVER_HOST:$SERVER_PORT (--prec $PRECISION --nfe $NFE); health http://127.0.0.1:$SERVER_PORT/healthz"
echo "Log: $STATE_DIR/server.log"
(( SERVER_DUMP_ENABLED )) && echo "Dump: $SERVER_DUMP_DIR (root-owned until --stop)"
exit 0
