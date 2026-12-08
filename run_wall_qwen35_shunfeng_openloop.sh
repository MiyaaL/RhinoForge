#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
# The served SF sorting deployment (start_server_shunfeng.sh) replayed on the
# recorded episode: same checkpoint, flow steps, RPU switches, rpu_ops binaries
# and environment, all from the shared profile. Differences are inherent to the
# protocol: no RTC (each request is one unpinned chunk compared with the recorded
# master-arm trajectory), the episode's own task text instead of the client's,
# and the non-RTC Graph/SDK budgets that the runtime selects; Graphs build on
# first use instead of a startup warmup.
# shellcheck source=scripts/shunfeng_profile.sh
source "$SCRIPT_DIR/scripts/shunfeng_profile.sh"
export ENV_SH="$SHUNFENG_ENV_SH"
export CHECKPOINT_PATH="$SHUNFENG_CHECKPOINT"
export NUM_INFERENCE_STEPS="$SHUNFENG_FLOW_STEPS"
export "${SHUNFENG_RPU_ENV[@]}"
# The server's librpu_ops, Launch library and operator asset: the installed
# rpu_ops prefix. RPU_OPS_ROOT stays the rpu_ops main checkout it was installed
# from, whose git state the runner records as provenance.
RPU_OPS_PREFIX="$(set +u; source "$ENV_SH" >/dev/null; shunfeng_rpu_ops_prefix "$CONDA_PREFIX/bin/python")"
export RPU_OPS_ROOT="${RPU_OPS_ROOT:-$(cd -- "$SCRIPT_DIR/../rpu_ops" && pwd -P)}"
export RPU_OPS_LIBRARY="$RPU_OPS_PREFIX/lib/librpu_ops.so"
export RPU_KERNEL_LIB_PATH="$RPU_OPS_PREFIX/lib/rhinoOpLib_rhinoforge_v1.0.0.ref"
export RHINO_LAUNCH_LIB_DIR="$RPU_OPS_PREFIX/lib"

# --prec fp16|mxint8 (the server's option, from the shared profile) and
# --nfe N (cold Euler step count override, 1..10; the frozen profile serves 8);
# every other argument goes to run_wall_qwen35_openloop.sh.
PRECISION="${PREC:-fp16}"
NFE="${NFE:-}"
FORWARD=()
while (($#)); do
    case "$1" in
        --prec)
            [[ $# -ge 2 && -n "$2" ]] || { echo '--prec requires fp16, action_mxint8, mxint8 or rpu_c3' >&2; exit 2; }
            PRECISION="$2"; shift 2 ;;
        --prec=*) PRECISION="${1#--prec=}"; shift ;;
        --nfe)
            [[ $# -ge 2 && -n "$2" ]] || { echo '--nfe requires an integer in 1..10' >&2; exit 2; }
            NFE="$2"; shift 2 ;;
        --nfe=*) NFE="${1#--nfe=}"; shift ;;
        *) FORWARD+=("$1"); shift ;;
    esac
done
set -- "${FORWARD[@]}"
shunfeng_precision "$PRECISION" || exit 2
export "${SHUNFENG_PRECISION_ENV[@]}"
if [[ -n "$NFE" ]]; then
    [[ "$NFE" =~ ^[1-9][0-9]*$ && "$NFE" -le 10 ]] \
        || { echo "--nfe must be an integer in 1..10, got: $NFE" >&2; exit 2; }
    export NUM_INFERENCE_STEPS="$NFE"
fi

export DATASET_DIR="${DATASET_DIR:-/mnt/nvme/miyaa/work/dataset/20260924-night-desktop_sf_fuzhou_sort_pkg_v3-_c2_empty_desktop@MASTER_SLAVE_MODE@2026_09_24_22_42_56}"
export NOISE_SEED="${NOISE_SEED:-10236}"
export OUTPUT_DIR="${OUTPUT_DIR:-/mnt/nvme/miyaa/work/prof/wall_qwen35_shunfeng_openloop_$(date +%Y%m%d_%H%M%S)_$$}"

for argument in "$@"; do
    case "$argument" in
        --help|-h)
            printf '%s\n' '快递分拣 open-loop：整条 raw episode，H 从 checkpoint 读取，GT 从 anchor+1 开始。'
            printf '%s\n' '冻结 metadata 来自 openloop_meta.json；输出 run.log、report.json、meta.json 和预测/GT。'
            printf '%s\n' '运行配置与 start_server_shunfeng.sh 共用 scripts/shunfeng_profile.sh（checkpoint、步数、RPU 开关、rpu_ops 库），'
            printf '%s\n' '但 open-loop 不含 RTC、使用 episode 自带任务文本。沿用下列基础选项；--check/--dry-run 仅做板外输入检查。'
            printf '%s\n' '  --prec fp16|action_mxint8|mxint8|rpu_c3  精度（默认 fp16）；mxint8 = 所有已有 MXINT8 实现的模块（当前为 Action GEMM）'
            printf '%s\n' '  --nfe N                  冷启动 Euler 步数 1..10（默认 8，即 profile 的 SHUNFENG_FLOW_STEPS）'
            printf '%s\n' 'Profiling 默认关闭，指定目录才开启对应的 profile（会拉长时延，最终时延请不带 profiling 重跑）：'
            printf '%s\n' '  --torch-profile-dir DIR  每个请求一个 Torch trace'
            printf '%s\n' '  --hw-perf-dir DIR        r4 硬件 kernel/DMA Chrome trace'
            echo
            exec bash "$SCRIPT_DIR/run_wall_qwen35_openloop.sh" --help
            ;;
        --check|--dry-run)
            exec bash "$SCRIPT_DIR/run_wall_qwen35_openloop.sh" \
                --evaluation-protocol sorting_raw_future "$@" --no-sudo
            ;;
    esac
done

# Keep the existing process-global lease throughout the launcher and inference.
# The Python runner additionally waits for actual device FDs/mappings immediately
# before installation. Other owners are never terminated.
BOARD_LEASE="$SCRIPT_DIR/skills/rhinoforge-kernel-opt/scripts/board_lease.py"
BOARD_JOURNAL=/tmp/rhinoforge-rpu-board-v3.lock
LAUNCHER=(bash "$SCRIPT_DIR/run_wall_qwen35_openloop.sh"
    --evaluation-protocol sorting_raw_future "$@")
if ((EUID == 0)) || [[ ! -e "$BOARD_JOURNAL" || -O "$BOARD_JOURNAL" ]]; then
    exec /usr/bin/python3 "$BOARD_LEASE" --timeout 86400 -- "${LAUNCHER[@]}"
fi
# board_lease.py only opens a journal owned by its effective user, and a sudo
# lease leaves it root-owned. Lease as root, then run the launcher as the caller
# with the variables that sudo strips or rewrites restored.
CALLER_ENV=("PATH=$PATH" "USER=$(id -un)" "LOGNAME=$(id -un)")
for name in PYTHONPATH LD_LIBRARY_PATH; do
    if [[ -v $name ]]; then
        CALLER_ENV+=("$name=${!name}")
    fi
done
exec sudo -n --preserve-env /usr/bin/python3 -I "$BOARD_LEASE" --timeout 86400 -- \
    /usr/bin/setpriv --reuid="$(id -u)" --regid="$(id -g)" --init-groups -- \
    /usr/bin/env -u SUDO_COMMAND -u SUDO_USER -u SUDO_UID -u SUDO_GID \
    "${CALLER_ENV[@]}" "${LAUNCHER[@]}"
