#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
# Same deployment as start_server_shunfeng.sh: CES v1010 midtrain 1_30000, H16,
# eight flow steps, the isolated ABI 11 package with its matching SDK, Language
# and Vision fusion, unfused Action, and deferred Graph completion. The open
# loop has no RTC: each request is one unpinned chunk compared with the recorded
# master-arm trajectory, so inference_delay and the wire shift do not apply.
SDK_ROOT="${SDK_ROOT:-/mnt/nvme/miyaa/work/openloop/v1010_runtime/sdk}"
STAGE="${WALL_QWEN35_SERVER_PYTHON_ROOT:-/mnt/nvme/miyaa/work/openloop/v1010_runtime/python_v4}"

export DATASET_DIR="${DATASET_DIR:-/mnt/nvme/miyaa/work/dataset/20260924-night-desktop_sf_fuzhou_sort_pkg_v3-_c2_empty_desktop@MASTER_SLAVE_MODE@2026_09_24_22_42_56}"
export CHECKPOINT_PATH="${CHECKPOINT_PATH:-/mnt/nvme/miyaa/work/ckpt/qwen35_2B_v1010_midtrain_30k}"
export NOISE_SEED="${NOISE_SEED:-10236}"
export OUTPUT_DIR="${OUTPUT_DIR:-/mnt/nvme/miyaa/work/prof/wall_qwen35_sorting_openloop_$(date +%Y%m%d_%H%M%S)_$$}"
# CES keeps saved scheduler steps ten and serves eight.
export NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-8}"

# Runtime assets: the staged diagnostic package and the SDK it was built against.
export PYTHONPATH="${PYTHONPATH:-$STAGE}"
export RPU_OPS_ROOT="${RPU_OPS_ROOT:-$SDK_ROOT}"
export RPU_OPS_LIBRARY="${RPU_OPS_LIBRARY:-$SDK_ROOT/lib/librpu_ops.so}"
export RPU_KERNEL_LIB_PATH="${RPU_KERNEL_LIB_PATH:-$SDK_ROOT/lib/rhinoOpLib_rhinoforge_v1.0.0.ref}"
export RHINO_LAUNCH_LIB_DIR="${RHINO_LAUNCH_LIB_DIR:-$SDK_ROOT/lib}"

export RPU_SOURCE_OPS="${RPU_SOURCE_OPS:-1}"
export WALL_QWEN35_OPT="${WALL_QWEN35_OPT:-1}"
export RPU_QWEN35_LANG_FUSION="${RPU_QWEN35_LANG_FUSION:-1}"
export RPU_QWEN35_VISION_FUSION="${RPU_QWEN35_VISION_FUSION:-1}"
export RPU_QWEN35_ACTION_FUSION="${RPU_QWEN35_ACTION_FUSION:-0}"
export RPU_QWEN35_WALL_FUSED_SILU_MUL="${RPU_QWEN35_WALL_FUSED_SILU_MUL:-0}"
export RPU_QWEN35_WALL_PREREDUCE_RESIDUAL_GATE="${RPU_QWEN35_WALL_PREREDUCE_RESIDUAL_GATE:-0}"
export RPU_WALL_QWEN35_DEFERRED_GRAPHS="${RPU_WALL_QWEN35_DEFERRED_GRAPHS:-1}"
# CES puts the packed embedding in the Vision Graph, so its signature follows
# the prefix bucket. Retain one entry per admitted bucket (64..512) instead of
# evicting and rebuilding all three Graphs when an episode crosses a bucket.
export QWEN3_5_VISION_GRAPH_MAX_ENTRIES="${QWEN3_5_VISION_GRAPH_MAX_ENTRIES:-8}"

for argument in "$@"; do
    case "$argument" in
        --help|-h)
            printf '%s\n' '快递分拣 open-loop：整条 raw episode，H 从 checkpoint 读取，GT 从 anchor+1 开始。'
            printf '%s\n' '冻结 metadata 来自 openloop_meta.json；输出 run.log、report.json、meta.json 和预测/GT。'
            printf '%s\n' '运行配置对标 start_server_shunfeng.sh（CES v1010、八步、SDK v4、融合 Vision、延迟完成），'
            printf '%s\n' 'open-loop 本身不含 RTC。沿用下列基础选项；--check/--dry-run 仅做板外输入检查。'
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
exec /usr/bin/python3 "$SCRIPT_DIR/skills/rhinoforge-kernel-opt/scripts/board_lease.py" \
    --timeout 86400 -- bash "$SCRIPT_DIR/run_wall_qwen35_openloop.sh" \
    --evaluation-protocol sorting_raw_future "$@"
