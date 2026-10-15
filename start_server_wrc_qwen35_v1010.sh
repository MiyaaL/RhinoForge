#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
SDK_ROOT="/mnt/nvme/miyaa/work/prof/wall_tf_input_20261012/sdk/v4"

# Keep this diagnostic profile isolated from installed packages and live services.
export CHECKPOINT_PATH="${CHECKPOINT_PATH:-/mnt/nvme/miyaa/work/ckpt/qwen35_2B_v1010_midtrain_30k}"
export WALL_QWEN35_SERVER_PYTHON_ROOT="${WALL_QWEN35_SERVER_PYTHON_ROOT:-$SCRIPT_DIR/artifacts/openloop_v1010_20261014/python_v4}"
export SERVER_STATE_DIR="${SERVER_STATE_DIR:-$SCRIPT_DIR/logs/wrc_qwen35_v1010}"
export RPU_OPS_LIBRARY="$SDK_ROOT/lib/librpu_ops.so"
export RPU_KERNEL_LIB_PATH="$SDK_ROOT/lib/rhinoOpLib_rhinoforge_v1.0.0.ref"
export RHINO_LAUNCH_LIB_DIR="$SDK_ROOT/lib"
export RPU_SOURCE_OPS=1
export WALL_QWEN35_OPT=1
export RPU_QWEN35_LANG_FUSION=1
export RPU_QWEN35_VISION_FUSION=0
export RPU_QWEN35_ACTION_FUSION=0
export RPU_QWEN35_WALL_PREREDUCE_RESIDUAL_GATE=0
export WALL_QWEN35_WAIT_BOARD_IDLE=1
export PORT="${PORT:-43001}"

exec bash "$SCRIPT_DIR/start_server_wrc_qwen35_2B.sh" \
    --rtc --num-flow-steps 8 \
    --instruction 'Pick a package, flip it to show the barcode, then pass it. [dir: r2l; speed: fast; quality: good; control_mode: model-base]' \
    "$@"
