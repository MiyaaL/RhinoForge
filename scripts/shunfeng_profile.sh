# shellcheck shell=bash
# CES v1010 SF package-sorting deployment, sourced by start_server_shunfeng.sh and
# run_wall_qwen35_shunfeng_openloop.sh so the open loop measures the served model.
# Defines variables and one helper; runs nothing.
#
# Code comes from this RhinoForge checkout and rpu_ops main (../rpu_ops), both
# editable installs in the ENV_SH environment. rpu_ops supplies librpu_ops, the
# Launch library and the operator asset. Everything else is in the runtime dir.
SHUNFENG_RUNTIME_DIR="${RHINOFORGE_RUNTIME_DIR:-/mnt/nvme/miyaa/work/src/runtime}"
SHUNFENG_ENV_SH="${ENV_SH:-$SHUNFENG_RUNTIME_DIR/env.sh}"
SHUNFENG_CHECKPOINT="${CHECKPOINT_PATH:-/mnt/nvme/miyaa/work/ckpt/qwen35_2B_v1010_midtrain_30k}"
# CES keeps saved scheduler steps ten and serves eight.
SHUNFENG_FLOW_STEPS=8
# Source operators with Language and Vision fusion; RTC keeps Action fusion and
# the pre-reduce gate off. Fused Vision (868 rows) and deferred Vision/Prefill
# completion replay the recorded 170 requests byte-identically to the unfused
# synchronous arm; set either variable to 0 to select that arm. The CES Vision
# Graph signature follows the prefix bucket: retain one entry per bucket (64..512).
SHUNFENG_RPU_ENV=(
    "RPU_SOURCE_OPS=1" "WALL_QWEN35_OPT=1" "RPU_QWEN35_LANG_FUSION=1"
    "RPU_QWEN35_VISION_FUSION=${RPU_QWEN35_VISION_FUSION:-1}"
    "RPU_QWEN35_ACTION_FUSION=0"
    "RPU_WALL_QWEN35_DEFERRED_GRAPHS=${RPU_WALL_QWEN35_DEFERRED_GRAPHS:-1}"
    "RPU_QWEN35_WALL_FUSED_SILU_MUL=0" "RPU_QWEN35_WALL_PREREDUCE_RESIDUAL_GATE=0"
    "RPU_FUSED_COEXIST_KEEP_PERSISTENT_GEN=1"
    "QWEN3_5_VISION_GRAPH_MAX_ENTRIES=8"
)

# Print the installed rpu_ops SDK prefix for the given Python interpreter.
shunfeng_rpu_ops_prefix() {
    "$1" -m rpu_ops --prefix \
        || { echo 'rpu_ops is not installed; run pip install -e . in rpu_ops main' >&2; return 1; }
}
