#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
SERVER_STATE_DIR="${SERVER_STATE_DIR:-$SCRIPT_DIR/logs/wrc_qwen35_2B}"
PORT="${PORT:-43009}"
RUN_WITH_SUDO="${RUN_WITH_SUDO:-1}"
STOP_TIMEOUT="${STOP_TIMEOUT:-30}"
force=0
while (($#)); do
    case "$1" in
        -h|--help)
            printf '%s\n' 'Usage: bash stop_server_wrc_qwen35_2B.sh [--port PORT] [--state-dir PATH] [--no-sudo] [--timeout SEC] [--force]' \
                'Stops only the recorded server after PID/start-time/boot/command identity checks.' \
                '--force sends SIGKILL if SIGTERM has not completed within the timeout.'
            exit 0 ;;
        --no-sudo) RUN_WITH_SUDO=0; shift ;;
        --sudo) RUN_WITH_SUDO=1; shift ;;
        --force) force=1; shift ;;
        --port|--state-dir|--timeout)
            [[ $# -ge 2 && -n "$2" ]] || { printf '%s requires a value\n' "$1" >&2; exit 2; }
            case "$1" in
                --port) PORT="$2" ;;
                --state-dir) SERVER_STATE_DIR="$2" ;;
                --timeout) STOP_TIMEOUT="$2" ;;
            esac
            shift 2 ;;
        *) printf 'unknown option: %s\n' "$1" >&2; exit 2 ;;
    esac
done
[[ "$RUN_WITH_SUDO" == 0 || "$RUN_WITH_SUDO" == 1 ]] || { printf 'RUN_WITH_SUDO must be 0 or 1\n' >&2; exit 2; }
args=(/usr/bin/python3 "$SCRIPT_DIR/scripts/wall_qwen35_server_process.py" stop
    --state-dir "$SERVER_STATE_DIR" --port "$PORT" --timeout "$STOP_TIMEOUT")
((force == 0)) || args+=(--force)
if ((RUN_WITH_SUDO && EUID != 0)); then
    exec sudo "${args[@]}"
fi
exec "${args[@]}"
