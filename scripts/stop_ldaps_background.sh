#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage:
  scripts/stop_ldaps_background.sh [options]

Options:
  --log-dir DIR          Log directory. Default: logs/ldaps or LDAPS_LOG_DIR.
  --pid-file FILE        PID file. Default: <log-dir>/fetch_ldaps.pid or LDAPS_PID_FILE.
  --timeout-seconds N    Seconds to wait before SIGKILL. Default: 10 or LDAPS_STOP_TIMEOUT_SECONDS.
  -h, --help             Show this help.

Examples:
  scripts/stop_ldaps_background.sh
  scripts/stop_ldaps_background.sh --pid-file logs/ldaps/fetch_ldaps.pid
USAGE
}

is_running() {
  local pid="$1"
  local stat

  if ! kill -0 "$pid" 2>/dev/null; then
    return 1
  fi

  stat="$(ps -p "$pid" -o stat= 2>/dev/null | tr -d '[:space:]' || true)"
  if [[ "$stat" == *Z* ]]; then
    return 1
  fi

  return 0
}

is_expected_collector() {
  local pid="$1"
  local command

  command="$(ps -p "$pid" -o command= 2>/dev/null || true)"
  [[ "$command" == *"fetch_ldaps.py"* || "$command" == *"fetch_ldaps_2023.py"* ]]
}

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
log_dir="${LDAPS_LOG_DIR:-$root_dir/logs/ldaps}"
pid_file="${LDAPS_PID_FILE:-}"
timeout_seconds="${LDAPS_STOP_TIMEOUT_SECONDS:-10}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --log-dir)
      if [[ $# -lt 2 ]]; then
        echo "Missing value for --log-dir" >&2
        exit 2
      fi
      log_dir="$2"
      shift 2
      ;;
    --pid-file)
      if [[ $# -lt 2 ]]; then
        echo "Missing value for --pid-file" >&2
        exit 2
      fi
      pid_file="$2"
      shift 2
      ;;
    --timeout-seconds)
      if [[ $# -lt 2 ]]; then
        echo "Missing value for --timeout-seconds" >&2
        exit 2
      fi
      timeout_seconds="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "$pid_file" ]]; then
  pid_file="$log_dir/fetch_ldaps.pid"
  legacy_pid_file="$log_dir/fetch_ldaps_2023.pid"
  if [[ ! -f "$pid_file" && -f "$legacy_pid_file" ]]; then
    pid_file="$legacy_pid_file"
  fi
fi

if ! [[ "$timeout_seconds" =~ ^[0-9]+$ ]] || [[ "$timeout_seconds" -lt 1 ]]; then
  echo "--timeout-seconds must be a positive integer, got: $timeout_seconds" >&2
  exit 2
fi

if [[ ! -f "$pid_file" ]]; then
  echo "No LDAPS collection PID file found: $pid_file"
  exit 0
fi

pid="$(tr -d '[:space:]' < "$pid_file" || true)"
if ! [[ "$pid" =~ ^[0-9]+$ ]]; then
  echo "Invalid PID file contents in $pid_file: $pid" >&2
  exit 2
fi

if ! is_running "$pid"; then
  echo "No running LDAPS collection found for PID $pid"
  rm -f "$pid_file"
  echo "Removed stale PID file: $pid_file"
  exit 0
fi

if ! is_expected_collector "$pid"; then
  echo "PID $pid does not look like LDAPS collection process." >&2
  echo "PID file was left in place: $pid_file" >&2
  exit 1
fi

echo "Stopping LDAPS collection with PID $pid..."
kill "$pid"

deadline=$((SECONDS + timeout_seconds))
while [[ "$SECONDS" -lt "$deadline" ]]; do
  if ! is_running "$pid"; then
    rm -f "$pid_file"
    echo "Stopped LDAPS collection with PID $pid"
    echo "Removed PID file: $pid_file"
    exit 0
  fi
  sleep 1
done

if is_running "$pid"; then
  echo "PID $pid did not stop after ${timeout_seconds}s; sending SIGKILL."
  kill -KILL "$pid" 2>/dev/null || true
  sleep 1
fi

if is_running "$pid"; then
  echo "Failed to stop LDAPS collection with PID $pid" >&2
  exit 1
fi

rm -f "$pid_file"
echo "Stopped LDAPS collection with PID $pid"
echo "Removed PID file: $pid_file"
