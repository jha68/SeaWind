#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage:
  scripts/run_ldaps_background.sh [options] [-- fetch_ldaps_args...]

Options:
  --dry-run           Print the background command without starting it.
  --log-dir DIR       Log directory. Default: logs/ldaps or LDAPS_LOG_DIR.
  --pid-file FILE     PID file. Default: <log-dir>/fetch_ldaps.pid or LDAPS_PID_FILE.
  --python BIN        Python executable. Default: python3 or PYTHON_BIN.
  --retry-seconds N   Seconds to wait after any collection failure. Default: 60.
  -h, --help          Show this help.

Examples:
  scripts/run_ldaps_background.sh -- --year 2021 --variable-set wind_surface
  scripts/run_ldaps_background.sh --dry-run -- --year 2022 --variables u_pressure,v_pressure --pressure-levels 925,850
USAGE
}

quote_command() {
  local part
  for part in "$@"; do
    printf "%q " "$part"
  done
}

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON_BIN:-python3}"
log_dir="${LDAPS_LOG_DIR:-$root_dir/logs/ldaps}"
pid_file="${LDAPS_PID_FILE:-}"
dry_run=0
retry_seconds="${LDAPS_RETRY_SECONDS:-${KMA_LDAPS_RETRY_SECONDS:-60}}"
fetch_args=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      dry_run=1
      shift
      ;;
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
    --python)
      if [[ $# -lt 2 ]]; then
        echo "Missing value for --python" >&2
        exit 2
      fi
      python_bin="$2"
      shift 2
      ;;
    --retry-seconds)
      if [[ $# -lt 2 ]]; then
        echo "Missing value for --retry-seconds" >&2
        exit 2
      fi
      retry_seconds="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      fetch_args+=("$@")
      break
      ;;
    *)
      fetch_args+=("$1")
      shift
      ;;
  esac
done

if [[ -z "$pid_file" ]]; then
  pid_file="$log_dir/fetch_ldaps.pid"
fi
legacy_pid_file="$log_dir/fetch_ldaps_2023.pid"

timestamp="$(date +%Y%m%d_%H%M%S)"
log_file="$log_dir/fetch_ldaps_$timestamp.log"
pythonpath="$root_dir/src${PYTHONPATH:+:$PYTHONPATH}"
collector="$root_dir/scripts/fetch_ldaps.py"
command=(
  env
  "PYTHONPATH=$pythonpath"
  "KMA_LDAPS_RETRY_SECONDS=$retry_seconds"
  "$python_bin"
  "$collector"
  "${fetch_args[@]}"
)

if ! [[ "$retry_seconds" =~ ^[0-9]+$ ]] || [[ "$retry_seconds" -lt 1 ]]; then
  echo "--retry-seconds must be a positive integer, got: $retry_seconds" >&2
  exit 2
fi

if [[ "$dry_run" -eq 1 ]]; then
  echo "Would run in background:"
  printf "  cd %q\n" "$root_dir"
  printf "  nohup bash -c '<retry loop>' -- %q " "$retry_seconds"
  quote_command "${command[@]}"
  printf ">> %q 2>&1 &\n" "$log_file"
  printf "PID file: %s\n" "$pid_file"
  printf "Log file: %s\n" "$log_file"
  printf "Retry seconds: %s\n" "$retry_seconds"
  exit 0
fi

mkdir -p "$log_dir"

if [[ ! -f "$pid_file" && -f "$legacy_pid_file" ]]; then
  legacy_pid="$(tr -d '[:space:]' < "$legacy_pid_file" || true)"
  if [[ "$legacy_pid" =~ ^[0-9]+$ ]] && kill -0 "$legacy_pid" 2>/dev/null; then
    echo "A legacy LDAPS collection is already running with PID $legacy_pid"
    echo "Stop it with: scripts/stop_ldaps_background.sh"
    exit 1
  fi
fi

if [[ -f "$pid_file" ]]; then
  old_pid="$(tr -d '[:space:]' < "$pid_file" || true)"
  if [[ "$old_pid" =~ ^[0-9]+$ ]] && kill -0 "$old_pid" 2>/dev/null; then
    echo "LDAPS collection is already running with PID $old_pid"
    echo "PID file: $pid_file"
    exit 1
  fi
fi

{
  echo "Started at: $(date -Is)"
  echo "Working dir: $root_dir"
  echo "Retry seconds: $retry_seconds"
  printf "Command: "
  quote_command "${command[@]}"
  echo
  echo
} >> "$log_file"

(
  cd "$root_dir"
  nohup bash -c '
    set -u
    retry_seconds="$1"
    shift

    while true; do
      echo "Collector attempt started at: $(date -Is)"
      "$@"
      status="$?"
      echo "Collector attempt exited with status $status at: $(date -Is)"

      if [[ "$status" -eq 0 ]]; then
        exit 0
      fi

      if [[ "$status" -ne 75 ]]; then
        echo "Collector stopped with non-retryable status $status."
        exit "$status"
      fi

      echo "Collector reported a temporary failure. Retrying in ${retry_seconds}s."
      sleep "$retry_seconds"
    done
  ' -- "$retry_seconds" "${command[@]}" >> "$log_file" 2>&1 &
  echo "$!" > "$pid_file"
)

new_pid="$(cat "$pid_file")"
echo "Started LDAPS collection in background."
echo "PID: $new_pid"
echo "PID file: $pid_file"
echo "Log file: $log_file"
echo "Follow logs with: tail -f $(printf "%q" "$log_file")"
