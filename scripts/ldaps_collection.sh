#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage:
  scripts/ldaps_collection.sh start YEAR
  scripts/ldaps_collection.sh dry-run YEAR
  scripts/ldaps_collection.sh status
  scripts/ldaps_collection.sh watch
  scripts/ldaps_collection.sh logs
  scripts/ldaps_collection.sh stop

Commands:
  start YEAR    Start a KST operational-year LDAPS collection in the background.
  dry-run YEAR  Print the cutoff-safe command without starting it.
  status        Print the current progress.md once.
  watch         Refresh progress.md every two seconds.
  logs          Follow the newest LDAPS log file.
  stop          Stop the background collection.

Environment:
  LDAPS_VARIABLE_SET  wind_all (default), wind_core, wind_surface, or wind_pressure_profile.
  LDAPS_STATUS_FILE   progress.md path. Default: data/processed/ldaps_janghang/progress.md.
USAGE
}

validate_year() {
  local year="$1"
  if ! [[ "$year" =~ ^[0-9]{4}$ ]]; then
    echo "YEAR must be four digits, got: $year" >&2
    exit 2
  fi
}

root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
runner="$root_dir/scripts/run_ldaps_background.sh"
stopper="$root_dir/scripts/stop_ldaps_background.sh"
variable_set="${LDAPS_VARIABLE_SET:-wind_all}"
status_file="${LDAPS_STATUS_FILE:-$root_dir/data/processed/ldaps_janghang/progress.md}"
log_dir="${LDAPS_LOG_DIR:-$root_dir/logs/ldaps}"
command="${1:-}"

case "$command" in
  start|dry-run)
    year="${2:-}"
    if [[ -z "$year" ]]; then
      echo "Missing YEAR for $command." >&2
      usage >&2
      exit 2
    fi
    validate_year "$year"

    runner_args=()
    if [[ "$command" == "dry-run" ]]; then
      runner_args+=(--dry-run)
      PYTHONPATH="$root_dir/src${PYTHONPATH:+:$PYTHONPATH}" \
        "${PYTHON_BIN:-python3}" "$root_dir/scripts/fetch_ldaps.py" \
        --year "$year" \
        --variable-set "$variable_set" \
        --describe
    fi
    "$runner" "${runner_args[@]}" -- \
      --year "$year" \
      --variable-set "$variable_set"

    if [[ "$command" == "start" ]]; then
      echo "Progress: $status_file"
      echo "Check once: scripts/ldaps_collection.sh status"
      echo "Watch: scripts/ldaps_collection.sh watch"
      echo "Stop: scripts/ldaps_collection.sh stop"
    fi
    ;;
  status)
    if [[ ! -f "$status_file" ]]; then
      echo "LDAPS progress file does not exist yet: $status_file" >&2
      exit 1
    fi
    cat "$status_file"
    ;;
  watch)
    if command -v watch >/dev/null 2>&1; then
      exec watch -n 2 cat "$status_file"
    fi
    while true; do
      clear || true
      if [[ -f "$status_file" ]]; then
        cat "$status_file"
      else
        echo "Waiting for LDAPS progress file: $status_file"
      fi
      sleep 2
    done
    ;;
  logs)
    shopt -s nullglob
    log_files=("$log_dir"/fetch_ldaps_*.log)
    shopt -u nullglob
    if [[ "${#log_files[@]}" -eq 0 ]]; then
      echo "No LDAPS log file found in: $log_dir" >&2
      exit 1
    fi
    newest_log="${log_files[0]}"
    for log_file in "${log_files[@]:1}"; do
      if [[ "$log_file" -nt "$newest_log" ]]; then
        newest_log="$log_file"
      fi
    done
    exec tail -F "$newest_log"
    ;;
  stop)
    exec "$stopper"
    ;;
  -h|--help|help)
    usage
    ;;
  *)
    if [[ -n "$command" ]]; then
      echo "Unknown command: $command" >&2
    fi
    usage >&2
    exit 2
    ;;
esac
