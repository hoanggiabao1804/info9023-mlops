#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export LOCAL_UID="$(id -u)"
export LOCAL_GID="$(id -g)"
mkdir -p assignment/models assignment/artifacts
base=(docker compose -f directed_work/07_vllm/compose.local.yaml)
command="${1:-start}"
if (( $# > 0 )); then shift; fi

case "$command" in
  start|mounted)
    backend="${BACKEND:-cpu}"
    server=("${base[@]}")
    case "$backend" in
      cpu) ;;
      gpu) server+=(-f directed_work/07_vllm/compose.gpu.yaml) ;;
      *) echo 'BACKEND must be cpu or gpu' >&2; exit 2 ;;
    esac
    # Recreate this lab's network when switching online/offline modes.
    "${base[@]}" down
    "${base[@]}" build tools
    if [[ "$command" == mounted ]]; then
      "${base[@]}" run --rm --no-deps tools download
      "${base[@]}" down
      export MODEL_PATH=/models/qwen
      server+=(-f directed_work/07_vllm/compose.offline.yaml)
    else
      export MODEL_PATH=Qwen/Qwen2.5-0.5B-Instruct
    fi
    "${server[@]}" config --quiet
    started=$SECONDS
    if ! "${server[@]}" up -d --wait --wait-timeout "${STARTUP_TIMEOUT:-3600}" vllm gateway; then
      "${server[@]}" logs --tail=100 vllm gateway
      echo 'Startup failed. See logs above; fix the error and rerun.' >&2
      exit 1
    fi
    stamp="$(date -u +%Y%m%dT%H%M%SZ)"
    "${server[@]}" logs --no-color vllm gateway > "assignment/artifacts/startup-$stamp.log"
    echo "Server ready after $((SECONDS - started)) seconds ($backend/$command)."
    "${server[@]}" run --rm --no-deps tools verify
    echo "API: http://127.0.0.1:${LAB7_PORT:-8000}/v1"
    ;;
  verify|chat|benchmark)
    # Keep the existing network mode when running a one-off client container.
    if [[ "$(docker network inspect lab7-local_default --format '{{.Internal}}' 2>/dev/null)" == true ]]; then
      base+=(-f directed_work/07_vllm/compose.offline.yaml)
    fi
    "${base[@]}" run --rm --no-deps tools "$command" "$@"
    ;;
  logs) "${base[@]}" logs --tail=100 -f vllm gateway ;;
  status) "${base[@]}" ps ;;
  stop) "${base[@]}" down ;;
  *) echo 'Usage: bash assignment/run_lab.sh {start|mounted|verify|chat|benchmark|logs|status|stop}' >&2; exit 2 ;;
esac
