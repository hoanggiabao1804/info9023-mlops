#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export LOCAL_UID="$(id -u)"
export LOCAL_GID="$(id -g)"
export RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-$$"
export CSV_FILE="${CSV_FILE:-Housing.csv}"
export TARGET_COLUMN="${TARGET_COLUMN:-price}"

test -f "assignment/data/$CSV_FILE"
mkdir -p "assignment/artifacts/$RUN_ID"
compose_file=directed_work/06_vertex/compose.local.yaml

docker compose -f "$compose_file" config --quiet
docker compose -f "$compose_file" build ingest

for stage in ingest preprocess train evaluate; do
    echo "=== $stage ($RUN_ID) ==="
    docker compose -f "$compose_file" run --rm --no-deps "$stage" \
        2>&1 | tee "assignment/artifacts/$RUN_ID/$stage.log"
done

echo "Report: assignment/artifacts/$RUN_ID/html.html"
cat "assignment/artifacts/$RUN_ID/metrics.json"
