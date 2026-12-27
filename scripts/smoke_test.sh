#!/usr/bin/env bash
# Runs the pipeline of an image on made-up data, up to one answer of the API.
# Usage: scripts/smoke_test.sh IMAGE
set -euo pipefail
cd "$(dirname "$0")/.."

image=$1
work=$(mktemp -d)
mkdir "$work/data" "$work/artifacts"
api=""
trap '[ -z "$api" ] || docker rm --force "$api" >/dev/null; rm -rf "$work"' EXIT

options=(--user "$(id -u):$(id -g)" --volume "$work/data:/app/data" --volume "$work/artifacts:/app/artifacts")
run() { docker run --rm "${options[@]}" "$image" "$@"; }

uv run python -m tests.synthetic "$work/data/raw.jsonl"
run ingest data/raw.jsonl
run split
run build configs/v1.yaml --scope validation
run build configs/v1_1.yaml --scope validation
run evaluate v1_1 --reference v1
run build configs/v1_1.yaml --scope full
run publish v1_1

api=$(docker run --detach --publish 127.0.0.1::8000 "${options[@]}" "$image")
url="http://$(docker port "$api" 8000)"
curl --silent --fail --retry 30 --retry-delay 1 --retry-all-errors "$url/health" || { docker logs "$api"; exit 1; }
curl --silent --fail "$url/recommendations" --header 'content-type: application/json' --data '{"session_id": 1, "events": [{"item_id": 5, "timestamp_s": 1660000000, "event_type": "click"}]}'
