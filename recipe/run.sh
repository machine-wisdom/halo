#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 5 ]]; then
    echo "Usage: bash recipe/run.sh FROZEN BALANCED OUTPUT [RUN_ID [MINUTES]]" >&2
    exit 2
fi

recipe_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
frozen_dir="$(cd "$1" && pwd -P)"
balanced_dir="$(cd "$2" && pwd -P)"
umask 077
mkdir -p -- "$3"
output_dir="$(cd "$3" && pwd -P)"
run_id="${4:-bg208-qwen9b-fit-reproduction}"
minutes="${5:-220}"
image="public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"

exec docker run --rm --platform linux/amd64 --gpus all --shm-size=16g \
    --env PYTHONDONTWRITEBYTECODE=1 --env HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
    --env HF_HUB_DISABLE_TELEMETRY=1 \
    --mount "type=bind,source=$recipe_dir,target=/recipe,readonly" \
    --mount "type=bind,source=$frozen_dir,target=/frozen,readonly" \
    --mount "type=bind,source=$balanced_dir,target=/balanced,readonly" \
    --mount "type=bind,source=$output_dir,target=/fit-results" \
    --entrypoint python "$image" /recipe/reproduce.py fit "$run_id" --minutes "$minutes"
