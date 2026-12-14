#!/usr/bin/env bash
# Single-host alternative to a prestarted Halo companion. Requires Docker with NVIDIA support.
set -euo pipefail
dir="$(cd "$(dirname "$0")" && pwd)"
name="naql-$$-${RANDOM}"
net="$name-net"
base=public.ecr.aws/whitecircle/halo
mounts=(-v "$dir/eval.py:/app/evaluation/eval.py:ro" -v "$dir/naql:/app/evaluation/naql:ro" -w /app)
docker network create "$net" >/dev/null
cleanup() {
    docker rm -f "$name" "$name-grader" >/dev/null 2>&1 || true
    docker network rm "$net" >/dev/null 2>&1 || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
docker run -d --name "$name" --network "$net" --network-alias server --gpus "device=${NAQL_GPU:-0}" \
    --shm-size 16g "${mounts[@]}" --entrypoint python3 "$base:vllm-0.32.0" \
    evaluation/eval.py --serve --host 0.0.0.0 --port 8000 >/dev/null
ready=0
for ((i=0;i<360;i++)); do
    if [[ "$(docker inspect -f '{{.State.Running}}' "$name")" != true ]]; then break; fi
    if docker exec "$name" python3 -c 'import json,urllib.request; data=json.load(urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=3)); assert {"caption-stock","caption-adapter"} <= {m["id"] for m in data["data"]}' 2>/dev/null; then
        ready=1
        break
    fi
    sleep 5
done
if [[ "$ready" != 1 ]]; then
    docker logs --tail 80 "$name" >&2
    exit 1
fi
docker run --name "$name-grader" --network "$net" "${mounts[@]}" \
    -e VLLM_SERVER_URL=http://server:8000 --entrypoint python3 "$base:hopper-1.3.0" \
    evaluation/eval.py "$@"
