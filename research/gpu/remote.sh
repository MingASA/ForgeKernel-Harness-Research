#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
image=swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/pytorch/pytorch:2.9.1-cuda13.0-cudnn9-devel
label=fk-paired-"${PWD##*.}"
exec 9>"/dev/shm/fk-paired-$UID.lock"
flock -n 9 || exit 43
pids() { timeout 8 nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader,nounits; }
quiet() {
    local p u
    p=$(pids "$1") || return 1
    [[ -z "$p" ]] || return 1
    u=$(timeout 8 nvidia-smi -i "$1" --query-gpu=utilization.gpu,utilization.memory,memory.used --format=csv,noheader,nounits) || return 1
    echo "$(date -u +%FT%TZ) gpu=$1 util%,mem%,MiB $u" >&2
    awk -F, 'NF==3 && $1+0<=5 && $2+0<=5 && $3+0<100 {ok=1} END {exit !ok}' <<<"$u"
}
device=
for i in 7 5 6 4 3 2 1 0; do
    quiet "$i" && sleep 1 && quiet "$i" && sleep 1 && quiet "$i" || continue
    device=$i
    break
done
[[ -n "$device" ]] || exit 44
echo "$(date -u +%FT%TZ) select=$device $label" >&2
docker run --rm --pull never --network none --cap-drop ALL --security-opt no-new-privileges \
    --entrypoint timeout --name "$label" --read-only --gpus "device=$device" --cpus=5 --memory=24g --pids-limit=512 \
    --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,size=2g -e HOME=/tmp -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$PWD:/study:ro" -w /study "$image" -k 5 360 python -u bench.py &
job=$!
cleanup() { docker stop -t 2 "$label" >/dev/null 2>&1 || true; }
trap cleanup INT TERM HUP
while kill -0 "$job" 2>/dev/null; do
    sleep 1
    seen=$(pids "$device") || { cleanup; exit 46; }
    if [[ -n "$seen" ]]; then
        owned=$(docker top "$label" -eo pid 2>/dev/null | awk 'NR>1{print $1}') || {
            if ! kill -0 "$job" 2>/dev/null; then break; fi
            cleanup; exit 47
        }
        for pid in $seen; do
            if ! grep -qx "$pid" <<<"$owned"; then
                echo "$(date -u +%FT%TZ) external compute, abort" >&2
                cleanup; exit 48
            fi
        done
    fi
done
wait "$job"
echo "$(date -u +%FT%TZ) complete" >&2
