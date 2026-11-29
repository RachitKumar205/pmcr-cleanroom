#!/usr/bin/env bash
# Run a command in the clean-room training container (code mounted read-only at /work/clean).
#   deploy/clean.sh NAME CMD...        e.g. deploy/clean.sh tests python -m pytest -q tests
# Environment: CLEAN_WORK (host work root; required), CLEAN_IMAGE (default localhost/pmcr:current),
# CLEAN_CPUS (default 4), CLEAN_MEM (default 16g), CLEAN_PODMAN (extra podman args, e.g. --root/--runroot),
# CLEAN_CODE (host code directory mounted at /work/clean; default $CLEAN_WORK/clean).
set -euo pipefail
name=${1:?name}; shift
W=${CLEAN_WORK:?set CLEAN_WORK}
cpus=${CLEAN_CPUS:-4}
# shellcheck disable=SC2086
exec nice -n 10 podman ${CLEAN_PODMAN:-} run -d --rm --name "clean-$name" \
  --device nvidia.com/gpu=all --security-opt label=disable --network none \
  --userns keep-id --cap-drop all --security-opt no-new-privileges --read-only \
  --tmpfs /tmp:rw,size=8g --pids-limit 4096 --cpus "$cpus" --memory "${CLEAN_MEM:-16g}" --shm-size 2g \
  -e OMP_NUM_THREADS="$cpus" -e MKL_NUM_THREADS="$cpus" -e TORCH_HOME=/work/data/torch \
  --log-driver k8s-file --log-opt max-size=10m --log-opt "path=$W/data/logs/clean-$name.log" \
  -v "${CLEAN_CODE:-$W/clean}:/work/clean:ro" -v "$W/data:/work/data" -w /work/clean \
  "${CLEAN_IMAGE:-localhost/pmcr:current}" "$@"
