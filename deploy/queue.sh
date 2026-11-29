#!/usr/bin/env bash
# Host-side GPU queue: for each arm ID (one per line in $1) and fold 0-4, run the 5k continuation and then
# its EP2 scoring in one container, at most $CLEAN_SLOTS (default 10) at a time. A job is skipped when its
# ep2/rows.json exists or it was already started (its log exists); a failed job keeps its log and artifacts.
# A clone arm waits until its parent's clone-point checkpoint exists. Checks every 60 s.
#   CLEAN_WORK=... CLEAN_PODMAN=... deploy/queue.sh /work-host/path/arms.txt
set -uo pipefail
list=${1:?arm list}
W=${CLEAN_WORK:?}
slots=${CLEAN_SLOTS:-10}
code=${CLEAN_CODE:-$W/clean}
runs=$W/data/clean/runs
running() { podman ${CLEAN_PODMAN:-} ps -q --filter name=clean-q- | wc -l; }
while :; do
  pending=0
  while read -r arm; do
    [ -z "$arm" ] && continue
    for f in 0 1 2 3 4; do
      [ -f "$runs/fold$f/$arm/ep2/rows.json" ] && continue
      [ -f "$W/data/logs/clean-q-$arm-f$f.log" ] && continue
      pending=$((pending + 1))
      clone=$(grep -E "^$arm " "$list.clones" 2>/dev/null | awk '{print $2" "$3}')
      if [ -n "$clone" ]; then
        set -- $clone
        [ -f "$runs/fold$f/$1/step$(printf %05d "$2").pth" ] || continue
      fi
      [ "$(running)" -ge "$slots" ] && break 2
      "$code/deploy/clean.sh" "q-$arm-f$f" bash -c "python scripts/run.py arm --cache /work/data/clean/cache-v2 \
        --runs /work/data/clean/runs --fold $f --arm $arm --device cuda && python scripts/run.py eval \
        --raw /work/data/chaos_raw/Train_Sets/MR --runs /work/data/clean/runs --fold $f --arm $arm --device cuda" \
        >/dev/null && echo "$(date -u +%FT%TZ) start $arm f$f"
    done
  done < "$list"
  [ "$pending" -eq 0 ] && [ "$(running)" -eq 0 ] && { echo "$(date -u +%FT%TZ) queue empty"; break; }
  sleep 60
done
