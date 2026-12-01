#!/usr/bin/env bash
# Host-side readout queue. Each line of $1: "ARM [extra args]" (e.g. "CR09-memory --donor C03").
# For every fold, once the readout's parent (or --recipient) has its EP2 rows (training finished and scored),
# run the frozen readout in one container: scripts/diagnostics.py for PM02-scoring/PM03-support_only/PM12/G11
# IDs, scripts/readout_crr.py otherwise. At most $CLEAN_RSLOTS (default 2) at a time; skips jobs whose log
# exists. Parents are resolved from the registry inside the container image's code. Checks every 60 s.
set -uo pipefail
list=${1:?readout list}
W=${CLEAN_WORK:?}
slots=${CLEAN_RSLOTS:-2}
code=${CLEAN_CODE:-$W/clean}
runs=$W/data/clean/runs
running() { podman ${CLEAN_PODMAN:-} ps -q --filter name=clean-r- | wc -l; }
for iter in $(seq 2880); do   # at most 48 h
  pending=0
  while read -r arm rest; do
    [ -z "$arm" ] && continue
    parent=$(grep -E "^$arm " "$list.parents" | awk '{print $2}')
    case " $rest " in *" --recipient "*) parent=$(echo "$rest" | sed -E 's/.*--recipient ([^ ]+).*/\1/');; esac
    tag=$arm; case " $rest " in *" --donor "*) tag="$arm-$(echo "$rest" | sed -E 's/.*--donor ([^ ]+).*/\1/')";; esac
    case " $rest " in *" --hist "*) tag="$tag-hist";; esac   # FP01 re-scores get their own logs
    for f in 0 1 2 3 4; do
      [ -f "$W/data/logs/clean-r-$tag-f$f.log" ] && continue
      pending=$((pending + 1))
      [ -f "$runs/fold$f/$parent/ep2/rows.json" ] || continue
      [ "$(running)" -ge "$slots" ] && break 2
      case $arm in
        PM02-scoring*|PM03-support_only*|PM12*|G11)
          cmd="python scripts/diagnostics.py --cache /work/data/clean/cache-v2 --runs /work/data/clean/runs --fold $f --arm $arm --device cuda $rest";;
        *)
          cmd="python scripts/readout_crr.py --raw /work/data/chaos_raw/Train_Sets/MR --runs /work/data/clean/runs --fold $f --arm $arm --device cuda $rest";;
      esac
      "$code/deploy/clean.sh" "r-$tag-f$f" bash -c "$cmd" >/dev/null && echo "$(date -u +%FT%TZ) start $tag f$f"
    done
  done < "$list"
  [ "$pending" -eq 0 ] && [ "$(running)" -eq 0 ] && { echo "$(date -u +%FT%TZ) readout queue empty"; break; }
  sleep 60
done
