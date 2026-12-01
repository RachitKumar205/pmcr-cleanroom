#!/usr/bin/env bash
# Regenerate the Stage-1 report on the training host, copy the result files (metrics and receipts only)
# into results/, then commit and push if anything changed. Never copies predictions, checkpoints, images,
# masks or logs (CHAOS is CC BY-NC-SA; derived voxel data stays on the host).
#   deploy/sync_results.sh [rounds] [interval_s]      (default: one round)
set -uo pipefail
rounds=${1:-1}; every=${2:-1800}
HOST=${CLEAN_HOST:-rkumar@10.0.0.71}
SSH="ssh -o ControlPath=$HOME/.ssh/cm-gaming -o BatchMode=yes $HOST"
cd "$(dirname "$0")/.."
for r in $(seq "$rounds"); do
  $SSH '
W=/s3/pmcr/work
export CLEAN_WORK=$W CLEAN_CPUS=2 CLEAN_MEM=6g
export CLEAN_PODMAN="--root $W/containers/storage --runroot /run/user/$(id -u)/pmcr --events-backend file --tmpdir $W/tmp/libpod"
n=report-$(date +%s)
$W/clean/deploy/clean.sh $n bash -c "python scripts/readback.py --cache /work/data/clean/cache-v2 --runs /work/data/clean/runs --out /work/data/clean/runs/readback.json && python scripts/report.py --runs /work/data/clean/runs --logs /work/data/logs \
  --out /work/data/clean/REPORT.md" >/dev/null
for i in $(seq 30); do podman $CLEAN_PODMAN ps -q --filter name=clean-$n | grep -q . || break; sleep 10; done' || echo "report round $r failed"
  mkdir -p results
  rsync -a -m -e "ssh -o ControlPath=$HOME/.ssh/cm-gaming -o BatchMode=yes" \
    --include='*/' --include='rows.json' --include='slice_split.json' --include='fp01_hist.npz' --include='diagnostic.json' --include='*_record.json' \
    --include='*_match25.json' --include='readback.json' --exclude='*' "$HOST:/s3/pmcr/work/data/clean/runs/" results/runs/
  rsync -a -e "ssh -o ControlPath=$HOME/.ssh/cm-gaming -o BatchMode=yes" \
    "$HOST:/s3/pmcr/work/data/clean/REPORT.md" "$HOST:/s3/pmcr/work/data/clean/REPORT.json" results/ 2>/dev/null
  rsync -a -m -e "ssh -o ControlPath=$HOME/.ssh/cm-gaming -o BatchMode=yes" --include='*/' --include='*.json' \
    --exclude='*' "$HOST:/s3/pmcr/work/data/clean/preflight/" results/preflight/
  rsync -a -m -e "ssh -o ControlPath=$HOME/.ssh/cm-gaming -o BatchMode=yes" --include='fold*/' \
    --include='receipt.json' --exclude='*' "$HOST:/s3/pmcr/work/data/clean/cache-v2/" results/manifests/
  git add results
  if ! git diff --cached --quiet; then
    git commit -q -m "results: Stage-1 snapshot $(date -u +%Y-%m-%dT%H:%MZ)" && git push -q origin main \
      && echo "$(date -u +%FT%TZ) pushed $(git rev-parse --short HEAD)"
  else
    echo "$(date -u +%FT%TZ) no new results"
  fi
  [ "$r" -lt "$rounds" ] && sleep "$every"
done
