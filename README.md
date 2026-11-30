# chaos-cleanroom

A clean-room implementation of the CHAOS MR few-shot segmentation benchmark defined in
[`spec/clean-room-benchmark-spec.md`](spec/clean-room-benchmark-spec.md) (SHA-256
`2ead7046d43258342b3f60cf074654e4c5ac9f9e1b70c00cb9b93fee53718347`). Everything here is written from
scratch: papers and earlier projects are specifications and evidence, not code to copy, import or run.
No historical model or optimizer state is used.

The main spec is never edited after a run binds its hash. Later records sit beside it in `spec/`:
- [`stage1-interpretation-decisions.md`](spec/stage1-interpretation-decisions.md): decisions on B08a, B12b,
  CR07-Ncount and G11.
- [`g11f-definition.md`](spec/g11f-definition.md): the frozen G11f support-composition diagnostic.
- [`b13-negative-query.md`](spec/b13-negative-query.md): B13, a post-hoc exploratory arm that trains on
  target-absent queries from outside the organ span.

**Status:** first block, `B00`/`B01` (plain continuation and match25 foreground CE), with preflight.
Nothing in this repository authorizes a launch; each block's manifest is approved before training.

## What is implemented (spec section in brackets)

| Module | Contents |
|---|---|
| `cleanroom/data/raw.py` | Raw T2SPIR DICOM + label PNG reader: stem matching, geometry checks, physical plane order, label map 0/63/126/189/252 → 0..4, unknown labels rejected (§1) |
| `cleanroom/data/folds.py` | EP2 / ADNet CHAOST2 folds: five positions from 4f, last ID supports, others query (§1) |
| `cleanroom/data/preprocess.py` | 256×256 half-pixel bilinear images, nearest masks (ties high), Setting-2 eligibility from native labels, per-scan z-score (eligible planes for training, all planes at evaluation), native reprojection (§1) |
| `cleanroom/data/supervoxel3d.py` | `ssl-admissibility-v2`: 3D 26-neighbour Felzenszwalb per contiguous eligible run on the patient-wide 0–255 graph image, physical edge weighting, scale 1/255, min size 5000; then a per-plane image-only body mask (`I_graph>10`, largest 8-connected component, holes filled) sets outside-body IDs to 0; SSL pair pools (≥200 post-mask px on both planes) (§1) |
| `cleanroom/data/augment.py` | One-view gamma and centred zoom/rotation/translation with frozen parameters (§1) |
| `cleanroom/data/manifest.py` | Frozen per-fold episode stream (p(SSL)=0.5), separate RNG derivations from seed 2024; SSL proposals conditioned on admissibility at preparation time (support banks before and after the warp, warped query FG; ≤64 proposals per slot, rejections logged); validation of every frozen draw (§1) |
| `cleanroom/models/encoder.py` | DeepLabV3-ResNet101 stride-8 + COCO ASPP (SHA-256 checked), fresh 1×1 projection + ReLU (§1) |
| `cleanroom/models/alp.py` | Occupancy/bilinear projection, 4×4 train / 2×2 eval windows, >0.95 rule, FG global prototype, local-only BG bank, 20·cos scoring (§1) |
| `cleanroom/train/loop.py` | SGD schedule, global clip 10, 10k base → 5k fork, atomic 1k checkpoints with RNG state, per-step journal, match25 with calibrated floor; arms `B00`, `B01` (§1–2) |
| `cleanroom/eval/ep2.py` | EP2: middle organ-positive support slice, frozen inference, native-grid threshold, 3D TP/FP/FN/Dice (§1) |
| `cleanroom/eval/stats.py` | Paired deltas, seen/unseen summaries averaged within patient first, patient-cluster bootstrap (10k, seed 2024), LOO, pooled Dice (§1) |

## Running (on the training host)

Data never enters this repository (CHAOS is CC BY-NC-SA 4.0). Download `CHAOS_Train_Sets.zip` from
[Zenodo record 3431873](https://zenodo.org/records/3431873) onto the training host.

```bash
# tests (synthetic DICOM, no real data)
python -m pytest -q
# 1. per-patient cache and frozen manifests (Stage 1: right kidney held out, Setting 2)
python scripts/prepare.py --raw <CHAOS>/Train_Sets/MR --out <work>/cache-v2   # fresh directory per SSL rule
# 2. shared 10k base per fold, then each arm's 5k continuation
python scripts/run.py base --cache <work>/cache --runs <work>/runs --fold 0
python scripts/run.py arm  --cache <work>/cache --runs <work>/runs --fold 0 --arm B00
python scripts/run.py arm  --cache <work>/cache --runs <work>/runs --fold 0 --arm B01
# 3. EP2 scoring of each 15k endpoint and the paired comparison
python scripts/run.py eval --raw <CHAOS>/Train_Sets/MR --runs <work>/runs --fold 0 --arm B00
python scripts/compare.py --runs <work>/runs --cand B01 --ctrl B00
```

`deploy/Containerfile` pins the environment; `deploy/clean.sh` runs a command in it with the code mounted
read-only.

## Not yet implemented

The spec's remaining catalog (PCM `P*`/`PM*`, CRR `C*`/`CR*`, geometry `G*`, consistency `S*`,
transport `T*`, native `N*`, validation `V*`), Setting 1 and Stage 2. They are added under their own IDs
when a block is chosen.
