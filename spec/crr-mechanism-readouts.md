# CRR mechanism readouts: FP01 and CR11

**Status:** frozen before implementation and before any outcome, 2026-12-02.

This is a Stage-1 addendum to [clean-room-benchmark-spec.md](clean-room-benchmark-spec.md), §4 (CRR stage controls and readouts). The main spec is unchanged.

Both readouts are frozen. They load existing 15k checkpoints, train nothing and modify nothing, and are reported apart from the EP2 efficacy results. They answer two questions about the query residual refinement:
- the graph-gated kernel, `C01`;
- the static kernel, `C02`.

## Why they were added

`C02 − B00` raised unseen-kidney Dice by +4.11 [+1.23, +6.92]. Per patient, `C02` has fewer right-kidney false positives than `B00` for all 19 query patients. It also has lower recall for 18 of 19, and pooled recall falls from 0.638 to 0.533.

The EP2 rows cannot tell apart two explanations for this:
1. the refinement separates kidney from background better;
2. it mostly makes predictions more conservative.

Nor can they say which part of the 3×3 kernel carries the effect. These questions were raised after the Stage-1 outcomes were known, so both readouts are **post hoc and exploratory**.

## FP01: where the refinement removes false positives

**Arms.** `B00`, `C01`, `C02`, scored at their 15k checkpoints. The CR11 readouts below are scored the same way.

**Inference.** Identical to EP2: same support slice, same frozen model, the continuous FG−BG margin reprojected to the native query grid.

**Margins.** For every fold, query volume and organ, the margins are binned into fixed histograms over [−40, 40]:
- bin width 0.05;
- values outside the range are clipped into the end bins;
- a value lying exactly on a bin edge goes to the upper bin, so `margin > τ` is exact at bin edges.

Three disjoint voxel sets are histogrammed separately:
- `pos`: ground-truth organ voxels;
- `neg_present`: background voxels on query slices that contain the organ;
- `neg_absent`: background voxels on query slices that do not contain the organ.

Query labels are used for scoring only.

**Reported quantities.** For the unseen right kidney, and separately for each seen organ:

1. **At the EP2 threshold τ = 0:**
   - FP on absent slices and FP on present slices;
   - absent slices with any FP;
   - recall.

   These must equal the EP2 row counts. A mismatch is an error.
2. **Ranking quality.** The AUC of `pos` against `neg_absent`, against `neg_present`, and against all negatives. Computed per volume and summarised per patient, then over patients.
3. **FP at matched recall, pooled over all folds and patients.** For each arm, find the threshold τ_r at which pooled recall equals a target r, then report FP absent, FP present and Dice at τ_r. Two targets:
   - r = `B00`'s pooled recall at τ = 0;
   - r = `C02`'s pooled recall at τ = 0.

   τ_r is the bin edge whose recall is closest to r.
4. **FP at matched recall, per patient.** For each patient, set each arm's threshold so that its recall on that patient equals `B00`'s recall at τ = 0. Report:
   - the number of patients with fewer FP than `B00`, split into absent-slice and present-slice FP;
   - the paired difference with the usual patient bootstrap (10,000 resamples, seed 2024).

**Reading, declared in advance and descriptive only.**
- If refined FP stays clearly below `B00` at matched recall, and the AUC is higher, the refinement separates kidney from background better.
- If the FP difference largely disappears at matched recall, the gain is mainly a shift towards conservative predictions.

Thresholds chosen with query labels are a diagnostic, never a score. No FP01 result changes EP2 or selects an arm.

## CR11: which kernel taps matter

**Parents.**
- `C02` (static kernel), the primary.
- `C01` (graph-gated kernel), as a check.

**Readouts.** In each readout the parent's trained kernel K, bias and residual path are kept. At inference only, the gate A, which is static or dynamic as trained, is multiplied by a fixed tap mask:

| Readout | Tap mask | What remains |
|---|---|---|
| `CR11-<parent>-center` | centre tap only (index 4 of the row-major 3×3) | equivalent to a 1×1 residual with the trained centre weights |
| `CR11-<parent>-neighbors` | the eight off-centre taps only | |
| `CR11-<parent>-biasonly` | all taps zero | the trained bias, added as a constant residual |

`CR01-<parent>-native` (full kernel) and `CR01-<parent>-bypass` already exist and are reused as the end points.

**Scoring.**
- Full EP2 rows, paired against the parent and against `B00` with the usual statistics.
- FP01 histograms for the same readouts.
- The model state must be unchanged after scoring.

**Reading, declared in advance and descriptive only.** Let G be the unseen-organ gain of the native readout over bypass at the same checkpoint.
- If `center` keeps most of G: a 1×1 query residual is the simpler method. It would be a separate training arm with its own matched comparison.
- If `neighbors` keeps most of G: spatial context before prototype scoring is what helps.
- If `biasonly` keeps much of G: the effect is a constant feature shift.

A tap mask applied to a kernel trained in full is not the same as training that reduced kernel, so a CR11 result motivates a training arm and does not replace one.

## Out of scope

- New training arms. A 1×1 residual arm would be defined in its own addendum if CR11 points to it.
- Higher-rank SVD or further transport variants.
- Any change to EP2.

## Implementation clarification (2026-12-02, before any FP01 or CR11 run or outcome)

1. **Bin edges.** The histogram description above has a slip. For `margin > τ` to be exact at a bin
   edge, a value equal to an edge must fall into the bin *below* it, not above. Bins are therefore
   right-closed: (e_{i-1}, e_i]. The threshold τ = 0 is edge index 800. This is implemented in
   `cleanroom/eval/fp01.py`.
2. **Matching ties.** When two edges give the same distance to the target recall, the higher threshold
   is used.

## Deviation: CPU inference (2026-12-02, after one pilot readout and before any arm comparison)

The GPU on the server was fully occupied by another service, so every FP01 and CR11 readout runs on
CPU (`--device cpu`). Each readout's histograms are checked exactly against the EP2 rows computed in the
same CPU run. They do not equal the stored GPU EP2 rows exactly: in the pilot (`B00`, fold 0, 16 volume-organ
cells) the CPU counts differed by at most 40 voxels per cell (under 0.1%), from floating-point
differences near the threshold. All arms are scored on CPU, so comparisons between arms use one backend.
The only outcome seen before this note was the pilot's own per-cell Dice.
