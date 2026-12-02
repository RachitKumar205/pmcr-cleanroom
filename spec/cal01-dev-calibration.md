# CAL01: development-calibrated thresholds for B00, C01 and C02

**Status:** frozen before implementation and before any CAL01 outcome, 2026-12-02.

This is a Stage-1 addendum to [clean-room-benchmark-spec.md](clean-room-benchmark-spec.md), §7 `V05`
("a calibrated predictor needs its threshold locked on development and its own named matched arm"), and
to [crr-mechanism-readouts.md](crr-mechanism-readouts.md). The main spec is unchanged.

## Why it was added

FP01 found that, on the unseen right kidney, `C02`'s gain over `B00` mostly disappears when `B00`'s
threshold is raised to 0.45. That threshold was set with query labels, so it is an oracle diagnostic
only. In the second implementation, a single threshold chosen on seen-organ development volumes raised
plain ALP's fold-0 unseen right-kidney Dice from 13.95% to 26.27%, at the cost of recall (55.4% to 28.1%).
That pilot is exploratory, on a fold whose outcomes had already been inspected, and from a different
implementation.

The question here is whether the query residual refinement still adds anything once **both** models get
an operating point chosen without query labels. This was asked after the FP01 outcomes were known, so
CAL01 is **post hoc**.

## Development data

For fold f, the development volumes are the fold's 15 training patients (spec §1). They are
training-lineage data and are labelled **exposed**: the models were trained on their seen-organ labels.
Each development volume is scored exactly as EP2 scores a query: same frozen checkpoint, same support
patient and support slice per organ, whole volume, native grid. **Only the seen organs (liver 1, left
kidney 3, spleen 4) are scored on development volumes.** No right-kidney label of any patient, and no
label or outcome of any EP2 query volume, enters the threshold choice.

## Calibration rule

For each fold and each model separately:
1. Bin the development margins as in FP01: right-closed bins of width 0.05 on [−40, 40].
2. Candidate thresholds: the bin edges in [−5, +5].
3. Objective: the mean of volume Dice over every (development patient, seen organ) pair.
4. The locked threshold is the candidate with the highest objective. Ties go to the candidate closest to 0.

The locked thresholds are recorded before any query is scored with them.

## Scoring

The locked threshold is applied to the existing FP01 query histograms of the same model and fold (CPU,
exact at bin edges). It applies to every organ: one threshold per model and fold.

**Arms**, each reported on the same five folds and 19 query patients:
- `B00` at 0 and `B00` calibrated;
- `C02` at 0 and `C02` calibrated;
- `C01` at 0 and `C01` calibrated, reported as a check.

**Reported per arm**, for the unseen right kidney:
- patient-mean Dice;
- pooled recall;
- pooled FP on kidney-absent and on kidney-present slices.

The seen organs' patient-mean Dice is reported as well.

**Primary CAL01 contrast:** calibrated `C02` − calibrated `B00`, unseen right-kidney Dice, with the
patient bootstrap (10,000 resamples, seed 2024), W/L and leave-one-fold-out range. `C02`@0 − `B00`@0 is
shown beside it for reference.

**Reading, declared in advance and descriptive only.**
- If calibrated `C02` stays clearly above calibrated `B00`, the refinement adds something beyond an
  operating point.
- If the difference shrinks to within the noise floor, its unseen-kidney gain is largely what a
  development-chosen threshold also gives.

The oracle threshold from FP01 stays a separate diagnostic. No CAL01 result changes EP2 or selects an arm.

## Left-kidney overlap (descriptive)

In the same run, for each EP2 query, each organ's margins are also histogrammed over the voxels of every
other labelled organ. For right-kidney predictions, this gives the right-kidney false-positive voxels
lying inside the labelled left kidney, liver and spleen. They are reported at 0 and at the locked
threshold, per fold and pooled.

**Consistency check.** The query τ = 0 counts of this run must equal the FP01 rows of the same model and
fold, which were also run on CPU.

## Out of scope

- New training.
- Per-organ thresholds.
- Thresholds chosen on query data.
- Rank-0/1 SVD readouts, which belong to the second implementation and are reported from its own records.
