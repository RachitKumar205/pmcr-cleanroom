# B13 — target-absent queries outside the organ span

**Status: frozen before implementation or any B13 outcome**, 2026-12-01. This is a Stage-1 addendum to
[clean-room-benchmark-spec.md](clean-room-benchmark-spec.md) (§2, baseline and shared control arms). The main spec
stays unchanged, because every run binds its hash. B13 is a new ID, not a repair of `B11`.

## Why it was added, and what that means for the claim

The arm was chosen **after** looking at held-out EP2 outcomes. On fold 0, plain `B00` scored 11.5% Dice on the
unseen right kidney with 301,016 false-positive and 20,987 false-negative voxels. A second, independent
implementation found the same pattern: 72% of its one-shot false positives were on query slices with no right
kidney. Every training episode in both implementations has a target-positive query, so the model is never trained
to return an empty mask.

The spec forbids held-out outcomes from selecting a branch (§1, budget order). B13 is therefore **post hoc and
exploratory**. It is reported as a separate addendum and never ranked with the prospective Stage-1 arms. It tests
one question: does training on target-absent queries reduce false positives on target-absent test slices without
losing foreground recall?

`B11` asked a related question and could not run. It draws negatives only **inside** the target's first-to-last
positive span, and that pool was empty for some (target, support-patient) strata. B13 draws them **outside** the
span instead.

## Definition

**Everything is `B00` unless listed here.** Same 10k fork per fold, 5k continuation to 15k, plain CE, all method
switches off, same EP2 evaluation, same comparator (`B00`).

**Stream.** A continuation-stream variant derived from each fold's frozen default manifest, in the same way as
`B11` (`cleanroom/data/streams.py`):
- Slots 0–9,999 are copied byte-identically. Episode types are unchanged in every slot.
- SSL slots are unchanged.
- Each labeled slot from 10,000 on draws `u` from `SeedSequence(2024, spawn_key=(fold, 105, slot))`. If
  `u < 0.10`, its query is replaced by a negative plane; otherwise the slot is unchanged.
- In a replaced slot, the target, the support (patient, plane, positive mask) and the augmentation parameters are the
  default slot's. Only the query plane changes.

**Negative pool.** For target `t` and patient `p`, the pool is the planes that satisfy all of:
- they are in `p`'s Setting-2 eligible pool (no right-kidney pixel; native labels);
- they have no pixel of target `t`;
- they lie **outside** `p`'s native first-to-last `t`-positive span (computed from all native planes, before the
  eligibility filter).

A patient with no `t`-positive plane has no span, so its pool for `t` is empty.

**Query choice.** The query patient is the default slot's query patient, so the patient stream stays matched. Its
plane is drawn uniformly from that patient's pool for `t`.

If that pool is empty, the query patient is drawn uniformly from the patients whose pool for `t` is non-empty,
excluding the support patient, and the plane is then drawn uniformly from that pool. This is a declared rule. Each
use is counted and reported per fold and target.

If no patient other than the support has a non-empty pool, design validation fails for that stratum and B13 does
not run on that fold. No other substitution is allowed.

**Validation.** A replaced episode carries `"negative": true`. Its warped query mask must be empty, and its support
must pass the usual support-bank checks. Report per fold:
- the number of replaced slots (expected about 10% of about 2,500 labeled continuation slots);
- the number by target;
- the number of fallback patient draws;
- the number of distinct negative planes.

**Loss.** Plain query CE over all `256²` pixels against the all-background target, exactly as for a positive
episode. No reweighting, no extra term, no Dice.

## Readouts

**Primary.** Unchanged whole-volume EP2 for all four organs. Report paired `B13 − B00` with the patient-cluster
bootstrap (10,000 resamples, seed 2024, 95% CI), seen and unseen. Query slices are never dropped or filtered.

**Secondary (predeclared diagnostic, query labels used for scoring only).** For `B13` and for the saved `B00` 15k
checkpoint, rescored with the same evaluator, record per query volume and organ:
- false-positive voxels on target-absent query slices versus target-present slices;
- foreground recall `TP / (TP + FN)`.

**What counts as the hoped-for pattern** (descriptive, no threshold or test): absent-slice false positives fall
while recall on the unseen right kidney is no lower than `B00`'s.

No B13 result selects an evaluation policy, a threshold or another arm. Whatever the outcome, the Stage-1 numbers
stay as they are.

## Implementation clarifications (2026-12-01, before any B13 run or outcome)

These pin down choices the definition above left implicit. They were written after the code and before
any B13 manifest was built or any arm trained.

1. **Draw order.** One generator per labeled continuation slot, `SeedSequence(2024, spawn_key=(fold, 105,
   slot))`, supplies every B13 draw for that slot, in this order: `u`; then, only when the fallback applies,
   the query patient (uniform over the sorted eligible patient IDs); then the query plane (uniform over the
   patient's pool in ascending plane order).
2. **Secondary readout from saved predictions.** The model is not rerun for the diagnostic. For each arm
   (`B00` and `B13` alike), `scripts/slice_split.py` reads the binary predictions EP2 already saved
   (`ep2/predictions.npz`) and the native query labels. It splits false positives by whether the query
   slice contains the target, and checks that the two parts sum to the EP2 row's false-positive count; a
   mismatch is an error. Output: `ep2/slice_split.json`.
3. **One added count.** The diagnostic also records `absent_slices_with_fp`: the number of target-absent
   query slices with at least one false-positive voxel. Like the rest of the diagnostic, it is descriptive
   only.

## Not in scope

- Adding negatives to CRR or PCM arms (a later, separately named comparison if B13 shows the pattern).
- Changing EP2, for example scoring only target-present slices. An oracle that uses query labels to pick slices
  is a diagnostic, never a score.
- A from-start version (would need its own matched `V06`-style comparison).
