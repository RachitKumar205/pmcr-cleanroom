# Stage 1 summary, read against the clean-room spec

Right kidney held out, Setting 2, EP2. 10k plain-ALP fork, then 5k matched continuation per arm, 15k endpoint.
Numbers are paired candidate − comparator Dice points (patient-cluster bootstrap, 10,000 resamples, seed 2024,
95% CI), 5 folds, 19 query patients. All statements are **descriptive and conditional** on the fixed supports,
the 15k endpoints, one seed and overlapping training folds (spec §1). Full tables: [REPORT.md](REPORT.md).

## What was run

The queue followed the spec's priority order (§8) for the agreed 5–6 h window: `B00/B01`, the PCM correct/sham
blocks, the CRR×Dice block, `C01/C02/C05`, `P10`, `I01`, then baseline controls. 29 training arms have all 80 EP2
rows. 156 registered training arms have no result (listed in REPORT.md): 104 were queued but not reached, the
rest were not queued (held `P01` variants and arms outside the run block). No claim is made about them.

**Readback (§8).** Every scored arm-fold executed all 5,000 continuation updates with no repeated or missing
steps, its bound manifest hash, 15k checkpoint and arm digest all match, and it has 16/16 EP2 rows. Auxiliary terms
were active on every step. Every PCM sham changed its reference on 94.5–100% of steps, so the sham contrasts are
active correspondence tests in the spec's sense. The 500-sweep Sinkhorn plans met the 10⁻⁴ residual gate
throughout (largest residual 2.1×10⁻⁵).

**Interpretation decisions.** Four spec items with an open implementation choice were decided after the run
([decisions](../spec/stage1-interpretation-decisions.md)). `B08a` (BN modules alone in eval mode, fork statistics,
affine trainable) and `B12b` (U[−1,1] fields, σ = 5 smoothing, ×10 multiplier, no renormalization; zero-border
smoothing and elastic-after-affine composition fixed in code before the run) comply as run, so their results
stand. `CR07-Ncount` complies but was not reached. `G11` ran as the frozen `G11f` (below).

## Declared blocks that have no result

- **`P01/P01s` (paper-form raw-dot PCM):** failed numerical preflight (residual 15.9 after 500 sweeps, 64/64
  episodes). Kept as a failure, no substitute recipe (§8).
- **`P02/P02s`, `P03/P03s` as declared (50 sweeps):** Sinkhorn residual gate failed in every fold; terminal for
  the declared variant (§3). The PCM results below are the **separately named 500-sweep variants** (`-s500`)
  added by the `pcm-sinkhorn-500` amendment, not the declared blocks.
- **`B04b/B04c` (reverse alignment):** empty predicted-mask bank mid-run (`BankError`); no 15k endpoint.
- **`B05`:** bilinear projection invalid on 151 manifest draws; refused before training. **`B11`:** no in-span
  negative planes; infeasible by design validation.

## Main attributions (spec §8 priority)

**Foreground control.** `B01 − B00`: seen −1.43 [−2.41, −0.57], unseen +1.19 [−0.26, +2.70].

**PCM, 500-sweep variants (target specificity = true − sham, §3).**
- Spectral, live reference: `P02-s500 − P02s-s500` unseen +12.47 [+6.24, +19.26] (16/19), seen −4.18. Both cells
  are far below `B00` (`P02-s500` seen −25.97, unseen −10.14; sham unseen −22.61).
- Spectral, detached reference: `P04-s500 − P04s-s500` seen −4.57 [−7.66, −1.96], unseen −5.92 [−15.89, +2.91].
  The true-over-sham advantage does not survive detaching the reference; with it detached the sham is no worse.
  The live-reference advantage is therefore not evidence of target-specific correspondence.
- Foreground loading: `P03-s500 − P03s-s500` unseen −1.02 [−5.18, +2.50], seen +1.48 [−0.32, +3.31]. No
  target specificity. `P03-s500 − B00` unseen +1.00 [−6.59, +9.12].

**CRR×Dice (§4, `C04 − B07 − C03 + B00`).** Unseen +3.05 [+1.12, +5.01], seen −0.46 [−2.02, +0.71]. Dice
alone does nothing (`B07 − B00` unseen +0.07); the Dice effect appears only with CRR. Per §4, `C04 − B00` is not a
pure CRR effect.

## Refinement (CRR endpoint arms)

- `C01 − B00` (query residual refinement): unseen +5.21 [+1.73, +8.91], seen +0.52.
- `C02 − C01` (static vs dynamic kernel): unseen −1.10 [−4.00, +1.61]; `C02 − B00` +4.11 [+1.23, +6.92]. Most of
  the gain is reproduced by a static kernel; no evidence here for the graph-conditioned modulation itself.
- `C03 − C01` (also refine support): unseen −4.70 [−9.90, −0.22].
- `C05 − C01` (query replacement, no identity path): unseen −5.05 [−8.25, −1.69].

## Interactions (§4 `I01`, Dice off in all cells)

- FG CE: `[I01-B01 − C01] − [B01 − B00]` unseen −2.44 [−5.00, −0.08], seen +0.47. FG CE adds less on top of CRR
  than on plain ALP.
- FG PCM: `[I01-P03-s500 − C01] − [P03-s500 − B00]` unseen −12.18 [−21.72, −4.16]. Adding the FG PCM term to CRR
  costs about 11 points against CRR alone (`I01-P03-s500 − C01` −11.17).
- Package (`P10`, labelled separately): `P10-s500 − C04` unseen +1.93 [−4.75, +9.01];
  `P10-s500 − P10s-s500` +2.10 [−0.82, +5.50].

## Frozen readouts and diagnostics (not EP2 efficacy)

**CR09 component swaps into `C01`** (EP2 rows, unseen kidney). Swapping in B00's encoder: −0.93 [−2.59, +0.81]
against C01, still +4.28 [+1.82, +7.21] above B00. Swapping in B00's projection: −0.05 against C01, +5.15 above
B00. Swapping in C03's memory: +0.01 against C01. So at C01's endpoint the unseen-kidney gain over B00 sits in the
CRR head, not in encoder drift. These are frozen readouts, not training contrasts.

**G11f support composition** ([definition](../spec/g11f-definition.md), frozen before running; B00 parent,
635 development episodes, 0 failures). With the query and per-class anchor count fixed, the AUC of the FG−BG margin
barely changes under any condition (mean |Δ| < 0.001, median 0). Support composition moves the margin offset, not
the ranking. Removing the dominant BG mode raises the BG-site margin by +0.53 (median +0.22), meaning background
moves toward FG: the most populous BG mode is what holds background below threshold. In a two-donor bank, donor 2
takes 53% of BG wins with about half the BG anchors, and lowers the BG margin by 0.15. FG stresses apply to only
220 of 635 episodes: kidney and spleen supports give one or two FG anchors (mostly the global prototype), so only
liver has more than one FG mode. Descriptive, development data (training lineage, exposed).

**PM12-s500 and PM03-support_only-s500** are tabulated in REPORT.md under "Frozen diagnostics". The earlier
provisional `G11` output is kept as an artifact and not reported.

## Addendum: training on target-absent queries (`B13`, post hoc)

**Why.** On the unseen kidney, most of `B00`'s errors are false positives: 350,456 of its 522,402
false-positive voxels lie on query slices with no right kidney. No training episode had an empty query.
`B13` ([definition](../spec/b13-negative-query.md), frozen before running) swaps 10% of labeled continuation
queries for target-absent slices outside the organ's span (228–266 per fold), trained with plain CE. It was
chosen after seeing EP2 outcomes, so it is exploratory and is not ranked with the prospective arms.

**Result.** It helps the trained organs and not the unseen one.
- Seen organs: `B13 − B00` +3.76 [+2.10, +5.47] (16/19 patients better). Liver +4.70 and spleen +7.68; left
  kidney −1.09. False positives on organ-absent slices fall by 68% for liver and 53% for spleen, with recall
  unchanged.
- Unseen right kidney: −1.42 [−3.15, +0.40] (6/19 better). Absent-slice false positives rise by 10%
  (350,456 → 385,535), and recall rises from 0.638 to 0.688.

So the model learns when a *trained* organ is absent, and that does not transfer to the held-out organ. The
overprediction on kidney-absent slices is not fixed by showing empty queries of other organs. Full table:
REPORT.md, "Addendum".

## Reading

Under this budget, a residual refinement of query features is the one intervention with a consistent unseen-organ
gain over plain ALP, and a static kernel reproduces most of it. The declared PCM variants were not numerically
feasible; under the 500-sweep amendment neither PCM target shows target-specific benefit once the reference is
detached, and the FG target interferes with CRR. These are descriptive Stage-1 readings: the mechanism ablations
(`CR02–CR08`, `PM01–PM14`), Stage 2 and seed repeats (`V02`) were not run. The unseen organ (right kidney) has a
supervised sibling (left kidney) in training.
