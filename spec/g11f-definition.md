# G11f — frozen support-composition diagnostic

**Status: frozen before implementation or any outcome**, following the 2026-11-30 decision on G11
([stage1-interpretation-decisions.md](stage1-interpretation-decisions.md)). It is a new ID, so it does not
repair G11. The earlier G11 output (`readouts/G11/diagnostic.json`, "closest declared version") is a
provisional diagnostic: its donor selection, mode assignment and replacement were not frozen as the decision
requires, and it is not a G11 result. G11f is a frozen readout diagnostic, reported separately from the primary
one-shot EP2. It measures exposure, coverage and discrimination, and makes no claim about anatomy modes.

## Fixed inputs

- **Parent:** `B00`, the 15k checkpoint of each fold. Eval mode (frozen BN statistics), `no_grad`, unrefined
  encoder features. The model state must not change.
- **Banks:** the parent's evaluation ALP banks (`eval.window` 2, `alp.mask` occupancy): FG local windows plus the
  global FG prototype, BG local windows, unit rows. `n_c` is the donor-1 bank size of class `c`.
- **Data:** development episodes only, from the fold's frozen default manifest continuation. They are training
  lineage, so they are labelled as exposed. No EP2 query patient's slices are used.
  - **Eval block:** labeled episodes with ids 10000–10255. Each gives a query and donor 1 (its support).
  - **Mode-fit block:** labeled episodes with ids 10256–10511, used only to fit modes. The two blocks are
    disjoint by episode. They can share patients, because the training pool is small.
- **Query:** fixed per eval episode across all conditions. Hard classes on the 32×32 grid (8×8 occupancy > .5).

## Modes (from development support only)

For each (fold, target, class), pool the parent's ALP bank rows from every mode-fit-block support with that target.
Fit `K = 4` centers with `geometry.balanced_spherical` (the G05 rule: deterministic farthest-center
initialization, 5 capacitated updates). An anchor's mode is the argmax cosine to the four centers, lowest index on
ties. Mode identities are fixed after fitting and never refit on the eval block. Fewer than 4 pooled rows is a
design error for that (fold, target, class).

## Conditions

Every condition uses the same query and, for each class, exactly `n_c` anchors. Draws use
`SeedSequence(2024, spawn_key=(fold, 1012, episode id, condition index))`.

| # | Condition | Bank |
|---|---|---|
| 0 | `control` | Donor-1 banks as they are. |
| 1 | `two_donor` | Donor 2 is the support of the next labeled eval-block episode in id order (cyclic) with the same target, whose support patient differs from both donor 1's and the query's. If there is none, the episode is recorded as `no_second_donor`. For each class: `n_c − k_c` donor-1 anchors drawn uniformly without replacement, plus `k_c = min(n_c // 2, |donor-2 bank|)` donor-2 anchors drawn the same way. |
| 2, 3 | `fg_flatten`, `bg_flatten` | Prevalence shift at fixed identities, on one class (the other class stays at control). The present modes `M` (those with `a_m > 0` donor-1 anchors) get equal target counts `t_m = n_c // |M|`. The remainder goes one each to present modes in ascending mode index. |
| 4, 5 | `fg_drop_dominant`, `bg_drop_dominant` | Missing mode, on one class. Remove the present mode with the most anchors (lowest index on ties). Its `a_r` count goes to the remaining present modes in proportion to `a_m`, by largest remainder (ties to the lower mode index). Each remaining mode gets `t_m = a_m + share_m`. |
| 6, 7 | `fg_drop_minor`, `bg_drop_minor` | As above, removing the present mode with the fewest anchors (lowest index on ties). |

**Filling a mode to `t_m` from its `a_m` fixed anchors:** each anchor appears `t_m // a_m` times, plus a seeded
uniform draw without replacement of `t_m mod a_m` of its anchors, each appearing once more. Duplicates are
intended, because prevalence is an anchor count. Conditions 2–7 are `not_applicable` when `|M| < 2` for that
class, and are recorded as such.

## Scores and outputs

For each condition: ALP class logits on the query grid (`Σ softmax(20 cos) · 20 cos`), with margin = FG − BG.
Recorded per condition:
- FG and BG mean margin on hard query cells, and the AUC of the margin, FG against BG.
- For each class bank: anchors that never win (argmax cosine over all 1,024 query sites) and the used fraction.
- For each mode: whether any of its anchors wins a site; modes that never win are logged.
- For `two_donor`: the share of wins taken by donor-2 anchors.

Deltas are condition − control. Summaries are per fold and pooled, by condition, class and target: n, mean,
median, min and max, plus `not_applicable` and failure counts. They are descriptive only: no threshold, no
selection, and no EP2 or efficacy claim. Every failure is recorded, never skipped.
