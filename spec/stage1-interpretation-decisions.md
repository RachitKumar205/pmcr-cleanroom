# Stage-1 interpretation decisions

Decisions on four spec items whose wording left an implementation choice open, recorded 2026-11-30 after the
Stage-1 run. Each entry states the decision, the implementation it was checked against, and whether the scored
result complies. The code paths named here were last changed in `e8c6ae6` (2026-11-30 04:53 IST), before the
Stage-1 queue started, and were not redeployed during the run.

## B08a — frozen BatchNorm statistics

**Decision.** Only the BatchNorm modules are in eval mode for the continuation. They use the running mean and
variance from the 10k fork without updating them; BN scale and bias stay trainable. The rest of the model stays in
training mode.

**Implementation.** `ArmModel.train()` (`cleanroom/models/arm_model.py`) calls `super().train(mode)` and then
puts every encoder `_BatchNorm` module in eval mode when `train.freeze = bn_stats`. No parameter has
`requires_grad` turned off. B08a has no head, so the encoder holds every BN module. The running statistics come from
the 10k fork checkpoint.

**Status.** Complies. The scored B08a result stands.

## B12b — elastic displacement magnitude

**Decision.** 10 pixels is a multiplier, not the realized displacement. Draw independent seeded horizontal and
vertical fields from U[−1, 1], Gaussian-smooth each with σ = 5 pixels, then multiply each by 10. No
renormalization to a 10-pixel peak or RMS. The boundary rule for the smoothing and how the elastic warp composes
with the affine must be frozen before running the arm.

**Implementation.** `elastic_field` (`cleanroom/data/augment_ext.py`) draws `u ~ U[−1, 1]` of shape 2×H×W from a
seeded generator, smooths each channel with `scipy.ndimage.gaussian_filter(σ = 5)` and returns `10 · G_σ * u`,
with no renormalization. The choices the spec leaves open were fixed in that code before the run:

- **Smoothing boundary:** constant-zero border (`mode="constant", cval=0`), so the field tapers toward the
  image edge.
- **Composition:** the elastic displacement is applied after the affine in the forward sense. Output pixel `p`
  samples the input at `A⁻¹(p + d(p))`, as one composed inverse map and one resampling.
- **Resampling:** image bilinear, mask nearest, zero padding outside the image, `align_corners=False`. This is the
  same rule as the default affine.
- **View:** the elastic warp is applied only to the view that carries the default affine. B00's affine
  parameters are unchanged per episode.

**Status.** Complies. The magnitude follows the decision, and the open choices were frozen before the run. They
are now stated here. The scored B12b result stands.

## CR07-Ncount — literal feature count

**Decision.** Replace only the numerator: `n = min(10, N, max(1, floor(N / 80)))`, where N counts occupied
foreground feature cells. The divisor, cap, minimum, selector and centroid updates are unchanged. N = 0 is an
error. This is a literal numerator swap, not an area-equivalent conversion.

**Implementation.** `centroid_count(area, n_cells, rule="feature")` (`cleanroom/models/crr.py`) uses `n_cells` as
the numerator with the same divisor (80), cap (10), minimum (1) and the `min(…, N)` bound. It raises `CRRError`
when N = 0. The selector and centroid updates are shared with `C01`.

**Status.** Complies. The arm was queued but not reached within the time budget, so it has no result.

## G11 — support composition

**Decision.** Deferred. The comparison is defined in principle, but donor selection, mode assignments, and exact
anchor allocation and replacement are not frozen. Specify those on development support before running, keeping
the query and the per-class anchor budget fixed. Report it separately from the primary one-shot EP2.

**Implementation.** G11 is registered as a frozen readout with a refusal reason. The readout queue nevertheless
ran a "closest declared version" before this decision (`readouts/G11/diagnostic.json`). Its donor selection, mode
assignment and replacement were not frozen as this decision requires, so it is kept as a provisional artifact and
is not a G11 result.

**Status.** Run as the new ID `G11f`: the definition was frozen in `spec/g11f-definition.md` (commit `5b05926`)
before implementation and before any outcome. It ran on all 5 folds (635 eval episodes, 0 failures) and is reported
in REPORT.md under "Frozen diagnostics", apart from EP2.
