# FIG01 and FIG02: qualitative figures

**Status:** frozen before any image is rendered, 2026-12-02.

These two figures illustrate results that are already reported. They add no metric and select nothing.
Query labels are used only to choose slices and to draw outlines.

Disclosure: while confirming which saved arm IDs match the paper's numbers, we listed the query patients
whose baseline (`B00`) unseen right-kidney Dice is closest to the median. This used only `B00`'s EP2
rows. No image or per-arm comparison was looked at before this rule was written.

## FIG01: masks

**Arms**, using saved EP2 predictions at threshold 0:
- `B00`, the baseline;
- `P02-s500`, spectral PCM (the paper's −10.1 arm);
- `C05`, CRR as printed (replace path);
- `C02`, the static query refinement.

The controlled study has no single "PCM + CRR as printed" arm. The two halves are shown separately.

**Patients.** The two query patients whose patient-mean `B00` unseen right-kidney Dice is closest to the
median over the 19 query patients. A patient that appears in two folds would be shown from the lower fold.

**Slices**, for each patient:
- **kidney slice:** the middle right-kidney-positive slice (position n//2 among positive slices, the same
  rule as the EP2 support slice);
- **kidney-free slice:** of the two kidney-free slices adjacent to the right-kidney span, the one with
  more liver voxels. Ties go to the lower index.

**Rendering.**
- The native slice is shown in grey, windowed to its 1st–99th percentile.
- Colours mark correct voxels (TP), false positives and misses.
- The labelled liver is outlined.
- Each panel is annotated with that volume's right-kidney Dice for the arm.

## FIG02: what PCM pairs

**Episode.**
- Fold: the first FIG01 patient's fold.
- Support: the EP2 right-kidney support slice of that fold's support patient.
- Query: that patient's FIG01 kidney slice.

**Features**, from two frozen checkpoints:
- `B00`, the features PCM would see without PCM training;
- `P02-s500`.

**Quantities**, from `PCMModule.forward(..., return_parts=True)` with the P02 parameters:
- U_k: the query maps of the paired SVD;
- the reference R, i.e. the target;
- the plan W.

**Rendering.**
- The support slice with its selected cells.
- For the top three modes, U_k² over the query slice, with the right kidney and liver outlined.
- The share of each mode's U_k² mass that lies inside the labelled right kidney and inside the
  labelled liver. This is descriptive, computed with the query label.
- Heat maps of R and W.

PCM uses no query label, and the query mask enters nothing shown except the outlines and the shares.

## Data handling

- Images are rendered on the training host.
- Only the final figure files are copied off.
- CHAOS (CC BY-NC-SA 4.0) is credited in each caption.

## Rendering amendment (2026-12-02, after the first render and an internal review; selection unchanged)

Patients, slices, episode and arms are unchanged. Presentation only:

- **Colours** now follow Okabe–Ito, which is colour-blind safe: correct is blue, false positive is
  vermillion and missed is reddish purple. The right-kidney label is drawn as a cyan outline.
- **FIG01 crop.** Each patient's panels are cropped to the bounding box of the liver and right-kidney
  labels on that patient's two slices, padded by 16 pixels. This is a fixed rule, based on labels only.
- **FIG02.**
  - The plan W column is dropped. The text does not use it, and in the baseline row it would come from
    untrained PCM heads.
  - The support panel is shown once, with its selected 8×8 cells marked.
  - Shares are printed to one decimal.
  - Each map and R are scaled to their own range, which the caption states.
