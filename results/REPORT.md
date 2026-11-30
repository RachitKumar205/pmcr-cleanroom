# Stage 1 results (right kidney held out, Setting 2, EP2)

Paired candidate − comparator Dice in points, mean over query patients, patient-cluster bootstrap 95% CI (10,000 resamples, seed 2024), W/L = patients better/worse. Descriptive only: conditional on the fixed supports and 15k endpoints, 19 query patients, overlapping training folds. Only folds where both arms have all 16 rows are used.

## Arms against their matched comparators

| Arm | Comparator | Folds | Seen organs | Unseen right kidney |
|---|---|---|---|---|
| B01 | B00 | 5 | -1.43 [-2.41, -0.57] W/L 3/16 (n=19) | +1.19 [-0.26, +2.70] W/L 11/8 (n=19) |
| B07 | B00 | 5 | +0.46 [-0.55, +1.52] W/L 10/9 (n=19) | +0.07 [-2.01, +2.08] W/L 8/11 (n=19) |
| C03 | B00 | 5 | +0.59 [-0.26, +1.58] W/L 9/10 (n=19) | +0.51 [-1.64, +2.60] W/L 12/7 (n=19) |
| CR01-C03-bypass-both | C03 | 5 | -1.68 [-2.31, -1.11] W/L 1/18 (n=19) | -1.49 [-2.54, -0.53] W/L 6/13 (n=19) |
| CR01-C03-bypass-both | B00 | 5 | -1.09 [-1.64, -0.51] W/L 4/15 (n=19) | -0.98 [-3.71, +1.65] W/L 11/8 (n=19) |
| CR01-C03-bypass-q | C03 | 5 | -2.43 [-2.99, -1.87] W/L 1/18 (n=19) | -3.38 [-4.48, -2.38] W/L 0/19 (n=19) |
| CR01-C03-bypass-q | B00 | 5 | -1.84 [-2.45, -1.14] W/L 2/17 (n=19) | -2.87 [-5.58, -0.49] W/L 5/14 (n=19) |
| CR01-C03-native | C03 | 5 | +0.00 [+0.00, +0.00] W/L 0/0 (n=19) | +0.00 [+0.00, +0.00] W/L 0/0 (n=19) |
| CR01-C03-native | B00 | 5 | +0.59 [-0.26, +1.58] W/L 9/10 (n=19) | +0.51 [-1.64, +2.60] W/L 12/7 (n=19) |
| CR01-C03-static-q | C03 | 5 | +0.01 [+0.00, +0.01] W/L 11/8 (n=19) | +0.01 [-0.00, +0.03] W/L 8/11 (n=19) |
| CR01-C03-static-q | B00 | 5 | +0.60 [-0.25, +1.59] W/L 9/10 (n=19) | +0.52 [-1.63, +2.62] W/L 12/7 (n=19) |
| P02-s500 | B00 | 5 | -25.97 [-29.91, -22.39] W/L 0/19 (n=19) | -10.14 [-17.38, -3.21] W/L 6/13 (n=19) |
| P02-s500 | B01 | 5 | -24.53 [-28.02, -21.24] W/L 0/19 (n=19) | -11.33 [-18.79, -4.51] W/L 6/13 (n=19) |
| P02-s500 | P02s-s500 | 5 | -4.18 [-8.07, -0.66] W/L 5/14 (n=19) | +12.47 [+6.24, +19.26] W/L 16/3 (n=19) |
| P02s-s500 | P02-s500 | 5 | +4.18 [+0.66, +8.07] W/L 14/5 (n=19) | -12.47 [-19.26, -6.24] W/L 3/16 (n=19) |
| P02s-s500 | B00 | 5 | -21.79 [-26.86, -16.76] W/L 1/18 (n=19) | -22.61 [-29.88, -15.12] W/L 1/18 (n=19) |
| P02s-s500 | B01 | 5 | -20.35 [-25.28, -15.10] W/L 1/18 (n=19) | -23.80 [-31.06, -16.43] W/L 1/18 (n=19) |
| P03-s500 | B00 | 5 | -0.92 [-1.87, -0.04] W/L 5/14 (n=19) | +1.00 [-6.59, +9.12] W/L 7/12 (n=19) |
| P03-s500 | B01 | 5 | +0.51 [-0.90, +2.07] W/L 7/12 (n=19) | -0.18 [-7.84, +7.71] W/L 7/12 (n=19) |
| P03-s500 | P03s-s500 | 2 | +1.37 [+0.09, +2.79] W/L 7/1 (n=8) | -0.03 [-1.28, +1.04] W/L 5/3 (n=8) |
| P03s-s500 | P03-s500 | 2 | -1.37 [-2.79, -0.09] W/L 1/7 (n=8) | +0.03 [-1.04, +1.28] W/L 3/5 (n=8) |
| P03s-s500 | B00 | 2 | -1.25 [-2.51, -0.12] W/L 3/5 (n=8) | +0.18 [-4.22, +5.73] W/L 2/6 (n=8) |
| P03s-s500 | B01 | 2 | +0.42 [-0.26, +1.04] W/L 6/2 (n=8) | -0.54 [-3.91, +3.71] W/L 2/6 (n=8) |

## Interaction contrasts

| Contrast | Folds | Seen organs | Unseen right kidney |
|---|---|---|---|
| CRR x Dice (C04 - B07 - C03 + B00) | – | not all cells finished | |
| I01 FG CE ([I01-B01 - C01] - [B01 - B00]) | – | not all cells finished | |
| I01 PCM-FG ([I01-P03-s500 - C01] - [P03-s500 - B00]) | – | not all cells finished | |

## Failed jobs (kept as recorded failures)

| Arm | Folds | Last error |
|---|---|---|
| G10 | 0,1,2,3,4 | KeyError |
| P02 | 0,1,2,3,4 | cleanroom.models.pcm.SinkhornError: |
| P02s | 0,1,2,3,4 | cleanroom.models.pcm.SinkhornError: |
| P03 | 0,1,2,3,4 | cleanroom.models.pcm.SinkhornError |
| P03s | 0,1,2,3,4 | cleanroom.models.pcm.SinkhornError |
| PM03-support_only-s500 | 1,4 | ValueError: Out of range float values are not JSON compliant: nan |

## Not finished (180 training arms without complete EP2 rows)

B02a, B02b, B03, B04a, B04b, B04c, B05, B06, B08a, B08b, B09, B10, B11, B12a, B12b, C01, C02, C04, C05, C06, C06b, C06c, C07, CR02-g0.1, CR02-g0.5, CR02-nox9, CR03-in, CR03-joint, CR03-m1, CR03-m2, CR03-out, CR04-bypass, CR04-shuffle, CR05-decoupled, CR05-wd0, CR06-frozen, CR06-off, CR07-Ncount, CR07-bilhard, CR07-n1, CR07-pooled, CR07-seeds, CR08-dirac, CR08-dirac-replace, CR08-ds128, CR08-ds512, CR08-k1, CR08-k5, CR08-nq32, CR08-nq8, G01, G02, G03, G04, G04r, G05, G05r, G06a, G06b, G06c, G07a, G07b, G07c, G08a, G08b, G09a, G09b, G10t, I01-B01, I01-P03, I01-P03-s500, P01, P01-s500, P01s, P01s-s500, P04, P04-s500, P04s, P04s-s500, P05a, P05a-s500, P05b, P05b-s500, P05c, P05c-s500, P05d, P05d-s500, P06, P06-s500, P06s, P06s-s500, P08a, P08a-s500, P08b, P08b-s500, P09, P09-s500, P09s, P09s-s500, P10, P10-s500, P10s, P10s-s500, P11, P11-s500, PM01-bilinear_half, PM01-bilinear_half-s500, PM01-nearest_center, PM01-nearest_center-s500, PM01-occupancy_half, PM01-occupancy_half-s500, PM02-K16, PM02-K16-s500, PM02-K32, PM02-K32-s500, PM02-K8, PM02-K8-s500, PM03-map, PM03-map-s500, PM03-qr, PM03-qr-s500, PM04-lowrank, PM04-lowrank-s500, PM05-W1, PM05-joint_off, PM05-joint_off-s500, PM05-joint_self_only, PM05-joint_self_only-s500, PM05-within_neither, PM05-within_neither-s500, PM05-within_query, PM05-within_query-s500, PM05-within_support, PM05-within_support-s500, PM06-context_mean, PM06-context_mean-s500, PM06-sigmoid_norm, PM06-sigmoid_norm-s500, PM06-sigmoid_residual, PM06-sigmoid_residual-s500, PM06-sigmoid_sum, PM06-sigmoid_sum-s500, PM06-softmax_residual, PM06-softmax_residual-s500, PM07-identity, PM07-identity-s500, PM07-metric, PM07-metric-s500, PM07-wv_identity_over_k, PM07-wv_identity_over_k-s500, PM08-energy, PM08-energy-s500, PM08-l1, PM08-l1-s500, PM08-log_energy, PM08-log_energy-s500, PM08-softmax, PM08-softmax-s500, PM08-uniform, PM08-uniform-s500, PM09-assignment, PM09-off, PM09-product, PM09-scale_unit, PM09-scale_unit-s500, PM09-uniform_plan, PM10-cpu64, PM10-cpu64-s500, PM10-homotopy, PM11-l1norm, PM11-l1norm-s500, PM13, PM13-full, PM14-rank16, PM14-raw, S01, S01s, S02, S02s, T00

