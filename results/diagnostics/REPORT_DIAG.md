# Diagnostics round

Seeds 0-29 (30); 12 test insiders per seed. pAUC-10 = normalised area under early-detection-rate vs user-level-FPR on [0, 10%], in % (100 = every insider detected early at FPR 0). EDR@FPR read from the curve as max EDR over thresholds with evaluation FPR ≤ the level. Early = first alert in [t_start, t_e) (strict `>` threshold, as in the main evaluation). All variants use the Q1 normalisation (all events) unless stated.

## 1. Gate (14) open rate, % of user-days (days ≥ 30; mean ± std over seeds)

| y normalisation | normal user-days | insider user-days in [t_start, t_e] |
|---|---|---|
| before (training-half statistics) | 38.81 ± 1.78 | 92.38 ± 1.88 |
| after (all events) | 30.65 ± 1.44 | 85.37 ± 2.36 |

## 2. Detectors and variants (mean ± std over seeds)

| Detector / variant | EDR at F7 threshold, % | eval FPR at F7, % | EDR @ FPR 2%, % | @ 5%, % | @ 10%, % | pAUC-10, % | median lead time, days |
|---|---|---|---|---|---|---|---|
| GRU, behavior only | 43.9 ± 15.6 | 9.4 ± 2.8 | 28.9 ± 14.8 | 36.7 ± 16.5 | 43.9 ± 17.2 | 35.0 ± 15.1 | 3.0 |
| Proposed: P + gate | 34.7 ± 21.9 | 7.3 ± 3.5 | 22.5 ± 19.8 | 31.7 ± 21.7 | 38.3 ± 22.7 | 29.3 ± 20.3 | 2.0 |
| Proposed: P only | 33.3 ± 22.1 | 7.7 ± 3.6 | 19.7 ± 18.9 | 29.2 ± 21.6 | 36.1 ± 24.0 | 26.5 ± 19.6 | 2.0 |
| Proposed user_counts: P + gate | 51.7 ± 18.9 | 7.2 ± 2.7 | 37.2 ± 19.0 | 46.9 ± 19.0 | 55.8 ± 20.3 | 44.8 ± 18.0 | 2.0 |
| Proposed user_counts: P only | 46.7 ± 18.3 | 8.0 ± 2.8 | 33.3 ± 17.1 | 44.4 ± 19.4 | 50.0 ± 19.5 | 40.9 ± 17.2 | 2.0 |
| LR: P + gate | 45.6 ± 16.8 | 5.2 ± 2.0 | 27.2 ± 16.1 | 45.6 ± 16.5 | 62.5 ± 15.1 | 41.7 ± 13.9 | 2.0 |
| LR: P only | 40.8 ± 18.0 | 5.5 ± 2.3 | 23.6 ± 16.4 | 39.4 ± 18.4 | 55.8 ± 16.7 | 37.0 ± 14.6 | 2.0 |
| LSTM: P + gate | 52.2 ± 24.5 | 8.5 ± 3.8 | 30.8 ± 24.5 | 42.5 ± 26.8 | 53.1 ± 24.2 | 40.8 ± 23.5 | 3.0 |
| LSTM: P only | 47.5 ± 24.2 | 8.3 ± 3.6 | 28.6 ± 22.5 | 40.0 ± 25.5 | 51.1 ± 25.7 | 38.2 ± 23.0 | 2.0 |

Median lead time: median of the pooled lead times (detected test insiders, F7 threshold) over all seeds.

## 3. Paired Wilcoxon signed-rank tests over seeds (two-sided; difference = proposed − other)

| Proposed variant | vs | metric | mean diff | p |
|---|---|---|---|---|
| Proposed: P + gate | GRU, behavior only | pAUC-10 | -5.65 | 0.1772 |
| Proposed: P + gate | GRU, behavior only | EDR @ 5% FPR | -5.00 | 0.2585 |
| Proposed: P + gate | LR: P + gate | pAUC-10 | -12.39 | 0.0017 |
| Proposed: P + gate | LR: P + gate | EDR @ 5% FPR | -13.89 | 0.0060 |
| Proposed: P + gate | LR: P only | pAUC-10 | -7.63 | 0.0606 |
| Proposed: P + gate | LR: P only | EDR @ 5% FPR | -7.78 | 0.1217 |
| Proposed: P + gate | LSTM: P + gate | pAUC-10 | -11.47 | 0.0262 |
| Proposed: P + gate | LSTM: P + gate | EDR @ 5% FPR | -10.83 | 0.0534 |
| Proposed: P + gate | LSTM: P only | pAUC-10 | -8.90 | 0.0767 |
| Proposed: P + gate | LSTM: P only | EDR @ 5% FPR | -8.33 | 0.1297 |
| Proposed: P only | GRU, behavior only | pAUC-10 | -8.50 | 0.0523 |
| Proposed: P only | GRU, behavior only | EDR @ 5% FPR | -7.50 | 0.1334 |
| Proposed: P only | LR: P + gate | pAUC-10 | -15.25 | 0.0002 |
| Proposed: P only | LR: P + gate | EDR @ 5% FPR | -16.39 | 0.0012 |
| Proposed: P only | LR: P only | pAUC-10 | -10.48 | 0.0099 |
| Proposed: P only | LR: P only | EDR @ 5% FPR | -10.28 | 0.0196 |
| Proposed: P only | LSTM: P + gate | pAUC-10 | -14.32 | 0.0081 |
| Proposed: P only | LSTM: P + gate | EDR @ 5% FPR | -13.33 | 0.0236 |
| Proposed: P only | LSTM: P only | pAUC-10 | -11.75 | 0.0293 |
| Proposed: P only | LSTM: P only | EDR @ 5% FPR | -10.83 | 0.0534 |

## 4. ROC AUC of P_u(t) (test half, days ≥ 30, label = exfiltration within H days)

| Model | ROC AUC |
|---|---|
| GRU, behavior only | 0.894 ± 0.064 |
| Proposed (per_resource) | 0.862 ± 0.090 |
| Proposed (user_counts) | 0.895 ± 0.076 |
| LSTM | 0.931 ± 0.038 |
| LR | 0.971 ± 0.016 |
