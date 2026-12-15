# Experiment report v6 (consistent run)

Seeds 0-29 (30), 24 insiders per seed, 12 in the evaluation half. All numbers come from one run of the current code (`y_norm_mode="all"`, `resource_state_mode="per_resource"` unless stated; `user_counts` rows are exploratory). Threshold b₂ = 95% quantile of the per-user maximum score over training-half normals (F7); FPR is measured on the evaluation half. EDR@FPR = max early-detection rate over thresholds with evaluation FPR ≤ the level; pAUC-10 = normalised area under EDR vs FPR on [0, 10%], in %. `P + gate` = score P_u(t)·gate (14); `P only` = score P_u(t) of the same trained network. Mean ± std over seeds.

## A. Detection and timeliness

| Detector / variant | Detection, % | EDR at F7, % | eval FPR at F7, % | EDR@2%, % | EDR@5%, % | EDR@10%, % | pAUC-10, % | median lead, days |
|---|---|---|---|---|---|---|---|---|
| DLP rule | 93.3 ± 6.7 | 0.0 ± 0.0 | 0.8 ± 0.6 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 |
| Daily anomaly score | 8.3 ± 10.9 | 1.1 ± 3.6 | 4.9 ± 2.0 | 0.6 ± 2.1 | 0.6 ± 2.1 | 3.6 ± 5.2 | 1.4 ± 2.7 | 0.0 |
| Rule-based automaton | 13.3 ± 11.3 | 0.3 ± 1.5 | 5.2 ± 1.9 | 0.3 ± 1.5 | 0.8 ± 2.5 | 1.4 ± 3.2 | 0.8 ± 2.0 | 0.0 |
| Resource-state rule | 6.4 ± 7.2 | 6.1 ± 6.9 | 5.5 ± 2.3 | 1.9 ± 4.2 | 4.7 ± 6.4 | 11.1 ± 10.1 | 5.0 ± 5.1 | 3.0 |
| Isolation Forest | 5.8 ± 7.0 | 1.7 ± 3.4 | 5.2 ± 2.0 | 0.6 ± 2.1 | 1.4 ± 3.2 | 3.6 ± 5.7 | 1.7 ± 2.9 | 0.0 |
| GRU, behavior only | 47.8 ± 16.8 | 43.9 ± 15.6 | 9.4 ± 2.8 | 28.9 ± 14.8 | 36.7 ± 16.5 | 43.9 ± 17.2 | 35.0 ± 15.1 | 3.0 |
| Proposed: P + gate | 53.1 ± 23.8 | 34.7 ± 21.9 | 7.3 ± 3.5 | 22.5 ± 19.8 | 31.7 ± 21.7 | 38.3 ± 22.7 | 29.3 ± 20.3 | 2.0 |
| Proposed: P only | 51.1 ± 23.0 | 33.3 ± 22.1 | 7.7 ± 3.6 | 19.7 ± 18.9 | 29.2 ± 21.6 | 36.1 ± 24.0 | 26.5 ± 19.6 | 2.0 |
| LSTM: P + gate | 68.9 ± 19.8 | 52.2 ± 24.5 | 8.5 ± 3.8 | 30.8 ± 24.5 | 42.5 ± 26.8 | 53.1 ± 24.2 | 40.8 ± 23.5 | 3.0 |
| LSTM: P only | 65.0 ± 22.9 | 47.5 ± 24.2 | 8.3 ± 3.6 | 28.6 ± 22.5 | 40.0 ± 25.5 | 51.1 ± 25.7 | 38.2 ± 23.0 | 2.0 |
| LR: P + gate | 65.8 ± 20.3 | 45.6 ± 16.8 | 5.2 ± 2.0 | 27.2 ± 16.1 | 45.6 ± 16.5 | 62.5 ± 15.1 | 41.7 ± 13.9 | 2.0 |
| LR: P only | 61.1 ± 20.0 | 40.8 ± 18.0 | 5.5 ± 2.3 | 23.6 ± 16.4 | 39.4 ± 18.4 | 55.8 ± 16.7 | 37.0 ± 14.6 | 2.0 |
| Proposed user_counts: P + gate | 63.3 ± 18.3 | 51.7 ± 18.9 | 7.2 ± 2.7 | 37.2 ± 19.0 | 46.9 ± 19.0 | 55.8 ± 20.3 | 44.8 ± 18.0 | 2.0 |
| Proposed user_counts: P only | 58.6 ± 17.3 | 46.7 ± 18.3 | 8.0 ± 2.8 | 33.3 ± 17.1 | 44.4 ± 19.4 | 50.0 ± 19.5 | 40.9 ± 17.2 | 2.0 |

Median lead time: median of pooled lead times of detected test insiders (F7 threshold) over all seeds.

## B. Network variants: stage, time, probability

| Network variant | Stage accuracy, threat days, % | Time MAE, days | ROC AUC of P_u(t) |
|---|---|---|---|
| GRU, behavior only | 9.6 ± 4.4 | 2.06 ± 0.33 | 0.893 ± 0.059 |
| Proposed: P + gate | 5.5 ± 3.1 | 2.15 ± 0.35 | 0.859 ± 0.089 |
| Proposed: P only | 5.5 ± 3.1 | 2.15 ± 0.35 | 0.859 ± 0.089 |
| LSTM: P + gate | 7.6 ± 4.8 | 2.03 ± 0.33 | 0.931 ± 0.037 |
| LSTM: P only | 7.6 ± 4.8 | 2.03 ± 0.33 | 0.931 ± 0.037 |
| LR: P + gate | – | – | – |
| LR: P only | – | – | – |
| Proposed user_counts: P + gate | 8.9 ± 4.5 | 2.01 ± 0.27 | 0.892 ± 0.076 |
| Proposed user_counts: P only | 8.9 ± 4.5 | 2.01 ± 0.27 | 0.892 ± 0.076 |

Stage accuracy, time MAE and ROC AUC depend only on the network output, so `P + gate` and `P only` of one network share them.

## C. Gate open rate

Gate (14) open rate, % of user-days (days ≥ 30; mean ± std over seeds): normal users 30.65 ± 1.44; insiders in [t_start, t_e] 85.37 ± 2.36.

## D. Paired Wilcoxon tests (two-sided, over seeds; difference = `Proposed: P + gate` − other)

| Other | metric | mean diff | wins/ties/losses | p |
|---|---|---|---|---|
| DLP rule | pAUC-10 | +29.32 | 28/2/0 | 0.0000 |
| DLP rule | EDR@5% | +31.67 | 27/3/0 | 0.0000 |
| Daily anomaly score | pAUC-10 | +27.96 | 28/0/2 | 0.0000 |
| Daily anomaly score | EDR@5% | +31.11 | 27/2/1 | 0.0000 |
| Rule-based automaton | pAUC-10 | +28.57 | 28/1/1 | 0.0000 |
| Rule-based automaton | EDR@5% | +30.83 | 27/2/1 | 0.0000 |
| Resource-state rule | pAUC-10 | +24.37 | 26/1/3 | 0.0000 |
| Resource-state rule | EDR@5% | +26.94 | 25/2/3 | 0.0000 |
| Isolation Forest | pAUC-10 | +27.65 | 28/0/2 | 0.0000 |
| Isolation Forest | EDR@5% | +30.28 | 26/3/1 | 0.0000 |
| GRU, behavior only | pAUC-10 | -5.65 | 13/0/17 | 0.1772 |
| GRU, behavior only | EDR@5% | -5.00 | 12/6/12 | 0.2585 |
| Proposed: P only | pAUC-10 | +2.85 | 26/4/0 | 0.0000 |
| Proposed: P only | EDR@5% | +2.50 | 8/22/0 | 0.0106 |
| LSTM: P + gate | pAUC-10 | -11.47 | 9/0/21 | 0.0262 |
| LSTM: P + gate | EDR@5% | -10.83 | 7/4/19 | 0.0534 |
| LSTM: P only | pAUC-10 | -8.90 | 10/0/20 | 0.0767 |
| LSTM: P only | EDR@5% | -8.33 | 8/6/16 | 0.1297 |
| LR: P + gate | pAUC-10 | -12.39 | 7/0/23 | 0.0017 |
| LR: P + gate | EDR@5% | -13.89 | 7/1/22 | 0.0060 |
| LR: P only | pAUC-10 | -7.63 | 10/0/20 | 0.0606 |
| LR: P only | EDR@5% | -7.78 | 12/1/17 | 0.1217 |
| Proposed user_counts: P + gate | pAUC-10 | -15.45 | 4/0/26 | 0.0002 |
| Proposed user_counts: P + gate | EDR@5% | -15.28 | 4/3/23 | 0.0006 |
| Proposed user_counts: P only | pAUC-10 | -11.55 | 7/0/23 | 0.0019 |
| Proposed user_counts: P only | EDR@5% | -12.78 | 4/6/20 | 0.0031 |

### P + gate vs P only (two-sided)

| Network | metric | mean diff (gate − P only) | wins/ties/losses | p |
|---|---|---|---|---|
| Proposed | pAUC-10 | +2.85 | 26/4/0 | 0.0000 |
| Proposed | EDR@5% | +2.50 | 8/22/0 | 0.0106 |
| LSTM | pAUC-10 | +2.57 | 27/3/0 | 0.0000 |
| LSTM | EDR@5% | +2.50 | 8/22/0 | 0.0097 |
| LR | pAUC-10 | +4.76 | 28/2/0 | 0.0000 |
| LR | EDR@5% | +6.11 | 13/17/0 | 0.0014 |
| Proposed user_counts | pAUC-10 | +3.90 | 29/1/0 | 0.0000 |
| Proposed user_counts | EDR@5% | +2.50 | 8/22/0 | 0.0106 |

## Remaining deviations from the paper

1. **Stage 1 / log normalisation (AUDIT N1).** Events come from the simulator; `ied/cert.py` is an unfinished skeleton, not imported or tested. No server/proxy/endpoint log parsers.
2. **Learning loop (N2).** No retraining on analyst feedback; the network is trained once per seed on the training half.
3. **SIEM output and baits/traps (N5).** Not implemented; the tuple (15) is only written to `early_warnings_example.json`.
4. **One role per user (D6).** Z is a function U→K, not a relation.
5. **c(r) is drawn at random** from {0.2, 0.5, 0.8} with probabilities 0.6/0.3/0.1 (D7), not from a classification policy.
6. **Five resource-state components (D8),** (c, deg, d, v, g), not four.
7. **Transition function f ignores o (D5).** Q_u(t) = f(q̂_u(t−1)); the mask is applied at inference and does not affect P_u(t) or alerts.
8. **Network input** is [o, z/5, y] (15 dims), not o and y only (D3).
9. **Normalisation of y** (`y_norm_mode="all"`) uses mean/std over (resource, profile-day) pairs of y_r(t) built from the events of **all** users (training and evaluation halves) on profile days (< 30). The statistics use no labels, but they include evaluation-half events. b₃ = 2.0 was not tuned; the gate-open rates are reported below.
10. **Standard-deviation floors:** 0.5 for the behavioural profile s_{k,i} and 1e-6 for the y normalisation. The 30-day profile starts at day `n` for features and day 0 for y⁰_r.
11. **Labels for P_u(t):** 1 on [t_e−H, t_e], 0 after t_e although the true stage stays q4; the output layer has a bias.
12. **Rule-based automaton baseline** keeps its original user-level-count thresholds (it reads `user_resource_states_user_counts`).
13. **Early-warning tuples** are built for alerts of the evaluation half only, after b₂ is calibrated; R′ is computed from the stored per-window graph. The v6 run does not regenerate them.
14. **FPR is out of sample** (F7): measured on the evaluation half, so it differs from 5% for every detector.
15. **`user_counts` representation** (user's own counts, fixed scaling) is not the per-resource state (4) of the paper; it is reported as exploratory (Part 1) and as the representation under test in the confirmatory run.

## Hyperparameters and code

No model, feature, threshold, hyperparameter or metric code was changed for this run. Script: `scripts/run_v6.py`.
