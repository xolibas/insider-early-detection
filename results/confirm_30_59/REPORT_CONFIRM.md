# Confirmatory test, seeds 30-59

Seeds 30-59 (30); same code and variants as `results/main_v6/`. Metric: pAUC-10 (%), paired over seeds. Differences are first-named minus second-named.

## Results by hypothesis

**H1 (primary): user_counts P + gate > per_resource P + gate** (one-sided Wilcoxon, α = 0.05): **confirmed**. Mean diff +7.93, wins/ties/losses 22/0/8, p = 0.0047.

**H2 (secondary): user_counts P + gate vs LR / LSTM P + gate** (two-sided Wilcoxon, Holm over 2, α = 0.05):

| Comparison | mean diff | W/T/L | raw p | Holm p | result |
|---|---|---|---|---|---|
| user_counts vs LR: P + gate | -0.26 | 15/1/14 | 0.9193 | 1.0000 | not confirmed |
| user_counts vs LSTM: P + gate | -0.19 | 14/0/16 | 1.0000 | 1.0000 | not confirmed |

**H3 (replication): P + gate > P only** (one-sided Wilcoxon, Holm over 4, α = 0.05):

| Network | mean diff | W/T/L | raw p | Holm p | result |
|---|---|---|---|---|---|
| Proposed | +1.92 | 25/5/0 | 0.0000 | 0.0000 | confirmed |
| LSTM | +3.19 | 25/5/0 | 0.0000 | 0.0000 | confirmed |
| LR | +4.62 | 28/1/1 | 0.0000 | 0.0000 | confirmed |
| Proposed user_counts | +3.61 | 29/1/0 | 0.0000 | 0.0000 | confirmed |

## All detectors and variants (descriptive)

| Detector / variant | Detection, % | EDR at F7, % | eval FPR at F7, % | EDR@2%, % | EDR@5%, % | EDR@10%, % | pAUC-10, % | median lead, days |
|---|---|---|---|---|---|---|---|---|
| DLP rule | 93.1 ± 6.6 | 0.0 ± 0.0 | 0.7 ± 0.6 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 |
| Daily anomaly score | 11.4 ± 9.4 | 1.9 ± 4.2 | 5.2 ± 1.2 | 0.8 ± 2.5 | 2.2 ± 4.3 | 3.3 ± 5.2 | 1.9 ± 3.4 | 0.0 |
| Rule-based automaton | 13.6 ± 9.4 | 1.4 ± 3.2 | 4.8 ± 1.5 | 0.6 ± 2.1 | 1.7 ± 3.4 | 2.5 ± 4.5 | 1.4 ± 2.7 | 0.0 |
| Resource-state rule | 8.3 ± 8.2 | 7.2 ± 7.5 | 5.1 ± 2.7 | 3.6 ± 7.5 | 6.9 ± 7.6 | 12.2 ± 9.0 | 7.0 ± 6.4 | 1.0 |
| Isolation Forest | 5.6 ± 5.5 | 1.1 ± 2.9 | 4.6 ± 2.0 | 0.3 ± 1.5 | 2.5 ± 5.0 | 3.9 ± 6.1 | 1.8 ± 3.0 | 0.0 |
| GRU, behavior only | 50.0 ± 19.2 | 43.1 ± 15.2 | 9.0 ± 2.6 | 28.3 ± 16.3 | 35.6 ± 16.5 | 44.7 ± 16.2 | 34.5 ± 15.4 | 2.0 |
| Proposed: P + gate | 57.5 ± 19.6 | 36.9 ± 17.0 | 8.3 ± 2.9 | 23.9 ± 18.7 | 32.5 ± 16.6 | 41.9 ± 18.4 | 31.1 ± 16.1 | 2.0 |
| Proposed: P only | 55.8 ± 20.0 | 35.3 ± 16.8 | 8.4 ± 3.0 | 21.7 ± 17.5 | 31.4 ± 16.8 | 36.4 ± 17.8 | 29.2 ± 15.7 | 1.0 |
| LSTM: P + gate | 63.1 ± 26.1 | 46.7 ± 23.3 | 8.0 ± 3.6 | 30.6 ± 20.7 | 42.8 ± 22.7 | 51.1 ± 23.7 | 39.3 ± 20.6 | 2.0 |
| LSTM: P only | 60.0 ± 27.4 | 43.3 ± 24.1 | 8.1 ± 3.6 | 28.1 ± 21.5 | 39.7 ± 22.6 | 47.2 ± 22.2 | 36.1 ± 19.9 | 2.0 |
| LR: P + gate | 59.2 ± 13.6 | 41.9 ± 16.0 | 5.4 ± 1.8 | 26.7 ± 16.6 | 41.9 ± 16.6 | 56.9 ± 16.5 | 39.3 ± 14.1 | 1.0 |
| LR: P only | 56.4 ± 14.1 | 38.6 ± 17.0 | 5.9 ± 2.2 | 22.8 ± 15.5 | 35.8 ± 16.4 | 51.7 ± 15.8 | 34.7 ± 13.8 | 1.0 |
| Proposed user_counts: P + gate | 56.4 ± 18.0 | 49.4 ± 19.7 | 9.3 ± 2.8 | 27.8 ± 15.5 | 41.9 ± 20.8 | 51.4 ± 19.1 | 39.1 ± 16.8 | 2.0 |
| Proposed user_counts: P only | 52.5 ± 20.3 | 45.3 ± 18.9 | 10.1 ± 3.6 | 26.4 ± 14.4 | 37.8 ± 20.1 | 47.8 ± 19.1 | 35.5 ± 16.6 | 2.0 |

## Network variants

| Network variant | Stage accuracy, threat days, % | Time MAE, days | ROC AUC of P_u(t) |
|---|---|---|---|
| GRU, behavior only | 9.5 ± 5.3 | 1.98 ± 0.30 | 0.910 ± 0.044 |
| Proposed: P + gate | 5.4 ± 2.4 | 2.13 ± 0.20 | 0.895 ± 0.055 |
| Proposed: P only | 5.4 ± 2.4 | 2.13 ± 0.20 | 0.895 ± 0.055 |
| LSTM: P + gate | 7.6 ± 4.5 | 1.99 ± 0.26 | 0.913 ± 0.063 |
| LSTM: P only | 7.6 ± 4.5 | 1.99 ± 0.26 | 0.913 ± 0.063 |
| LR: P + gate | – | – | – |
| LR: P only | – | – | – |
| Proposed user_counts: P + gate | 8.4 ± 4.7 | 2.04 ± 0.25 | 0.896 ± 0.048 |
| Proposed user_counts: P only | 8.4 ± 4.7 | 2.04 ± 0.25 | 0.896 ± 0.048 |

Gate (14) open rate, % of user-days (days ≥ 30; mean ± std over seeds): normal users 30.90 ± 1.44; insiders in [t_start, t_e] 85.56 ± 1.99.
