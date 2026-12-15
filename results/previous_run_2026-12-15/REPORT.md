# Experiment Report

Generated: 2026-12-15T04:18:23.130053
Seeds: 10 (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)

## Previous ied/ run → this run

Previous = `results/previous_run_2026-12-07/` (code before fixes F1-F9).

| Metric | Previous ied/ run | This run |
|--------|-------------------|----------|
| Proposed system, early detection | 84.5% | 30.8% |
| Proposed system, median lead time | 2 days | 2 days |
| LSTM, early detection | 74.7% | 40.8% |
| Logistic regression, early detection | 71.3% | 37.5% |
| GRU behavior-only, early detection | 40.9% | 39.2% |
| DLP rule, early / detected | 0.0% / 54.1% | 0.0% / 92.5% |
| Without role profiles, early detection | 74.7% | 19.2% |
| Stage accuracy on threat days (proposed) | 19.5% | 4.4% |
| ROC AUC (proposed) | 0.944 | 0.823 |
| Time MAE (proposed) | 1.68 days | 2.21 days |

## Design notes (what the code implements)

- **Network input (F5).** The GRU/LSTM cell input is `[o, z/5, y]`, 15 dimensions: the 5 binary indicators o_u(t), the 5 z-scores divided by 5, and the 5 components of y_u(t). The z-scores were kept on purpose; formula (10) in the paper must say so.
- **Automaton mask (F9).** The transition function f depends only on q̂_u(t−1) (not on o). The mask is applied at inference and changes q̂ only, not P_u(t); alerts use P_u(t) and the gate, so the *without mask* ablation cannot change detection (identical early-detection rate and lead time by construction). It changes only the stage metrics.
- **y_u(t) (F2).** `resource_state_mode="per_resource"`: y_r(t) = (c, deg, d, v, g) per resource over the window (t−n, t] (deg = distinct users, d/v/g = copies / archive operations / permission changes on r by anyone); y_u(t) = componentwise max over resources u accessed in the window; graph per window. Every component is standardised by its mean/std over all resources and profile days (< 30), computed from the events of the **training half** only. `user_counts` (user's own counts, fixed scaling) is reported only as an ablation.
- **R′ and alert (F3).** y⁰_r = mean of y_r(t) over all profile days on normalised components 2–5; R′_u(t) = {r accessed in the window : ‖y_r(t) − y⁰_r‖ > b₃}, b₃ = 2.0 (fixed, = b₁); alert = P_u(t) ≥ b₂ and max_{r∈R′} c(r) ≥ 0.8; score = P·gate.
- **Calibration (F7).** b₂ of every detector = 95% quantile of the per-user maximum score after day 30 over the normal users of the **training** half; FPR is measured on the normal users of the **evaluation** half and is therefore not exactly 5%.
- **Split (F8).** 50/50 stratified split: 12 insiders in each half (24 in each half for the 48-insider robustness run).
- **Benign permission changes (F1).** Poisson, 0.3/day for administrators, 0.05/day for other roles, on resources the user has already accessed; sanctioned-copy days also archive confidential resources.
- **Baselines (F6).** DLP: transfer of a resource with c(r) ≥ c_min. GRU behavior-only: no y, no gate, score = P. LSTM, logistic regression (3-day window) and Isolation Forest: input `[o, z/5, y]` and the same gate (14); LSTM has the same mask as the proposed system. Resource-state rule: max over accessed confidential resources of ‖y_r(t) − y⁰_r‖, no network.

## A. Detection and Timeliness

Detection is counted only within [t_start, t_e] where t_start is the first day of the insider scenario.

| Detector | Detection (%) | Early Detection (%) | Median Lead (days) | FPR (%) | Pre-scenario Alerts (%) |
|----------|---------------|---------------------|-------------------|---------|-------------------------|
| DLP rule | 92.5 +/- 8.7 | 0.0 +/- 0.0 | 0.0 | 0.9 +/- 0.6 | 0.0 +/- 0.0 |
| Daily anomaly score | 10.8 +/- 9.2 | 0.8 +/- 2.5 | 0.0 | 5.3 +/- 2.5 | 2.5 +/- 3.8 |
| Rule-based automaton | 14.2 +/- 11.8 | 0.0 +/- 0.0 | 0.0 | 5.5 +/- 2.3 | 2.5 +/- 5.3 |
| GRU, behavior only | 43.3 +/- 16.6 | 39.2 +/- 14.9 | 2.0 | 9.5 +/- 3.1 | 3.3 +/- 5.5 |
| Proposed system | 46.7 +/- 28.7 | 30.8 +/- 20.8 | 2.0 | 7.2 +/- 3.2 | 1.7 +/- 3.3 |
| Resource-state rule | 5.0 +/- 8.5 | 5.0 +/- 8.5 | 1.5 | 5.3 +/- 1.7 | 0.8 +/- 2.5 |
| Isolation Forest | 8.3 +/- 8.3 | 1.7 +/- 3.3 | 0.0 | 6.3 +/- 2.4 | 2.5 +/- 3.8 |
| Logistic Regression | 57.5 +/- 20.9 | 37.5 +/- 13.0 | 1.0 | 4.3 +/- 2.3 | 4.2 +/- 5.6 |
| LSTM | 47.5 +/- 24.2 | 40.8 +/- 21.2 | 3.0 | 7.6 +/- 3.2 | 6.7 +/- 8.2 |

### Block A. Stronger Baselines

LSTM, logistic regression and Isolation Forest use the same input [o, z/5, y] and the same gate (14) as the proposed system; the resource-state rule uses the per-resource distance without a network.
b₂ of every detector is calibrated at 5% FPR on the normal users of the training half; the FPR column is measured on the evaluation half.

## B. Stage Estimation

| Detector | Stage Acc. All (%) | Stage Acc. Threat (%) | Macro-F1 | Violations (%) |
|----------|-------------------|----------------------|----------|----------------|
| GRU, behavior only | 75.9 +/- 1.5 | 8.7 +/- 3.7 | 0.344 +/- 0.050 | 0.00 +/- 0.00 |
| Proposed system | 74.1 +/- 2.9 | 4.4 +/- 3.1 | 0.252 +/- 0.051 | 0.00 +/- 0.00 |
| LSTM | 74.9 +/- 2.4 | 5.4 +/- 2.1 | 0.274 +/- 0.042 | 0.00 +/- 0.00 |

## C. Forecast Quality (Proposed System)

- **Time MAE**: 2.21 +/- 0.25 days
- **Brier Score**: 0.1063 +/- 0.0052
- **ECE (10 bins)**: 0.1060 +/- 0.0050
- **ROC AUC**: 0.823 +/- 0.152
- **PR AUC**: 0.570 +/- 0.153

## D. Ablations

### D14. Without resource states
See 'GRU, behavior only' in table above.

### D15. Without automaton mask in (11)
- Early Detection Rate: 30.8 +/- 20.8%
- Median Lead Time: 1.7 days
- Stage Accuracy: 74.7 +/- 2.1%

### D15b. Mask in training (ablation variant)
- Early Detection Rate: 7.5 +/- 13.1%
- Median Lead Time: 1.1 days
- Stage Accuracy: 73.6 +/- 2.0%

### D16. Without role profiles (global profile)
- Early Detection Rate: 19.2 +/- 18.7%
- Median Lead Time: 1.4 days
- Stage Accuracy: 74.4 +/- 2.3%

### D17. `user_counts` instead of per-resource y_u(t) (ablation)
- Early Detection Rate: 45.0 +/- 21.8%
- Median Lead Time: 1.7 days
- Stage Accuracy: 74.7 +/- 4.1%

## E. Sensitivity Analysis

### Horizon H

| H (days) | Early Detection (%) | Median Lead (days) |
|----------|---------------------|-------------------|
| 1 | 24.2 +/- 13.7 | 1.1 |
| 3 | 30.8 +/- 20.8 | 1.7 |
| 5 | 28.3 +/- 18.7 | 2.6 |
| 7 | 25.0 +/- 20.4 | 2.8 |

### Window n

| n (days) | Early Detection (%) | Median Lead (days) |
|----------|---------------------|-------------------|
| 1 | 30.8 +/- 20.8 | 1.7 |
| 3 | 26.7 +/- 14.3 | 2.1 |
| 7 | 30.0 +/- 13.0 | 1.1 |

## F. Engineering

- **GRU Parameters**: 1686
- **Training Time**: 6.0 +/- 0.0 seconds per seed

## G. DLP Rule

The DLP rule alerts on a transfer event whose **transferred resource** has c(r) ≥ c_min = 0.8. It has no behavioural condition, so it can only fire on the exfiltration day (q4) and cannot be early.

## H. Robustness (signal s, noise, stealth, 48 insiders)

Robustness tests vary data generation parameters to assess detector sensitivity.

### Signal Strength (s)

Resource-state signal strength s multiplies insider resource-state activity (copies, archives, perms).

| s | GRU, behavior only | Proposed system | Resource-state rule | Isolation Forest | Logistic Regression | LSTM |
|---|---|---|---|---|---|---|
| 1.0 | 39.2% | 30.8% | 5.0% | 1.7% | 37.5% | 40.8% |
| 0.5 | 20.8% | 11.7% | 5.0% | 1.7% | 12.5% | 20.0% |
| 0.25 | 10.0% | 19.2% | 4.2% | 0.0% | 7.5% | 28.3% |
| 0.0 | 15.8% | 13.3% | 0.8% | 0.8% | 6.7% | 12.5% |

### Other Variations

| Configuration | Proposed System | GRU behavior-only |
|---------------|-----------------|-------------------|
| noise=5% | 23.3% | 35.8% |
| noise=10% | 25.0% | 41.7% |
| stealth=0.5 | 26.7% | 35.0% |
| insiders=48 | 53.3% | 54.2% |

## I. Statistics (vs every detector)

### Bootstrap 95% Confidence Intervals (Proposed System)

- **Early Detection Rate**: 30.8% [18.3%, 43.3%]
- **Median Lead Time**: 1.70 days [0.70, 2.80]
- **ROC AUC**: 0.823 [0.725, 0.908]
- **Time MAE**: 2.21 days [2.07, 2.38]

### Pairwise Comparisons (Proposed vs. Each Detector)

| Detector | Wins/Ties/Loses | Mean Diff | 95% CI | Wilcoxon p |
|----------|-----------------|-----------|--------|------------|
| DLP rule | 8/2/0 | +30.8% | [+18.3, +43.3] | 0.0078* |
| Daily anomaly score | 8/1/1 | +30.0% | [+16.6, +43.3] | 0.0078* |
| Rule-based automaton | 8/2/0 | +30.8% | [+18.3, +43.3] | 0.0078* |
| GRU, behavior only | 3/1/6 | -8.3% | [-20.8, +5.0] | 0.234 |
| Resource-state rule | 8/1/1 | +25.8% | [+11.7, +40.8] | 0.0117* |
| Isolation Forest | 8/2/0 | +29.2% | [+16.7, +41.7] | 0.0078* |
| Logistic Regression | 3/2/5 | -6.7% | [-21.7, +9.2] | 0.547 |
| LSTM | 3/2/5 | -10.0% | [-25.8, +5.0] | 0.203 |

*p < 0.05

## Environment

- **Python**: 3.15.3
- **PyTorch**: 2.15.0
- **NumPy**: 2.5.5
- **OS**: Darwin 27.2.0
- **CPU**: arm

## Remaining deviations from the paper

1. **Stage 1 / log normalisation (AUDIT N1).** Events come from the simulator; `ied/cert.py` is an unfinished skeleton, not imported or tested. No server/proxy/endpoint log parsers.
2. **Learning loop (N2).** No retraining on analyst feedback; the network is trained once per seed on the training half.
3. **SIEM output and baits/traps (N5).** Not implemented; the tuple (15) is only written to `early_warnings_example.json`.
4. **One role per user (D6).** Z is a function U→K, not a relation.
5. **c(r) is drawn at random** from {0.2, 0.5, 0.8} with probabilities 0.6/0.3/0.1 (D7), not from a classification policy.
6. **Five resource-state components (D8),** (c, deg, d, v, g), not four.
7. **Transition function f ignores o (D5).** Q_u(t) = f(q̂_u(t−1)); the mask is applied at inference and does not affect P_u(t) or alerts.
8. **Network input** is [o, z/5, y] (15 dims), not o and y only (D3).
9. **Normalisation of y** uses mean/std over (resource, profile-day) pairs of y_r(t) built from the events of the training users only; applied to all events. This makes the scale of deg, d, v, g (which count all users in the evaluation) larger than in the statistics' source, so b₃ = 2.0 is crossed often by normal users (see gate-open rate in the report); b₃ was not tuned.
10. **Standard-deviation floors:** 0.5 for the behavioural profile s_{k,i} and 1e-6 for the y normalisation. The 30-day profile starts at day `n` for features and day 0 for y⁰_r.
11. **Labels for P_u(t):** 1 on [t_e−H, t_e], 0 after t_e although the true stage stays q4; the output layer has a bias.
12. **Rule-based automaton baseline** keeps its original user-level-count thresholds (it reads `user_resource_states_user_counts`), unchanged by F2.
13. **Early-warning tuples** are built for alerts of the evaluation half only, after b₂ is calibrated; R′ is computed from the stored per-window graph.
14. **FPR is out of sample** (F7): measured on the evaluation half, so it differs from 5% for every detector.

## Hyperparameters

| Parameter | Value | Source |
|-----------|-------|--------|
| n_users | 400 | Section V |
| n_insiders | 24 | Section V |
| n_days | 90 | Section V |
| n_roles | 4 | Section V |
| profile_period | 30 days | Section V |
| window_length n | 1 day | Section V |
| horizon H | 3 days | Section V |
| b1 (deviation threshold) | 2.0 | Fixed |
| c_min | 0.8 | Fixed |
| b3 (resource deviation threshold) | 2.0 | Fixed (= b1) |
| GRU hidden_size | 16 | Section V |
| Training epochs | 400 | Chosen |
| Learning rate | 0.02 | Chosen |
| Adam betas | (0.9, 0.999) | Standard |
| CE weight | 1.0 | Chosen |
| BCE weight | 2.0 | Chosen |
| Target FPR | 5% | Section V |
