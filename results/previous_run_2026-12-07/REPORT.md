# Experiment Report

Generated: 2026-12-07T03:38:09.897761
Seeds: 10 (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)

## Previous vs. Reproduced Values

| Metric | Previous | Reproduced |
|--------|----------|------------|
| DLP rule early detection | 5.8% | 0.0% |
| Daily anomaly early detection | 6.7% | 2.7% |
| Rule-based automaton early detection | 5.1% | 1.2% |
| GRU behavior only early detection | 35.0% | 40.9% |
| Proposed system early detection | 79.1% | 84.5% |
| Proposed system median lead time | 3.0 days | 2.0 days |
| Proposed system stage accuracy | 78.2% | 78.7% |
| Proposed system time MAE | 1.3 days | 1.68 days |

## A. Detection and Timeliness

Detection is counted only within [t_start, t_e] where t_start is the first day of the insider scenario.

| Detector | Detection (%) | Early Detection (%) | Median Lead (days) | FPR (%) | Pre-scenario Alerts (%) |
|----------|---------------|---------------------|-------------------|---------|-------------------------|
| DLP rule | 54.1 +/- 16.3 | 0.0 +/- 0.0 | 0.0 | 3.0 +/- 1.3 | 1.0 +/- 3.0 |
| Daily anomaly score | 8.1 +/- 9.6 | 2.7 +/- 4.3 | 0.0 | 5.3 +/- 0.1 | 1.6 +/- 3.3 |
| Rule-based automaton | 9.5 +/- 10.8 | 1.2 +/- 3.8 | 0.0 | 5.3 +/- 0.1 | 0.8 +/- 2.3 |
| GRU, behavior only | 42.7 +/- 15.3 | 40.9 +/- 15.3 | 3.0 | 5.3 +/- 0.1 | 2.2 +/- 3.4 |
| Proposed system | 84.5 +/- 11.7 | 84.5 +/- 11.7 | 2.0 | 5.3 +/- 0.1 | 2.2 +/- 3.4 |
| Proposed system, class-weighted | 67.3 +/- 18.1 | 65.4 +/- 18.0 | 2.0 | 5.3 +/- 0.1 | 1.4 +/- 2.9 |
| Resource-state rule | 6.9 +/- 5.8 | 6.9 +/- 5.8 | 5.0 | 4.9 +/- 0.5 | 0.9 +/- 2.7 |
| Isolation Forest | 2.9 +/- 4.5 | 2.1 +/- 4.3 | 1.0 | 5.3 +/- 0.1 | 3.4 +/- 6.2 |
| Logistic Regression | 78.7 +/- 8.1 | 71.3 +/- 9.9 | 2.0 | 5.3 +/- 0.1 | 0.8 +/- 2.5 |
| LSTM | 78.1 +/- 13.3 | 74.7 +/- 11.2 | 2.0 | 5.3 +/- 0.1 | 0.8 +/- 2.5 |

### Block A. Stronger Baselines

Block A baselines use the same inputs as the proposed system: observations, z-scores, and y_u(t).
All are calibrated to 5% user-level FPR.

## B. Stage Estimation

| Detector | Stage Acc. All (%) | Stage Acc. Threat (%) | Macro-F1 | Violations (%) |
|----------|-------------------|----------------------|----------|----------------|
| GRU, behavior only | 75.9 +/- 2.9 | 9.2 +/- 3.4 | 0.349 +/- 0.055 | 0.00 +/- 0.00 |
| Proposed system | 78.7 +/- 1.9 | 19.5 +/- 3.9 | 0.477 +/- 0.034 | 0.00 +/- 0.00 |
| Proposed system, class-weighted | 75.2 +/- 4.1 | 26.3 +/- 13.9 | 0.478 +/- 0.128 | 0.00 +/- 0.00 |

## C. Forecast Quality (Proposed System)

- **Time MAE**: 1.68 +/- 0.20 days
- **Brier Score**: 0.0571 +/- 0.0114
- **ECE (10 bins)**: 0.0624 +/- 0.0117
- **ROC AUC**: 0.944 +/- 0.024
- **PR AUC**: 0.834 +/- 0.062

## D. Ablations

### D14. Without resource states
See 'GRU, behavior only' in table above.

### D15. Without automaton mask in (11)
- Early Detection Rate: 84.5 +/- 11.7%
- Median Lead Time: 2.0 days
- Stage Accuracy: 78.8 +/- 2.0%

### D15b. Mask in training (ablation variant)
- Early Detection Rate: 83.6 +/- 12.9%
- Median Lead Time: 2.1 days
- Stage Accuracy: 78.3 +/- 2.3%

### D16. Without role profiles (global profile)
- Early Detection Rate: 74.7 +/- 11.3%
- Median Lead Time: 1.7 days
- Stage Accuracy: 78.6 +/- 2.0%

## E. Sensitivity Analysis

### Horizon H

| H (days) | Early Detection (%) | Median Lead (days) |
|----------|---------------------|-------------------|
| 1 | 80.6 +/- 13.1 | 1.8 |
| 3 | 84.5 +/- 11.7 | 2.0 |
| 5 | 82.9 +/- 12.7 | 2.5 |
| 7 | 76.9 +/- 9.5 | 2.0 |

### Window n

| n (days) | Early Detection (%) | Median Lead (days) |
|----------|---------------------|-------------------|
| 1 | 84.5 +/- 11.7 | 2.0 |
| 3 | 75.0 +/- 13.8 | 1.9 |
| 7 | 75.0 +/- 9.2 | 2.0 |

## F. Engineering

- **GRU Parameters**: 1686
- **Training Time**: 6.0 +/- 0.5 seconds per seed

## G. DLP Rule Detection Analysis

The DLP rule alerts when BOTH conditions are met:
1. `transfers > 0` - an external transfer event must occur
2. `max_conf >= 0.8` - the transferred resource must be highly confidential

Unlike behavioral detectors, DLP has no z-score condition - it fires purely on data content.
This means DLP cannot detect early (before exfiltration) since it only triggers ON the exfiltration day.

Missed exfiltrations occur when:
- The exfiltration involves medium-confidentiality resources (c(r) < 0.8)
- No external transfer event occurs (e.g., physical media exfiltration)

## H. Class-Weighted Variant

The 'Proposed system, class-weighted' variant was added after observing low recall on threat stages (q1-q3).
It uses inverse frequency class weights in the cross-entropy loss to address class imbalance,
where stage q0 (normal) dominates the training data.

Weights are computed as: `w_j = n_classes / (count_j * sum_k(1/count_k))`

## I. Block B: Robustness Analysis

Robustness tests vary data generation parameters to assess detector sensitivity.

### Signal Strength (s)

Resource-state signal strength s multiplies insider resource-state activity (copies, archives, perms).

| s | GRU, behavior only | Proposed system | Resource-state rule | Isolation Forest | Logistic Regression | LSTM |
|---|---|---|---|---|---|---|
| 1.0 | 40.9% | 84.5% | 6.9% | 2.1% | 71.3% | 74.7% |
| 0.5 | 13.5% | 59.6% | 1.8% | 1.2% | 48.4% | 53.8% |
| 0.25 | 5.9% | 37.6% | 3.1% | 1.7% | 21.7% | 35.1% |
| 0.0 | 8.0% | 10.3% | 3.1% | 0.8% | 3.4% | 8.9% |

### Other Variations

| Configuration | Proposed System | GRU behavior-only |
|---------------|-----------------|-------------------|
| noise=5% | 80.6% | 26.9% |
| noise=10% | 83.9% | 44.2% |
| stealth=0.5 | 79.6% | 25.4% |
| insiders=48 | 84.9% | 52.4% |

## J. Block C: Statistical Analysis

### Bootstrap 95% Confidence Intervals (Proposed System)

- **Early Detection Rate**: 84.5% [76.8%, 91.2%]
- **Median Lead Time**: 2.05 days [1.80, 2.30]
- **ROC AUC**: 0.944 [0.929, 0.958]
- **Time MAE**: 1.68 days [1.56, 1.80]

### Pairwise Comparisons (Proposed vs. Each Detector)

| Detector | Wins/Ties/Loses | Mean Diff | 95% CI | Wilcoxon p |
|----------|-----------------|-----------|--------|------------|
| DLP rule | 10/0/0 | +84.5% | [+76.8, +91.2] | 0.0020* |
| Daily anomaly score | 10/0/0 | +81.8% | [+74.7, +88.5] | 0.0020* |
| Rule-based automaton | 10/0/0 | +83.3% | [+75.6, +90.3] | 0.0020* |
| GRU, behavior only | 10/0/0 | +43.6% | [+33.7, +54.3] | 0.0020* |
| Proposed system, class-weighted | 8/2/0 | +19.1% | [+9.3, +29.1] | 0.0078* |
| Resource-state rule | 10/0/0 | +77.6% | [+69.6, +85.1] | 0.0020* |
| Isolation Forest | 10/0/0 | +82.4% | [+75.0, +89.2] | 0.0020* |
| Logistic Regression | 7/2/1 | +13.2% | [+4.3, +22.7] | 0.0312* |
| LSTM | 7/3/0 | +9.8% | [+4.5, +15.8] | 0.0156* |

*p < 0.05

## Environment

- **Python**: 3.15.2
- **PyTorch**: 2.15.0
- **NumPy**: 2.5.5
- **OS**: Darwin 27.2.0
- **CPU**: arm

## Deviations from the Paper

1. **One role per user**: The paper allows multiple roles via Z ⊆ U × K; this implementation assigns exactly one role per user.

2. **Transition function f(q, o)**: The transition function does not depend on observation o; it only depends on the current stage q. The paper notation f(q, o) suggests it could depend on o.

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
| b3 (resource deviation threshold) | 1.0 | Chosen |
| GRU hidden_size | 16 | Section V |
| Training epochs | 400 | Chosen |
| Learning rate | 0.02 | Chosen |
| Adam betas | (0.9, 0.999) | Standard |
| CE weight | 1.0 | Chosen |
| BCE weight | 2.0 | Chosen |
| Target FPR | 5% | Section V |
