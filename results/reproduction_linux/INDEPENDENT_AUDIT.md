# Independent audit of insider-early-detection (main, downloaded 2026-12-21)

Environment of the reproduction: Linux x86_64, Python 3.13, PyTorch 2.16.0 (CPU), scikit-learn 1.9.1.
Original runs: macOS arm64, Python 3.15, PyTorch 2.15.0.

## 1. Tests
`pytest -q`: 112 passed.

## 2. Reproduction of the confirmatory seeds 30-59 (`scripts/run_v6.py`, unchanged code)

| Variant | pAUC-10 reproduced | pAUC-10 in repo | EDR@5% reproduced | EDR@5% in repo |
|---|---|---|---|---|
| DLP rule | 0.0 | 0.0 | 0.0 | 0.0 |
| Resource-state rule | 7.0 | 7.0 | 6.9 | 6.9 |
| GRU, behavior only | 31.0 | 34.5 | 33.1 | 35.6 |
| Proposed (per-resource y): P + gate | 35.8 | 31.1 | 38.3 | 32.5 |
| Proposed (user counts y): P + gate | 39.0 | 39.1 | 41.9 | 41.9 |
| LSTM: P + gate | 43.1 | 39.3 | 45.3 | 42.8 |
| LR: P + gate | 39.2 | 39.3 | 41.4 | 41.9 |

Simulation, gate rates (30.9% / 85.6%), DLP and rule-based detectors reproduce exactly.
Logistic regression and the user-counts GRU reproduce within 0.5 points.
GRU behavior-only, the per-resource GRU and LSTM differ by 3.5-4.7 points: network training
is not deterministic across platforms / PyTorch versions.

Pre-registered hypotheses on the reproduction:
- H1 (user counts > per-resource): +3.3 pAUC-10, 17/13 wins/losses, one-sided p = 0.22. **Not reproduced** (repo: +7.9, p = 0.005).
- H2 (user counts vs LR / LSTM): -0.2 (p = 0.94) and -4.1 (p = 0.29). Not significant, as in the repo.
- H3 (predicate (14) improves every network): +2.7, +3.3, +4.7, +3.6; 25-29 wins, at most 1 loss; p < 1e-5. **Reproduced.**

## 3. Label leakage check (seed 1, single feature, day level, insider days before exfiltration vs normal days)
Largest single-feature ROC AUC: gate (14) 0.76, new resources 0.73, max c 0.72. No single
feature separates insiders almost perfectly.

## 4. Code vs paper (v6)
Matches: (1)-(3), (4) except v_r, (5)-(9), (10) with z_u(t) and user counts, (11) largest set,
(12), (13) with b3 = 2, (14), (15) built for alerts; 6-13 day scenarios, 5% bursts, 2% sanctioned
copying, benign permission changes, stratified split, calibration on the training half,
early = first alert in [t_start, t_e - 1], pAUC-10.

Differences to fix:
1. LSTM, logistic regression and Isolation Forest receive the per-resource y_u(t), not the user
   counts used by the proposed system; the paper says "the same inputs".
2. (4): v_r(t) is a number of archiving operations, not a volume.
3. The five behavioral features (off-hour events, new resources, copies, archives, external
   transfers) are not listed in the paper.
4. Insider events in all stages are drawn only from resources with c(r) >= 0.8 (98% of insider
   transfers, 67% of archives, 42% of copies hit confidential resources, against 10-18% for normal
   users). This design assumption explains the gate effect and is not stated in the paper.
5. Isolation Forest is scored with the gate (14); the paper does not say so.
