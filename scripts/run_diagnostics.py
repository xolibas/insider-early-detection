#!/usr/bin/env python3
"""
Diagnostic round: gate-open rates, EDR at fixed FPR levels, ROC AUC. No tuning; the variant list is fixed.

Usage:
    python scripts/run_diagnostics.py --seeds 30 --workers 10
Outputs: results/diagnostics/{per_seed.json, REPORT_DIAG.md, fig_edr_vs_fpr.png}
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

OUT = Path(__file__).parent.parent / "results" / "diagnostics"
FPR_GRID = np.linspace(0.0, 0.2, 401)          # user-level FPR grid for the curves
N10 = int(np.searchsorted(FPR_GRID, 0.1 + 1e-12))  # grid points with FPR <= 10%

# Fixed variant list. name -> (family, gate?)
VARIANTS = [
    "GRU, behavior only",
    "Proposed: P + gate",
    "Proposed: P only",
    "Proposed user_counts: P + gate",
    "Proposed user_counts: P only",
    "LR: P + gate",
    "LR: P only",
    "LSTM: P + gate",
    "LSTM: P only",
]
# variants that have a network/probability output P_u(t) -> ROC AUC
AUC_VARIANTS = {
    "GRU, behavior only": "GRU, behavior only",
    "Proposed (per_resource)": "Proposed: P only",
    "Proposed (user_counts)": "Proposed user_counts: P only",
    "LSTM": "LSTM: P only",
    "LR": "LR: P only",
}


def curve_edr_vs_fpr(scores, sim, users):
    """EDR(f) = max early-detection rate over thresholds with user-level FPR <= f (test half)."""
    pp = sim.config.profile_period
    ins = [u for u in users if u in sim.insider_users and u in sim.exfil_times]
    nor = [u for u in users if u not in sim.insider_users]
    # early alert <=> score > thr on some day in [t_start, t_e - 1]
    ins_max = np.array([scores[u, sim.scenario_start_times[u]:sim.exfil_times[u]].max()
                        if sim.exfil_times[u] > sim.scenario_start_times[u] else -np.inf for u in ins])
    nor_max = np.array([scores[u, pp:].max() for u in nor])
    thr = np.unique(np.concatenate([nor_max, ins_max[np.isfinite(ins_max)], [scores.max()]]))
    fpr = np.array([(nor_max > t).mean() for t in thr])
    edr = np.array([(ins_max > t).mean() for t in thr])
    out = np.zeros_like(FPR_GRID)
    for i, f in enumerate(FPR_GRID):
        ok = fpr <= f + 1e-12
        out[i] = edr[ok].max() * 100 if ok.any() else 0.0
    return out


def run_seed(seed: int):
    import torch
    torch.set_num_threads(1)
    from ied.simulate import generate_simulation, SimulationConfig
    from ied.detectors import (gru_behavior_only_detector, proposed_system_detector,
                               lstm_detector, logistic_regression_detector, gated)
    from ied.evaluate import calibrate_threshold, compute_detection_metrics
    from sklearn.metrics import roc_auc_score

    sim = generate_simulation(SimulationConfig(y_norm_mode="all"), seed)
    sim_before = generate_simulation(SimulationConfig(y_norm_mode="train"), seed)
    pp = sim.config.profile_period
    tr, te = sim.train_users, sim.test_users

    # ---- gate-open rate on normal / insider user-days (days >= profile period) ----
    def gate_rates(s):
        normals = [u for u in range(s.config.n_users) if u not in s.insider_users]
        g_n = s.resource_gate[normals, pp:]
        ins_days = [s.resource_gate[u, s.scenario_start_times[u]:s.exfil_times[u] + 1]
                    for u in s.insider_users if u in s.exfil_times]
        return dict(normal=float(g_n.mean()) * 100,
                    insider=float(np.concatenate(ins_days).mean()) * 100)
    gate = dict(before=gate_rates(sim_before), after=gate_rates(sim))

    # ---- detectors (each network trained once; gate / no gate are two scorings of the same P) ----
    kw = dict(train_users=tr, test_users=te, seed=seed, device="cpu", verbose=False)
    scores, probs = {}, {}

    r = gru_behavior_only_detector(sim, **kw)
    scores["GRU, behavior only"] = r.scores; probs["GRU, behavior only"] = r.exfil_probs

    r = proposed_system_detector(sim, **kw)
    scores["Proposed: P + gate"] = gated(sim, r.exfil_probs)
    scores["Proposed: P only"] = r.exfil_probs; probs["Proposed (per_resource)"] = r.exfil_probs

    sim_uc = copy.copy(sim)
    sim_uc.user_resource_states = sim.user_resource_states_user_counts
    r = proposed_system_detector(sim_uc, **kw)
    scores["Proposed user_counts: P + gate"] = gated(sim, r.exfil_probs)
    scores["Proposed user_counts: P only"] = r.exfil_probs; probs["Proposed (user_counts)"] = r.exfil_probs

    r = logistic_regression_detector(sim, **kw)
    scores["LR: P + gate"] = gated(sim, r.exfil_probs)
    scores["LR: P only"] = r.exfil_probs; probs["LR"] = r.exfil_probs

    r = lstm_detector(sim, **kw)
    scores["LSTM: P + gate"] = gated(sim, r.exfil_probs)
    scores["LSTM: P only"] = r.exfil_probs; probs["LSTM"] = r.exfil_probs

    # ---- metrics ----
    normal_cal = np.array([u for u in tr if u not in sim.insider_users])
    test_ins = [u for u in te if u in sim.insider_users]
    mask = np.zeros(sim.config.n_users, dtype=bool); mask[test_ins + [u for u in te if u not in sim.insider_users]] = True
    res = {}
    for name in VARIANTS:
        sc = scores[name]
        class _R: pass
        R = _R(); R.scores = sc
        thr = calibrate_threshold(sc, normal_cal, pp, 0.05)
        m = compute_detection_metrics(R, sim, te, thr, pp)
        curve = curve_edr_vs_fpr(sc, sim, te)
        res[name] = dict(
            edr_f7=m.early_detection_rate, fpr_f7=m.user_level_fpr, lead_times=m.lead_time_distribution,
            edr_fpr2=float(curve[np.searchsorted(FPR_GRID, 0.02 - 1e-12)]),
            edr_fpr5=float(curve[np.searchsorted(FPR_GRID, 0.05 - 1e-12)]),
            edr_fpr10=float(curve[np.searchsorted(FPR_GRID, 0.10 - 1e-12)]),
            pauc10=float(np.trapezoid(curve[:N10], FPR_GRID[:N10]) / 0.1),
            curve=curve.tolist(),
        )
    auc = {}
    for k, v in AUC_VARIANTS.items():
        p = probs[[kk for kk in probs if kk == k][0]]
        auc[k] = float(roc_auc_score(sim.exfil_labels[te][:, pp:].ravel(), p[te][:, pp:].ravel()))
    return dict(seed=seed, gate=gate, variants=res, auc=auc,
                n_test_insiders=len(test_ins))


def pm(x, d=1):
    x = np.asarray(x, dtype=float)
    return f"{x.mean():.{d}f} ± {x.std(ddof=1):.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--reuse", action="store_true", help="aggregate existing per_seed.json only")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "per_seed.json"
    if a.reuse:
        R = json.load(open(f))
    else:
        with Pool(a.workers) as p:
            R = p.map(run_seed, range(a.seeds), chunksize=1)
        json.dump(R, open(f, "w"))
    aggregate(R)


def aggregate(R):
    from scipy.stats import wilcoxon
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    S = len(R)
    L = []
    L.append("# Diagnostics round\n")
    L.append(f"Seeds 0-{S-1} ({S}); 12 test insiders per seed. pAUC-10 = normalised area under "
             "early-detection-rate vs user-level-FPR on [0, 10%], in % (100 = every insider detected early at FPR 0). "
             "EDR@FPR read from the curve as max EDR over thresholds with evaluation FPR ≤ the level. "
             "Early = first alert in [t_start, t_e) (strict `>` threshold, as in the main evaluation). "
             "All variants use the Q1 normalisation (all events) unless stated.\n")

    L.append("## 1. Gate (14) open rate, % of user-days (days ≥ 30; mean ± std over seeds)\n")
    L.append("| y normalisation | normal user-days | insider user-days in [t_start, t_e] |\n|---|---|---|")
    for lab, k in (("before (training-half statistics)", "before"), ("after (all events)", "after")):
        L.append(f"| {lab} | {pm([r['gate'][k]['normal'] for r in R], 2)} | {pm([r['gate'][k]['insider'] for r in R], 2)} |")
    L.append("")

    V = lambda n, key: np.array([r["variants"][n][key] for r in R])
    L.append("## 2. Detectors and variants (mean ± std over seeds)\n")
    L.append("| Detector / variant | EDR at F7 threshold, % | eval FPR at F7, % | EDR @ FPR 2%, % | @ 5%, % | @ 10%, % | pAUC-10, % | median lead time, days |")
    L.append("|---|---|---|---|---|---|---|---|")
    for n in VARIANTS:
        lt = np.concatenate([r["variants"][n]["lead_times"] for r in R]) if any(r["variants"][n]["lead_times"] for r in R) else np.array([0.0])
        L.append(f"| {n} | {pm(V(n,'edr_f7'))} | {pm(V(n,'fpr_f7'))} | {pm(V(n,'edr_fpr2'))} | {pm(V(n,'edr_fpr5'))} | "
                 f"{pm(V(n,'edr_fpr10'))} | {pm(V(n,'pauc10'))} | {np.median(lt):.1f} |")
    L.append("\nMedian lead time: median of the pooled lead times (detected test insiders, F7 threshold) over all seeds.\n")

    L.append("## 3. Paired Wilcoxon signed-rank tests over seeds (two-sided; difference = proposed − other)\n")
    L.append("| Proposed variant | vs | metric | mean diff | p |\n|---|---|---|---|---|")
    others = ["GRU, behavior only", "LR: P + gate", "LR: P only", "LSTM: P + gate", "LSTM: P only"]
    for pv in ("Proposed: P + gate", "Proposed: P only"):
        for o in others:
            for key, lab in (("pauc10", "pAUC-10"), ("edr_fpr5", "EDR @ 5% FPR")):
                d = V(pv, key) - V(o, key)
                try:
                    p = wilcoxon(d).pvalue
                except ValueError:
                    p = float("nan")
                L.append(f"| {pv} | {o} | {lab} | {d.mean():+.2f} | {p:.4f} |")
    L.append("")

    L.append("## 4. ROC AUC of P_u(t) (test half, days ≥ 30, label = exfiltration within H days)\n")
    L.append("| Model | ROC AUC |\n|---|---|")
    for k in R[0]["auc"]:
        L.append(f"| {k} | {pm([r['auc'][k] for r in R], 3)} |")
    L.append("")
    txt = "\n".join(L)
    (OUT / "REPORT_DIAG.md").write_text(txt)
    print(txt)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for n in ("Proposed: P + gate", "Proposed: P only", "GRU, behavior only",
              "LR: P + gate", "LR: P only", "LSTM: P + gate", "LSTM: P only"):
        c = np.mean([r["variants"][n]["curve"] for r in R], axis=0)
        ax.plot(FPR_GRID * 100, c, label=n, lw=2 if n.startswith("Proposed") else 1.2,
                ls="--" if n.endswith("P only") else "-")
    ax.set_xlabel("User-level FPR on evaluation half, %")
    ax.set_ylabel("Early detection rate, %")
    ax.set_xlim(0, 20); ax.axvline(10, color="grey", lw=0.5)
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    ax.set_title(f"Early detection vs FPR (mean over {S} seeds)")
    fig.tight_layout(); fig.savefig(OUT / "fig_edr_vs_fpr.png", dpi=150)


if __name__ == "__main__":
    main()
