#!/usr/bin/env python3
"""
Consistent v6 run: all detectors and variants on one seed range, no model/metric changes.

Usage:
    python scripts/run_v6.py run --seeds 0 30 --out results/main_v6 --workers 10
    python scripts/run_v6.py main --out results/main_v6        # aggregate seeds 0-29 -> REPORT.md, metrics.json
    python scripts/run_v6.py confirm --out results/confirm_30_59
"""
from __future__ import annotations

import argparse, copy, dataclasses, functools, json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

FPR_GRID = np.linspace(0.0, 0.2, 401)
N10 = int(np.searchsorted(FPR_GRID, 0.1 + 1e-12))

ORDER = [
    "DLP rule", "Daily anomaly score", "Rule-based automaton", "Resource-state rule",
    "Isolation Forest", "GRU, behavior only",
    "Proposed: P + gate", "Proposed: P only",
    "LSTM: P + gate", "LSTM: P only",
    "LR: P + gate", "LR: P only",
    "Proposed user_counts: P + gate", "Proposed user_counts: P only",
]
NETWORK = [v for v in ORDER if v.startswith(("GRU", "Proposed", "LSTM", "LR"))]


def run_seed(seed: int, deterministic: bool = False):
    import torch
    torch.set_num_threads(1)
    if deterministic:
        from ied import determinism
        determinism.enable(True)
    from ied.simulate import generate_simulation, SimulationConfig
    from ied import detectors as D
    from ied.evaluate import evaluate_detector
    from run_diagnostics import curve_edr_vs_fpr

    sim = generate_simulation(SimulationConfig(y_norm_mode="all"), seed)
    pp = sim.config.profile_period
    tr, te = sim.train_users, sim.test_users
    kw = dict(train_users=tr, test_users=te, seed=seed, device="cpu", verbose=False)

    R = {}  # variant -> DetectorResult
    R["DLP rule"] = D.dlp_rule_detector(sim)
    R["Daily anomaly score"] = D.daily_anomaly_detector(sim)
    R["Rule-based automaton"] = D.rule_based_automaton_detector(sim)
    R["Resource-state rule"] = D.resource_state_rule_detector(sim, **kw)
    R["Isolation Forest"] = D.isolation_forest_detector(sim, **kw)
    R["GRU, behavior only"] = D.gru_behavior_only_detector(sim, **kw)

    def both(prefix, r):
        # detector scores are already P * gate; "P only" scores P itself (same trained network)
        R[f"{prefix}: P + gate"] = r
        R[f"{prefix}: P only"] = dataclasses.replace(r, scores=r.exfil_probs.copy())

    both("Proposed", D.proposed_system_detector(sim, **kw))
    both("LSTM", D.lstm_detector(sim, **kw))
    both("LR", D.logistic_regression_detector(sim, **kw))
    sim_uc = copy.copy(sim)
    sim_uc.user_resource_states = sim.user_resource_states_user_counts
    both("Proposed user_counts", D.proposed_system_detector(sim_uc, **kw))

    # gate-open rate (days >= profile period)
    normals = [u for u in range(sim.config.n_users) if u not in sim.insider_users]
    ins = [sim.resource_gate[u, sim.scenario_start_times[u]:sim.exfil_times[u] + 1]
           for u in sim.insider_users if u in sim.exfil_times]
    gate = dict(normal=float(sim.resource_gate[normals, pp:].mean()) * 100,
                insider=float(np.concatenate(ins).mean()) * 100)

    out = {}
    for name in ORDER:
        r = dataclasses.replace(R[name], name=name)   # name != "Proposed system": no early-warning build
        m = evaluate_detector(r, sim, te, 0.05, tr)
        d = m.detection
        curve = curve_edr_vs_fpr(r.scores, sim, te)
        e = dict(detection=d.detection_rate, edr_f7=d.early_detection_rate, fpr_f7=d.user_level_fpr,
                 lead_times=list(d.lead_time_distribution),
                 edr_fpr2=float(curve[np.searchsorted(FPR_GRID, 0.02 - 1e-12)]),
                 edr_fpr5=float(curve[np.searchsorted(FPR_GRID, 0.05 - 1e-12)]),
                 edr_fpr10=float(curve[np.searchsorted(FPR_GRID, 0.10 - 1e-12)]),
                 pauc10=float(np.trapezoid(curve[:N10], FPR_GRID[:N10]) / 0.1),
                 curve=curve.tolist())
        if name in NETWORK:
            e.update(stage_acc_threat=m.stage.daily_stage_accuracy_threat if m.stage else None,
                     time_mae=m.forecast.time_mae_overall if m.forecast else None,
                     roc_auc=m.forecast.roc_auc if m.forecast else None)
        out[name] = e
    return dict(seed=seed, gate=gate, variants=out)


def pm(x, d=1):
    x = np.asarray(x, dtype=float)
    return f"{x.mean():.{d}f} ± {x.std(ddof=1):.{d}f}"


def wil(d, alt="two-sided"):
    from scipy.stats import wilcoxon
    d = np.asarray(d)
    if np.all(d == 0):
        return 1.0
    return float(wilcoxon(d, alternative=alt).pvalue)


def wtl(d):
    return f"{int((d > 1e-9).sum())}/{int((np.abs(d) <= 1e-9).sum())}/{int((d < -1e-9).sum())}"


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.zeros(m); run = 0.0
    for i, k in enumerate(order):
        run = max(run, (m - i) * ps[k]); adj[k] = min(1.0, run)
    return adj.tolist()


def table(R):
    V = lambda n, k: np.array([r["variants"][n][k] for r in R])
    L = ["| Detector / variant | Detection, % | EDR at F7, % | eval FPR at F7, % | EDR@2%, % | EDR@5%, % | EDR@10%, % | pAUC-10, % | median lead, days |",
         "|---|---|---|---|---|---|---|---|---|"]
    for n in ORDER:
        lt = np.concatenate([r["variants"][n]["lead_times"] for r in R]) if any(r["variants"][n]["lead_times"] for r in R) else np.array([0.0])
        L.append(f"| {n} | {pm(V(n,'detection'))} | {pm(V(n,'edr_f7'))} | {pm(V(n,'fpr_f7'))} | {pm(V(n,'edr_fpr2'))} | "
                 f"{pm(V(n,'edr_fpr5'))} | {pm(V(n,'edr_fpr10'))} | {pm(V(n,'pauc10'))} | {np.median(lt):.1f} |")
    N = ["| Network variant | Stage accuracy, threat days, % | Time MAE, days | ROC AUC of P_u(t) |", "|---|---|---|---|"]
    for n in NETWORK:
        f = lambda k, d: pm(V(n, k), d) if all(r["variants"][n].get(k) is not None for r in R) else "–"
        N.append(f"| {n} | {f('stage_acc_threat', 1)} | {f('time_mae', 2)} | {f('roc_auc', 3)} |")
    return L, N


DEVIATIONS = [
    "**Stage 1 / log normalisation (AUDIT N1).** Events come from the simulator; `ied/cert.py` is an unfinished skeleton, not imported or tested. No server/proxy/endpoint log parsers.",
    "**Learning loop (N2).** No retraining on analyst feedback; the network is trained once per seed on the training half.",
    "**SIEM output and baits/traps (N5).** Not implemented; the tuple (15) is only written to `early_warnings_example.json`.",
    "**One role per user (D6).** Z is a function U→K, not a relation.",
    "**c(r) is drawn at random** from {0.2, 0.5, 0.8} with probabilities 0.6/0.3/0.1 (D7), not from a classification policy.",
    "**Five resource-state components (D8),** (c, deg, d, v, g), not four.",
    "**Transition function f ignores o (D5).** Q_u(t) = f(q̂_u(t−1)); the mask is applied at inference and does not affect P_u(t) or alerts.",
    "**Network input** is [o, z/5, y] (15 dims), not o and y only (D3).",
    "**Normalisation of y** (`y_norm_mode=\"all\"`) uses mean/std over (resource, profile-day) pairs of y_r(t) built from the events of **all** users (training and evaluation halves) on profile days (< 30). The statistics use no labels, but they include evaluation-half events. b₃ = 2.0 was not tuned; the gate-open rates are reported below.",
    "**Standard-deviation floors:** 0.5 for the behavioural profile s_{k,i} and 1e-6 for the y normalisation. The 30-day profile starts at day `n` for features and day 0 for y⁰_r.",
    "**Labels for P_u(t):** 1 on [t_e−H, t_e], 0 after t_e although the true stage stays q4; the output layer has a bias.",
    "**Rule-based automaton baseline** keeps its original user-level-count thresholds (it reads `user_resource_states_user_counts`).",
    "**Early-warning tuples** are built for alerts of the evaluation half only, after b₂ is calibrated; R′ is computed from the stored per-window graph. The v6 run does not regenerate them.",
    "**FPR is out of sample** (F7): measured on the evaluation half, so it differs from 5% for every detector.",
    "**`user_counts` representation** (user's own counts, fixed scaling) is not the per-resource state (4) of the paper; it is reported as exploratory (Part 1) and as the representation under test in the confirmatory run.",
]


def gate_table(R):
    return [f"Gate (14) open rate, % of user-days (days ≥ 30; mean ± std over seeds): normal users {pm([r['gate']['normal'] for r in R], 2)}; "
            f"insiders in [t_start, t_e] {pm([r['gate']['insider'] for r in R], 2)}."]


def cmd_main(out):
    R = json.load(open(out / "per_seed.json"))
    S = len(R)
    V = lambda n, k: np.array([r["variants"][n][k] for r in R])
    T, N = table(R)
    L = ["# Experiment report v6 (consistent run)\n",
         f"Seeds {R[0]['seed']}-{R[-1]['seed']} ({S}), 24 insiders per seed, 12 in the evaluation half. All numbers come from one run of the current code "
         "(`y_norm_mode=\"all\"`, `resource_state_mode=\"per_resource\"` unless stated; `user_counts` rows are exploratory). "
         "Threshold b₂ = 95% quantile of the per-user maximum score over training-half normals (F7); FPR is measured on the evaluation half. "
         "EDR@FPR = max early-detection rate over thresholds with evaluation FPR ≤ the level; pAUC-10 = normalised area under EDR vs FPR on [0, 10%], in %. "
         "`P + gate` = score P_u(t)·gate (14); `P only` = score P_u(t) of the same trained network. Mean ± std over seeds.\n",
         "## A. Detection and timeliness\n"] + T + ["", "Median lead time: median of pooled lead times of detected test insiders (F7 threshold) over all seeds.\n"]
    L += ["## B. Network variants: stage, time, probability\n"] + N + [
        "", "Stage accuracy, time MAE and ROC AUC depend only on the network output, so `P + gate` and `P only` of one network share them.\n",
        "## C. Gate open rate\n"] + gate_table(R) + ["", "## D. Paired Wilcoxon tests (two-sided, over seeds; difference = `Proposed: P + gate` − other)\n",
        "| Other | metric | mean diff | wins/ties/losses | p |", "|---|---|---|---|---|"]
    base = "Proposed: P + gate"
    for o in ORDER:
        if o == base:
            continue
        for k, lab in (("pauc10", "pAUC-10"), ("edr_fpr5", "EDR@5%")):
            d = V(base, k) - V(o, k)
            L.append(f"| {o} | {lab} | {d.mean():+.2f} | {wtl(d)} | {wil(d):.4f} |")
    L += ["", "### P + gate vs P only (two-sided)\n", "| Network | metric | mean diff (gate − P only) | wins/ties/losses | p |", "|---|---|---|---|---|"]
    for pre in ("Proposed", "LSTM", "LR", "Proposed user_counts"):
        for k, lab in (("pauc10", "pAUC-10"), ("edr_fpr5", "EDR@5%")):
            d = V(f"{pre}: P + gate", k) - V(f"{pre}: P only", k)
            L.append(f"| {pre} | {lab} | {d.mean():+.2f} | {wtl(d)} | {wil(d):.4f} |")
    L += ["", "## Remaining deviations from the paper\n"] + [f"{i}. {x}" for i, x in enumerate(DEVIATIONS, 1)]
    L += ["", "## Hyperparameters and code", "", "No model, feature, threshold, hyperparameter or metric code was changed for this run. Script: `scripts/run_v6.py`."]
    txt = "\n".join(L) + "\n"
    (out / "REPORT.md").write_text(txt)
    # metrics.json
    M = {n: {k: dict(mean=float(np.mean(V(n, k))), std=float(np.std(V(n, k), ddof=1)))
             for k in R[0]["variants"][n] if k not in ("lead_times", "curve") and R[0]["variants"][n][k] is not None} for n in ORDER}
    json.dump(dict(seeds=[r["seed"] for r in R], gate=dict(normal=pm([r['gate']['normal'] for r in R], 2),
              insider=pm([r['gate']['insider'] for r in R], 2)), variants=M), open(out / "metrics.json", "w"), indent=1)
    print(txt)


def cmd_confirm(out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R = json.load(open(out / "per_seed.json"))
    S = len(R)
    V = lambda n, k: np.array([r["variants"][n][k] for r in R])
    T, N = table(R)
    uc, pr = "Proposed user_counts: P + gate", "Proposed: P + gate"
    L = ["# Confirmatory test, seeds 30-59\n",
         f"Seeds {R[0]['seed']}-{R[-1]['seed']} ({S}); same code and variants as `results/main_v6/`. Metric: pAUC-10 (%), paired over seeds. "
         "Differences are first-named minus second-named.\n", "## Results by hypothesis\n"]
    # H1
    d = V(uc, "pauc10") - V(pr, "pauc10"); p = wil(d, "greater")
    L += [f"**H1 (primary): user_counts P + gate > per_resource P + gate** (one-sided Wilcoxon, α = 0.05): "
          f"**{'confirmed' if p < 0.05 else 'not confirmed'}**. Mean diff {d.mean():+.2f}, wins/ties/losses {wtl(d)}, p = {p:.4f}.\n"]
    # H2
    names = ["LR: P + gate", "LSTM: P + gate"]
    ds = [V(uc, "pauc10") - V(o, "pauc10") for o in names]
    ps = [wil(x) for x in ds]; adj = holm(ps)
    L += ["**H2 (secondary): user_counts P + gate vs LR / LSTM P + gate** (two-sided Wilcoxon, Holm over 2, α = 0.05):\n",
          "| Comparison | mean diff | W/T/L | raw p | Holm p | result |", "|---|---|---|---|---|---|"]
    for o, x, a, b in zip(names, ds, ps, adj):
        L.append(f"| user_counts vs {o} | {x.mean():+.2f} | {wtl(x)} | {a:.4f} | {b:.4f} | {'confirmed' if b < 0.05 else 'not confirmed'} |")
    # H3
    pres = ["Proposed", "LSTM", "LR", "Proposed user_counts"]
    ds = [V(f"{p_}: P + gate", "pauc10") - V(f"{p_}: P only", "pauc10") for p_ in pres]
    ps = [wil(x, "greater") for x in ds]; adj = holm(ps)
    L += ["", "**H3 (replication): P + gate > P only** (one-sided Wilcoxon, Holm over 4, α = 0.05):\n",
          "| Network | mean diff | W/T/L | raw p | Holm p | result |", "|---|---|---|---|---|---|"]
    for o, x, a, b in zip(pres, ds, ps, adj):
        L.append(f"| {o} | {x.mean():+.2f} | {wtl(x)} | {a:.4f} | {b:.4f} | {'confirmed' if b < 0.05 else 'not confirmed'} |")
    L += ["", "## All detectors and variants (descriptive)\n"] + T + ["", "## Network variants\n"] + N + [""] + gate_table(R)
    txt = "\n".join(L) + "\n"
    (out / "REPORT_CONFIRM.md").write_text(txt)
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for n in ("Proposed: P + gate", "Proposed: P only", "Proposed user_counts: P + gate", "Proposed user_counts: P only",
              "GRU, behavior only", "LR: P + gate", "LSTM: P + gate"):
        c = np.mean([r["variants"][n]["curve"] for r in R], axis=0)
        ax.plot(FPR_GRID * 100, c, label=n, ls="--" if n.endswith("P only") else "-", lw=1.6)
    ax.set_xlabel("User-level FPR on evaluation half, %"); ax.set_ylabel("Early detection rate, %")
    ax.set_xlim(0, 20); ax.axvline(10, color="grey", lw=0.5); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    ax.set_title(f"Early detection vs FPR (mean over {S} seeds, 30-59)")
    fig.tight_layout(); fig.savefig(out / "fig_edr_vs_fpr.png", dpi=150)
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "main", "confirm"])
    ap.add_argument("--seeds", type=int, nargs=2, default=[0, 30])
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--deterministic", action="store_true",
                    help="deterministic torch algorithms and fixed seeds (default off; existing results were made without it)")
    a = ap.parse_args()
    out = Path(a.out); out = out if out.is_absolute() else ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "run":
        with Pool(a.workers) as p:
            res = p.map(functools.partial(run_seed, deterministic=a.deterministic), range(*a.seeds), chunksize=1)
        json.dump(res, open(out / "per_seed.json", "w"))
    elif a.cmd == "main":
        cmd_main(out)
    else:
        cmd_confirm(out)
