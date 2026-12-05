#!/usr/bin/env python3
"""
Main experiment script for the IDAACS 2027 paper.

Runs 10 seeds (by default), evaluates all detectors, and generates:
- results/metrics.json
- results/REPORT.md
- results/table2.csv
- results/fig3.png

Usage:
    python scripts/run_experiment.py --seeds 10
    python scripts/run_experiment.py --seeds 3 --verbose  # Quick test
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Tuple

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

from ied.simulate import generate_simulation, SimulationConfig, compute_global_profile_observations
from ied.detectors import (
    run_all_detectors,
    run_robustness_detectors,
    proposed_system_detector,
    gru_behavior_only_detector
)
from ied.evaluate import evaluate_all_detectors, FullMetrics
from ied.model import ThreatAutomaton
import copy
from scipy import stats


# =============================================================================
# Configuration
# =============================================================================

DETECTOR_ORDER = [
    "DLP rule",
    "Daily anomaly score",
    "Rule-based automaton",
    "GRU, behavior only",
    "Proposed system",
]

# Stronger baselines (same inputs as the proposed system)
BLOCK_A_BASELINES = [
    "Resource-state rule",
    "Isolation Forest",
    "Logistic Regression",
    "LSTM",
]

# Full detector order
ALL_DETECTOR_ORDER = DETECTOR_ORDER + BLOCK_A_BASELINES

# Robustness detectors
ROBUSTNESS_DETECTORS = [
    "GRU, behavior only",
    "Proposed system",
    "Resource-state rule",
    "Isolation Forest",
    "Logistic Regression",
    "LSTM",
]


REMAINING_DEVIATIONS = [
    "**Stage 1 / log normalisation (AUDIT N1).** Events come from the simulator; `ied/cert.py` is an unfinished skeleton, not imported or tested. No server/proxy/endpoint log parsers.",
    "**Learning loop (N2).** No retraining on analyst feedback; the network is trained once per seed on the training half.",
    "**SIEM output and baits/traps (N5).** Not implemented; the tuple (15) is only written to `early_warnings_example.json`.",
    "**One role per user (D6).** Z is a function U→K, not a relation.",
    "**c(r) is drawn at random** from {0.2, 0.5, 0.8} with probabilities 0.6/0.3/0.1 (D7), not from a classification policy.",
    "**Five resource-state components (D8),** (c, deg, d, v, g), not four.",
    "**Transition function f ignores o (D5).** Q_u(t) = f(q̂_u(t−1)); the mask is applied at inference and does not affect P_u(t) or alerts.",
    "**Network input** is [o, z/5, y] (15 dims), not o and y only (D3).",
    "**Normalisation of y** uses mean/std over (resource, profile-day) pairs of y_r(t) built from the events of the training users only; applied to all events. This makes the scale of deg, d, v, g (which count all users in the evaluation) larger than in the statistics' source, so b₃ = 2.0 is crossed often by normal users (see gate-open rate in the report); b₃ was not tuned.",
    "**Standard-deviation floors:** 0.5 for the behavioural profile s_{k,i} and 1e-6 for the y normalisation. The 30-day profile starts at day `n` for features and day 0 for y⁰_r.",
    "**Labels for P_u(t):** 1 on [t_e−H, t_e], 0 after t_e although the true stage stays q4; the output layer has a bias.",
    "**Rule-based automaton baseline** keeps its original user-level-count thresholds (it reads `user_resource_states_user_counts`), unchanged by F2.",
    "**Early-warning tuples** are built for alerts of the evaluation half only, after b₂ is calibrated; R′ is computed from the stored per-window graph.",
    "**FPR is out of sample** (F7): measured on the evaluation half, so it differs from 5% for every detector.",
]


# =============================================================================
# Experiment runner
# =============================================================================

def run_single_seed(
    seed: int,
    config: SimulationConfig | None = None,
    device: str = "cpu",
    verbose: bool = False
) -> Dict[str, Any]:
    """
    Run experiment for a single seed.

    Args:
        seed: Random seed
        config: Simulation configuration
        device: PyTorch device
        verbose: Show progress

    Returns:
        Dict with all results for this seed
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"Running seed {seed}")
        print(f"{'='*60}")

    if verbose:
        print("Generating simulation data...")
    start_time = time.time()
    sim = generate_simulation(config, seed)
    gen_time = time.time() - start_time

    if verbose:
        print(f"  Generated {len(sim.events)} events in {gen_time:.1f}s")
        print(f"  Users: {sim.config.n_users}, Insiders: {len(sim.insider_users)}")
        print(f"  Resources: {sim.config.n_resources}")

    # Stratified 50/50 split (12 insiders in each half), drawn in generate_simulation
    train_users = sim.train_users
    test_users = sim.test_users

    if verbose:
        print("Running detectors...")
    detector_results = run_all_detectors(
        sim=sim,
        train_users=train_users,
        test_users=test_users,
        seed=seed,
        device=device,
        verbose=verbose
    )

    if verbose:
        print("Evaluating detectors...")
    metrics = evaluate_all_detectors(
        detector_results, sim, test_users, target_fpr=0.05, calibration_users=train_users
    )

    early_warnings = [early_warning_to_dict(w, sim) for w in
                      (detector_results["Proposed system"].early_warnings or [])]

    ablation_results = run_ablations(
        sim, train_users, test_users, seed, device, verbose
    )

    sensitivity_results = run_sensitivity(
        sim, train_users, test_users, seed, device, verbose
    )

    engineering = {
        "generation_time": gen_time,
        "n_events": len(sim.events),
    }

    for name, result in detector_results.items():
        if result.n_parameters is not None:
            engineering[f"{name}_parameters"] = result.n_parameters
        if result.training_time is not None:
            engineering[f"{name}_training_time"] = result.training_time
        if result.inference_time is not None:
            engineering[f"{name}_inference_time"] = result.inference_time
        if result.training_loss is not None:
            engineering[f"{name}_final_loss"] = result.training_loss

    return {
        "seed": seed,
        "metrics": {name: m.to_dict() for name, m in metrics.items()},
        "ablations": ablation_results,
        "sensitivity": sensitivity_results,
        "engineering": engineering,
        "n_test_insiders": int(len(set(test_users.tolist()) & sim.insider_users)),
        "n_train_insiders": int(len(set(train_users.tolist()) & sim.insider_users)),
        "_early_warnings": early_warnings,   # removed before saving (seed 0 example only)
        "_scenarios": {
            int(u): {"t_start": int(sim.scenario_start_times[u]), "t_e": int(sim.exfil_times[u])}
            for u in sim.insider_users if u in sim.exfil_times
        },
        "_test_users": [int(u) for u in test_users],
    }


def early_warning_to_dict(w, sim) -> Dict[str, Any]:
    """JSON form of the early-warning tuple (15)."""
    from ied.model import ThreatAutomaton
    return {
        "user": int(w.user_id),
        "day": int(w.time),
        "stage": int(w.estimated_stage),
        "stage_name": ThreatAutomaton.STAGE_NAMES[int(w.estimated_stage)],
        "P": float(w.exfil_probability),
        "t_hat_days": float(w.expected_time),
        "resources_at_risk": sorted(int(r) for r in w.resources_at_risk),
        "resources_at_risk_confidentiality": {
            int(r): float(sim.resources[r].confidentiality) for r in sorted(w.resources_at_risk)
        },
        "triggered_indicators": sorted(int(i) + 1 for i in w.triggered_indicators),  # i = 1..m
    }


def make_early_warnings_example(seed0: Dict[str, Any], n_users: int = 3) -> Dict[str, Any]:
    """Tuples of the first `n_users` detected test insiders of seed 0 (all alerts in [t_start, t_e])."""
    scen = seed0["_scenarios"]
    test = set(seed0["_test_users"])
    out = []
    for u in sorted(int(k) for k in scen):
        if u not in test:
            continue
        sc = scen[u] if u in scen else scen[str(u)]
        ws = [w for w in seed0["_early_warnings"]
              if w["user"] == u and sc["t_start"] <= w["day"] <= sc["t_e"]]
        if not ws:
            continue
        ws.sort(key=lambda w: w["day"])
        out.append({
            "user": u, "t_start": sc["t_start"], "t_e": sc["t_e"],
            "first_alert_day": ws[0]["day"], "lead_time_days": sc["t_e"] - ws[0]["day"],
            "early_warnings": ws,
        })
        if len(out) == n_users:
            break
    return {
        "description": ("Early-warning tuples I_u(t) = <q_hat, P, t_hat, R', X_u> (formula 15) of the "
                        "proposed system, seed 0: the first 3 detected test insiders (by user id), "
                        "all alerts between t_start and t_e. Indicators are numbered 1..5 = "
                        "[off-hour logons, new resources, copies, archives, transfers]."),
        "seed": 0,
        "insiders": out,
    }


def run_ablations(
    sim, train_users, test_users, seed, device, verbose
) -> Dict[str, Any]:
    """Run ablation studies (Section D)."""
    results = {}

    # Without resource states = GRU behavior only, already computed
    if verbose:
        print("Running ablation: without automaton mask...")

    result_no_mask = proposed_system_detector(
        sim, train_users, test_users, seed,
        apply_mask_inference=False,
        device=device, verbose=False
    )
    metrics_no_mask = evaluate_all_detectors(
        {"Proposed (no mask)": result_no_mask}, sim, test_users, 0.05
    )["Proposed (no mask)"]

    results["without_mask"] = {
        "early_detection_rate": metrics_no_mask.detection.early_detection_rate,
        "lead_time_median": metrics_no_mask.detection.lead_time_median,
        "stage_accuracy": metrics_no_mask.stage.daily_stage_accuracy if metrics_no_mask.stage else 0,
        "automaton_violation_rate": metrics_no_mask.stage.automaton_violation_rate if metrics_no_mask.stage else 0,
    }

    # D15b: Mask in training (ablation variant b)
    if verbose:
        print("Running ablation: mask in training...")

    result_mask_train = proposed_system_detector(
        sim, train_users, test_users, seed,
        apply_mask_inference=True,
        apply_mask_training=True,
        device=device, verbose=False
    )
    metrics_mask_train = evaluate_all_detectors(
        {"Proposed (mask train)": result_mask_train}, sim, test_users, 0.05
    )["Proposed (mask train)"]

    results["mask_in_training"] = {
        "early_detection_rate": metrics_mask_train.detection.early_detection_rate,
        "lead_time_median": metrics_mask_train.detection.lead_time_median,
        "stage_accuracy": metrics_mask_train.stage.daily_stage_accuracy if metrics_mask_train.stage else 0,
    }

    # Without role profiles (global profile)
    if verbose:
        print("Running ablation: global profile (D16)...")

    global_obs, global_z = compute_global_profile_observations(sim)

    sim_global = copy.copy(sim)
    sim_global.observations = global_obs
    sim_global.z_scores = global_z

    result_global = proposed_system_detector(
        sim_global, train_users, test_users, seed,
        apply_mask_inference=True,
        device=device, verbose=False
    )
    metrics_global = evaluate_all_detectors(
        {"Proposed (global)": result_global}, sim_global, test_users, 0.05
    )["Proposed (global)"]

    results["without_role_profiles"] = {
        "early_detection_rate": metrics_global.detection.early_detection_rate,
        "lead_time_median": metrics_global.detection.lead_time_median,
        "stage_accuracy": metrics_global.stage.daily_stage_accuracy if metrics_global.stage else 0,
    }

    # User-level counts instead of per-resource y_u(t)
    if verbose:
        print("Running ablation: user_counts...")

    sim_uc = copy.copy(sim)
    sim_uc.user_resource_states = sim.user_resource_states_user_counts

    result_uc = proposed_system_detector(
        sim_uc, train_users, test_users, seed,
        apply_mask_inference=True,
        device=device, verbose=False
    )
    metrics_uc = evaluate_all_detectors(
        {"Proposed (user_counts)": result_uc}, sim_uc, test_users, 0.05
    )["Proposed (user_counts)"]

    results["user_counts"] = {
        "early_detection_rate": metrics_uc.detection.early_detection_rate,
        "lead_time_median": metrics_uc.detection.lead_time_median,
        "stage_accuracy": metrics_uc.stage.daily_stage_accuracy if metrics_uc.stage else 0,
    }

    return results


def run_sensitivity(
    sim, train_users, test_users, seed, device, verbose
) -> Dict[str, Any]:
    """Run sensitivity analysis (Section E)."""
    results = {
        "horizon_H": {},
        "window_n": {}
    }

    # E17: Horizon H in {1, 3, 5, 7}
    if verbose:
        print("Running sensitivity: horizon H...")

    for H in [1, 3, 5, 7]:
        # Modify simulation config for different H
        sim_h = copy.copy(sim)
        sim_h.config = copy.copy(sim.config)
        sim_h.config.horizon_H = H

        n_users, n_days = sim.true_stages.shape
        exfil_labels = np.zeros((n_users, n_days), dtype=np.float32)
        for user_id in sim.insider_users:
            if user_id in sim.exfil_times:
                t_e = sim.exfil_times[user_id]
                start = max(0, t_e - H)
                exfil_labels[user_id, start:t_e + 1] = 1.0
        sim_h.exfil_labels = exfil_labels

        result_h = proposed_system_detector(
            sim_h, train_users, test_users, seed,
            device=device, verbose=False
        )
        metrics_h = evaluate_all_detectors(
            {"Proposed": result_h}, sim_h, test_users, 0.05
        )["Proposed"]

        results["horizon_H"][f"H={H}"] = {
            "early_detection_rate": metrics_h.detection.early_detection_rate,
            "lead_time_median": metrics_h.detection.lead_time_median,
        }

    # E18: Window n in {1, 3, 7}
    if verbose:
        print("Running sensitivity: window n...")

    for n in [1, 3, 7]:
        # Need to regenerate simulation with different window_length
        config_n = SimulationConfig(window_length=n)
        sim_n = generate_simulation(config_n, seed)

        # Use same train/test split
        result_n = proposed_system_detector(
            sim_n, train_users, test_users, seed,
            device=device, verbose=False
        )
        metrics_n = evaluate_all_detectors(
            {"Proposed": result_n}, sim_n, test_users, 0.05
        )["Proposed"]

        results["window_n"][f"n={n}"] = {
            "early_detection_rate": metrics_n.detection.early_detection_rate,
            "lead_time_median": metrics_n.detection.lead_time_median,
        }

    return results


# =============================================================================
# Robustness configurations
# =============================================================================

def run_robustness_seed(
    seed: int,
    config: SimulationConfig,
    device: str = "cpu",
    verbose: bool = False
) -> Dict[str, Any]:
    """
    Run robustness experiment for a single seed with a specific configuration.

    Only runs the 6 robustness detectors (no ablations, no sensitivity).

    Args:
        seed: Random seed
        config: Simulation configuration with robustness parameters
        device: PyTorch device
        verbose: Show progress

    Returns:
        Dict with detector results for this seed
    """
    sim = generate_simulation(config, seed)

    train_users = sim.train_users
    test_users = sim.test_users

    detector_results = run_robustness_detectors(
        sim=sim,
        train_users=train_users,
        test_users=test_users,
        seed=seed,
        device=device,
        verbose=verbose
    )

    metrics = evaluate_all_detectors(
        detector_results, sim, test_users, target_fpr=0.05, calibration_users=train_users
    )

    return {
        "seed": seed,
        "metrics": {name: m.to_dict() for name, m in metrics.items()},
    }


def run_robustness_configuration(
    config_name: str,
    config: SimulationConfig,
    n_seeds: int,
    device: str = "cpu",
    verbose: bool = False,
    output_dir: Path | None = None
) -> List[Dict]:
    """
    Run all seeds for a single robustness configuration.

    Args:
        config_name: Name of the configuration
        config: SimulationConfig with robustness parameters
        n_seeds: Number of seeds to run
        device: PyTorch device
        verbose: Show progress
        output_dir: If provided, save intermediate results

    Returns:
        List of results for each seed
    """
    results = []

    for seed in range(n_seeds):
        if verbose:
            print(f"  {config_name}: seed {seed}...")

        result = run_robustness_seed(seed, config, device, verbose=False)
        results.append(result)

        if output_dir is not None:
            intermediate_path = output_dir / f"robustness_{config_name.replace(' ', '_')}.json"
            with open(intermediate_path, "w") as f:
                json.dump(results, f, indent=2, default=float)

    return results


def get_robustness_configurations() -> Dict[str, SimulationConfig]:
    """
    Get all robustness configurations.

    Returns:
        Dict mapping configuration name -> SimulationConfig
    """
    configs = {}

    # Baseline configuration (s=1.0, noise=2%, stealth=1.0, 24 insiders)
    # This equals the main experiment - will be reused

    # 1. Resource signal strength s in {0.5, 0.25, 0.0} (s=1.0 is baseline)
    for s in [0.5, 0.25, 0.0]:
        configs[f"signal_s={s}"] = SimulationConfig(resource_signal_strength=s)

    # 2. Benign resource noise in {5%, 10%} (2% is baseline)
    for noise in [0.05, 0.10]:
        configs[f"noise={int(noise*100)}%"] = SimulationConfig(benign_resource_noise=noise)

    # 3. Stealthy insiders: behavioral_deviation_scale=0.5 (1.0 is baseline)
    configs["stealth=0.5"] = SimulationConfig(behavioral_deviation_scale=0.5)

    # 4. More insiders: 48 instead of 24
    configs["insiders=48"] = SimulationConfig(n_insiders=48)

    return configs


# =============================================================================
# Statistics
# =============================================================================

def compute_bootstrap_ci(
    values: List[float],
    n_bootstrap: int = 10000,
    confidence: float = 0.95,
    seed: int = 42
) -> Tuple[float, float, float]:
    """
    Compute bootstrap confidence interval.

    Args:
        values: List of values (one per seed)
        n_bootstrap: Number of bootstrap resamples
        confidence: Confidence level (e.g., 0.95 for 95%)
        seed: Random seed

    Returns:
        (mean, ci_lower, ci_upper)
    """
    if not values:
        return (0.0, 0.0, 0.0)

    rng = np.random.default_rng(seed)
    values = np.array(values)
    n = len(values)

    bootstrap_means = []
    for _ in range(n_bootstrap):
        resample = rng.choice(values, size=n, replace=True)
        bootstrap_means.append(np.mean(resample))

    bootstrap_means = np.array(bootstrap_means)

    # Confidence interval
    alpha = 1 - confidence
    ci_lower = np.percentile(bootstrap_means, alpha / 2 * 100)
    ci_upper = np.percentile(bootstrap_means, (1 - alpha / 2) * 100)

    return (float(np.mean(values)), float(ci_lower), float(ci_upper))


def compute_pairwise_statistics(
    proposed_values: List[float],
    other_values: List[float],
    n_bootstrap: int = 10000,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Compute pairwise statistics between proposed system and another detector.

    Args:
        proposed_values: List of values for proposed system (one per seed)
        other_values: List of values for the other detector (one per seed)
        n_bootstrap: Number of bootstrap resamples
        seed: Random seed

    Returns:
        Dict with wins/ties/loses, mean difference, 95% CI, Wilcoxon p-value
    """
    if not proposed_values or not other_values:
        return {
            "wins": 0, "ties": 0, "loses": 0,
            "mean_diff": 0.0, "ci_lower": 0.0, "ci_upper": 0.0,
            "wilcoxon_p": 1.0
        }

    proposed = np.array(proposed_values)
    other = np.array(other_values)
    diffs = proposed - other

    wins = int(np.sum(diffs > 0))
    ties = int(np.sum(diffs == 0))
    loses = int(np.sum(diffs < 0))

    rng = np.random.default_rng(seed)
    n = len(diffs)
    bootstrap_means = []
    for _ in range(n_bootstrap):
        resample = rng.choice(diffs, size=n, replace=True)
        bootstrap_means.append(np.mean(resample))

    bootstrap_means = np.array(bootstrap_means)
    ci_lower = float(np.percentile(bootstrap_means, 2.5))
    ci_upper = float(np.percentile(bootstrap_means, 97.5))

    try:
        # Only run if there are non-zero differences
        non_zero_diffs = diffs[diffs != 0]
        if len(non_zero_diffs) > 0:
            _, wilcoxon_p = stats.wilcoxon(non_zero_diffs)
            wilcoxon_p = float(wilcoxon_p)
        else:
            wilcoxon_p = 1.0
    except Exception:
        wilcoxon_p = 1.0

    return {
        "wins": wins,
        "ties": ties,
        "loses": loses,
        "mean_diff": float(np.mean(diffs)),
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "wilcoxon_p": wilcoxon_p
    }


def compute_all_statistics(
    all_results: List[Dict],
    aggregated: Dict
) -> Dict[str, Any]:
    """
    Compute bootstrap CIs and pairwise comparisons.

    Args:
        all_results: List of per-seed results
        aggregated: Aggregated results

    Returns:
        Dict with pairwise comparisons and bootstrap CIs
    """
    statistics = {
        "pairwise_comparisons": {},
        "bootstrap_ci": {}
    }

    proposed_values = []
    for result in all_results:
        if "Proposed system" in result["metrics"]:
            proposed_values.append(
                result["metrics"]["Proposed system"]["detection"]["early_detection_rate"]
            )

    for detector in ALL_DETECTOR_ORDER:
        if detector == "Proposed system":
            continue

        other_values = []
        for result in all_results:
            if detector in result["metrics"]:
                other_values.append(
                    result["metrics"][detector]["detection"]["early_detection_rate"]
                )

        if other_values:
            statistics["pairwise_comparisons"][detector] = compute_pairwise_statistics(
                proposed_values, other_values
            )

    if "Proposed system" in aggregated["detectors"]:
        # Early detection rate
        ed_values = [r["metrics"]["Proposed system"]["detection"]["early_detection_rate"]
                     for r in all_results if "Proposed system" in r["metrics"]]
        statistics["bootstrap_ci"]["early_detection_rate"] = compute_bootstrap_ci(ed_values)

        # Lead time median (per-seed medians)
        lt_values = [r["metrics"]["Proposed system"]["detection"]["lead_time_median"]
                     for r in all_results if "Proposed system" in r["metrics"]]
        statistics["bootstrap_ci"]["lead_time_median"] = compute_bootstrap_ci(lt_values)

        auc_values = []
        for r in all_results:
            if "Proposed system" in r["metrics"]:
                forecast = r["metrics"]["Proposed system"].get("forecast")
                if forecast:
                    auc_values.append(forecast["roc_auc"])
        if auc_values:
            statistics["bootstrap_ci"]["roc_auc"] = compute_bootstrap_ci(auc_values)

        mae_values = []
        for r in all_results:
            if "Proposed system" in r["metrics"]:
                forecast = r["metrics"]["Proposed system"].get("forecast")
                if forecast:
                    mae_values.append(forecast["time_mae_overall"])
        if mae_values:
            statistics["bootstrap_ci"]["time_mae"] = compute_bootstrap_ci(mae_values)

    return statistics


def aggregate_results(all_results: List[Dict]) -> Dict[str, Any]:
    """Aggregate results across seeds."""
    n_seeds = len(all_results)

    aggregated = {
        "n_seeds": n_seeds,
        "seeds": [r["seed"] for r in all_results],
        "detectors": {},
        "ablations": {},
        "sensitivity": {},
        "engineering": {}
    }

    for name in ALL_DETECTOR_ORDER:
        det_metrics = {
            "detection_rate": [],
            "early_detection_rate": [],
            "lead_time_median": [],
            "lead_time_mean": [],
            "user_level_fpr": [],
            "user_level_precision": [],
            "alerts_per_normal_30d": [],
            "all_lead_times": [],
            "pre_scenario_alert_rate": [],
        }

        stage_metrics = {
            "daily_stage_accuracy": [],
            "daily_stage_accuracy_threat": [],
            "macro_f1": [],
            "automaton_violation_rate": [],
            "confusion_matrix": None,
        }

        forecast_metrics = {
            "time_mae_overall": [],
            "brier_score": [],
            "ece": [],
            "roc_auc": [],
            "pr_auc": [],
        }

        for result in all_results:
            if name not in result["metrics"]:
                continue

            m = result["metrics"][name]
            d = m["detection"]

            det_metrics["detection_rate"].append(d["detection_rate"])
            det_metrics["early_detection_rate"].append(d["early_detection_rate"])
            det_metrics["lead_time_median"].append(d["lead_time_median"])
            det_metrics["lead_time_mean"].append(d["lead_time_mean"])
            det_metrics["user_level_fpr"].append(d["user_level_fpr"])
            det_metrics["user_level_precision"].append(d["user_level_precision"])
            det_metrics["alerts_per_normal_30d"].append(d["alerts_per_normal_user_30d"])
            det_metrics["all_lead_times"].extend(d["lead_time_distribution"])
            det_metrics["pre_scenario_alert_rate"].append(d.get("pre_scenario_alert_rate", 0))

            if "stage" in m and m["stage"] is not None:
                s = m["stage"]
                stage_metrics["daily_stage_accuracy"].append(s["daily_stage_accuracy"])
                stage_metrics["daily_stage_accuracy_threat"].append(s.get("daily_stage_accuracy_threat", 0))
                stage_metrics["macro_f1"].append(s["macro_f1"])
                stage_metrics["automaton_violation_rate"].append(s["automaton_violation_rate"])

                cm = np.array(s["confusion_matrix"])
                if stage_metrics["confusion_matrix"] is None:
                    stage_metrics["confusion_matrix"] = cm
                else:
                    stage_metrics["confusion_matrix"] += cm

            if "forecast" in m and m["forecast"] is not None:
                f = m["forecast"]
                forecast_metrics["time_mae_overall"].append(f["time_mae_overall"])
                forecast_metrics["brier_score"].append(f["brier_score"])
                forecast_metrics["ece"].append(f["expected_calibration_error"])
                forecast_metrics["roc_auc"].append(f["roc_auc"])
                forecast_metrics["pr_auc"].append(f["pr_auc"])

        def mean_std(lst):
            if not lst:
                return {"mean": 0, "std": 0}
            return {"mean": float(np.mean(lst)), "std": float(np.std(lst))}

        aggregated["detectors"][name] = {
            "detection_rate": mean_std(det_metrics["detection_rate"]),
            "early_detection_rate": mean_std(det_metrics["early_detection_rate"]),
            "lead_time_median": float(np.median(det_metrics["all_lead_times"])) if det_metrics["all_lead_times"] else 0,
            "lead_time_mean": mean_std(det_metrics["lead_time_mean"]),
            "lead_time_iqr": (
                float(np.percentile(det_metrics["all_lead_times"], 25)) if det_metrics["all_lead_times"] else 0,
                float(np.percentile(det_metrics["all_lead_times"], 75)) if det_metrics["all_lead_times"] else 0
            ),
            "user_level_fpr": mean_std(det_metrics["user_level_fpr"]),
            "user_level_precision": mean_std(det_metrics["user_level_precision"]),
            "alerts_per_normal_30d": mean_std(det_metrics["alerts_per_normal_30d"]),
            "pre_scenario_alert_rate": mean_std(det_metrics["pre_scenario_alert_rate"]),
        }

        if stage_metrics["daily_stage_accuracy"]:
            aggregated["detectors"][name]["stage"] = {
                "daily_stage_accuracy": mean_std(stage_metrics["daily_stage_accuracy"]),
                "daily_stage_accuracy_threat": mean_std(stage_metrics["daily_stage_accuracy_threat"]),
                "macro_f1": mean_std(stage_metrics["macro_f1"]),
                "automaton_violation_rate": mean_std(stage_metrics["automaton_violation_rate"]),
                "confusion_matrix": stage_metrics["confusion_matrix"].tolist() if stage_metrics["confusion_matrix"] is not None else None
            }

        if forecast_metrics["time_mae_overall"]:
            aggregated["detectors"][name]["forecast"] = {
                "time_mae_overall": mean_std(forecast_metrics["time_mae_overall"]),
                "brier_score": mean_std(forecast_metrics["brier_score"]),
                "ece": mean_std(forecast_metrics["ece"]),
                "roc_auc": mean_std(forecast_metrics["roc_auc"]),
                "pr_auc": mean_std(forecast_metrics["pr_auc"]),
            }

    ablation_keys = ["without_mask", "mask_in_training", "without_role_profiles", "user_counts"]
    for key in ablation_keys:
        values = {
            "early_detection_rate": [],
            "lead_time_median": [],
            "stage_accuracy": [],
        }
        for result in all_results:
            if key in result["ablations"] and isinstance(result["ablations"][key], dict):
                a = result["ablations"][key]
                values["early_detection_rate"].append(a.get("early_detection_rate", 0))
                values["lead_time_median"].append(a.get("lead_time_median", 0))
                values["stage_accuracy"].append(a.get("stage_accuracy", 0))

        aggregated["ablations"][key] = {
            "early_detection_rate": mean_std(values["early_detection_rate"]),
            "lead_time_median": float(np.mean(values["lead_time_median"])) if values["lead_time_median"] else 0,
            "stage_accuracy": mean_std(values["stage_accuracy"]),
        }

    sensitivity_h = {}
    for H in ["H=1", "H=3", "H=5", "H=7"]:
        values = {"early_detection_rate": [], "lead_time_median": []}
        for result in all_results:
            if "sensitivity" in result and "horizon_H" in result["sensitivity"]:
                if H in result["sensitivity"]["horizon_H"]:
                    h_data = result["sensitivity"]["horizon_H"][H]
                    values["early_detection_rate"].append(h_data.get("early_detection_rate", 0))
                    values["lead_time_median"].append(h_data.get("lead_time_median", 0))

        if values["early_detection_rate"]:
            sensitivity_h[H] = {
                "early_detection_rate": mean_std(values["early_detection_rate"]),
                "lead_time_median": float(np.mean(values["lead_time_median"])),
            }

    aggregated["sensitivity"]["horizon_H"] = sensitivity_h

    sensitivity_n = {}
    for n in ["n=1", "n=3", "n=7"]:
        values = {"early_detection_rate": [], "lead_time_median": []}
        for result in all_results:
            if "sensitivity" in result and "window_n" in result["sensitivity"]:
                if n in result["sensitivity"]["window_n"]:
                    n_data = result["sensitivity"]["window_n"][n]
                    values["early_detection_rate"].append(n_data.get("early_detection_rate", 0))
                    values["lead_time_median"].append(n_data.get("lead_time_median", 0))

        if values["early_detection_rate"]:
            sensitivity_n[n] = {
                "early_detection_rate": mean_std(values["early_detection_rate"]),
                "lead_time_median": float(np.mean(values["lead_time_median"])),
            }

    aggregated["sensitivity"]["window_n"] = sensitivity_n

    # Engineering metrics
    eng_keys = ["generation_time", "Proposed system_training_time", "Proposed system_parameters"]
    for key in eng_keys:
        values = [r["engineering"].get(key, 0) for r in all_results if key in r["engineering"]]
        if values:
            aggregated["engineering"][key] = mean_std(values)

    return aggregated


# =============================================================================
# Output generation
# =============================================================================

def generate_table2_csv(aggregated: Dict, output_path: Path):
    """Generate Table II as CSV."""
    rows = []
    rows.append("Detector,Median lead time (days),User-level FPR (%)")

    for name in DETECTOR_ORDER:
        if name not in aggregated["detectors"]:
            continue
        d = aggregated["detectors"][name]
        lead = d["lead_time_median"]
        fpr_mean = d["user_level_fpr"]["mean"]
        fpr_std = d["user_level_fpr"]["std"]
        rows.append(f"{name},{lead:.1f},{fpr_mean:.1f} +/- {fpr_std:.1f}")

    output_path.write_text("\n".join(rows))


def generate_fig3(aggregated: Dict, output_path: Path):
    """Generate Figure 3: detection rates bar chart."""
    names = DETECTOR_ORDER
    labels = ["DLP\nrule", "Daily\nanomaly", "Rule-based\nautomaton", "GRU,\nbehavior", "Proposed\nsystem"]

    det = []
    det_std = []
    early = []
    early_std = []

    for name in names:
        if name not in aggregated["detectors"]:
            det.append(0)
            det_std.append(0)
            early.append(0)
            early_std.append(0)
            continue

        d = aggregated["detectors"][name]
        det.append(d["detection_rate"]["mean"])
        det_std.append(d["detection_rate"]["std"])
        early.append(d["early_detection_rate"]["mean"])
        early_std.append(d["early_detection_rate"]["std"])

    det = np.array(det)
    det_std = np.array(det_std)
    early = np.array(early)
    early_std = np.array(early_std)

    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
        'font.size': 8,
        'axes.linewidth': 0.6,
        'hatch.linewidth': 0.6
    })

    fig, ax = plt.subplots(figsize=(3.3, 2.0), dpi=600)
    x = np.arange(len(names))
    w = 0.36

    ax.bar(x - w/2 - 0.01, det, w,
           yerr=[np.minimum(det_std, det), np.minimum(det_std, 100-det)],
           color='#D9D9D9', edgecolor='black', linewidth=0.6,
           error_kw=dict(lw=0.6, capsize=1.8, capthick=0.6),
           label='Detected up to exfiltration')

    ax.bar(x + w/2 + 0.01, early, w,
           yerr=[np.minimum(early_std, early), np.minimum(early_std, 100-early)],
           color='#555555', edgecolor='black', linewidth=0.6, hatch='////',
           error_kw=dict(lw=0.6, capsize=1.8, capthick=0.6),
           label='Detected before exfiltration')

    for i in range(len(names)):
        ax.text(x[i] + w/2 + 0.01, min(early[i] + early_std[i], 100) + 2,
                f"{early[i]:.1f}", ha='center', va='bottom', fontsize=6.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel('Insider scenarios, %')
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.grid(True, lw=0.4, color='#BBBBBB')
    ax.set_axisbelow(True)

    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)

    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0),
              fontsize=6.5, frameon=False, ncol=2, handlelength=1.6, columnspacing=1.2)

    fig.tight_layout(pad=0.2)
    fig.savefig(output_path, dpi=600)
    plt.close(fig)


def generate_fig_baselines(aggregated: Dict, output_path: Path):
    """Generate the baselines comparison bar chart."""
    # Include GRU behavior-only and Proposed for comparison
    names = ["GRU, behavior only", "Proposed system"] + BLOCK_A_BASELINES
    labels = ["GRU\nbehavior", "Proposed\nsystem", "Resource\nrule", "Isolation\nForest", "Logistic\nReg.", "LSTM"]

    det = []
    det_std = []
    early = []
    early_std = []

    for name in names:
        if name not in aggregated["detectors"]:
            det.append(0)
            det_std.append(0)
            early.append(0)
            early_std.append(0)
            continue

        d = aggregated["detectors"][name]
        det.append(d["detection_rate"]["mean"])
        det_std.append(d["detection_rate"]["std"])
        early.append(d["early_detection_rate"]["mean"])
        early_std.append(d["early_detection_rate"]["std"])

    det = np.array(det)
    det_std = np.array(det_std)
    early = np.array(early)
    early_std = np.array(early_std)

    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
        'font.size': 8,
        'axes.linewidth': 0.6,
        'hatch.linewidth': 0.6
    })

    fig, ax = plt.subplots(figsize=(3.5, 2.2), dpi=600)
    x = np.arange(len(names))
    w = 0.36

    ax.bar(x - w/2 - 0.01, det, w,
           yerr=[np.minimum(det_std, det), np.minimum(det_std, 100-det)],
           color='#D9D9D9', edgecolor='black', linewidth=0.6,
           error_kw=dict(lw=0.6, capsize=1.8, capthick=0.6),
           label='Detection rate')

    ax.bar(x + w/2 + 0.01, early, w,
           yerr=[np.minimum(early_std, early), np.minimum(early_std, 100-early)],
           color='#555555', edgecolor='black', linewidth=0.6, hatch='////',
           error_kw=dict(lw=0.6, capsize=1.8, capthick=0.6),
           label='Early detection rate')

    for i in range(len(names)):
        ax.text(x[i] + w/2 + 0.01, min(early[i] + early_std[i], 100) + 2,
                f"{early[i]:.1f}", ha='center', va='bottom', fontsize=6)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_ylabel('Insider scenarios, %')
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.grid(True, lw=0.4, color='#BBBBBB')
    ax.set_axisbelow(True)

    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)

    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0),
              fontsize=6.5, frameon=False, ncol=2, handlelength=1.6, columnspacing=1.2)

    fig.tight_layout(pad=0.2)
    fig.savefig(output_path, dpi=600)
    plt.close(fig)


def generate_fig_robustness(robustness_results: Dict, output_path: Path):
    """Generate Figure: Robustness line plot (early detection vs signal strength)."""
    signal_configs = ["baseline", "signal_s=0.5", "signal_s=0.25", "signal_s=0.0"]
    x_values = [1.0, 0.5, 0.25, 0.0]

    styles = {
        "Proposed system": {"marker": "o", "linestyle": "-", "color": "black"},
        "GRU, behavior only": {"marker": "s", "linestyle": "--", "color": "black"},
        "Resource-state rule": {"marker": "^", "linestyle": "-.", "color": "#555555"},
        "Isolation Forest": {"marker": "D", "linestyle": ":", "color": "#555555"},
        "Logistic Regression": {"marker": "v", "linestyle": "-", "color": "#888888"},
        "LSTM": {"marker": "x", "linestyle": "--", "color": "#888888"},
    }

    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
        'font.size': 8,
        'axes.linewidth': 0.6,
    })

    fig, ax = plt.subplots(figsize=(3.5, 2.5), dpi=600)

    for detector in ROBUSTNESS_DETECTORS:
        early_det = []
        early_std = []

        for config in signal_configs:
            if config in robustness_results and detector in robustness_results[config]:
                d = robustness_results[config][detector]
                early_det.append(d["early_detection_rate"]["mean"])
                early_std.append(d["early_detection_rate"]["std"])
            else:
                early_det.append(0)
                early_std.append(0)

        style = styles.get(detector, {"marker": "o", "linestyle": "-", "color": "black"})
        ax.errorbar(
            x_values, early_det, yerr=early_std,
            marker=style["marker"], linestyle=style["linestyle"], color=style["color"],
            markersize=4, linewidth=1, capsize=2, capthick=0.6,
            label=detector
        )

    ax.set_xlabel('Resource signal strength (s)')
    ax.set_ylabel('Early detection rate (%)')
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 0.25, 0.5, 1.0])
    ax.invert_xaxis()  # Higher s on left
    ax.yaxis.grid(True, lw=0.4, color='#BBBBBB')
    ax.set_axisbelow(True)

    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)

    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5),
              fontsize=6, frameon=False, handlelength=2)

    fig.tight_layout(pad=0.2)
    fig.savefig(output_path, dpi=600, bbox_inches='tight')
    plt.close(fig)


def generate_report(aggregated: Dict, all_results: List[Dict], output_path: Path, env_info: Dict,
                    statistics: Dict | None = None, robustness_results: Dict | None = None):
    """Generate REPORT.md with all metrics."""
    lines = []

    lines.append("# Experiment Report")
    lines.append("")
    lines.append(f"Generated: {datetime.now().isoformat()}")
    lines.append(f"Seeds: {aggregated['n_seeds']} ({', '.join(map(str, aggregated['seeds']))})")
    lines.append("")

    det = aggregated["detectors"]
    prop = det["Proposed system"]
    abl = aggregated["ablations"]

    lines.append("## Previous ied/ run → this run")
    lines.append("")
    lines.append("Previous = `results/previous_run_2026-12-07/` (code before fixes F1-F9).")
    lines.append("")
    lines.append("| Metric | Previous ied/ run | This run |")
    lines.append("|--------|-------------------|----------|")
    rows = [
        ("Proposed system, early detection", "84.5%", f"{prop['early_detection_rate']['mean']:.1f}%"),
        ("Proposed system, median lead time", "2 days", f"{prop['lead_time_median']:.0f} days"),
        ("LSTM, early detection", "74.7%", f"{det['LSTM']['early_detection_rate']['mean']:.1f}%"),
        ("Logistic regression, early detection", "71.3%", f"{det['Logistic Regression']['early_detection_rate']['mean']:.1f}%"),
        ("GRU behavior-only, early detection", "40.9%", f"{det['GRU, behavior only']['early_detection_rate']['mean']:.1f}%"),
        ("DLP rule, early / detected", "0.0% / 54.1%",
         f"{det['DLP rule']['early_detection_rate']['mean']:.1f}% / {det['DLP rule']['detection_rate']['mean']:.1f}%"),
        ("Without role profiles, early detection", "74.7%",
         f"{abl['without_role_profiles']['early_detection_rate']['mean']:.1f}%"),
        ("Stage accuracy on threat days (proposed)", "19.5%",
         f"{prop['stage']['daily_stage_accuracy_threat']['mean']:.1f}%" if "stage" in prop else "N/A"),
        ("ROC AUC (proposed)", "0.944",
         f"{prop['forecast']['roc_auc']['mean']:.3f}" if "forecast" in prop else "N/A"),
        ("Time MAE (proposed)", "1.68 days",
         f"{prop['forecast']['time_mae_overall']['mean']:.2f} days" if "forecast" in prop else "N/A"),
    ]
    for m, prev_v, now_v in rows:
        lines.append(f"| {m} | {prev_v} | {now_v} |")
    lines.append("")

    lines.append("## Design notes (what the code implements)")
    lines.append("")
    lines.append("- **Network input (F5).** The GRU/LSTM cell input is `[o, z/5, y]`, 15 dimensions: the 5 binary indicators o_u(t), the 5 z-scores divided by 5, and the 5 components of y_u(t). The z-scores were kept on purpose; formula (10) in the paper must say so.")
    lines.append("- **Automaton mask (F9).** The transition function f depends only on q̂_u(t−1) (not on o). The mask is applied at inference and changes q̂ only, not P_u(t); alerts use P_u(t) and the gate, so the *without mask* ablation cannot change detection (identical early-detection rate and lead time by construction). It changes only the stage metrics.")
    lines.append("- **y_u(t) (F2).** `resource_state_mode=\"per_resource\"`: y_r(t) = (c, deg, d, v, g) per resource over the window (t−n, t] (deg = distinct users, d/v/g = copies / archive operations / permission changes on r by anyone); y_u(t) = componentwise max over resources u accessed in the window; graph per window. Every component is standardised by its mean/std over all resources and profile days (< 30), computed from the events of the **training half** only. `user_counts` (user's own counts, fixed scaling) is reported only as an ablation.")
    lines.append("- **R′ and alert (F3).** y⁰_r = mean of y_r(t) over all profile days on normalised components 2–5; R′_u(t) = {r accessed in the window : ‖y_r(t) − y⁰_r‖ > b₃}, b₃ = 2.0 (fixed, = b₁); alert = P_u(t) ≥ b₂ and max_{r∈R′} c(r) ≥ 0.8; score = P·gate.")
    lines.append("- **Calibration (F7).** b₂ of every detector = 95% quantile of the per-user maximum score after day 30 over the normal users of the **training** half; FPR is measured on the normal users of the **evaluation** half and is therefore not exactly 5%.")
    lines.append("- **Split (F8).** 50/50 stratified split: 12 insiders in each half (24 in each half for the 48-insider robustness run).")
    lines.append("- **Benign permission changes (F1).** Poisson, 0.3/day for administrators, 0.05/day for other roles, on resources the user has already accessed; sanctioned-copy days also archive confidential resources.")
    lines.append("- **Baselines (F6).** DLP: transfer of a resource with c(r) ≥ c_min. GRU behavior-only: no y, no gate, score = P. LSTM, logistic regression (3-day window) and Isolation Forest: input `[o, z/5, y]` and the same gate (14); LSTM has the same mask as the proposed system. Resource-state rule: max over accessed confidential resources of ‖y_r(t) − y⁰_r‖, no network.")
    lines.append("")

    lines.append("## A. Detection and Timeliness")
    lines.append("")
    lines.append("Detection is counted only within [t_start, t_e] where t_start is the first day of the insider scenario.")
    lines.append("")
    lines.append("| Detector | Detection (%) | Early Detection (%) | Median Lead (days) | FPR (%) | Pre-scenario Alerts (%) |")
    lines.append("|----------|---------------|---------------------|-------------------|---------|-------------------------|")

    for name in ALL_DETECTOR_ORDER:
        if name not in aggregated["detectors"]:
            continue
        d = aggregated["detectors"][name]
        pre_scen = d.get("pre_scenario_alert_rate", {"mean": 0, "std": 0})
        lines.append(
            f"| {name} | "
            f"{d['detection_rate']['mean']:.1f} +/- {d['detection_rate']['std']:.1f} | "
            f"{d['early_detection_rate']['mean']:.1f} +/- {d['early_detection_rate']['std']:.1f} | "
            f"{d['lead_time_median']:.1f} | "
            f"{d['user_level_fpr']['mean']:.1f} +/- {d['user_level_fpr']['std']:.1f} | "
            f"{pre_scen['mean']:.1f} +/- {pre_scen['std']:.1f} |"
        )

    lines.append("")

    lines.append("### Block A. Stronger Baselines")
    lines.append("")
    lines.append("LSTM, logistic regression and Isolation Forest use the same input [o, z/5, y] and the same gate (14) as the proposed system; the resource-state rule uses the per-resource distance without a network.")
    lines.append("b₂ of every detector is calibrated at 5% FPR on the normal users of the training half; the FPR column is measured on the evaluation half.")
    lines.append("")

    lines.append("## B. Stage Estimation")
    lines.append("")
    lines.append("| Detector | Stage Acc. All (%) | Stage Acc. Threat (%) | Macro-F1 | Violations (%) |")
    lines.append("|----------|-------------------|----------------------|----------|----------------|")

    for name in ["GRU, behavior only", "Proposed system", "LSTM"]:
        if name not in aggregated["detectors"]:
            continue
        d = aggregated["detectors"][name]
        if "stage" in d:
            s = d["stage"]
            threat_acc = s.get("daily_stage_accuracy_threat", {"mean": 0, "std": 0})
            lines.append(
                f"| {name} | "
                f"{s['daily_stage_accuracy']['mean']:.1f} +/- {s['daily_stage_accuracy']['std']:.1f} | "
                f"{threat_acc['mean']:.1f} +/- {threat_acc['std']:.1f} | "
                f"{s['macro_f1']['mean']:.3f} +/- {s['macro_f1']['std']:.3f} | "
                f"{s['automaton_violation_rate']['mean']:.2f} +/- {s['automaton_violation_rate']['std']:.2f} |"
            )

    lines.append("")

    lines.append("## C. Forecast Quality (Proposed System)")
    lines.append("")

    if "Proposed system" in aggregated["detectors"] and "forecast" in aggregated["detectors"]["Proposed system"]:
        f = aggregated["detectors"]["Proposed system"]["forecast"]
        lines.append(f"- **Time MAE**: {f['time_mae_overall']['mean']:.2f} +/- {f['time_mae_overall']['std']:.2f} days")
        lines.append(f"- **Brier Score**: {f['brier_score']['mean']:.4f} +/- {f['brier_score']['std']:.4f}")
        lines.append(f"- **ECE (10 bins)**: {f['ece']['mean']:.4f} +/- {f['ece']['std']:.4f}")
        lines.append(f"- **ROC AUC**: {f['roc_auc']['mean']:.3f} +/- {f['roc_auc']['std']:.3f}")
        lines.append(f"- **PR AUC**: {f['pr_auc']['mean']:.3f} +/- {f['pr_auc']['std']:.3f}")

    lines.append("")

    lines.append("## D. Ablations")
    lines.append("")
    lines.append("### D14. Without resource states")
    lines.append("See 'GRU, behavior only' in table above.")
    lines.append("")

    lines.append("### D15. Without automaton mask in (11)")
    if "without_mask" in aggregated["ablations"]:
        a = aggregated["ablations"]["without_mask"]
        lines.append(f"- Early Detection Rate: {a['early_detection_rate']['mean']:.1f} +/- {a['early_detection_rate']['std']:.1f}%")
        lines.append(f"- Median Lead Time: {a['lead_time_median']:.1f} days")
        lines.append(f"- Stage Accuracy: {a['stage_accuracy']['mean']:.1f} +/- {a['stage_accuracy']['std']:.1f}%")
    lines.append("")

    lines.append("### D15b. Mask in training (ablation variant)")
    if "mask_in_training" in aggregated["ablations"]:
        a = aggregated["ablations"]["mask_in_training"]
        lines.append(f"- Early Detection Rate: {a['early_detection_rate']['mean']:.1f} +/- {a['early_detection_rate']['std']:.1f}%")
        lines.append(f"- Median Lead Time: {a['lead_time_median']:.1f} days")
        lines.append(f"- Stage Accuracy: {a['stage_accuracy']['mean']:.1f} +/- {a['stage_accuracy']['std']:.1f}%")
    lines.append("")

    lines.append("### D16. Without role profiles (global profile)")
    if "without_role_profiles" in aggregated["ablations"]:
        a = aggregated["ablations"]["without_role_profiles"]
        lines.append(f"- Early Detection Rate: {a['early_detection_rate']['mean']:.1f} +/- {a['early_detection_rate']['std']:.1f}%")
        lines.append(f"- Median Lead Time: {a['lead_time_median']:.1f} days")
        lines.append(f"- Stage Accuracy: {a['stage_accuracy']['mean']:.1f} +/- {a['stage_accuracy']['std']:.1f}%")
    lines.append("")

    lines.append("### D17. `user_counts` instead of per-resource y_u(t) (ablation)")
    if "user_counts" in aggregated["ablations"]:
        a = aggregated["ablations"]["user_counts"]
        lines.append(f"- Early Detection Rate: {a['early_detection_rate']['mean']:.1f} +/- {a['early_detection_rate']['std']:.1f}%")
        lines.append(f"- Median Lead Time: {a['lead_time_median']:.1f} days")
        lines.append(f"- Stage Accuracy: {a['stage_accuracy']['mean']:.1f} +/- {a['stage_accuracy']['std']:.1f}%")
    lines.append("")

    lines.append("## E. Sensitivity Analysis")
    lines.append("")
    lines.append("### Horizon H")
    lines.append("")
    lines.append("| H (days) | Early Detection (%) | Median Lead (days) |")
    lines.append("|----------|---------------------|-------------------|")

    if "sensitivity" in aggregated and "horizon_H" in aggregated["sensitivity"]:
        for H in ["H=1", "H=3", "H=5", "H=7"]:
            if H in aggregated["sensitivity"]["horizon_H"]:
                h_data = aggregated["sensitivity"]["horizon_H"][H]
                lines.append(
                    f"| {H.replace('H=', '')} | "
                    f"{h_data['early_detection_rate']['mean']:.1f} +/- {h_data['early_detection_rate']['std']:.1f} | "
                    f"{h_data['lead_time_median']:.1f} |"
                )
    lines.append("")

    lines.append("### Window n")
    lines.append("")
    lines.append("| n (days) | Early Detection (%) | Median Lead (days) |")
    lines.append("|----------|---------------------|-------------------|")

    if "sensitivity" in aggregated and "window_n" in aggregated["sensitivity"]:
        for n in ["n=1", "n=3", "n=7"]:
            if n in aggregated["sensitivity"]["window_n"]:
                n_data = aggregated["sensitivity"]["window_n"][n]
                lines.append(
                    f"| {n.replace('n=', '')} | "
                    f"{n_data['early_detection_rate']['mean']:.1f} +/- {n_data['early_detection_rate']['std']:.1f} | "
                    f"{n_data['lead_time_median']:.1f} |"
                )
    lines.append("")

    lines.append("## F. Engineering")
    lines.append("")
    if "Proposed system_parameters" in aggregated["engineering"]:
        lines.append(f"- **GRU Parameters**: {int(aggregated['engineering']['Proposed system_parameters']['mean'])}")
    if "Proposed system_training_time" in aggregated["engineering"]:
        t = aggregated["engineering"]["Proposed system_training_time"]
        lines.append(f"- **Training Time**: {t['mean']:.1f} +/- {t['std']:.1f} seconds per seed")
    lines.append("")

    lines.append("## G. DLP Rule")
    lines.append("")
    lines.append("The DLP rule alerts on a transfer event whose **transferred resource** has c(r) ≥ c_min = 0.8. It has no behavioural condition, so it can only fire on the exfiltration day (q4) and cannot be early.")
    lines.append("")

    # Robustness
    if robustness_results:
        lines.append("## H. Robustness (signal s, noise, stealth, 48 insiders)")
        lines.append("")
        lines.append("Robustness tests vary data generation parameters to assess detector sensitivity.")
        lines.append("")

        lines.append("### Signal Strength (s)")
        lines.append("")
        lines.append("Resource-state signal strength s multiplies insider resource-state activity (copies, archives, perms).")
        lines.append("")
        lines.append("| s | " + " | ".join(ROBUSTNESS_DETECTORS) + " |")
        lines.append("|---|" + "|".join(["---"] * len(ROBUSTNESS_DETECTORS)) + "|")

        for s_val in [1.0, 0.5, 0.25, 0.0]:
            config_name = "baseline" if s_val == 1.0 else f"signal_s={s_val}"
            row = [f"{s_val}"]
            for det in ROBUSTNESS_DETECTORS:
                if config_name in robustness_results and det in robustness_results[config_name]:
                    ed = robustness_results[config_name][det]["early_detection_rate"]["mean"]
                    row.append(f"{ed:.1f}%")
                else:
                    row.append("N/A")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

        lines.append("### Other Variations")
        lines.append("")
        lines.append("| Configuration | Proposed System | GRU behavior-only |")
        lines.append("|---------------|-----------------|-------------------|")

        for config_name in ["noise=5%", "noise=10%", "stealth=0.5", "insiders=48"]:
            if config_name in robustness_results:
                proposed = robustness_results[config_name].get("Proposed system", {})
                gru = robustness_results[config_name].get("GRU, behavior only", {})
                p_ed = proposed.get("early_detection_rate", {}).get("mean", 0)
                g_ed = gru.get("early_detection_rate", {}).get("mean", 0)
                lines.append(f"| {config_name} | {p_ed:.1f}% | {g_ed:.1f}% |")
        lines.append("")

    # Statistics
    if statistics:
        lines.append("## I. Statistics (vs every detector)")
        lines.append("")

        if "bootstrap_ci" in statistics:
            lines.append("### Bootstrap 95% Confidence Intervals (Proposed System)")
            lines.append("")
            bc = statistics["bootstrap_ci"]
            if "early_detection_rate" in bc:
                mean, lo, hi = bc["early_detection_rate"]
                lines.append(f"- **Early Detection Rate**: {mean:.1f}% [{lo:.1f}%, {hi:.1f}%]")
            if "lead_time_median" in bc:
                mean, lo, hi = bc["lead_time_median"]
                lines.append(f"- **Median Lead Time**: {mean:.2f} days [{lo:.2f}, {hi:.2f}]")
            if "roc_auc" in bc:
                mean, lo, hi = bc["roc_auc"]
                lines.append(f"- **ROC AUC**: {mean:.3f} [{lo:.3f}, {hi:.3f}]")
            if "time_mae" in bc:
                mean, lo, hi = bc["time_mae"]
                lines.append(f"- **Time MAE**: {mean:.2f} days [{lo:.2f}, {hi:.2f}]")
            lines.append("")

        if "pairwise_comparisons" in statistics:
            lines.append("### Pairwise Comparisons (Proposed vs. Each Detector)")
            lines.append("")
            lines.append("| Detector | Wins/Ties/Loses | Mean Diff | 95% CI | Wilcoxon p |")
            lines.append("|----------|-----------------|-----------|--------|------------|")

            for det, stats in statistics["pairwise_comparisons"].items():
                wtl = f"{stats['wins']}/{stats['ties']}/{stats['loses']}"
                diff = f"{stats['mean_diff']:+.1f}%"
                ci = f"[{stats['ci_lower']:+.1f}, {stats['ci_upper']:+.1f}]"
                p = f"{stats['wilcoxon_p']:.4f}" if stats['wilcoxon_p'] < 0.05 else f"{stats['wilcoxon_p']:.3f}"
                sig = "*" if stats['wilcoxon_p'] < 0.05 else ""
                lines.append(f"| {det} | {wtl} | {diff} | {ci} | {p}{sig} |")
            lines.append("")
            lines.append("*p < 0.05")
            lines.append("")

    lines.append("## Environment")
    lines.append("")
    lines.append(f"- **Python**: {env_info['python_version']}")
    lines.append(f"- **PyTorch**: {env_info['torch_version']}")
    lines.append(f"- **NumPy**: {env_info['numpy_version']}")
    lines.append(f"- **OS**: {env_info['os']}")
    lines.append(f"- **CPU**: {env_info['cpu']}")
    if env_info.get('commit_hash'):
        lines.append(f"- **Commit**: {env_info['commit_hash']}")
    lines.append("")

    lines.append("## Remaining deviations from the paper")
    lines.append("")
    for i, text in enumerate(REMAINING_DEVIATIONS, 1):
        lines.append(f"{i}. {text}")
    lines.append("")

    lines.append("## Hyperparameters")
    lines.append("")
    lines.append("| Parameter | Value | Source |")
    lines.append("|-----------|-------|--------|")
    lines.append("| n_users | 400 | Section V |")
    lines.append("| n_insiders | 24 | Section V |")
    lines.append("| n_days | 90 | Section V |")
    lines.append("| n_roles | 4 | Section V |")
    lines.append("| profile_period | 30 days | Section V |")
    lines.append("| window_length n | 1 day | Section V |")
    lines.append("| horizon H | 3 days | Section V |")
    lines.append("| b1 (deviation threshold) | 2.0 | Fixed |")
    lines.append("| c_min | 0.8 | Fixed |")
    lines.append("| b3 (resource deviation threshold) | 2.0 | Fixed (= b1) |")
    lines.append("| GRU hidden_size | 16 | Section V |")
    lines.append("| Training epochs | 400 | Chosen |")
    lines.append("| Learning rate | 0.02 | Chosen |")
    lines.append("| Adam betas | (0.9, 0.999) | Standard |")
    lines.append("| CE weight | 1.0 | Chosen |")
    lines.append("| BCE weight | 2.0 | Chosen |")
    lines.append("| Target FPR | 5% | Section V |")
    lines.append("")

    output_path.write_text("\n".join(lines))


def get_environment_info() -> Dict[str, str]:
    """Collect environment information."""
    info = {
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "os": f"{platform.system()} {platform.release()}",
        "cpu": platform.processor() or "Unknown",
    }

    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            info["commit_hash"] = result.stdout.strip()[:8]
    except Exception:
        pass

    return info


# =============================================================================
# Main
# =============================================================================

def aggregate_robustness_results(config_name: str, results: List[Dict]) -> Dict[str, Any]:
    """Aggregate robustness results for a single configuration."""
    aggregated = {}

    def mean_std(lst):
        if not lst:
            return {"mean": 0, "std": 0}
        return {"mean": float(np.mean(lst)), "std": float(np.std(lst))}

    for detector in ROBUSTNESS_DETECTORS:
        values = {
            "early_detection_rate": [],
            "detection_rate": [],
            "lead_time_median": [],
        }

        for result in results:
            if detector in result["metrics"]:
                d = result["metrics"][detector]["detection"]
                values["early_detection_rate"].append(d["early_detection_rate"])
                values["detection_rate"].append(d["detection_rate"])
                values["lead_time_median"].append(d["lead_time_median"])

        if values["early_detection_rate"]:
            aggregated[detector] = {
                "early_detection_rate": mean_std(values["early_detection_rate"]),
                "detection_rate": mean_std(values["detection_rate"]),
                "lead_time_median": float(np.mean(values["lead_time_median"])),
            }

    return aggregated


def finalize_main_outputs(output_dir: Path, all_results: List[Dict], env_info: Dict,
                          total_time: float, robustness_results: Dict | None):
    """Aggregate, compute statistics and write every output file."""
    aggregated = aggregate_results(all_results)
    aggregated["total_time"] = total_time
    aggregated["environment"] = env_info

    print("\nComputing statistics...")
    statistics = compute_all_statistics(all_results, aggregated)
    aggregated["statistics"] = statistics
    if robustness_results:
        aggregated["robustness"] = robustness_results

    metrics_path = output_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(aggregated, f, indent=2, default=float)
    print(f"Saved {metrics_path}")

    per_seed_path = output_dir / "metrics_per_seed.json"
    with open(per_seed_path, "w") as f:
        json.dump(all_results, f, indent=2, default=float)
    print(f"Saved {per_seed_path}")

    generate_table2_csv(aggregated, output_dir / "table2.csv")
    generate_fig3(aggregated, output_dir / "fig3.png")
    generate_fig_baselines(aggregated, output_dir / "fig_baselines.png")
    print("Saved table2.csv, fig3.png, fig_baselines.png")

    if robustness_results:
        generate_fig_robustness(robustness_results, output_dir / "fig_robustness.png")
        print("Saved fig_robustness.png")

    generate_report(
        aggregated, all_results, output_dir / "REPORT.md", env_info,
        statistics=statistics,
        robustness_results=robustness_results if robustness_results else None
    )
    print(f"Saved {output_dir / 'REPORT.md'}")
    return aggregated


def run_seed_worker(args):
    """Process-pool worker: one seed of the main experiment."""
    seed, device, verbose = args
    torch.set_num_threads(1)
    return run_single_seed(seed, device=device, verbose=verbose)


def main():
    parser = argparse.ArgumentParser(description="Run insider threat detection experiment")
    parser.add_argument("--seeds", type=int, default=10, help="Number of seeds to run")
    parser.add_argument("--device", type=str, default="cpu", help="PyTorch device")
    parser.add_argument("--verbose", action="store_true", help="Show progress")
    parser.add_argument("--output-dir", type=str, default="results", help="Output directory")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes (seeds)")
    parser.add_argument("--robustness", action="store_true",
                        help="Run robustness tests after the main experiment in the same call")
    parser.add_argument("--robustness-only", action="store_true",
                        help="Load the finished main results and run only the robustness tests")
    args = parser.parse_args()

    script_dir = Path(__file__).parent.parent
    output_dir = script_dir / args.output_dir
    output_dir.mkdir(exist_ok=True)

    print(f"Output directory: {output_dir}")
    env_info = get_environment_info()
    print(f"Python {env_info['python_version']}, PyTorch {env_info['torch_version']}")

    total_start = time.time()
    run_robustness = args.robustness or args.robustness_only

    if args.robustness_only:
        with open(output_dir / "metrics_per_seed.json") as f:
            all_results = json.load(f)
        with open(output_dir / "metrics.json") as f:
            main_time = json.load(f).get("total_time", 0.0)
        print(f"Loaded {len(all_results)} finished main seeds")
    else:
        print(f"Running experiment with {args.seeds} seeds ({args.workers} workers)")
        seeds = list(range(args.seeds))
        all_results = []
        if args.workers > 1:
            import multiprocessing as mp
            ctx = mp.get_context("spawn")
            with ctx.Pool(args.workers) as pool:
                for result in pool.imap(run_seed_worker, [(sd, args.device, args.verbose) for sd in seeds]):
                    all_results.append(result)
                    m = result["metrics"]["Proposed system"]["detection"]
                    print(f"Seed {result['seed']}: early={m['early_detection_rate']:.1f}% "
                          f"lead={m['lead_time_median']:.1f}d", flush=True)
        else:
            for seed in seeds:
                result = run_single_seed(seed, device=args.device, verbose=args.verbose)
                all_results.append(result)
                m = result["metrics"]["Proposed system"]["detection"]
                print(f"Seed {seed}: early={m['early_detection_rate']:.1f}% "
                      f"lead={m['lead_time_median']:.1f}d", flush=True)

        # Early-warning example (seed 0), then strip helper keys from the per-seed results
        seed0 = next(r for r in all_results if r["seed"] == 0)
        example = make_early_warnings_example(seed0)
        with open(output_dir / "early_warnings_example.json", "w") as f:
            json.dump(example, f, indent=2)
        print(f"Saved early_warnings_example.json ({len(example['insiders'])} insiders)")
        for r in all_results:
            for k in ("_early_warnings", "_scenarios", "_test_users"):
                r.pop(k, None)

        main_time = time.time() - total_start
        print(f"\nMain experiment: {main_time:.1f}s")

    robustness_results = {}
    if run_robustness:
        print("\n" + "=" * 60)
        print("RUNNING ROBUSTNESS TESTS")
        print("=" * 60)

        robustness_results["baseline"] = aggregate_robustness_results("baseline", all_results)
        robustness_path = output_dir / "robustness_results.json"
        with open(robustness_path, "w") as f:
            json.dump(robustness_results, f, indent=2, default=float)

        for config_name, config in get_robustness_configurations().items():
            print(f"\nRunning {config_name}...", flush=True)
            start = time.time()
            results = run_robustness_configuration(
                config_name=config_name, config=config, n_seeds=len(all_results),
                device=args.device, verbose=args.verbose, output_dir=output_dir
            )
            robustness_results[config_name] = aggregate_robustness_results(config_name, results)
            with open(robustness_path, "w") as f:
                json.dump(robustness_results, f, indent=2, default=float)
            ed = robustness_results[config_name].get("Proposed system", {}).get("early_detection_rate", {}).get("mean", 0)
            print(f"  {config_name}: Proposed={ed:.1f}%, time={time.time() - start:.1f}s", flush=True)

    total_time = main_time if args.robustness_only else time.time() - total_start
    aggregated = finalize_main_outputs(output_dir, all_results, env_info, main_time,
                                       robustness_results if robustness_results else None)

    print("\n" + "=" * 60)
    print("FINAL RESULTS SUMMARY")
    print("=" * 60)
    for name in ALL_DETECTOR_ORDER:
        if name not in aggregated["detectors"]:
            continue
        d = aggregated["detectors"][name]
        print(f"\n{name}:")
        print(f"  Detection rate: {d['detection_rate']['mean']:.1f} +/- {d['detection_rate']['std']:.1f}%")
        print(f"  Early detection: {d['early_detection_rate']['mean']:.1f} +/- {d['early_detection_rate']['std']:.1f}%")
        print(f"  Median lead time: {d['lead_time_median']:.1f} days")
        print(f"  User-level FPR (eval half): {d['user_level_fpr']['mean']:.1f} +/- {d['user_level_fpr']['std']:.1f}%")


if __name__ == "__main__":
    main()
