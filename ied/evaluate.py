"""
Evaluation metrics and threshold calibration.

Implements all metrics from the paper requirements:
- A. Detection and timeliness
- B. Stage estimation
- C. Forecast quality
"""

from __future__ import annotations

from typing import Dict, List, Set, Tuple, Any
from dataclasses import dataclass, field, asdict
import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

from .model import ThreatAutomaton
from .detectors import DetectorResult, build_early_warnings
from .simulate import SimulationResult


# =============================================================================
# =============================================================================

@dataclass
class DetectionMetrics:
    """Metrics A: Detection and timeliness."""
    detection_rate: float          # % insiders detected within [t_start, t_e]
    early_detection_rate: float    # % insiders detected within [t_start, t_e)
    lead_time_median: float        # Median t_e - t_a in days
    lead_time_mean: float          # Mean lead time
    lead_time_iqr: Tuple[float, float]  # 25th and 75th percentile
    lead_time_distribution: List[int]   # All lead times
    user_level_fpr: float          # % normal users with at least one alert
    alerts_per_normal_user_30d: float  # Alerts per normal user per 30 days
    user_level_precision: float    # Insiders among alerted users
    pre_scenario_alert_rate: float # % insiders with alert before t_start


@dataclass
class StageMetrics:
    """Metrics B: Stage estimation."""
    daily_stage_accuracy: float    # Accuracy on all insider days up to t_e
    daily_stage_accuracy_threat: float  # Accuracy on threat days only (q1-q4)
    per_stage_precision: List[float]  # Precision for q0-q4
    per_stage_recall: List[float]     # Recall for q0-q4
    per_stage_f1: List[float]         # F1 for q0-q4
    macro_f1: float                # Macro-averaged F1
    confusion_matrix: np.ndarray   # 5x5 confusion matrix
    automaton_violation_rate: float  # % estimated trajectories violating automaton


@dataclass
class ForecastMetrics:
    """Metrics C: Forecast quality."""
    time_mae_overall: float        # MAE of t_hat_u(t) overall
    time_mae_per_stage: Dict[int, float]  # MAE per true stage
    brier_score: float             # Brier score of P_u(t)
    expected_calibration_error: float  # ECE with 10 bins
    roc_auc: float                 # ROC AUC at user-day level
    pr_auc: float                  # PR AUC at user-day level


@dataclass
class FullMetrics:
    """All metrics for a detector."""
    detector_name: str
    detection: DetectionMetrics
    stage: StageMetrics | None = None
    forecast: ForecastMetrics | None = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        d = {
            "detector_name": self.detector_name,
            "detection": asdict(self.detection),
        }
        d["detection"]["lead_time_distribution"] = list(self.detection.lead_time_distribution)

        if self.stage is not None:
            stage_dict = asdict(self.stage)
            stage_dict["confusion_matrix"] = self.stage.confusion_matrix.tolist()
            d["stage"] = stage_dict

        if self.forecast is not None:
            d["forecast"] = asdict(self.forecast)

        return d


# =============================================================================
# Threshold calibration
# =============================================================================

def calibrate_threshold(
    scores: np.ndarray,
    normal_users: np.ndarray,
    profile_period: int,
    target_fpr: float = 0.05
) -> float:
    """
    Calibrate detection threshold to achieve target user-level false positive rate.

    The threshold is set so that target_fpr % of the given normal users have at least one
    score above the threshold (after the profile period). Pass the normal users of the
    training half to calibrate out of sample.

    Args:
        scores: Detector scores, shape (n_users, n_days)
        normal_users: Array of normal user IDs
        profile_period: Profile period (evaluation starts after this)
        target_fpr: Target user-level false positive rate (default: 5%)

    Returns:
        Calibrated threshold b_2
    """
    max_scores = []
    for u in normal_users:
        user_scores = scores[u, profile_period:]
        if len(user_scores) > 0:
            max_scores.append(user_scores.max())

    max_scores = np.array(max_scores)

    # e.g., for 5% FPR, we want 95% of normal users below threshold
    threshold = np.quantile(max_scores, 1 - target_fpr)

    return float(threshold)


# =============================================================================
# A. Detection and timeliness metrics
# =============================================================================

def compute_detection_metrics(
    result: DetectorResult,
    sim: SimulationResult,
    test_users: np.ndarray,
    threshold: float,
    profile_period: int
) -> DetectionMetrics:
    """
    Compute detection and timeliness metrics (Section A).

    Detection is counted only within [t_start, t_e] where t_start is the
    first day of the insider scenario (first day in stage q1).

    Args:
        result: Detector result with scores
        sim: Simulation result
        test_users: User IDs to evaluate on
        threshold: Calibrated detection threshold
        profile_period: Days to skip for evaluation

    Returns:
        DetectionMetrics
    """
    scores = result.scores

    test_insiders = [u for u in test_users if u in sim.insider_users]
    test_normals = [u for u in test_users if u not in sim.insider_users]

    n_days = sim.config.n_days

    n_detected = 0
    n_early = 0
    n_pre_scenario_alerts = 0
    lead_times: List[int] = []

    for u in test_insiders:
        if u not in sim.exfil_times or u not in sim.scenario_start_times:
            continue

        t_e = sim.exfil_times[u]
        t_start = sim.scenario_start_times[u]

        pre_alerts = np.where(scores[u, profile_period:t_start] > threshold)[0]
        if len(pre_alerts) > 0:
            n_pre_scenario_alerts += 1

        alerts_in_scenario = np.where(scores[u, t_start:t_e + 1] > threshold)[0]

        if len(alerts_in_scenario) > 0:
            n_detected += 1
            t_a = alerts_in_scenario[0] + t_start  # First alert time within scenario

            lead_time = t_e - t_a
            lead_times.append(int(lead_time))

            if lead_time > 0:  # Early = before t_e
                n_early += 1

    n_insiders = len([u for u in test_insiders if u in sim.exfil_times])
    detection_rate = n_detected / n_insiders * 100 if n_insiders > 0 else 0.0
    early_detection_rate = n_early / n_insiders * 100 if n_insiders > 0 else 0.0
    pre_scenario_alert_rate = n_pre_scenario_alerts / n_insiders * 100 if n_insiders > 0 else 0.0

    if lead_times:
        lead_time_median = float(np.median(lead_times))
        lead_time_mean = float(np.mean(lead_times))
        lead_time_iqr = (float(np.percentile(lead_times, 25)),
                        float(np.percentile(lead_times, 75)))
    else:
        lead_time_median = 0.0
        lead_time_mean = 0.0
        lead_time_iqr = (0.0, 0.0)

    n_fp_users = 0
    total_alerts = 0

    for u in test_normals:
        user_alerts = np.sum(scores[u, profile_period:] > threshold)
        total_alerts += user_alerts
        if user_alerts > 0:
            n_fp_users += 1

    n_normals = len(test_normals)
    user_level_fpr = n_fp_users / n_normals * 100 if n_normals > 0 else 0.0

    eval_days = n_days - profile_period
    alerts_per_30d = total_alerts / n_normals * 30 / eval_days if n_normals > 0 and eval_days > 0 else 0.0

    n_alerted = n_detected + n_fp_users
    user_level_precision = n_detected / n_alerted * 100 if n_alerted > 0 else 0.0

    return DetectionMetrics(
        detection_rate=detection_rate,
        early_detection_rate=early_detection_rate,
        lead_time_median=lead_time_median,
        lead_time_mean=lead_time_mean,
        lead_time_iqr=lead_time_iqr,
        lead_time_distribution=lead_times,
        user_level_fpr=user_level_fpr,
        alerts_per_normal_user_30d=alerts_per_30d,
        user_level_precision=user_level_precision,
        pre_scenario_alert_rate=pre_scenario_alert_rate
    )


# =============================================================================
# B. Stage estimation metrics
# =============================================================================

def compute_stage_metrics(
    result: DetectorResult,
    sim: SimulationResult,
    test_users: np.ndarray,
    profile_period: int
) -> StageMetrics | None:
    """
    Compute stage estimation metrics (Section B).

    Reports accuracy on:
    (a) all insider days up to t_e
    (b) threat days only (true stage q1-q4)

    Args:
        result: Detector result (must have estimated_stages)
        sim: Simulation result
        test_users: User IDs to evaluate on
        profile_period: Days to skip

    Returns:
        StageMetrics or None if detector doesn't estimate stages
    """
    if result.estimated_stages is None:
        return None

    estimated = result.estimated_stages
    true_stages = sim.true_stages

    test_insiders = [u for u in test_users if u in sim.insider_users]

    y_true = []
    y_pred = []
    y_true_threat = []  # Only days with true stage q1-q4
    y_pred_threat = []

    for u in test_insiders:
        if u not in sim.exfil_times:
            continue

        t_e = sim.exfil_times[u]

        for t in range(profile_period, t_e + 1):
            true_stage = true_stages[u, t]
            pred_stage = estimated[u, t]

            y_true.append(true_stage)
            y_pred.append(pred_stage)

            if true_stage > 0:
                y_true_threat.append(true_stage)
                y_pred_threat.append(pred_stage)

    if not y_true:
        return StageMetrics(
            daily_stage_accuracy=0.0,
            daily_stage_accuracy_threat=0.0,
            per_stage_precision=[0.0] * 5,
            per_stage_recall=[0.0] * 5,
            per_stage_f1=[0.0] * 5,
            macro_f1=0.0,
            confusion_matrix=np.zeros((5, 5), dtype=np.int64),
            automaton_violation_rate=0.0
        )

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    daily_accuracy = float(np.mean(y_true == y_pred) * 100)

    if y_true_threat:
        y_true_threat_arr = np.array(y_true_threat)
        y_pred_threat_arr = np.array(y_pred_threat)
        daily_accuracy_threat = float(np.mean(y_true_threat_arr == y_pred_threat_arr) * 100)
    else:
        daily_accuracy_threat = 0.0

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2, 3, 4], zero_division=0
    )

    macro_f1 = float(np.mean(f1))

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4])

    violation_rate = compute_automaton_violation_rate(result, sim, test_users, profile_period)

    return StageMetrics(
        daily_stage_accuracy=daily_accuracy,
        daily_stage_accuracy_threat=daily_accuracy_threat,
        per_stage_precision=precision.tolist(),
        per_stage_recall=recall.tolist(),
        per_stage_f1=f1.tolist(),
        macro_f1=macro_f1,
        confusion_matrix=cm,
        automaton_violation_rate=violation_rate
    )


def compute_automaton_violation_rate(
    result: DetectorResult,
    sim: SimulationResult,
    test_users: np.ndarray,
    profile_period: int
) -> float:
    """
    Compute the rate of estimated trajectories that violate the automaton.

    A violation occurs when estimated stage at t cannot follow from stage at t-1
    according to formula (9).

    Args:
        result: Detector result
        sim: Simulation result
        test_users: Users to check
        profile_period: Start of evaluation

    Returns:
        Violation rate as percentage
    """
    if result.estimated_stages is None:
        return 0.0

    estimated = result.estimated_stages
    automaton = ThreatAutomaton()

    n_violations = 0
    n_transitions = 0

    for u in test_users:
        for t in range(profile_period + 1, sim.config.n_days):
            prev_stage = int(estimated[u, t - 1])
            curr_stage = int(estimated[u, t])

            n_transitions += 1
            if not automaton.is_valid_transition(prev_stage, curr_stage):
                n_violations += 1

    return n_violations / n_transitions * 100 if n_transitions > 0 else 0.0


# =============================================================================
# C. Forecast quality metrics
# =============================================================================

def compute_forecast_metrics(
    result: DetectorResult,
    sim: SimulationResult,
    test_users: np.ndarray,
    profile_period: int,
    horizon_H: int = 3
) -> ForecastMetrics | None:
    """
    Compute forecast quality metrics (Section C).

    Args:
        result: Detector result (must have exfil_probs and expected_times)
        sim: Simulation result
        test_users: User IDs to evaluate on
        profile_period: Days to skip
        horizon_H: Forecast horizon

    Returns:
        ForecastMetrics or None if detector doesn't have forecasts
    """
    if result.exfil_probs is None or result.expected_times is None:
        return None

    test_insiders = [u for u in test_users if u in sim.insider_users]

    time_errors: Dict[int, List[float]] = {j: [] for j in range(5)}
    all_time_errors = []

    for u in test_insiders:
        if u not in sim.exfil_times:
            continue

        t_e = sim.exfil_times[u]

        for t in range(profile_period, t_e):  # Exclude t_e itself
            true_stage = sim.true_stages[u, t]
            if true_stage > 0:  # Only for threat stages
                actual_remaining = t_e - t
                predicted_remaining = result.expected_times[u, t]
                error = abs(predicted_remaining - actual_remaining)
                time_errors[true_stage].append(error)
                all_time_errors.append(error)

    time_mae_overall = float(np.mean(all_time_errors)) if all_time_errors else 0.0
    time_mae_per_stage = {
        j: float(np.mean(time_errors[j])) if time_errors[j] else 0.0
        for j in range(5)
    }

    y_true = []  # Whether exfiltration happens within H days
    y_prob = []  # P_u(t)

    for u in test_insiders:
        if u not in sim.exfil_times:
            continue

        t_e = sim.exfil_times[u]

        for t in range(profile_period, min(t_e + 1, sim.config.n_days)):
            days_to_exfil = t_e - t
            y_true.append(1 if 0 <= days_to_exfil <= horizon_H else 0)
            y_prob.append(result.exfil_probs[u, t])

    if not y_true or len(set(y_true)) < 2:
        return ForecastMetrics(
            time_mae_overall=time_mae_overall,
            time_mae_per_stage=time_mae_per_stage,
            brier_score=0.0,
            expected_calibration_error=0.0,
            roc_auc=0.5,
            pr_auc=0.5
        )

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)

    brier = float(brier_score_loss(y_true, y_prob))

    ece = compute_ece(y_true, y_prob, n_bins=10)

    try:
        roc_auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        roc_auc = 0.5

    try:
        pr_auc = float(average_precision_score(y_true, y_prob))
    except ValueError:
        pr_auc = 0.5

    return ForecastMetrics(
        time_mae_overall=time_mae_overall,
        time_mae_per_stage=time_mae_per_stage,
        brier_score=brier,
        expected_calibration_error=ece,
        roc_auc=roc_auc,
        pr_auc=pr_auc
    )


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """
    Compute Expected Calibration Error.

    ECE = sum_b |B_b| / n * |acc(B_b) - conf(B_b)|

    Args:
        y_true: Binary labels
        y_prob: Predicted probabilities
        n_bins: Number of bins

    Returns:
        ECE value
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(y_true)

    for i in range(n_bins):
        in_bin = (y_prob > bin_boundaries[i]) & (y_prob <= bin_boundaries[i + 1])
        prop_in_bin = in_bin.mean()

        if prop_in_bin > 0:
            accuracy_in_bin = y_true[in_bin].mean()
            avg_confidence_in_bin = y_prob[in_bin].mean()
            ece += np.abs(accuracy_in_bin - avg_confidence_in_bin) * prop_in_bin

    return float(ece)


# =============================================================================
# Full evaluation
# =============================================================================

def evaluate_detector(
    result: DetectorResult,
    sim: SimulationResult,
    test_users: np.ndarray,
    target_fpr: float = 0.05,
    calibration_users: np.ndarray | None = None
) -> FullMetrics:
    """
    Compute all metrics for a detector.

    The threshold b_2 is calibrated out of sample: it is the (1 - target_fpr)
    quantile of the per-user maximum score after the profile period over the NORMAL
    users of the training half (`calibration_users`, default `sim.train_users`). The
    FPR reported in the metrics is then measured on the normal users of `test_users`
    and is not exactly `target_fpr`.

    For detectors that estimate stages and probabilities (proposed system) the
    early-warning tuples (15) of all alerts of the test users are stored in
    `result.early_warnings`.

    Args:
        result: Detector result
        sim: Simulation result
        test_users: User IDs for evaluation
        target_fpr: Target false positive rate for threshold calibration
        calibration_users: Users whose normals are used for calibration

    Returns:
        FullMetrics with all computed metrics
    """
    profile_period = sim.config.profile_period

    if calibration_users is None:
        calibration_users = sim.train_users if sim.train_users is not None else test_users
    normal_users = np.array([u for u in calibration_users if u not in sim.insider_users])

    threshold = calibrate_threshold(
        result.scores, normal_users, profile_period, target_fpr
    )
    result.threshold = threshold

    detection = compute_detection_metrics(
        result, sim, test_users, threshold, profile_period
    )
    stage = compute_stage_metrics(result, sim, test_users, profile_period)
    forecast = compute_forecast_metrics(
        result, sim, test_users, profile_period, sim.config.horizon_H
    )

    if result.name == "Proposed system":
        result.early_warnings = build_early_warnings(
            sim, result, threshold, np.asarray(test_users)
        )

    return FullMetrics(
        detector_name=result.name,
        detection=detection,
        stage=stage,
        forecast=forecast
    )


def evaluate_all_detectors(
    results: Dict[str, DetectorResult],
    sim: SimulationResult,
    test_users: np.ndarray,
    target_fpr: float = 0.05,
    calibration_users: np.ndarray | None = None
) -> Dict[str, FullMetrics]:
    """
    Evaluate all detectors and return metrics.

    Args:
        results: Dict mapping detector name -> DetectorResult
        sim: Simulation result
        test_users: User IDs for evaluation
        target_fpr: Target false positive rate
        calibration_users: Users whose normals calibrate b_2 (default `sim.train_users`)

    Returns:
        Dict mapping detector name -> FullMetrics
    """
    metrics = {}
    for name, result in results.items():
        metrics[name] = evaluate_detector(
            result, sim, test_users, target_fpr, calibration_users
        )
    return metrics
