"""
Detectors for insider threat detection.

Original detectors (Section V.B of the paper):
1. DLP rule - alert on external transfer of a confidential resource
2. Daily anomaly score - sum of positive role-profile deviations per day
3. Rule-based automaton - stage tracking by fixed indicator rules
4. GRU, behavior only - recurrent stage estimator without resource states and
   without the resource gate (score = P_u(t) alone)
5. Proposed system - GRU with resource states and automaton constraint (formulas 10-14)

Stronger baselines (same inputs [o, z/5, y] and the same gate (14) as the proposed system):
6. Resource-state rule - max per-resource distance ||y_r(t) - y_r^0|| for c(r) >= c_min
7. Isolation Forest - unsupervised anomaly detection on [o, z/5, y_u(t)]
8. Logistic Regression - supervised classifier on a 3-day window of [o, z/5, y_u(t)]
9. LSTM - same architecture, inputs, gate and mask as the GRU, but with an LSTM cell

The resource part of alert (14), [max_{r in R'_u(t)} c(r) >= c_min], is computed in
`simulate.compute_features_from_events` (``sim.resource_gate``); R'_u(t) itself is
recovered by `stages.resources_at_risk` when early-warning tuples (15) are built.
"""

from __future__ import annotations

from typing import Dict, Set, Tuple, List
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from .model import ThreatAutomaton, N_BEHAVIOR_FEATURES
from .stages import (
    GRUStageEstimator,
    EarlyWarning,
    compute_stage_probabilities_numpy,
    compute_expected_time,
    compute_loss,
    create_early_warning,
    resources_at_risk,
    alert_condition,
    estimate_mean_times_to_exfil,
    N_USER_RESOURCE_FEATURES,
)
from .simulate import SimulationResult


# =============================================================================
# =============================================================================

@dataclass
class DetectorResult:
    """Results from running a detector."""
    name: str
    scores: np.ndarray           # Shape: (n_users, n_days) - alert scores
    estimated_stages: np.ndarray | None  # Shape: (n_users, n_days) - for stage estimators
    stage_probs: np.ndarray | None       # Shape: (n_users, n_days, 5) - stage probabilities
    exfil_probs: np.ndarray | None       # Shape: (n_users, n_days) - P_u(t)
    expected_times: np.ndarray | None    # Shape: (n_users, n_days) - t_hat_u(t)

    training_loss: float | None = None
    n_parameters: int | None = None
    training_time: float | None = None
    inference_time: float | None = None

    # Early-warning tuples (15), filled by the evaluation once b_2 is calibrated
    mean_times: np.ndarray | None = None          # l_j used for t_hat
    threshold: float | None = None                # calibrated b_2
    early_warnings: List[EarlyWarning] | None = None


def model_inputs(sim: SimulationResult, users: np.ndarray | None = None):
    """
    Common model input [o, z/5, y] (15 dims) as three arrays.

    Returns:
        (O, Z, Y): observations, z-scores (the network divides them by 5), resource states
    """
    if users is None:
        return sim.observations, sim.z_scores, sim.user_resource_states
    return sim.observations[users], sim.z_scores[users], sim.user_resource_states[users]


def flat_features(sim: SimulationResult) -> np.ndarray:
    """[o, z/5, y] per user-day, shape (n_users, n_days, 15)."""
    return np.concatenate(
        [sim.observations, sim.z_scores / 5.0, sim.user_resource_states], axis=-1
    ).astype(np.float32)


def gated(sim: SimulationResult, p: np.ndarray) -> np.ndarray:
    """
    Score of alert (14): P * [max_{r in R'_u(t)} c(r) >= c_min].

    b_2 is calibrated afterwards on the score (see evaluate.calibrate_threshold).
    """
    return (p * sim.resource_gate.astype(np.float32)).astype(np.float32)


# =============================================================================
# Detector 1: DLP Rule
# =============================================================================

def dlp_rule_detector(sim: SimulationResult) -> DetectorResult:
    """
    DLP rule: alert on a transfer event whose transferred resource has c(r) >= c_min.

    No behavioural condition. Score = number of such transfer events of the user
    on the day (0 otherwise).
    """
    return DetectorResult(
        name="DLP rule",
        scores=sim.confidential_transfers.astype(np.float32),
        estimated_stages=None,
        stage_probs=None,
        exfil_probs=None,
        expected_times=None
    )


# =============================================================================
# Detector 2: Daily Anomaly Score
# =============================================================================

def daily_anomaly_detector(sim: SimulationResult) -> DetectorResult:
    """
    Daily anomaly score: sum of positive z-score deviations per day.

    Score = sum over features of max(0, z_i)

    This is a simple baseline that flags unusual activity without
    considering the threat progression.

    Returns:
        DetectorResult with continuous anomaly scores
    """
    scores = np.clip(sim.z_scores, 0, None).sum(axis=-1)

    return DetectorResult(
        name="Daily anomaly score",
        scores=scores,
        estimated_stages=None,
        stage_probs=None,
        exfil_probs=None,
        expected_times=None
    )


# =============================================================================
# Detector 3: Rule-Based Automaton
# =============================================================================

def rule_based_automaton_detector(sim: SimulationResult) -> DetectorResult:
    """
    Rule-based automaton: deterministic stage tracking with fixed indicator rules.

    Stage transitions based on z-scores > 2.0:
    - q0 -> q1: off-hours or new resources
    - q1 -> q2: copies or high copy count
    - q2 -> q3: archives or permission changes
    - q3 -> q4: external transfers

    Returns to q0 after 7+ quiet days.

    Returns:
        DetectorResult with stage-based scores
    """
    n_users, n_days = sim.features.shape[:2]

    # Feature indices
    OFF_HOURS = 0
    NEW_RESOURCES = 1
    COPIES = 2
    ARCHIVES = 3
    TRANSFERS = 4

    z = sim.z_scores
    # Thresholds are tuned for user-level counts [max_conf, deg, copies/3, archives/3, perms]
    y = sim.user_resource_states_user_counts

    stages = np.zeros((n_users, n_days), dtype=np.int64)
    current_stage = np.zeros(n_users, dtype=np.int64)
    quiet_days = np.zeros(n_users, dtype=np.int64)

    for t in range(n_days):
        b = z[:, t, :] > 2.0  # Binary indicators

        # Reconnaissance indicators
        recon = b[:, OFF_HOURS] | b[:, NEW_RESOURCES]

        collect = b[:, COPIES] | (y[:, t, 2] > 1)  # copies feature or y copies > 1

        # Preparation indicators (index 3 = archives)
        prep = b[:, ARCHIVES] | (y[:, t, 3] > 1)  # archives or y_volume > 1

        # Exfiltration indicator
        exfil = b[:, TRANSFERS]

        next_stage = current_stage.copy()

        mask_q0_to_q1 = (current_stage == 0) & recon
        next_stage = np.where(mask_q0_to_q1, 1, next_stage)

        mask_to_q2 = (current_stage <= 1) & collect
        next_stage = np.where(mask_to_q2, np.maximum(next_stage, 2), next_stage)

        mask_to_q3 = (current_stage >= 1) & prep
        next_stage = np.where(mask_to_q3, np.maximum(next_stage, 3), next_stage)

        next_stage = np.where(exfil, 4, next_stage)

        quiet_days = np.where(next_stage == current_stage, quiet_days + 1, 0)
        next_stage = np.where((quiet_days > 7) & (next_stage < 4), 0, next_stage)

        current_stage = next_stage
        stages[:, t] = current_stage

    anomaly = np.clip(z, 0, None).sum(axis=-1)
    scores = stages.astype(np.float32) + anomaly / 100.0

    return DetectorResult(
        name="Rule-based automaton",
        scores=scores,
        estimated_stages=stages,
        stage_probs=None,
        exfil_probs=None,
        expected_times=None
    )


# =============================================================================
# Detector 4 & 5: GRU-based detectors
# =============================================================================

def train_gru_detector(
    sim: SimulationResult,
    train_users: np.ndarray,
    use_resource_states: bool = True,
    apply_mask_in_training: bool = False,
    seed: int = 0,
    n_epochs: int = 400,
    lr: float = 0.02,
    device: str = "cpu",
    verbose: bool = False
) -> Tuple[GRUStageEstimator, float, float]:
    """
    Train GRU stage estimator on training users.

    Args:
        sim: Simulation result with data
        train_users: Array of user IDs for training
        use_resource_states: Whether to include y_u(t) in input
        apply_mask_in_training: Whether to apply automaton mask during training
        seed: Random seed
        n_epochs: Number of training epochs
        lr: Learning rate
        device: Device to train on
        verbose: Whether to show progress

    Returns:
        Trained model, final loss, training time in seconds
    """
    import time

    torch.manual_seed(seed)
    np.random.seed(seed)

    O = sim.observations[train_users]  # (n_train, n_days, m)
    Z = sim.z_scores[train_users]
    Y = sim.user_resource_states[train_users] if use_resource_states else None
    S = sim.true_stages[train_users]
    E = sim.exfil_labels[train_users]

    O_t = torch.tensor(O, dtype=torch.float32, device=device)
    Z_t = torch.tensor(Z, dtype=torch.float32, device=device)
    Y_t = torch.tensor(Y, dtype=torch.float32, device=device) if Y is not None else None
    S_t = torch.tensor(S, dtype=torch.long, device=device)
    E_t = torch.tensor(E, dtype=torch.float32, device=device)

    model = GRUStageEstimator(
        n_behavior_features=N_BEHAVIOR_FEATURES,
        n_resource_features=N_USER_RESOURCE_FEATURES,
        hidden_size=sim.config.hidden_size,
        use_resource_states=use_resource_states
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))

    start_time = time.time()
    final_loss = 0.0

    iterator = range(1, n_epochs + 1)
    if verbose:
        iterator = tqdm(iterator, desc="Training GRU")

    for epoch in iterator:
        model.train()
        optimizer.zero_grad()

        _, out_seq = model.forward_sequence(O_t, Z_t, Y_t)

        stage_logits = out_seq[:, :, :5]
        exfil_logits = out_seq[:, :, 5]

        loss = compute_loss(
            stage_logits=stage_logits,
            exfil_logits=exfil_logits,
            true_stages=S_t,
            exfil_labels=E_t,
            prev_stages=S_t if apply_mask_in_training else None,
            apply_mask_in_training=apply_mask_in_training
        )

        loss.backward()
        optimizer.step()

        final_loss = loss.item()

    training_time = time.time() - start_time

    return model, final_loss, training_time


def run_gru_inference(
    model: GRUStageEstimator,
    sim: SimulationResult,
    users: np.ndarray,
    apply_mask: bool = True,
    device: str = "cpu"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Run GRU inference on specified users.

    Args:
        model: Trained GRU model
        sim: Simulation result
        users: User IDs for inference
        apply_mask: Whether to apply automaton mask
        device: Device

    Returns:
        stage_probs: (n_users, n_days, 5)
        estimated_stages: (n_users, n_days)
        exfil_probs: (n_users, n_days)
        expected_times: (n_users, n_days)
        inference_time: seconds
    """
    import time

    model.eval()
    automaton = ThreatAutomaton()

    n_users = len(users)
    n_days = sim.config.n_days

    O = sim.observations[users]
    Z = sim.z_scores[users]
    Y = sim.user_resource_states[users] if model.use_resource_states else None

    O_t = torch.tensor(O, dtype=torch.float32, device=device)
    Z_t = torch.tensor(Z, dtype=torch.float32, device=device)
    Y_t = torch.tensor(Y, dtype=torch.float32, device=device) if Y is not None else None

    start_time = time.time()

    with torch.no_grad():
        _, out_seq = model.forward_sequence(O_t, Z_t, Y_t)

    out_np = out_seq.cpu().numpy()

    stage_probs = np.zeros((n_users, n_days, 5), dtype=np.float32)
    estimated_stages = np.zeros((n_users, n_days), dtype=np.int64)

    for i in range(n_users):
        prev_stage = 0
        for t in range(n_days):
            logits = out_np[i, t, :5]

            probs = compute_stage_probabilities_numpy(
                logits, prev_stage, automaton, apply_mask=apply_mask
            )
            stage_probs[i, t] = probs

            q_hat = int(np.argmax(probs))
            estimated_stages[i, t] = q_hat

            prev_stage = q_hat

    exfil_probs = 1.0 / (1.0 + np.exp(-out_np[:, :, 5]))

    # We'll compute these in the full detector function
    expected_times = np.zeros((n_users, n_days), dtype=np.float32)

    inference_time = time.time() - start_time

    return stage_probs, estimated_stages, exfil_probs, expected_times, inference_time


def _expected_times(stage_probs: np.ndarray, mean_times: np.ndarray) -> np.ndarray:
    """t_hat_u(t) of formula (12) for every user-day."""
    n_users, n_days = stage_probs.shape[:2]
    out = np.zeros((n_users, n_days), dtype=np.float32)
    for u in range(n_users):
        for t in range(n_days):
            out[u, t] = compute_expected_time(stage_probs[u, t], mean_times)
    return out


def gru_behavior_only_detector(
    sim: SimulationResult,
    train_users: np.ndarray,
    test_users: np.ndarray,
    seed: int = 0,
    apply_mask_inference: bool = True,
    device: str = "cpu",
    verbose: bool = False
) -> DetectorResult:
    """
    GRU, behavior only: stage estimator without resource states.

    Uses formulas (10)-(12) without y_u(t) in the input and WITHOUT the resource
    gate of (14): the alert score is P_u(t) alone.
    """
    model, final_loss, train_time = train_gru_detector(
        sim=sim,
        train_users=train_users,
        use_resource_states=False,
        apply_mask_in_training=False,
        seed=seed,
        device=device,
        verbose=verbose
    )

    all_users = np.arange(sim.config.n_users)
    stage_probs, estimated_stages, exfil_probs, _, inf_time = run_gru_inference(
        model=model,
        sim=sim,
        users=all_users,
        apply_mask=apply_mask_inference,
        device=device
    )

    train_insiders = set(train_users) & sim.insider_users
    mean_times = estimate_mean_times_to_exfil(
        sim.true_stages, sim.exfil_times, train_insiders
    )
    expected_times = _expected_times(stage_probs, mean_times)

    return DetectorResult(
        name="GRU, behavior only",
        scores=exfil_probs.astype(np.float32),
        estimated_stages=estimated_stages,
        stage_probs=stage_probs,
        exfil_probs=exfil_probs,
        expected_times=expected_times,
        training_loss=final_loss,
        n_parameters=model.count_parameters(),
        training_time=train_time,
        inference_time=inf_time,
        mean_times=mean_times,
    )


def proposed_system_detector(
    sim: SimulationResult,
    train_users: np.ndarray,
    test_users: np.ndarray,
    seed: int = 0,
    apply_mask_inference: bool = True,
    apply_mask_training: bool = False,
    device: str = "cpu",
    verbose: bool = False
) -> DetectorResult:
    """
    Proposed system: GRU with resource states and automaton constraint.

    Implements formulas (10)-(14):
    - (10) GRU hidden state with input [o_u(t), z_u(t)/5, y_u(t)]
    - (11) Stage probabilities with automaton mask (inference; affects q_hat only)
    - (12) P_u(t) and t_hat_u(t)
    - (13), (14) Alert: [P_u(t) >= b_2] * [max_{r in R'_u(t)} c(r) >= c_min] = 1
      Score = P * gate; b_2 is calibrated in the evaluation (training-half normals).
    """
    model, final_loss, train_time = train_gru_detector(
        sim=sim,
        train_users=train_users,
        use_resource_states=True,
        apply_mask_in_training=apply_mask_training,
        seed=seed,
        device=device,
        verbose=verbose
    )

    all_users = np.arange(sim.config.n_users)
    stage_probs, estimated_stages, exfil_probs, _, inf_time = run_gru_inference(
        model=model,
        sim=sim,
        users=all_users,
        apply_mask=apply_mask_inference,
        device=device
    )

    train_insiders = set(train_users) & sim.insider_users
    mean_times = estimate_mean_times_to_exfil(
        sim.true_stages, sim.exfil_times, train_insiders
    )
    expected_times = _expected_times(stage_probs, mean_times)

    return DetectorResult(
        name="Proposed system",
        scores=gated(sim, exfil_probs),
        estimated_stages=estimated_stages,
        stage_probs=stage_probs,
        exfil_probs=exfil_probs,
        expected_times=expected_times,
        training_loss=final_loss,
        n_parameters=model.count_parameters(),
        training_time=train_time,
        inference_time=inf_time,
        mean_times=mean_times,
    )


def build_early_warnings(
    sim: SimulationResult,
    result: DetectorResult,
    threshold: float,
    users: np.ndarray,
    first_day: int | None = None,
) -> List[EarlyWarning]:
    """
    Build the early-warning tuple (15) for every alert of the proposed system.

    For each (u, t) with score > b_2 the tuple I_u(t) = <q_hat, P, t_hat, R', X_u> is
    created. R'_u(t) is recomputed with `stages.resources_at_risk` (13) from the
    per-window graph D_t and the per-resource states, and the alert is re-checked with
    `stages.alert_condition` (14) as a consistency guard.
    """
    if result.stage_probs is None or result.exfil_probs is None or result.mean_times is None:
        return []
    if first_day is None:
        first_day = sim.config.profile_period

    warnings: List[EarlyWarning] = []
    c_min = sim.config.c_min
    for u in users:
        days = np.flatnonzero(result.scores[u] > threshold)
        for t in days:
            if t < first_day:
                continue
            users_t, res_t = sim.window_pairs[t]
            lo = np.searchsorted(users_t, u, side="left")
            hi = np.searchsorted(users_t, u, side="right")
            d_t = {(int(u), int(r)) for r in res_t[lo:hi]}
            states = {int(r): sim.resource_states[t, r, 1:] for r in res_t[lo:hi]}
            baselines = {int(r): sim.resource_baselines[r] for r in res_t[lo:hi]}
            at_risk = resources_at_risk(int(u), d_t, states, baselines, threshold=sim.config.b3)
            p = float(result.exfil_probs[u, t])
            assert alert_condition(p, at_risk, sim.resources, c_min=c_min, b_2=threshold), \
                "alert of the vectorised pipeline disagrees with alert_condition (14)"
            warnings.append(create_early_warning(
                int(u), int(t), result.stage_probs[u, t], p,
                result.mean_times, at_risk, sim.observations[u, t]
            ))
    return warnings


# =============================================================================
# Resource-State Rule (no learning)
# =============================================================================

def resource_state_rule_detector(
    sim: SimulationResult,
    train_users: np.ndarray,
    test_users: np.ndarray,
    seed: int = 0,
    device: str = "cpu",
    verbose: bool = False
) -> DetectorResult:
    """
    Resource-state rule: score = max over resources r accessed by u in the window
    with c(r) >= c_min of ||y_r(t) - y_r^0|| (normalised components 2-5, y_r^0 = mean
    over all profile days). No network. b_2 is calibrated in the evaluation.

    This is the (13) distance without the threshold b_3, and shows whether the
    network adds anything beyond the resource states themselves.
    """
    return DetectorResult(
        name="Resource-state rule",
        scores=sim.resource_rule_scores.astype(np.float32),
        estimated_stages=None,
        stage_probs=None,
        exfil_probs=None,
        expected_times=None
    )


# =============================================================================
# Isolation Forest
# =============================================================================

def isolation_forest_detector(
    sim: SimulationResult,
    train_users: np.ndarray,
    test_users: np.ndarray,
    seed: int = 0,
    device: str = "cpu",
    verbose: bool = False
) -> DetectorResult:
    """
    Isolation Forest on the daily vector [o, z/5, y_u(t)] (15 dims), 200 trees.

    Fit on the profile period of training users. Anomaly = -score_samples in (0, 1);
    the score is multiplied by the same gate (14) as the proposed system.
    """
    from sklearn.ensemble import IsolationForest

    n_users = sim.config.n_users
    n_days = sim.config.n_days
    profile_period = sim.config.profile_period

    features = flat_features(sim)
    train_features = features[np.asarray(train_users), :profile_period].reshape(-1, features.shape[-1])

    iso_forest = IsolationForest(
        n_estimators=200,
        contamination='auto',
        random_state=seed,
        n_jobs=-1
    )
    iso_forest.fit(train_features)

    anomaly = -iso_forest.score_samples(features.reshape(-1, features.shape[-1]))
    scores = gated(sim, anomaly.reshape(n_users, n_days))

    return DetectorResult(
        name="Isolation Forest",
        scores=scores,
        estimated_stages=None,
        stage_probs=None,
        exfil_probs=None,
        expected_times=None
    )


# =============================================================================
# Logistic Regression
# =============================================================================

def logistic_regression_detector(
    sim: SimulationResult,
    train_users: np.ndarray,
    test_users: np.ndarray,
    seed: int = 0,
    device: str = "cpu",
    verbose: bool = False
) -> DetectorResult:
    """
    Logistic regression on a 3-day window of [o, z/5, y_u(t)] (45 dims).

    Label: exfiltration within H days. Score = predicted probability times the same
    gate (14) as the proposed system.
    """
    from sklearn.linear_model import LogisticRegression

    n_users = sim.config.n_users
    n_days = sim.config.n_days
    window_size = 3

    daily = flat_features(sim)                       # (n_users, n_days, 15)
    d = daily.shape[-1]
    padded = np.concatenate(
        [np.zeros((n_users, window_size - 1, d), dtype=np.float32), daily], axis=1
    )
    windows = np.concatenate(
        [padded[:, k:k + n_days] for k in range(window_size)], axis=-1
    )                                                # (n_users, n_days, 3 * 15)

    tr = np.asarray(train_users)
    X_train = windows[tr].reshape(-1, windows.shape[-1])
    y_train = sim.exfil_labels[tr].reshape(-1)

    lr = LogisticRegression(
        random_state=seed,
        max_iter=1000,
        class_weight='balanced'
    )
    lr.fit(X_train, y_train)

    proba = lr.predict_proba(windows.reshape(-1, windows.shape[-1]))[:, 1]
    scores = gated(sim, proba.reshape(n_users, n_days))

    return DetectorResult(
        name="Logistic Regression",
        scores=scores,
        estimated_stages=None,
        stage_probs=None,
        exfil_probs=proba.reshape(n_users, n_days).astype(np.float32),
        expected_times=None
    )


# =============================================================================
# LSTM (same inputs, gate and mask as the proposed system)
# =============================================================================

class LSTMStageEstimator(nn.Module):
    """
    LSTM-based stage estimator.

    Same input as the GRU, [o_u(t), z_u(t)/5, y_u(t)], and the same two output heads
    (5 stage logits, 1 exfiltration logit); only the recurrent cell differs.
    """

    def __init__(
        self,
        n_behavior_features: int = 5,
        n_resource_features: int = 5,
        hidden_size: int = 16,
        use_resource_states: bool = True
    ):
        super().__init__()
        self.n_behavior_features = n_behavior_features
        self.n_resource_features = n_resource_features
        self.hidden_size = hidden_size
        self.use_resource_states = use_resource_states

        input_size = n_behavior_features * 2  # o_u(t) and z-scores
        if use_resource_states:
            input_size += n_resource_features

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )
        self.output_layer = nn.Linear(hidden_size, 6)

    def forward_sequence(
        self,
        observations: torch.Tensor,
        z_scores: torch.Tensor,
        resource_states: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            observations: (batch, seq_len, n_behavior_features)
            z_scores: (batch, seq_len, n_behavior_features), divided by 5 here as in the GRU
            resource_states: (batch, seq_len, n_resource_features) or None

        Returns:
            hidden_states: (batch, seq_len, hidden_size)
            outputs: (batch, seq_len, 6) - stage logits + exfil logit
        """
        if self.use_resource_states and resource_states is not None:
            x = torch.cat([observations, z_scores / 5.0, resource_states], dim=-1)
        else:
            x = torch.cat([observations, z_scores / 5.0], dim=-1)

        hidden_states, _ = self.lstm(x)
        outputs = self.output_layer(hidden_states)
        return hidden_states, outputs

    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def train_lstm_detector(
    sim: SimulationResult,
    train_users: np.ndarray,
    seed: int = 0,
    n_epochs: int = 400,
    lr: float = 0.02,
    device: str = "cpu",
    verbose: bool = False
) -> Tuple[LSTMStageEstimator, float, float]:
    """Train LSTM stage estimator (same loss and optimiser as the GRU)."""
    import time

    torch.manual_seed(seed)
    np.random.seed(seed)

    O = sim.observations[train_users]
    Z = sim.z_scores[train_users]
    Y = sim.user_resource_states[train_users]
    S = sim.true_stages[train_users]
    E = sim.exfil_labels[train_users]

    O_t = torch.tensor(O, dtype=torch.float32, device=device)
    Z_t = torch.tensor(Z, dtype=torch.float32, device=device)
    Y_t = torch.tensor(Y, dtype=torch.float32, device=device)
    S_t = torch.tensor(S, dtype=torch.long, device=device)
    E_t = torch.tensor(E, dtype=torch.float32, device=device)

    model = LSTMStageEstimator(
        n_behavior_features=N_BEHAVIOR_FEATURES,
        n_resource_features=N_USER_RESOURCE_FEATURES,
        hidden_size=sim.config.hidden_size,
        use_resource_states=True
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))

    start_time = time.time()
    final_loss = 0.0

    iterator = range(1, n_epochs + 1)
    if verbose:
        iterator = tqdm(iterator, desc="Training LSTM")

    for epoch in iterator:
        model.train()
        optimizer.zero_grad()

        _, out_seq = model.forward_sequence(O_t, Z_t, Y_t)

        loss = compute_loss(
            stage_logits=out_seq[:, :, :5],
            exfil_logits=out_seq[:, :, 5],
            true_stages=S_t,
            exfil_labels=E_t,
            prev_stages=None,
            apply_mask_in_training=False,
        )

        loss.backward()
        optimizer.step()
        final_loss = loss.item()

    training_time = time.time() - start_time
    return model, final_loss, training_time


def lstm_detector(
    sim: SimulationResult,
    train_users: np.ndarray,
    test_users: np.ndarray,
    seed: int = 0,
    device: str = "cpu",
    verbose: bool = False
) -> DetectorResult:
    """
    LSTM detector: same architecture as the GRU but with an LSTM cell.

    Same input [o, z/5, y], same loss, same automaton mask at inference (applied to q_hat
    only, as in the proposed system) and the same gate (14). Tests whether the specific
    recurrent cell matters.
    """
    import time

    model, final_loss, train_time = train_lstm_detector(
        sim=sim,
        train_users=train_users,
        seed=seed,
        device=device,
        verbose=verbose
    )

    model.eval()
    automaton = ThreatAutomaton()

    n_users = sim.config.n_users
    n_days = sim.config.n_days

    O_t = torch.tensor(sim.observations, dtype=torch.float32, device=device)
    Z_t = torch.tensor(sim.z_scores, dtype=torch.float32, device=device)
    Y_t = torch.tensor(sim.user_resource_states, dtype=torch.float32, device=device)

    start_time = time.time()

    with torch.no_grad():
        _, out_seq = model.forward_sequence(O_t, Z_t, Y_t)

    out_np = out_seq.cpu().numpy()

    stage_probs = np.zeros((n_users, n_days, 5), dtype=np.float32)
    estimated_stages = np.zeros((n_users, n_days), dtype=np.int64)

    for i in range(n_users):
        prev_stage = 0
        for t in range(n_days):
            probs = compute_stage_probabilities_numpy(
                out_np[i, t, :5], prev_stage, automaton, apply_mask=True
            )
            stage_probs[i, t] = probs
            q_hat = int(np.argmax(probs))
            estimated_stages[i, t] = q_hat
            prev_stage = q_hat

    exfil_probs = 1.0 / (1.0 + np.exp(-out_np[:, :, 5]))

    train_insiders = set(train_users) & sim.insider_users
    mean_times = estimate_mean_times_to_exfil(
        sim.true_stages, sim.exfil_times, train_insiders
    )
    expected_times = _expected_times(stage_probs, mean_times)

    inference_time = time.time() - start_time

    return DetectorResult(
        name="LSTM",
        scores=gated(sim, exfil_probs),
        estimated_stages=estimated_stages,
        stage_probs=stage_probs,
        exfil_probs=exfil_probs,
        expected_times=expected_times,
        training_loss=final_loss,
        n_parameters=model.count_parameters(),
        training_time=train_time,
        inference_time=inference_time,
        mean_times=mean_times,
    )


# =============================================================================
# =============================================================================

def run_all_detectors(
    sim: SimulationResult,
    train_users: np.ndarray,
    test_users: np.ndarray,
    seed: int = 0,
    device: str = "cpu",
    verbose: bool = False
) -> Dict[str, DetectorResult]:
    """Run all nine detectors on the simulation data."""
    kw = dict(train_users=train_users, test_users=test_users, seed=seed,
              device=device, verbose=verbose)
    results: Dict[str, DetectorResult] = {}
    results["DLP rule"] = dlp_rule_detector(sim)
    results["Daily anomaly score"] = daily_anomaly_detector(sim)
    results["Rule-based automaton"] = rule_based_automaton_detector(sim)
    results["GRU, behavior only"] = gru_behavior_only_detector(sim, **kw)
    results["Proposed system"] = proposed_system_detector(sim, **kw)
    results["Resource-state rule"] = resource_state_rule_detector(sim, **kw)
    results["Isolation Forest"] = isolation_forest_detector(sim, **kw)
    results["Logistic Regression"] = logistic_regression_detector(sim, **kw)
    results["LSTM"] = lstm_detector(sim, **kw)
    return results


def run_robustness_detectors(
    sim: SimulationResult,
    train_users: np.ndarray,
    test_users: np.ndarray,
    seed: int = 0,
    device: str = "cpu",
    verbose: bool = False
) -> Dict[str, DetectorResult]:
    """Run only the 6 detectors needed for robustness testing."""
    kw = dict(train_users=train_users, test_users=test_users, seed=seed,
              device=device, verbose=verbose)
    results: Dict[str, DetectorResult] = {}
    results["GRU, behavior only"] = gru_behavior_only_detector(sim, **kw)
    results["Proposed system"] = proposed_system_detector(sim, **kw)
    results["Resource-state rule"] = resource_state_rule_detector(sim, **kw)
    results["Isolation Forest"] = isolation_forest_detector(sim, **kw)
    results["Logistic Regression"] = logistic_regression_detector(sim, **kw)
    results["LSTM"] = lstm_detector(sim, **kw)
    return results
