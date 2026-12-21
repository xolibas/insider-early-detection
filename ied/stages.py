"""
Processing stages for the insider threat detection system.

Implements formulas (10) to (15) from the IDAACS 2027 paper:
- GRU hidden state h_u(t) (10)
- Stage probabilities with automaton mask p_{u,j}(t) (11)
- Exfiltration probability P_u(t) and expected time t_hat_u(t) (12)
- Resources at risk R'_u(t) (13)
- Alert condition (14)
- Early warning tuple I_u(t) (15)
"""

from __future__ import annotations

from typing import NamedTuple, Set, Dict, List, Tuple
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import (
    ThreatAutomaton,
    Resource,
    Event,
    N_BEHAVIOR_FEATURES,
)


# Number of resource state features (from formula 4)
# y_r(t) = (c(r), deg_G(r), d(r,t), v(r,t), g(r,t))
N_RESOURCE_STATE_FEATURES = 5  # c(r), deg, d, v, g

# y_u(t) has 5 components. Mode "per_resource": componentwise max of y_r(t) over accessed
# resources. Mode "user_counts": max c, max deg, then the user's own copy/archive/permission
# counts (scaled).
N_USER_RESOURCE_FEATURES = 5


# =============================================================================
# Formula (10): GRU hidden state h_u(t) = GRU(h_u(t-1), o_u(t), y_u(t))
# =============================================================================

class GRUStageEstimator(nn.Module):
    """
    Formula (10): GRU hidden state update

    h_u(t) = GRU(h_u(t-1), o_u(t), y_u(t))

    where h_u(t) is the hidden state vector of user u at time t,
    h_u(0) = 0, GRU is the update function, and y_u(t) is the user's
    resource state, which has two modes (SimulationConfig.resource_state_mode):
    - "per_resource": componentwise maximum of y_r(t) over the resources
      accessed by the user;
    - "user_counts": max c(r), max deg(r) over accessed resources, then the
      user's own copy/archive/permission counts (fixed scaling).

    Implementation detail: the cell input is the 15-dimensional vector
    [o_u(t), z_u(t)/5, y_u(t)] (binary indicators, scaled z-scores, resource state).

    The network outputs:
    - 5 logits for stage probabilities (formula 11)
    - 1 logit for exfiltration probability (formula 12)
    """

    def __init__(
        self,
        n_behavior_features: int = N_BEHAVIOR_FEATURES,
        n_resource_features: int = N_USER_RESOURCE_FEATURES,
        hidden_size: int = 16,
        use_resource_states: bool = True
    ):
        """
        Initialize the GRU stage estimator.

        Args:
            n_behavior_features: Number of behavioral features (m in o_u(t))
            n_resource_features: Number of resource state features (in y_u(t))
            hidden_size: GRU hidden state dimension
            use_resource_states: Whether to include y_u(t) in input
        """
        super().__init__()

        self.n_behavior_features = n_behavior_features
        self.n_resource_features = n_resource_features
        self.hidden_size = hidden_size
        self.use_resource_states = use_resource_states

        # Input: o_u(t) indicators + z-scores + optionally y_u(t)
        # We use both binary indicators and continuous z-scores
        input_size = n_behavior_features * 2  # indicators + z-scores
        if use_resource_states:
            input_size += n_resource_features

        self.input_size = input_size

        self.gru = nn.GRUCell(input_size, hidden_size)

        self.output = nn.Linear(hidden_size, ThreatAutomaton.N_STAGES + 1)

    def forward(
        self,
        h_prev: torch.Tensor,
        o: torch.Tensor,
        z: torch.Tensor,
        y: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Formula (10): Single step GRU update.

        Args:
            h_prev: Previous hidden state h_u(t-1), shape (batch, hidden_size)
            o: Observation vector o_u(t), shape (batch, n_behavior_features)
            z: Z-scores, shape (batch, n_behavior_features)
            y: Resource state y_u(t), shape (batch, n_resource_features) or None

        Returns:
            h: Updated hidden state h_u(t), shape (batch, hidden_size)
            out: Output logits, shape (batch, 6) [5 stages + 1 P_u]
        """
        if self.use_resource_states and y is not None:
            x = torch.cat([o, z / 5.0, y], dim=-1)  # Normalize z-scores
        else:
            x = torch.cat([o, z / 5.0], dim=-1)

        h = self.gru(x, h_prev)

        out = self.output(h)

        return h, out

    def forward_sequence(
        self,
        o_seq: torch.Tensor,
        z_seq: torch.Tensor,
        y_seq: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process a sequence of observations.

        Args:
            o_seq: Observations, shape (batch, seq_len, n_behavior_features)
            z_seq: Z-scores, shape (batch, seq_len, n_behavior_features)
            y_seq: Resource states, shape (batch, seq_len, n_resource_features) or None

        Returns:
            h_seq: Hidden states, shape (batch, seq_len, hidden_size)
            out_seq: Output logits, shape (batch, seq_len, 6)
        """
        batch_size, seq_len, _ = o_seq.shape
        device = o_seq.device

        h = torch.zeros(batch_size, self.hidden_size, device=device)
        h_list = []
        out_list = []

        for t in range(seq_len):
            o_t = o_seq[:, t, :]
            z_t = z_seq[:, t, :]
            y_t = y_seq[:, t, :] if y_seq is not None else None

            h, out = self.forward(h, o_t, z_t, y_t)
            h_list.append(h)
            out_list.append(out)

        h_seq = torch.stack(h_list, dim=1)
        out_seq = torch.stack(out_list, dim=1)

        return h_seq, out_seq

    def count_parameters(self) -> int:
        """Count the number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# =============================================================================
# Formula (11): Stage probabilities with automaton mask
# =============================================================================

def compute_stage_probabilities(
    logits: torch.Tensor,
    prev_stages: torch.Tensor,
    automaton: ThreatAutomaton | None = None,
    apply_mask: bool = True
) -> torch.Tensor:
    """
    Formula (11): Stage probabilities with automaton mask

    p_{u,j}(t) = [q_j ∈ Q_u(t)] * exp(V_j h_u(t)) / sum_{q_i ∈ Q_u(t)} exp(V_i h_u(t))

    where Q_u(t) = f(q_hat_u(t-1), o_u(t)) is the set of admissible stages.

    The stages forbidden by the automaton receive zero probability.

    Args:
        logits: Raw stage logits from GRU output, shape (batch, 5)
        prev_stages: Previous estimated stages q_hat_u(t-1), shape (batch,)
        automaton: Threat automaton (uses default if None)
        apply_mask: Whether to apply the automaton mask

    Returns:
        probs: Stage probabilities, shape (batch, 5), sums to 1
    """
    if automaton is None:
        automaton = ThreatAutomaton()

    batch_size = logits.shape[0]
    device = logits.device

    if not apply_mask:
        return F.softmax(logits, dim=-1)

    masks = []
    for i in range(batch_size):
        prev = int(prev_stages[i].item())
        mask = automaton.get_admissible_mask(prev)
        masks.append(mask)

    mask_tensor = torch.tensor(np.stack(masks), device=device, dtype=logits.dtype)

    masked_logits = logits.clone()
    masked_logits[mask_tensor == 0] = float('-inf')

    # Softmax over admissible stages
    probs = F.softmax(masked_logits, dim=-1)

    # Handle edge case where all are -inf (shouldn't happen with proper automaton)
    probs = torch.nan_to_num(probs, nan=0.0)

    return probs


def compute_stage_probabilities_numpy(
    logits: np.ndarray,
    prev_stage: int,
    automaton: ThreatAutomaton | None = None,
    apply_mask: bool = True
) -> np.ndarray:
    """
    NumPy version of compute_stage_probabilities for inference.

    Args:
        logits: Raw stage logits, shape (5,)
        prev_stage: Previous estimated stage
        automaton: Threat automaton
        apply_mask: Whether to apply mask

    Returns:
        probs: Stage probabilities, shape (5,)
    """
    if automaton is None:
        automaton = ThreatAutomaton()

    if not apply_mask:
        exp_logits = np.exp(logits - logits.max())
        return exp_logits / exp_logits.sum()

    mask = automaton.get_admissible_mask(prev_stage)

    masked_logits = logits.copy()
    masked_logits[mask == 0] = -np.inf

    exp_logits = np.exp(masked_logits - np.nanmax(masked_logits[mask == 1]))
    exp_logits[mask == 0] = 0

    total = exp_logits.sum()
    if total > 0:
        return exp_logits / total
    else:
        # Fallback: uniform over admissible
        probs = mask / mask.sum()
        return probs


# =============================================================================
# Formula (12): P_u(t) and expected time t_hat_u(t)
# =============================================================================

def compute_exfil_probability(logit: torch.Tensor | float) -> torch.Tensor | float:
    """
    Formula (12): Probability of exfiltration within horizon H days

    P_u(t) = (1 + exp(-V_5 h_u(t)))^{-1} = sigmoid(V_5 h_u(t))

    Args:
        logit: V_5 h_u(t), scalar or tensor

    Returns:
        P_u(t) ∈ [0, 1]
    """
    if isinstance(logit, torch.Tensor):
        return torch.sigmoid(logit)
    else:
        return 1.0 / (1.0 + np.exp(-logit))


def compute_expected_time(
    stage_probs: np.ndarray,
    mean_times: np.ndarray
) -> float:
    """
    Formula (12): Expected time to exfiltration

    t_hat_u(t) = sum_{j=1}^{4} p_{u,j}(t) * l_j / sum_{j=1}^{4} p_{u,j}(t)

    where l_j is the mean time from stage q_j to exfiltration.

    Note: We sum over stages 1-4 (not q_0), as q_0 is normal work.

    Args:
        stage_probs: Probabilities p_{u,j}(t) for j=0..4, shape (5,)
        mean_times: Mean times l_j for j=0..4, shape (5,)

    Returns:
        t_hat_u(t): Expected time to exfiltration in days
    """
    probs_threat = stage_probs[1:5]  # q_1 to q_4
    times_threat = mean_times[1:5]

    prob_sum = probs_threat.sum()
    if prob_sum > 1e-8:
        return float(np.dot(probs_threat, times_threat) / prob_sum)
    else:
        return float(mean_times[1])  # Default to l_1


def estimate_mean_times_to_exfil(
    true_stages: np.ndarray,
    exfil_times: Dict[int, int],
    insider_users: Set[int]
) -> np.ndarray:
    """
    Estimate l_j: mean remaining days to exfiltration from stage q_j.

    Uses labeled insider data from training set.

    Args:
        true_stages: True stage labels, shape (n_users, n_days)
        exfil_times: Dict mapping insider user_id -> exfiltration day t_e
        insider_users: Set of insider user IDs

    Returns:
        l: Mean times for each stage, shape (5,)
    """
    times_per_stage = {j: [] for j in range(ThreatAutomaton.N_STAGES)}

    for u in insider_users:
        if u not in exfil_times:
            continue
        t_e = exfil_times[u]

        for t in range(t_e + 1):
            stage = true_stages[u, t]
            remaining = t_e - t
            times_per_stage[stage].append(remaining)

    l = np.zeros(ThreatAutomaton.N_STAGES, dtype=np.float32)
    for j in range(ThreatAutomaton.N_STAGES):
        if times_per_stage[j]:
            l[j] = np.mean(times_per_stage[j])
        else:
            l[j] = max(0, 10 - j * 2)  # Rough estimate

    return l


# =============================================================================
# Formula (13): Resources at risk R'_u(t)
# =============================================================================

def resources_at_risk(
    user_id: int,
    D_t: Set[Tuple[int, int]],
    resource_states: Dict[int, np.ndarray],
    baseline_states: Dict[int, np.ndarray],
    threshold: float = 2.0
) -> Set[int]:
    """
    Formula (13): Resources at risk

    R'_u(t) = {r | (u, r) ∈ D_t ∧ ||y_r(t) - y_r^0|| > b_3}

    where y_r^0 is the baseline state (mean over profile period) and b_3 is threshold.

    Args:
        user_id: User ID
        D_t: Access relation at time t
        resource_states: Current resource states y_r(t)
        baseline_states: Baseline states y_r^0 (same components as resource_states)
        threshold: b_3 threshold (fixed at 2.0, equal to b_1)

    Returns:
        R'_u(t): Set of resource IDs at risk
    """
    at_risk = set()

    for (u, r) in D_t:
        if u != user_id:
            continue

        if r not in resource_states or r not in baseline_states:
            continue

        y_r = resource_states[r]
        y_r_0 = baseline_states[r]

        deviation = np.linalg.norm(y_r - y_r_0)

        if deviation > threshold:
            at_risk.add(r)

    return at_risk


def resources_at_risk_simple(
    user_resource_state: np.ndarray,
    baseline: np.ndarray,
    threshold: float = 1.0
) -> bool:
    """
    Simplified check: does user's aggregated resource state deviate from baseline?

    Args:
        user_resource_state: y_u(t), shape (4,) or (5,)
        baseline: y_u^0 baseline, same shape
        threshold: b_3

    Returns:
        True if ||y_u(t) - y_u^0|| > b_3
    """
    # For simplicity, check if any component (excluding confidentiality) deviates
    # This checks copies, archives, permission changes
    if len(user_resource_state) >= 4:
        return bool(np.any(user_resource_state[1:] > 0))  # Any activity beyond baseline
    return False


# =============================================================================
# Formula (14): Alert condition
# =============================================================================

def alert_condition(
    P_u: float,
    resources_at_risk_set: Set[int],
    resources: Dict[int, Resource],
    c_min: float = 0.8,
    b_2: float = 0.5
) -> bool:
    """
    Formula (14): Alert condition

    [P_u(t) >= b_2] * [max_{r ∈ R'_u(t)} c(r) >= c_min] = 1

    An alert is raised when BOTH conditions are met:
    1. Exfiltration probability exceeds threshold b_2
    2. At least one resource at risk has confidentiality >= c_min

    Args:
        P_u: Exfiltration probability P_u(t)
        resources_at_risk_set: R'_u(t) set of resource IDs
        resources: Dict mapping resource_id -> Resource
        c_min: Minimum confidentiality level for alert (default: 0.8)
        b_2: Probability threshold (calibrated to 5% FPR)

    Returns:
        True if alert should be raised
    """
    prob_condition = P_u >= b_2

    if not resources_at_risk_set:
        conf_condition = False
    else:
        max_conf = max(
            resources.get(r, Resource(r, 0.0)).confidentiality
            for r in resources_at_risk_set
        )
        conf_condition = max_conf >= c_min

    return prob_condition and conf_condition


def alert_condition_simple(
    P_u: float,
    max_confidentiality: float,
    has_risk_activity: bool,
    c_min: float = 0.8,
    b_2: float = 0.5
) -> bool:
    """
    Simplified alert condition for array processing.

    Formula (14): [P_u(t) >= b_2] * [max c(r) >= c_min] = 1

    Args:
        P_u: Exfiltration probability
        max_confidentiality: Maximum confidentiality of accessed resources
        has_risk_activity: Whether there's risky resource activity
        c_min: Confidentiality threshold
        b_2: Probability threshold

    Returns:
        True if alert condition is met
    """
    prob_condition = P_u >= b_2
    conf_condition = (max_confidentiality >= c_min) and has_risk_activity

    return prob_condition and conf_condition


# =============================================================================
# Formula (15): Early warning tuple I_u(t)
# =============================================================================

class EarlyWarning(NamedTuple):
    """
    Formula (15): Early warning tuple

    I_u(t) = <q_hat_u(t), P_u(t), t_hat_u(t), R'_u(t), X_u(t)>

    where:
    - q_hat_u(t) is the most probable stage
    - P_u(t) is the probability of exfiltration within H days
    - t_hat_u(t) is the expected time to exfiltration
    - R'_u(t) is the set of resources at risk
    - X_u(t) = {i | o_i(u, t) = 1} is the set of triggered indicators
    """
    user_id: int
    time: int
    estimated_stage: int           # q_hat_u(t)
    exfil_probability: float       # P_u(t)
    expected_time: float           # t_hat_u(t)
    resources_at_risk: Set[int]    # R'_u(t)
    triggered_indicators: Set[int] # X_u(t)

    def __repr__(self) -> str:
        stage_name = ThreatAutomaton.STAGE_NAMES.get(self.estimated_stage, "unknown")
        return (
            f"EarlyWarning(user={self.user_id}, t={self.time}, "
            f"stage={stage_name}, P={self.exfil_probability:.3f}, "
            f"t_hat={self.expected_time:.1f}d, "
            f"|R'|={len(self.resources_at_risk)}, |X|={len(self.triggered_indicators)})"
        )


def create_early_warning(
    user_id: int,
    t: int,
    stage_probs: np.ndarray,
    P_u: float,
    mean_times: np.ndarray,
    resources_at_risk_set: Set[int],
    observation: np.ndarray
) -> EarlyWarning:
    """
    Create an early warning tuple from computed values.

    Args:
        user_id: User ID
        t: Time
        stage_probs: Stage probabilities, shape (5,)
        P_u: Exfiltration probability
        mean_times: Mean times l_j, shape (5,)
        resources_at_risk_set: R'_u(t)
        observation: o_u(t), shape (m,)

    Returns:
        EarlyWarning tuple
    """
    q_hat = int(np.argmax(stage_probs))

    # Expected time
    t_hat = compute_expected_time(stage_probs, mean_times)

    # Triggered indicators
    X_u = {i for i, o_i in enumerate(observation) if o_i > 0.5}

    return EarlyWarning(
        user_id=user_id,
        time=t,
        estimated_stage=q_hat,
        exfil_probability=P_u,
        expected_time=t_hat,
        resources_at_risk=resources_at_risk_set,
        triggered_indicators=X_u
    )


# =============================================================================
# Training utilities
# =============================================================================

def compute_loss(
    stage_logits: torch.Tensor,
    exfil_logits: torch.Tensor,
    true_stages: torch.Tensor,
    exfil_labels: torch.Tensor,
    prev_stages: torch.Tensor | None = None,
    apply_mask_in_training: bool = False,
    ce_weight: float = 1.0,
    bce_weight: float = 2.0
) -> torch.Tensor:
    """
    Compute training loss for the GRU stage estimator.

    Loss = CE(stage predictions, true stages) + weight * BCE(P_u, exfil labels)

    Args:
        stage_logits: Raw stage logits, shape (batch, seq_len, 5)
        exfil_logits: Exfiltration logits, shape (batch, seq_len)
        true_stages: True stage labels, shape (batch, seq_len)
        exfil_labels: Binary labels for exfiltration within H days, shape (batch, seq_len)
        prev_stages: Previous true stages for teacher forcing (if mask in training)
        apply_mask_in_training: Whether to apply automaton mask during training
        ce_weight: Weight for cross-entropy loss
        bce_weight: Weight for binary cross-entropy loss

    Returns:
        Total loss
    """
    batch_size, seq_len, n_stages = stage_logits.shape

    if apply_mask_in_training and prev_stages is not None:
        automaton = ThreatAutomaton()
        masked_logits = stage_logits.clone()

        for t in range(seq_len):
            if t == 0:
                prev = torch.zeros(batch_size, dtype=torch.long, device=stage_logits.device)
            else:
                prev = prev_stages[:, t - 1]

            for i in range(batch_size):
                mask = automaton.get_admissible_mask(int(prev[i].item()))
                mask_tensor = torch.tensor(mask, device=stage_logits.device)
                masked_logits[i, t, mask_tensor == 0] = float('-inf')

        log_probs = F.log_softmax(masked_logits, dim=-1)
    else:
        # Standard cross-entropy without mask
        log_probs = F.log_softmax(stage_logits, dim=-1)

    # Cross-entropy loss for stages
    ce_loss = F.nll_loss(
        log_probs.view(-1, n_stages),
        true_stages.view(-1),
        reduction='mean'
    )

    # Binary cross-entropy for exfiltration probability
    bce_loss = F.binary_cross_entropy_with_logits(
        exfil_logits,
        exfil_labels.float(),
        reduction='mean'
    )

    return ce_weight * ce_loss + bce_weight * bce_loss
