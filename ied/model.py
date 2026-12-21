"""
Formal model of the system for early detection of insider threats.

Implements formulas (1) to (9) from the IDAACS 2027 paper:
- System tuple S (1)
- Event structure E (2)
- Access relation and bipartite graph (3)
- Resource state vector y_r(t) (4)
- Sliding window W_u(t) (5)
- Iverson indicator o_i(u, t) (6)
- Observation vector o_u(t) (7)
- Automaton M (8)
- Admissibility condition (9)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple, Set, Dict, List, Tuple, FrozenSet
from collections import defaultdict
import numpy as np


# =============================================================================
# Formula (1): System tuple S = <U, K, Z, R, A, E, D, M>
# =============================================================================

@dataclass
class SystemConfig:
    """
    Formula (1): System tuple S = <U, K, Z, R, A, E, D, M>

    where U is the set of users, K is the set of roles, Z is the role assignment
    relation, R is the set of resources, A is the set of action types, E is the
    set of events, D is the family of access relations, and M is the automaton.

    Attributes:
        n_users: Number of users |U|
        n_roles: Number of roles |K|
        role_assignment: Dict mapping user_id -> role_id (Z relation)
        n_resources: Number of resources |R|
        action_types: Set of action types A = {read, copy, archive, permission_change, transfer}
    """
    n_users: int
    n_roles: int
    role_assignment: Dict[int, int]  # Z: user_id -> role_id
    n_resources: int
    action_types: FrozenSet[str] = field(default_factory=lambda: frozenset({
        "read", "copy", "archive", "permission_change", "transfer"
    }))

    # Deviation from paper: one role per user (paper allows multiple via Z ⊆ U × K)


# =============================================================================
# Formula (2): Event e = (t, u, r, a) ∈ T × U × R × A
# =============================================================================

class Event(NamedTuple):
    """
    Formula (2): Event e = (t, u, r, a)

    where t ∈ T is the discrete time (day), u ∈ U is the user, r ∈ R is the
    resource, and a ∈ A is the action type.

    This structure makes logs from different sources comparable.
    """
    t: int        # Time (day index)
    u: int        # User ID
    r: int        # Resource ID
    a: str        # Action type: read, copy, archive, permission_change, transfer

    is_off_hours: bool = False  # Whether the event occurred outside business hours


@dataclass
class Resource:
    """
    Information resource with confidentiality level.

    Attributes:
        resource_id: Unique identifier
        confidentiality: c(r) ∈ [0, 1], set by data classification policy
    """
    resource_id: int
    confidentiality: float  # c(r) ∈ [0, 1]

    def __post_init__(self):
        if not 0.0 <= self.confidentiality <= 1.0:
            raise ValueError(f"Confidentiality must be in [0, 1], got {self.confidentiality}")


# =============================================================================
# Formula (3): Access relation D_t and bipartite graph G_t = (U ∪ R, D_t)
# =============================================================================

def build_access_graph(
    events: List[Event],
    t: int,
    window_start: int | None = None
) -> Tuple[Set[Tuple[int, int]], Dict[int, Set[int]], Dict[int, Set[int]]]:
    """
    Formula (3): Access relation D_t and bipartite graph G_t = (U ∪ R, D_t)

    D_t = {(u, r) | ∃(t', u, r, a) ∈ E_t}

    where E_t is the set of events in the observation window ending at t.

    Args:
        events: List of all events
        t: Current time (end of window)
        window_start: Start of observation window (if None, uses all events up to t)

    Returns:
        D_t: Set of (user_id, resource_id) pairs (access relation)
        user_to_resources: Dict mapping user_id -> set of resource_ids
        resource_to_users: Dict mapping resource_id -> set of user_ids (degree computation)
    """
    if window_start is None:
        window_start = 0

    D_t: Set[Tuple[int, int]] = set()
    user_to_resources: Dict[int, Set[int]] = defaultdict(set)
    resource_to_users: Dict[int, Set[int]] = defaultdict(set)

    for e in events:
        if window_start <= e.t <= t:
            D_t.add((e.u, e.r))
            user_to_resources[e.u].add(e.r)
            resource_to_users[e.r].add(e.u)

    return D_t, dict(user_to_resources), dict(resource_to_users)


# =============================================================================
# Formula (4): Resource state vector y_r(t) = (c(r), deg_G(r), d_r(t), v_r(t), g_r(t))
# =============================================================================

def compute_resource_state(
    resource: Resource,
    events: List[Event],
    t: int,
    resource_to_users: Dict[int, Set[int]] | None = None,
    window_start: int = 0
) -> np.ndarray:
    """
    Formula (4): Resource state vector y_r(t) = (c(r), deg_G(r), d_r(t), v_r(t), g_r(t))

    where:
    - c(r) ∈ [0, 1] is the confidentiality level
    - deg_G(r) is the degree of vertex r in G_t (number of users who accessed it)
    - d_r(t) is the number of created copies
    - v_r(t) is the volume moved to intermediate storage (archives)
    - g_r(t) is the number of permission changes

    Args:
        resource: Resource object with confidentiality level
        events: List of all events
        t: Current time
        resource_to_users: Pre-computed mapping (if available)
        window_start: Start of window for counting

    Returns:
        y_r(t): 5-dimensional state vector
    """
    r_id = resource.resource_id

    c_r = resource.confidentiality

    if resource_to_users is not None:
        deg_r = len(resource_to_users.get(r_id, set()))
    else:
        users_accessed = set()
        for e in events:
            if e.r == r_id and window_start <= e.t <= t:
                users_accessed.add(e.u)
        deg_r = len(users_accessed)

    d_r = 0  # copies
    v_r = 0  # archives (volume moved to staging)
    g_r = 0  # permission changes

    for e in events:
        if e.r == r_id and window_start <= e.t <= t:
            if e.a == "copy":
                d_r += 1
            elif e.a == "archive":
                v_r += 1
            elif e.a == "permission_change":
                g_r += 1

    return np.array([c_r, deg_r, d_r, v_r, g_r], dtype=np.float32)


# =============================================================================
# Formula (5): Sliding window W_u(t) = {(t', u, r, a) ∈ E | t - n < t' <= t}
# =============================================================================

def sliding_window(
    events: List[Event],
    user_id: int,
    t: int,
    n: int = 1
) -> List[Event]:
    """
    Formula (5): Sliding window W_u(t) = {(t', u, r, a) ∈ E | t - n < t' <= t}

    The set of events of user u in the window ending at time t with length n days.

    Args:
        events: List of all events
        user_id: User ID (u)
        t: Current time (end of window)
        n: Window length in days (default: 1 for daily observations)

    Returns:
        W_u(t): List of events in the window
    """
    window_start = t - n
    return [e for e in events if e.u == user_id and window_start < e.t <= t]


# =============================================================================
# Formula (6): Iverson indicator o_i(u, t) = [(x_i(W_u(t)) - x^0_{k,i}) / s_{k,i} > b_1]
# =============================================================================

def compute_indicator(
    feature_value: float,
    role_mean: float,
    role_std: float,
    threshold: float = 2.0
) -> int:
    """
    Formula (6): Iverson indicator o_i(u, t) = [(x_i(W_u(t)) - x^0_{k,i}) / s_{k,i} > b_1]

    where:
    - x_i(W_u(t)) is the value of feature i in the window
    - x^0_{k,i} is the mean of feature i for role k
    - s_{k,i} is the standard deviation of feature i for role k
    - b_1 is the deviation threshold
    - [·] is Iverson notation: 1 if condition holds, 0 otherwise

    Args:
        feature_value: x_i(W_u(t))
        role_mean: x^0_{k,i}
        role_std: s_{k,i} (minimum 0.5 to avoid division issues)
        threshold: b_1 (default: 2.0)

    Returns:
        o_i(u, t) ∈ {0, 1}
    """
    std = max(role_std, 0.5)
    z_score = (feature_value - role_mean) / std
    return 1 if z_score > threshold else 0


def compute_z_score(
    feature_value: float,
    role_mean: float,
    role_std: float
) -> float:
    """
    Compute z-score for a feature value (used for continuous scoring).

    Args:
        feature_value: x_i(W_u(t))
        role_mean: x^0_{k,i}
        role_std: s_{k,i}

    Returns:
        z-score (can be positive or negative)
    """
    std = max(role_std, 0.5)
    return (feature_value - role_mean) / std


# =============================================================================
# Feature extraction from events
# =============================================================================

# Feature indices
FEATURE_OFF_HOURS = 0      # Off-hour logons
FEATURE_NEW_RESOURCES = 1  # New resources accessed
FEATURE_COPIES = 2         # Copy operations
FEATURE_ARCHIVES = 3       # Archive operations
FEATURE_TRANSFERS = 4      # External transfers

N_BEHAVIOR_FEATURES = 5


def extract_features_from_window(
    window_events: List[Event],
    user_id: int,
    t: int,
    historical_resources: Set[int] | None = None
) -> np.ndarray:
    """
    Extract the m=5 behavioral features from events in a window.

    Features (from Section V of the paper):
    1. Off-hour logons count
    2. New resources accessed (not seen before by this user)
    3. Copy operations count
    4. Archive operations count
    5. External transfer operations count

    Args:
        window_events: Events in W_u(t)
        user_id: User ID
        t: Current time
        historical_resources: Set of resources the user accessed before this window

    Returns:
        x(W_u(t)): 5-dimensional feature vector
    """
    if historical_resources is None:
        historical_resources = set()

    off_hours = 0
    new_resources = set()
    copies = 0
    archives = 0
    transfers = 0

    for e in window_events:
        if e.is_off_hours:
            off_hours += 1

        if e.r not in historical_resources:
            new_resources.add(e.r)

        if e.a == "copy":
            copies += 1
        elif e.a == "archive":
            archives += 1
        elif e.a == "transfer":
            transfers += 1

    return np.array([
        off_hours,
        len(new_resources),
        copies,
        archives,
        transfers
    ], dtype=np.float32)


# =============================================================================
# Formula (7): Observation vector o_u(t) = (o_1(u,t), ..., o_m(u,t)) ∈ {0,1}^m
# =============================================================================

@dataclass
class RoleProfile:
    """
    Profile of normal behavior for a role, estimated from historical data.

    Contains mean and std for each of the m features.
    """
    role_id: int
    means: np.ndarray   # x^0_{k,i} for i = 1..m
    stds: np.ndarray    # s_{k,i} for i = 1..m

    def __post_init__(self):
        if len(self.means) != N_BEHAVIOR_FEATURES:
            raise ValueError(f"Expected {N_BEHAVIOR_FEATURES} features, got {len(self.means)}")
        if len(self.stds) != N_BEHAVIOR_FEATURES:
            raise ValueError(f"Expected {N_BEHAVIOR_FEATURES} features, got {len(self.stds)}")


def observation_vector(
    feature_values: np.ndarray,
    profile: RoleProfile,
    threshold: float = 2.0
) -> np.ndarray:
    """
    Formula (7): Observation vector o_u(t) = (o_1(u,t), ..., o_m(u,t)) ∈ {0,1}^m

    Combines the indicators (6) for all m features.

    Args:
        feature_values: x(W_u(t)) - feature vector from the window
        profile: Role profile with means and stds
        threshold: b_1 deviation threshold (default: 2.0)

    Returns:
        o_u(t) ∈ {0, 1}^m
    """
    m = len(feature_values)
    o = np.zeros(m, dtype=np.float32)

    for i in range(m):
        o[i] = compute_indicator(
            feature_values[i],
            profile.means[i],
            profile.stds[i],
            threshold
        )

    return o


def compute_z_scores(
    feature_values: np.ndarray,
    profile: RoleProfile
) -> np.ndarray:
    """
    Compute z-scores for all features (continuous version of indicators).

    Args:
        feature_values: x(W_u(t))
        profile: Role profile

    Returns:
        z-scores for all features
    """
    z = np.zeros(len(feature_values), dtype=np.float32)
    for i in range(len(feature_values)):
        z[i] = compute_z_score(
            feature_values[i],
            profile.means[i],
            profile.stds[i]
        )
    return z


# =============================================================================
# Formulas (8) and (9): Automaton M and admissibility condition
# =============================================================================

class ThreatAutomaton:
    """
    Formula (8): Automaton M = <Q, {0,1}^m, f, q_0, F>

    where:
    - Q = {q_0, q_1, q_2, q_3, q_4} is the set of stages
    - {0,1}^m is the input alphabet (observations)
    - f is the transition function
    - q_0 is the initial stage (normal work)
    - F = {q_4} is the set of final stages (exfiltration)

    Stages:
    - q_0: Normal work
    - q_1: Reconnaissance
    - q_2: Collection
    - q_3: Preparation
    - q_4: Exfiltration (absorbing)

    Formula (9): Admissibility condition
    f(q_i, o) ⊆ {q_j | j >= i} ∪ {q_0}, f(q_4, o) = {q_4}

    This allows only transitions that keep or increase the stage, a return to
    normal work, and an absorbing exfiltration state.
    """

    Q0_NORMAL = 0
    Q1_RECONNAISSANCE = 1
    Q2_COLLECTION = 2
    Q3_PREPARATION = 3
    Q4_EXFILTRATION = 4

    N_STAGES = 5

    STAGE_NAMES = {
        0: "normal",
        1: "reconnaissance",
        2: "collection",
        3: "preparation",
        4: "exfiltration"
    }

    def __init__(self):
        """Initialize the automaton in state q_0."""
        self.initial_state = self.Q0_NORMAL
        self.final_states = frozenset({self.Q4_EXFILTRATION})

    def admissible_transitions(self, current_stage: int, observation: np.ndarray | None = None) -> Set[int]:
        """
        Formula (9): f(q_i, o) ⊆ {q_j | j >= i} ∪ {q_0}, f(q_4, o) = {q_4}

        Returns the set of admissible next stages given the current stage.

        Note: In this implementation, f does not depend on observation o.
        This is listed as a deviation from the paper, which allows f(q, o)
        to depend on the observation.

        Args:
            current_stage: q_i ∈ {0, 1, 2, 3, 4}
            observation: o_u(t) ∈ {0,1}^m (not used in this implementation)

        Returns:
            Set of admissible next stages
        """
        if current_stage == self.Q4_EXFILTRATION:
            return {self.Q4_EXFILTRATION}

        admissible = {self.Q0_NORMAL}  # Can always return to normal
        for j in range(current_stage, self.N_STAGES):
            admissible.add(j)

        return admissible

    def is_valid_transition(self, from_stage: int, to_stage: int) -> bool:
        """
        Check if a transition from from_stage to to_stage is valid.

        Args:
            from_stage: Current stage q_i
            to_stage: Next stage q_j

        Returns:
            True if q_j ∈ f(q_i, o)
        """
        return to_stage in self.admissible_transitions(from_stage)

    def get_admissible_mask(self, current_stage: int) -> np.ndarray:
        """
        Get a binary mask for admissible stages (for use in neural network).

        Args:
            current_stage: Current stage q_i

        Returns:
            mask ∈ {0, 1}^5 where mask[j] = 1 if q_j is admissible
        """
        admissible = self.admissible_transitions(current_stage)
        mask = np.zeros(self.N_STAGES, dtype=np.float32)
        for j in admissible:
            mask[j] = 1.0
        return mask


# =============================================================================
# =============================================================================

def aggregate_user_resource_state(
    user_id: int,
    events: List[Event],
    resources: Dict[int, Resource],
    t: int,
    D_t: Set[Tuple[int, int]] | None = None,
    window_start: int = 0
) -> np.ndarray:
    """
    Compute y_u(t) in the "per_resource" mode: componentwise maximum of y_r(t) over
    resources accessed by user u. (The simulator also has a "user_counts" mode: max c,
    max deg, then the user's own copy/archive/permission counts; not implemented here.)

    From formula (10): y_u(t) is the componentwise maximum of the states y_r(t)
    over the resources accessed by the user.

    Args:
        user_id: User ID
        events: List of all events
        resources: Dict mapping resource_id -> Resource
        t: Current time
        D_t: Access relation (if pre-computed)
        window_start: Start of window

    Returns:
        y_u(t): 5-dimensional vector (max over accessed resources)
    """
    if D_t is not None:
        accessed_resources = {r for (u, r) in D_t if u == user_id}
    else:
        accessed_resources = set()
        for e in events:
            if e.u == user_id and window_start <= e.t <= t:
                accessed_resources.add(e.r)

    if not accessed_resources:
        return np.zeros(5, dtype=np.float32)

    states = []
    for r_id in accessed_resources:
        if r_id in resources:
            y_r = compute_resource_state(
                resources[r_id],
                events,
                t,
                window_start=window_start
            )
            states.append(y_r)

    if not states:
        return np.zeros(5, dtype=np.float32)

    return np.max(np.stack(states), axis=0)


# =============================================================================
# Profile estimation from historical data
# =============================================================================

def estimate_role_profiles(
    events: List[Event],
    config: SystemConfig,
    profile_end_day: int,
    window_length: int = 1
) -> Dict[int, RoleProfile]:
    """
    Estimate role profiles from historical data (first profile_end_day days).

    For each role, computes mean and std of features over all users with that role.

    Args:
        events: List of all events
        config: System configuration with role assignments
        profile_end_day: Last day of profile period (exclusive)
        window_length: Window length n for feature extraction

    Returns:
        Dict mapping role_id -> RoleProfile
    """
    role_features: Dict[int, List[np.ndarray]] = defaultdict(list)

    user_historical_resources: Dict[int, Set[int]] = defaultdict(set)

    for t in range(window_length, profile_end_day):
        for user_id in range(config.n_users):
            role_id = config.role_assignment[user_id]

            window = sliding_window(events, user_id, t, window_length)

            features = extract_features_from_window(
                window,
                user_id,
                t,
                user_historical_resources[user_id]
            )

            role_features[role_id].append(features)

            for e in window:
                user_historical_resources[user_id].add(e.r)

    profiles = {}
    for role_id in range(config.n_roles):
        if role_id in role_features and len(role_features[role_id]) > 0:
            features_array = np.stack(role_features[role_id])
            means = features_array.mean(axis=0)
            stds = features_array.std(axis=0)
            stds = np.maximum(stds, 0.5)
        else:
            means = np.zeros(N_BEHAVIOR_FEATURES, dtype=np.float32)
            stds = np.ones(N_BEHAVIOR_FEATURES, dtype=np.float32)

        profiles[role_id] = RoleProfile(role_id, means, stds)

    return profiles
