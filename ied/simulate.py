"""
Synthetic corporate network generator for simulation study.

Generates event-level data (t, u, r, a) as described in Section V of the paper:
- 400 users with 4 roles (office staff, developers, managers, administrators)
- ~2000 information resources with confidentiality levels c(r) ∈ [0, 1]
- 90 days of activity
- 24 insider scenarios progressing through stages q1 to q4
- 5% benign bursts, 2% sanctioned copying
- 30-day profile period

All features are computed from events, not generated directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple
from collections import defaultdict
import numpy as np

from .model import (
    SystemConfig,
    Event,
    Resource,
    ThreatAutomaton,
    RoleProfile,
    sliding_window,
    extract_features_from_window,
    observation_vector,
    compute_z_scores,
    build_access_graph,
    aggregate_user_resource_state,
    N_BEHAVIOR_FEATURES,
)


# =============================================================================
# Simulation parameters (from Section V of the paper)
# =============================================================================

@dataclass
class SimulationConfig:
    """Configuration for the synthetic corporate network simulation."""

    # Network size
    n_users: int = 400
    n_insiders: int = 24
    n_resources: int = 2000

    # Time parameters
    n_days: int = 90
    profile_period: int = 30  # First 30 days for profile building

    # Role parameters
    n_roles: int = 4
    role_distribution: List[float] = field(default_factory=lambda: [0.4, 0.3, 0.2, 0.1])
    # Role names: 0=office staff, 1=developers, 2=managers, 3=administrators

    # Role activity profiles (mean events per day for each action type per role)
    # Columns: [off_hours_logons, new_resource_access, copies, archives, transfers,
    #           permission_changes]
    role_profiles: np.ndarray = field(default_factory=lambda: np.array([
        [0.2, 2.0, 2.0, 0.10, 0.02, 0.05],  # office staff
        [0.6, 4.0, 6.0, 0.40, 0.05, 0.05],  # developers
        [0.3, 3.0, 3.0, 0.20, 0.10, 0.05],  # managers
        [1.0, 5.0, 4.0, 0.60, 0.05, 0.30],  # administrators
    ], dtype=np.float32))

    # Resource confidentiality distribution
    conf_low_ratio: float = 0.6      # 60% low confidentiality (0.2)
    conf_medium_ratio: float = 0.3   # 30% medium (0.5)
    conf_high_ratio: float = 0.1     # 10% high (0.8)

    # Noise and bursts
    benign_burst_rate: float = 0.05  # 5% of user-days have benign bursts
    # The 2% sanctioned-copying rate is `benign_resource_noise` below.

    # Insider scenario parameters
    scenario_min_duration: int = 6
    scenario_max_duration: int = 13
    stage_durations: Tuple[Tuple[int, int], ...] = ((2, 6), (2, 5), (1, 4))  # (min, max) for q1, q2, q3

    # Detection parameters
    b1_threshold: float = 2.0  # Deviation threshold for indicators
    window_length: int = 1     # Window length n (days)
    horizon_H: int = 3         # Forecast horizon H (days)
    c_min: float = 0.8         # Minimum confidentiality for alerts
    b3: float = 2.0            # Resource deviation threshold in (13), fixed (= b1)

    # Resource state y_u(t) fed to the models:
    # "per_resource" - componentwise max of y_r(t) over accessed resources, (4) and (10)
    # "user_counts"  - max c, max deg, then the user's own copy/archive/permission counts
    #                  (the variant used in the paper)
    resource_state_mode: str = "per_resource"

    # Normalisation of y_r(t):
    # "all"   - mean/std over all events in the profile period (no labels)
    # "train" - mean/std from training users' events only
    y_norm_mode: str = "all"

    # GRU parameters
    hidden_size: int = 16

    # Robustness parameters
    resource_signal_strength: float = 1.0   # s ∈ {1.0, 0.5, 0.25, 0.0} - multiplier for insider resource-state activity
    benign_resource_noise: float = 0.02     # Sanctioned copying rate {0.02, 0.05, 0.10}
    behavioral_deviation_scale: float = 1.0 # {1.0, 0.5} - multiplier for insider behavioral deviations


# =============================================================================
# Data generation
# =============================================================================

@dataclass
class SimulationResult:
    """Results of a simulation run."""
    config: SimulationConfig
    system_config: SystemConfig
    events: List[Event]
    resources: Dict[int, Resource]
    true_stages: np.ndarray          # Shape: (n_users, n_days)
    insider_users: Set[int]
    exfil_times: Dict[int, int]      # user_id -> exfiltration day t_e
    scenario_start_times: Dict[int, int]  # user_id -> first day in q1 (t_start)
    role_profiles: Dict[int, RoleProfile]

    features: np.ndarray             # Shape: (n_users, n_days, n_features)
    observations: np.ndarray         # Shape: (n_users, n_days, n_features)
    z_scores: np.ndarray             # Shape: (n_users, n_days, n_features)
    user_resource_states: np.ndarray # Shape: (n_users, n_days, 5) - y_u(t) fed to the models
    exfil_labels: np.ndarray         # Shape: (n_users, n_days) - 1 if exfil within H days

    # Stratified 50/50 split of users (each half has the same number of insiders)
    train_users: np.ndarray = None
    test_users: np.ndarray = None

    # Per-resource state (4), computed per window (t-n, t]
    resource_states: np.ndarray = None       # (n_days, n_resources, 5) normalised y_r(t)
    resource_states_raw: np.ndarray = None   # (n_days, n_resources, 5) raw y_r(t)
    resource_baselines: np.ndarray = None    # (n_resources, 4) y0_r on normalised comps 2-5
    resource_deviation: np.ndarray = None    # (n_days, n_resources) ||y_r(t) - y0_r||
    y_norm_mean: np.ndarray = None           # (5,) normalisation mean (train half, profile period)
    y_norm_std: np.ndarray = None            # (5,) normalisation std
    window_pairs: List[Tuple[np.ndarray, np.ndarray]] = None  # per day: (users, resources) of D_t

    # Both variants of y_u(t); `user_resource_states` is one of them
    user_resource_states_per_resource: np.ndarray = None  # (n_users, n_days, 5) normalised
    user_resource_states_user_counts: np.ndarray = None   # (n_users, n_days, 5)

    # Formula (13)/(14) resource part
    resource_gate: np.ndarray = None         # (n_users, n_days) bool: max_{r in R'} c(r) >= c_min
    resource_rule_scores: np.ndarray = None  # (n_users, n_days) max_{r: c(r)>=c_min} ||y_r - y0_r||
    confidential_transfers: np.ndarray = None  # (n_users, n_days) transfers of r with c(r) >= c_min


def generate_resources(
    n_resources: int,
    conf_low_ratio: float,
    conf_medium_ratio: float,
    conf_high_ratio: float,
    rng: np.random.Generator
) -> Dict[int, Resource]:
    """
    Generate information resources with confidentiality levels.

    Args:
        n_resources: Number of resources to generate
        conf_low_ratio: Fraction with low confidentiality (0.2)
        conf_medium_ratio: Fraction with medium confidentiality (0.5)
        conf_high_ratio: Fraction with high confidentiality (0.8)
        rng: Random number generator

    Returns:
        Dict mapping resource_id -> Resource
    """
    resources = {}

    conf_levels = rng.choice(
        [0.2, 0.5, 0.8],
        size=n_resources,
        p=[conf_low_ratio, conf_medium_ratio, conf_high_ratio]
    )

    for r_id in range(n_resources):
        resources[r_id] = Resource(
            resource_id=r_id,
            confidentiality=float(conf_levels[r_id])
        )

    return resources


def generate_role_assignments(
    n_users: int,
    n_roles: int,
    role_distribution: List[float],
    rng: np.random.Generator
) -> Dict[int, int]:
    """
    Assign roles to users.

    Args:
        n_users: Number of users
        n_roles: Number of roles
        role_distribution: Probability distribution over roles
        rng: Random number generator

    Returns:
        Dict mapping user_id -> role_id
    """
    roles = rng.choice(n_roles, size=n_users, p=role_distribution)
    return {u: int(roles[u]) for u in range(n_users)}


def generate_normal_events(
    user_id: int,
    role_id: int,
    day: int,
    resources: Dict[int, Resource],
    role_profile: np.ndarray,
    user_accessed_resources: Set[int],
    rng: np.random.Generator,
    is_burst: bool = False,
    is_sanctioned_copy: bool = False
) -> List[Event]:
    """
    Generate normal (benign) events for a user on a given day.

    Args:
        user_id: User ID
        role_id: Role ID
        day: Day index
        resources: Available resources
        role_profile: Activity rates for this role
        user_accessed_resources: Resources user has accessed before
        rng: Random number generator
        is_burst: Whether this is a benign burst day
        is_sanctioned_copy: Whether this is a sanctioned copy day

    Returns:
        List of events for this user-day
    """
    events = []
    n_resources = len(resources)

    # rates: [off_hours, new_accesses, copies, archives, transfers, permission_changes]
    individual_variation = rng.gamma(6.0, 1 / 6.0, size=6)
    rates = role_profile * individual_variation

    if is_burst:
        burst_multiplier = np.array([0.8, 2.5, 6.0, 1.5, 0.3])
        rates[:5] = rates[:5] + rng.poisson(burst_multiplier)

    off_hours = int(rng.poisson(rates[0]))
    new_accesses = int(rng.poisson(rates[1]))
    copies = int(rng.poisson(rates[2]))
    archives = int(rng.poisson(rates[3]))
    transfers = int(rng.poisson(rates[4]))
    perm_changes = int(rng.poisson(rates[5]))  # benign permission changes

    if is_sanctioned_copy:
        copies += int(rng.poisson(3))
        archives += int(rng.poisson(1))

    def pick_resource(prefer_new: bool = False, prefer_confidential: bool = False) -> int:
        if prefer_confidential:
            conf_resources = [r for r, res in resources.items() if res.confidentiality >= 0.8]
            if conf_resources:
                return int(rng.choice(conf_resources))

        if prefer_new and len(user_accessed_resources) < n_resources * 0.8:
            new_resources = set(range(n_resources)) - user_accessed_resources
            if new_resources:
                return int(rng.choice(list(new_resources)))

        return int(rng.integers(0, n_resources))

    for _ in range(new_accesses):
        r = pick_resource(prefer_new=True)
        events.append(Event(t=day, u=user_id, r=r, a="read", is_off_hours=False))

    for _ in range(off_hours):
        r = pick_resource()
        events.append(Event(t=day, u=user_id, r=r, a="read", is_off_hours=True))

    for _ in range(copies):
        r = pick_resource(prefer_confidential=is_sanctioned_copy)
        events.append(Event(t=day, u=user_id, r=r, a="copy", is_off_hours=False))

    for _ in range(archives):
        r = pick_resource(prefer_confidential=is_sanctioned_copy)
        events.append(Event(t=day, u=user_id, r=r, a="archive", is_off_hours=False))

    for _ in range(transfers):
        r = pick_resource()
        events.append(Event(t=day, u=user_id, r=r, a="transfer", is_off_hours=False))

    # Benign permission changes: on random resources the user already accessed
    # (before today, or earlier today)
    if perm_changes > 0:
        accessible = sorted(user_accessed_resources | {e.r for e in events})
        if accessible:
            for _ in range(perm_changes):
                r = int(accessible[int(rng.integers(0, len(accessible)))])
                events.append(Event(t=day, u=user_id, r=r, a="permission_change", is_off_hours=False))

    return events


def generate_insider_events(
    user_id: int,
    day: int,
    stage: int,
    resources: Dict[int, Resource],
    rng: np.random.Generator,
    resource_signal_strength: float = 1.0,
    behavioral_deviation_scale: float = 1.0
) -> List[Event]:
    """
    Generate malicious insider events based on current threat stage.

    Stage behaviors:
    - q1 (reconnaissance): increased off-hours logons, new resource access
    - q2 (collection): increased copies of confidential data
    - q3 (preparation): archiving, permission changes
    - q4 (exfiltration): external transfers

    Robustness parameters:
    - behavioral_deviation_scale: multiplier for behavioral deviations (off-hours, new resources)
    - resource_signal_strength: multiplier for resource-state activity (copies, archives, perms)

    Args:
        user_id: User ID
        day: Day index
        stage: Current threat stage (1-4)
        resources: Available resources
        rng: Random number generator
        resource_signal_strength: Multiplier for resource-state activity in q2/q3
        behavioral_deviation_scale: Multiplier for behavioral deviations

    Returns:
        List of malicious events
    """
    events = []
    n_resources = len(resources)

    conf_resources = [r for r, res in resources.items() if res.confidentiality >= 0.8]

    k = rng.uniform(0.5, 1.5)

    b = behavioral_deviation_scale  # behavioral
    s = resource_signal_strength    # resource-state

    if stage == 1:  # Reconnaissance
        n_off_hours = int(rng.poisson(0.6 * k * b))
        n_new = int(rng.poisson(1.5 * k * b))

        for _ in range(n_off_hours):
            r = int(rng.choice(conf_resources)) if conf_resources else rng.integers(0, n_resources)
            events.append(Event(t=day, u=user_id, r=r, a="read", is_off_hours=True))

        for _ in range(n_new):
            r = int(rng.choice(conf_resources)) if conf_resources else rng.integers(0, n_resources)
            events.append(Event(t=day, u=user_id, r=r, a="read", is_off_hours=False))

    elif stage == 2:  # Collection
        n_off_hours = int(rng.poisson(0.3 * k * b))
        n_new = int(rng.poisson(0.5 * k * b))
        n_copies = int(rng.poisson(5 * k * s))
        n_archives = int(rng.poisson(0.2 * k * s))

        for _ in range(n_off_hours):
            r = int(rng.choice(conf_resources)) if conf_resources else rng.integers(0, n_resources)
            events.append(Event(t=day, u=user_id, r=r, a="read", is_off_hours=True))

        for _ in range(n_new):
            r = int(rng.choice(conf_resources)) if conf_resources else rng.integers(0, n_resources)
            events.append(Event(t=day, u=user_id, r=r, a="read", is_off_hours=False))

        for _ in range(n_copies):
            r = int(rng.choice(conf_resources)) if conf_resources else rng.integers(0, n_resources)
            events.append(Event(t=day, u=user_id, r=r, a="copy", is_off_hours=False))

        for _ in range(n_archives):
            r = int(rng.choice(conf_resources)) if conf_resources else rng.integers(0, n_resources)
            events.append(Event(t=day, u=user_id, r=r, a="archive", is_off_hours=False))

    elif stage == 3:  # Preparation
        n_off_hours = int(rng.poisson(0.3 * k * b))
        n_copies = int(rng.poisson(2 * k * s))
        n_archives = int(rng.poisson(2 * k * s))
        n_perm = int(rng.poisson(0.7 * k * s))

        for _ in range(n_off_hours):
            r = int(rng.choice(conf_resources)) if conf_resources else rng.integers(0, n_resources)
            events.append(Event(t=day, u=user_id, r=r, a="read", is_off_hours=True))

        for _ in range(n_copies):
            r = int(rng.choice(conf_resources)) if conf_resources else rng.integers(0, n_resources)
            events.append(Event(t=day, u=user_id, r=r, a="copy", is_off_hours=False))

        for _ in range(n_archives):
            r = int(rng.choice(conf_resources)) if conf_resources else rng.integers(0, n_resources)
            events.append(Event(t=day, u=user_id, r=r, a="archive", is_off_hours=False))

        for _ in range(n_perm):
            r = int(rng.choice(conf_resources)) if conf_resources else rng.integers(0, n_resources)
            events.append(Event(t=day, u=user_id, r=r, a="permission_change", is_off_hours=False))

    elif stage == 4:  # Exfiltration
        n_off_hours = int(rng.poisson(0.5 * k * b))
        n_copies = int(rng.poisson(2 * k * s))
        n_archives = int(rng.poisson(0.5 * k * s))
        n_transfers = int(rng.poisson(3 * k)) + 1  # At least one transfer (not scaled - exfil must happen)

        for _ in range(n_off_hours):
            r = int(rng.choice(conf_resources)) if conf_resources else rng.integers(0, n_resources)
            events.append(Event(t=day, u=user_id, r=r, a="read", is_off_hours=True))

        for _ in range(n_copies):
            r = int(rng.choice(conf_resources)) if conf_resources else rng.integers(0, n_resources)
            events.append(Event(t=day, u=user_id, r=r, a="copy", is_off_hours=False))

        for _ in range(n_archives):
            r = int(rng.choice(conf_resources)) if conf_resources else rng.integers(0, n_resources)
            events.append(Event(t=day, u=user_id, r=r, a="archive", is_off_hours=False))

        for _ in range(n_transfers):
            r = int(rng.choice(conf_resources)) if conf_resources else rng.integers(0, n_resources)
            events.append(Event(t=day, u=user_id, r=r, a="transfer", is_off_hours=False))

    return events


def generate_simulation(
    config: SimulationConfig | None = None,
    seed: int = 0
) -> SimulationResult:
    """
    Generate a complete simulation with event-level data.

    Args:
        config: Simulation configuration (uses defaults if None)
        seed: Random seed for reproducibility

    Returns:
        SimulationResult with all generated data
    """
    if config is None:
        config = SimulationConfig()

    rng = np.random.default_rng(seed)

    resources = generate_resources(
        config.n_resources,
        config.conf_low_ratio,
        config.conf_medium_ratio,
        config.conf_high_ratio,
        rng
    )

    role_assignment = generate_role_assignments(
        config.n_users,
        config.n_roles,
        config.role_distribution,
        rng
    )

    system_config = SystemConfig(
        n_users=config.n_users,
        n_roles=config.n_roles,
        role_assignment=role_assignment,
        n_resources=config.n_resources
    )

    true_stages = np.zeros((config.n_users, config.n_days), dtype=np.int64)

    insider_users = set(rng.choice(config.n_users, config.n_insiders, replace=False).tolist())
    exfil_times: Dict[int, int] = {}
    scenario_start_times: Dict[int, int] = {}

    for user_id in insider_users:
        d1 = int(rng.integers(config.stage_durations[0][0], config.stage_durations[0][1]))
        d2 = int(rng.integers(config.stage_durations[1][0], config.stage_durations[1][1]))
        d3 = int(rng.integers(config.stage_durations[2][0], config.stage_durations[2][1]))

        total_duration = d1 + d2 + d3 + 1  # +1 for exfiltration day

        earliest_start = config.profile_period + 5
        latest_start = config.n_days - total_duration - 2
        if latest_start <= earliest_start:
            latest_start = earliest_start + 1

        t_start = int(rng.integers(earliest_start, latest_start))
        scenario_start_times[user_id] = t_start

        t = t_start
        for _ in range(d1):
            if t < config.n_days:
                true_stages[user_id, t] = ThreatAutomaton.Q1_RECONNAISSANCE
                t += 1
        for _ in range(d2):
            if t < config.n_days:
                true_stages[user_id, t] = ThreatAutomaton.Q2_COLLECTION
                t += 1
        for _ in range(d3):
            if t < config.n_days:
                true_stages[user_id, t] = ThreatAutomaton.Q3_PREPARATION
                t += 1

        # Exfiltration day
        if t < config.n_days:
            true_stages[user_id, t] = ThreatAutomaton.Q4_EXFILTRATION
            exfil_times[user_id] = t
            # Stay at q4 after exfiltration
            for t2 in range(t + 1, config.n_days):
                true_stages[user_id, t2] = ThreatAutomaton.Q4_EXFILTRATION

    # benign_resource_noise controls sanctioned copying (robustness parameter)
    burst_days = rng.random((config.n_users, config.n_days)) < config.benign_burst_rate
    sanctioned_days = rng.random((config.n_users, config.n_days)) < config.benign_resource_noise

    events: List[Event] = []
    user_accessed_resources: Dict[int, Set[int]] = defaultdict(set)

    for day in range(config.n_days):
        for user_id in range(config.n_users):
            role_id = role_assignment[user_id]
            stage = true_stages[user_id, day]

            normal_events = generate_normal_events(
                user_id=user_id,
                role_id=role_id,
                day=day,
                resources=resources,
                role_profile=config.role_profiles[role_id],
                user_accessed_resources=user_accessed_resources[user_id],
                rng=rng,
                is_burst=bool(burst_days[user_id, day]),
                is_sanctioned_copy=bool(sanctioned_days[user_id, day])
            )
            events.extend(normal_events)

            for e in normal_events:
                user_accessed_resources[user_id].add(e.r)

            if stage > 0:
                insider_events = generate_insider_events(
                    user_id=user_id,
                    day=day,
                    stage=stage,
                    resources=resources,
                    rng=rng,
                    resource_signal_strength=config.resource_signal_strength,
                    behavioral_deviation_scale=config.behavioral_deviation_scale
                )
                events.extend(insider_events)

                for e in insider_events:
                    user_accessed_resources[user_id].add(e.r)

    # Stratified 50/50 split of users, used for training-half normalisation
    train_users, test_users = stratified_split(config.n_users, insider_users, seed)

    result = compute_features_from_events(
        events=events,
        resources=resources,
        system_config=system_config,
        config=config,
        true_stages=true_stages,
        insider_users=insider_users,
        exfil_times=exfil_times,
        scenario_start_times=scenario_start_times,
        train_users=train_users,
        test_users=test_users,
    )

    return result


def stratified_split(
    n_users: int,
    insider_users: Set[int],
    seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split users 50/50, stratified by insider status.

    Each half gets half of the insiders (12 + 12 for 24 insiders) and half of the
    normal users. Uses its own random stream so that it does not depend on the
    event generator.

    Returns:
        (train_users, test_users): sorted arrays of user ids
    """
    rng = np.random.default_rng([seed, 7919])
    insiders = np.array(sorted(insider_users), dtype=np.int64)
    normals = np.array([u for u in range(n_users) if u not in insider_users], dtype=np.int64)
    rng.shuffle(insiders)
    rng.shuffle(normals)
    k_ins = len(insiders) // 2
    k_nor = len(normals) // 2
    train = np.sort(np.concatenate([insiders[:k_ins], normals[:k_nor]]))
    test = np.sort(np.concatenate([insiders[k_ins:], normals[k_nor:]]))
    return train, test


ACTION_CODES = {"read": 0, "copy": 1, "archive": 2, "permission_change": 3, "transfer": 4}

# Fixed scaling of the old user-level count variant (resource_state_mode="user_counts")
_USER_COUNTS_SCALE = np.array([1.0, 10.0, 3.0, 3.0, 1.0], dtype=np.float32)


def _window_pairs_and_counts(
    t_arr: np.ndarray,
    u_arr: np.ndarray,
    r_arr: np.ndarray,
    a_arr: np.ndarray,
    conf: np.ndarray,
    n_users: int,
    n_days: int,
    window_length: int,
):
    """
    Per-window graph G_t and raw resource states y_r(t) (formulas (3), (4), (5)).

    For every day t the window is (t - n, t]. Within the window:
      deg_G(r) = number of distinct users who accessed r,
      d_r = copies of r, v_r = archive operations on r, g_r = permission changes on r
      (by any user).

    Returns:
        Y: (n_days, n_resources, 5) raw y_r(t) = (c, deg, d, v, g)
        pairs: list over days of (users, resources) = D_t, sorted by (user, resource)
    """
    n_res = len(conf)
    day_counts = np.zeros((3, n_days, n_res), dtype=np.float32)  # copies, archives, perms
    for k, code in enumerate((1, 2, 3)):
        m = a_arr == code
        if m.any():
            key = t_arr[m].astype(np.int64) * n_res + r_arr[m]
            day_counts[k] = np.bincount(key, minlength=n_days * n_res).reshape(n_days, n_res)

    day_pairs = []
    for day in range(n_days):
        m = t_arr == day
        key = np.unique(u_arr[m].astype(np.int64) * n_res + r_arr[m])
        day_pairs.append(key)

    Y = np.zeros((n_days, n_res, 5), dtype=np.float32)
    pairs = []
    for t in range(n_days):
        w0 = max(0, t - window_length + 1)
        key = np.unique(np.concatenate(day_pairs[w0:t + 1]))
        users = (key // n_res).astype(np.int64)
        res = (key % n_res).astype(np.int64)
        pairs.append((users, res))
        Y[t, :, 0] = conf
        Y[t, :, 1] = np.bincount(res, minlength=n_res)
        Y[t, :, 2:] = day_counts[:, w0:t + 1, :].sum(axis=1).T
    return Y, pairs


def compute_features_from_events(
    events: List[Event],
    resources: Dict[int, Resource],
    system_config: SystemConfig,
    config: SimulationConfig,
    true_stages: np.ndarray,
    insider_users: Set[int],
    exfil_times: Dict[int, int],
    scenario_start_times: Dict[int, int],
    train_users: np.ndarray | None = None,
    test_users: np.ndarray | None = None,
) -> SimulationResult:
    """
    Compute all features, observations, and resource states from raw events.

    This implements the data flow:
    events -> graph G_t per window -> y_r(t) per resource (4) -> y_u(t) = componentwise
    max over accessed resources ("per_resource") or user action counts ("user_counts") (10); events -> features (5, 6) -> observations (7).

    Resource-state normalisation (mean/std of every component of y over all resources
    and profile-period days) is computed on the training half only: y_r(t) is built from
    events of training users and the statistics are then applied to everything.

    Args:
        events: List of all events
        resources: Resource dictionary
        system_config: System configuration
        config: Simulation configuration
        true_stages: True stage labels
        insider_users: Set of insider user IDs
        exfil_times: Exfiltration times for insiders
        scenario_start_times: First day of each insider scenario
        train_users: Training half (stratified); if None, a stratified split is drawn
        test_users: Evaluation half

    Returns:
        Complete SimulationResult
    """
    n_users = system_config.n_users
    n_days = config.n_days
    profile_period = config.profile_period
    window_length = config.window_length
    n_res = config.n_resources

    if train_users is None or test_users is None:
        train_users, test_users = stratified_split(n_users, insider_users, 0)

    # index events by (user, day)
    events_by_user_day: Dict[Tuple[int, int], List[Event]] = defaultdict(list)
    for e in events:
        events_by_user_day[(e.u, e.t)].append(e)

    def get_window_events(user_id: int, day: int, n: int) -> List[Event]:
        """Get events in window (day-n, day] for user - O(n) instead of O(events)."""
        result = []
        for d in range(max(0, day - n + 1), day + 1):
            result.extend(events_by_user_day.get((user_id, d), []))
        return result

    user_historical_resources: Dict[int, Set[int]] = defaultdict(set)
    role_features_data: Dict[int, List[np.ndarray]] = defaultdict(list)

    for day in range(window_length, profile_period):
        for user_id in range(n_users):
            role_id = system_config.role_assignment[user_id]

            window = get_window_events(user_id, day, window_length)

            feat = extract_features_from_window(
                window,
                user_id,
                day,
                user_historical_resources[user_id]
            )
            role_features_data[role_id].append(feat)

            for e in window:
                user_historical_resources[user_id].add(e.r)

    role_profiles: Dict[int, RoleProfile] = {}
    for role_id in range(system_config.n_roles):
        if role_id in role_features_data and len(role_features_data[role_id]) > 0:
            features_array = np.stack(role_features_data[role_id])
            means = features_array.mean(axis=0).astype(np.float32)
            stds = np.maximum(features_array.std(axis=0), 0.5).astype(np.float32)
        else:
            means = np.zeros(N_BEHAVIOR_FEATURES, dtype=np.float32)
            stds = np.ones(N_BEHAVIOR_FEATURES, dtype=np.float32)

        role_profiles[role_id] = RoleProfile(role_id, means, stds)

    user_historical_resources = defaultdict(set)

    features = np.zeros((n_users, n_days, N_BEHAVIOR_FEATURES), dtype=np.float32)
    observations = np.zeros((n_users, n_days, N_BEHAVIOR_FEATURES), dtype=np.float32)
    z_scores = np.zeros((n_users, n_days, N_BEHAVIOR_FEATURES), dtype=np.float32)

    for day in range(n_days):
        for user_id in range(n_users):
            role_id = system_config.role_assignment[user_id]
            profile = role_profiles[role_id]

            window = get_window_events(user_id, day, window_length)

            feat = extract_features_from_window(
                window,
                user_id,
                day,
                user_historical_resources[user_id]
            )
            features[user_id, day] = feat
            observations[user_id, day] = observation_vector(feat, profile, config.b1_threshold)
            z_scores[user_id, day] = compute_z_scores(feat, profile)

            for e in window:
                user_historical_resources[user_id].add(e.r)

    # ------------------------------------------------------------------
    # Graph per window, per-resource state y_r(t), user state y_u(t)
    # ------------------------------------------------------------------
    t_arr = np.fromiter((e.t for e in events), dtype=np.int64, count=len(events))
    u_arr = np.fromiter((e.u for e in events), dtype=np.int64, count=len(events))
    r_arr = np.fromiter((e.r for e in events), dtype=np.int64, count=len(events))
    a_arr = np.fromiter((ACTION_CODES[e.a] for e in events), dtype=np.int64, count=len(events))
    conf = np.array([resources[r].confidentiality for r in range(n_res)], dtype=np.float32)

    Y_raw, pairs = _window_pairs_and_counts(
        t_arr, u_arr, r_arr, a_arr, conf, n_users, n_days, window_length
    )

    # Normalisation statistics: training half only, profile period only
    in_train = np.zeros(n_users, dtype=bool)
    in_train[np.asarray(train_users, dtype=np.int64)] = True
    keep = in_train[u_arr]
    Y_train, _ = _window_pairs_and_counts(
        t_arr[keep], u_arr[keep], r_arr[keep], a_arr[keep], conf, n_users, n_days, window_length
    )
    if config.y_norm_mode == "train":
        prof = Y_train[:profile_period].reshape(-1, 5)
    elif config.y_norm_mode == "all":
        prof = Y_raw[:profile_period].reshape(-1, 5)
    else:
        raise ValueError(f"Unknown y_norm_mode: {config.y_norm_mode}")
    y_mean = prof.mean(axis=0).astype(np.float32)
    y_std = np.maximum(prof.std(axis=0), 1e-6).astype(np.float32)

    Y_norm = ((Y_raw - y_mean) / y_std).astype(np.float32)

    # y0_r: mean of y_r(t) over all profile days (t < profile_period), components 2-5
    y0 = Y_norm[:profile_period, :, 1:].mean(axis=0)                   # (n_res, 4)
    deviation = np.linalg.norm(Y_norm[:, :, 1:] - y0[None], axis=-1)   # (n_days, n_res)

    is_conf = conf >= config.c_min

    y_per_resource = np.zeros((n_users, n_days, 5), dtype=np.float32)
    y_user_counts = np.zeros((n_users, n_days, 5), dtype=np.float32)
    resource_gate = np.zeros((n_users, n_days), dtype=bool)
    rule_scores = np.zeros((n_users, n_days), dtype=np.float32)

    # user-level action counts per window (user_counts mode)
    counts = np.zeros((3, n_users, n_days), dtype=np.float32)
    for k, code in enumerate((1, 2, 3)):
        m = a_arr == code
        if m.any():
            key = u_arr[m] * n_days + t_arr[m]
            counts[k] = np.bincount(key, minlength=n_users * n_days).reshape(n_users, n_days)
    csum = np.cumsum(counts, axis=2)

    for t in range(n_days):
        users, res = pairs[t]
        if len(users) == 0:
            continue
        starts = np.flatnonzero(np.r_[True, users[1:] != users[:-1]])
        uu = users[starts]

        # y_u(t) = componentwise max of y_r(t) over resources accessed by u in the window
        y_per_resource[uu, t] = np.maximum.reduceat(Y_norm[t][res], starts, axis=0)

        # user_counts: max c, max deg, then the user's own copy/archive/permission counts
        mc = np.maximum.reduceat(conf[res], starts)
        md = np.maximum.reduceat(Y_raw[t][res, 1], starts)
        w0 = max(0, t - window_length + 1)
        cnt = csum[:, :, t] - (csum[:, :, w0 - 1] if w0 > 0 else 0.0)
        y_user_counts[uu, t, 0] = mc
        y_user_counts[uu, t, 1] = md
        y_user_counts[:, t, 2:] = cnt.T
        y_user_counts[:, t, :] = y_user_counts[:, t, :] / _USER_COUNTS_SCALE

        # Resources at risk (13): ||y_r(t) - y0_r|| > b3, then gate of (14)
        dev = deviation[t][res]
        at_risk = dev > config.b3
        gate_pair = (at_risk & is_conf[res]).astype(np.int8)
        resource_gate[uu, t] = np.maximum.reduceat(gate_pair, starts) > 0
        # Resource-state rule: max distance over confidential accessed resources
        rule_scores[uu, t] = np.maximum.reduceat(np.where(is_conf[res], dev, 0.0), starts)

    # Confidential transfers per user-day (DLP): transferred resource has c(r) >= c_min
    conf_transfers = np.zeros((n_users, n_days), dtype=np.float32)
    m = (a_arr == 4) & is_conf[r_arr]
    if m.any():
        key = u_arr[m] * n_days + t_arr[m]
        conf_transfers = np.bincount(key, minlength=n_users * n_days).reshape(n_users, n_days).astype(np.float32)

    if config.resource_state_mode == "per_resource":
        user_states = y_per_resource
    elif config.resource_state_mode == "user_counts":
        user_states = y_user_counts
    else:
        raise ValueError(f"Unknown resource_state_mode: {config.resource_state_mode}")

    exfil_labels = np.zeros((n_users, n_days), dtype=np.float32)
    for user_id in insider_users:
        if user_id in exfil_times:
            t_e = exfil_times[user_id]
            start = max(0, t_e - config.horizon_H)
            exfil_labels[user_id, start:t_e + 1] = 1.0

    return SimulationResult(
        config=config,
        system_config=system_config,
        events=events,
        resources=resources,
        true_stages=true_stages,
        insider_users=insider_users,
        exfil_times=exfil_times,
        scenario_start_times=scenario_start_times,
        role_profiles=role_profiles,
        features=features,
        observations=observations,
        z_scores=z_scores,
        user_resource_states=user_states,
        exfil_labels=exfil_labels,
        train_users=np.asarray(train_users),
        test_users=np.asarray(test_users),
        resource_states=Y_norm,
        resource_states_raw=Y_raw,
        resource_baselines=y0,
        resource_deviation=deviation,
        y_norm_mean=y_mean,
        y_norm_std=y_std,
        window_pairs=pairs,
        user_resource_states_per_resource=y_per_resource,
        user_resource_states_user_counts=y_user_counts,
        resource_gate=resource_gate,
        resource_rule_scores=rule_scores,
        confidential_transfers=conf_transfers,
    )


def resources_at_risk_for(sim: SimulationResult, user_id: int, t: int) -> Set[int]:
    """
    R'_u(t) of formula (13) for one user-day, from the stored per-window graph.

    R'_u(t) = {r : (u, r) in D_t and ||y_r(t) - y0_r|| > b3}
    """
    users, res = sim.window_pairs[t]
    lo = np.searchsorted(users, user_id, side="left")
    hi = np.searchsorted(users, user_id, side="right")
    r_u = res[lo:hi]
    return {int(r) for r in r_u[sim.resource_deviation[t][r_u] > sim.config.b3]}


def compute_global_profile_observations(sim: SimulationResult) -> Tuple[np.ndarray, np.ndarray]:
    """
    Recompute observations using a global profile (over ALL users) instead of per-role.

    Ablation: no role profiles.

    Args:
        sim: Original simulation result with per-role profiles

    Returns:
        (observations, z_scores): Arrays computed using global profile
    """
    features = sim.features
    n_users, n_days, n_features = features.shape
    profile_period = sim.config.profile_period

    all_profile_features = []
    for day in range(sim.config.window_length, profile_period):
        for user_id in range(n_users):
            all_profile_features.append(features[user_id, day])

    if all_profile_features:
        all_features_arr = np.stack(all_profile_features)
        global_means = all_features_arr.mean(axis=0).astype(np.float32)
        global_stds = np.maximum(all_features_arr.std(axis=0), 0.5).astype(np.float32)
    else:
        global_means = np.zeros(N_BEHAVIOR_FEATURES, dtype=np.float32)
        global_stds = np.ones(N_BEHAVIOR_FEATURES, dtype=np.float32)

    global_profile = RoleProfile(role_id=-1, means=global_means, stds=global_stds)

    observations = np.zeros_like(features)
    z_scores = np.zeros_like(features)

    for day in range(n_days):
        for user_id in range(n_users):
            feat = features[user_id, day]
            observations[user_id, day] = observation_vector(feat, global_profile, sim.config.b1_threshold)
            z_scores[user_id, day] = compute_z_scores(feat, global_profile)

    return observations, z_scores
