"""
IED: Insider Early Detection

Computer System for Early Detection of Insider Threats to Information Confidentiality
in Corporate Networks.

This package implements the formal model and processing stages described in the
IDAACS 2027 paper.
"""

__version__ = "0.1.0"

from .model import (
    SystemConfig,
    Event,
    Resource,
    ThreatAutomaton,
    build_access_graph,
    compute_resource_state,
    sliding_window,
    compute_indicator,
    observation_vector,
    aggregate_user_resource_state,
)

from .stages import (
    GRUStageEstimator,
    compute_stage_probabilities,
    compute_exfil_probability,
    compute_expected_time,
    resources_at_risk,
    alert_condition,
    EarlyWarning,
)

__all__ = [
    # Model (formulas 1-9)
    "SystemConfig",
    "Event",
    "Resource",
    "ThreatAutomaton",
    "build_access_graph",
    "compute_resource_state",
    "sliding_window",
    "compute_indicator",
    "observation_vector",
    "aggregate_user_resource_state",
    # Stages (formulas 10-15)
    "GRUStageEstimator",
    "compute_stage_probabilities",
    "compute_exfil_probability",
    "compute_expected_time",
    "resources_at_risk",
    "alert_condition",
    "EarlyWarning",
]
