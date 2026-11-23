"""
Tests for processing stages (formulas 10-15).

Verifies:
- Stage probabilities (11) sum to 1 and are 0 for stages not in Q_u(t)
- P_u(t) is in [0, 1]
- Expected time (12) is non-negative
"""

import pytest
import numpy as np
import torch

from ied.model import ThreatAutomaton
from ied.stages import (
    GRUStageEstimator,
    compute_stage_probabilities,
    compute_stage_probabilities_numpy,
    compute_exfil_probability,
    compute_expected_time,
    alert_condition,
    alert_condition_simple,
    EarlyWarning,
    create_early_warning,
    N_USER_RESOURCE_FEATURES,
)
from ied.model import Resource, N_BEHAVIOR_FEATURES


class TestStageProbabilities:
    """Tests for formula (11) stage probabilities."""

    def test_probabilities_sum_to_one(self):
        """Stage probabilities must sum to 1."""
        automaton = ThreatAutomaton()

        for prev_stage in range(5):
            logits = np.random.randn(5)
            probs = compute_stage_probabilities_numpy(logits, prev_stage, automaton, apply_mask=True)

            assert np.isclose(probs.sum(), 1.0, atol=1e-6), \
                f"Probabilities must sum to 1, got {probs.sum()}"

    def test_forbidden_stages_have_zero_probability(self):
        """Stages not in Q_u(t) must have probability 0."""
        automaton = ThreatAutomaton()

        logits = np.random.randn(5)
        probs = compute_stage_probabilities_numpy(logits, prev_stage=2, automaton=automaton)

        assert probs[1] == 0.0, "q1 should have 0 probability when previous stage is q2"

        probs = compute_stage_probabilities_numpy(logits, prev_stage=3, automaton=automaton)
        assert probs[1] == 0.0, "q1 should have 0 probability when previous stage is q3"
        assert probs[2] == 0.0, "q2 should have 0 probability when previous stage is q3"

        probs = compute_stage_probabilities_numpy(logits, prev_stage=4, automaton=automaton)
        assert probs[4] == 1.0, "Only q4 should have probability when previous stage is q4"
        for j in range(4):
            assert probs[j] == 0.0, f"q{j} should have 0 probability when previous stage is q4"

    def test_probabilities_are_valid(self):
        """All probabilities should be in [0, 1]."""
        automaton = ThreatAutomaton()

        for _ in range(100):  # Random tests
            logits = np.random.randn(5) * 10  # Large values
            prev_stage = np.random.randint(0, 5)

            probs = compute_stage_probabilities_numpy(logits, prev_stage, automaton)

            assert np.all(probs >= 0), "Probabilities must be >= 0"
            assert np.all(probs <= 1), "Probabilities must be <= 1"

    def test_torch_numpy_consistency(self):
        """PyTorch and NumPy implementations should match."""
        automaton = ThreatAutomaton()

        for prev_stage in range(5):
            logits_np = np.random.randn(5).astype(np.float32)
            logits_t = torch.tensor(logits_np).unsqueeze(0)  # Batch of 1
            prev_t = torch.tensor([prev_stage])

            probs_np = compute_stage_probabilities_numpy(logits_np, prev_stage, automaton)
            probs_t = compute_stage_probabilities(logits_t, prev_t, automaton).squeeze().numpy()

            np.testing.assert_allclose(probs_np, probs_t, atol=1e-5)

    def test_without_mask_is_standard_softmax(self):
        """Without mask, should be standard softmax."""
        logits = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)

        probs = compute_stage_probabilities_numpy(logits, prev_stage=0, apply_mask=False)

        # Standard softmax
        exp_logits = np.exp(logits - logits.max())
        expected = exp_logits / exp_logits.sum()

        np.testing.assert_allclose(probs, expected, atol=1e-6)


class TestExfilProbability:
    """Tests for formula (12) P_u(t)."""

    def test_probability_in_range(self):
        """P_u(t) must be in [0, 1]."""
        for logit in [-100, -10, -1, 0, 1, 10, 100]:
            p = compute_exfil_probability(float(logit))
            assert 0 <= p <= 1, f"P_u must be in [0, 1], got {p} for logit {logit}"

    def test_sigmoid_behavior(self):
        """P_u(t) should follow sigmoid."""
        assert compute_exfil_probability(0.0) == 0.5
        assert compute_exfil_probability(100.0) > 0.99
        assert compute_exfil_probability(-100.0) < 0.01

    def test_monotonicity(self):
        """Higher logit should give higher probability."""
        logits = np.linspace(-10, 10, 100)
        probs = [compute_exfil_probability(l) for l in logits]

        for i in range(len(probs) - 1):
            assert probs[i] <= probs[i + 1], "P_u should be monotonic in logit"

    def test_torch_consistency(self):
        """Torch and float versions should match."""
        logit = 1.5
        p_float = compute_exfil_probability(logit)
        p_torch = compute_exfil_probability(torch.tensor(logit)).item()

        assert abs(p_float - p_torch) < 1e-6


class TestExpectedTime:
    """Tests for formula (12) t_hat_u(t)."""

    def test_expected_time_non_negative(self):
        """Expected time must be non-negative."""
        mean_times = np.array([10.0, 8.0, 5.0, 2.0, 0.0])  # l_j

        for _ in range(100):
            # Random probability distribution
            probs = np.random.dirichlet(np.ones(5))
            t_hat = compute_expected_time(probs, mean_times)

            assert t_hat >= 0, f"Expected time must be >= 0, got {t_hat}"

    def test_expected_time_bounded(self):
        """Expected time should be bounded by max l_j."""
        mean_times = np.array([10.0, 8.0, 5.0, 2.0, 0.0])

        for _ in range(100):
            probs = np.random.dirichlet(np.ones(5))
            t_hat = compute_expected_time(probs, mean_times)

            # Should be bounded by max of non-q0 times
            assert t_hat <= max(mean_times[1:4]), f"Expected time should be <= max(l_j)"

    def test_q0_excluded(self):
        """Stage q0 (normal) should be excluded from computation."""
        # All probability on q0
        probs = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
        mean_times = np.array([100.0, 8.0, 5.0, 2.0, 0.0])

        t_hat = compute_expected_time(probs, mean_times)

        # When all prob is on q0, function should return l_1 as default
        assert t_hat == mean_times[1]


class TestAlertCondition:
    """Tests for formula (14) alert condition."""

    def test_formula_14_exact(self):
        """
        Formula (14): [P_u(t) >= b_2] * [max c(r) >= c_min] = 1

        Alert only when BOTH conditions are met.
        """
        assert alert_condition_simple(
            P_u=0.6, max_confidentiality=0.9, has_risk_activity=True,
            c_min=0.8, b_2=0.5
        ) == True

        # Only P_u condition met -> no alert
        assert alert_condition_simple(
            P_u=0.6, max_confidentiality=0.5, has_risk_activity=True,
            c_min=0.8, b_2=0.5
        ) == False

        # Only conf condition met -> no alert
        assert alert_condition_simple(
            P_u=0.3, max_confidentiality=0.9, has_risk_activity=True,
            c_min=0.8, b_2=0.5
        ) == False

        # Neither condition met -> no alert
        assert alert_condition_simple(
            P_u=0.3, max_confidentiality=0.5, has_risk_activity=True,
            c_min=0.8, b_2=0.5
        ) == False

    def test_requires_risk_activity(self):
        """Alert requires risk activity in resources."""
        # High P_u, high conf, but no risk activity -> no alert
        assert alert_condition_simple(
            P_u=0.9, max_confidentiality=0.9, has_risk_activity=False,
            c_min=0.8, b_2=0.5
        ) == False

    def test_boundary_values(self):
        """Test boundary values for thresholds."""
        # Exactly at thresholds
        assert alert_condition_simple(
            P_u=0.5, max_confidentiality=0.8, has_risk_activity=True,
            c_min=0.8, b_2=0.5
        ) == True

        # Just below thresholds
        assert alert_condition_simple(
            P_u=0.4999, max_confidentiality=0.8, has_risk_activity=True,
            c_min=0.8, b_2=0.5
        ) == False

        assert alert_condition_simple(
            P_u=0.5, max_confidentiality=0.7999, has_risk_activity=True,
            c_min=0.8, b_2=0.5
        ) == False

    def test_no_extra_conditions(self):
        """
        Verify formula (14) has NO extra conditions.

        There must be no stage-based shortcut such as 'or stage >= q2'.
        """
        # Low P_u, high stage should NOT trigger alert (no stage condition)
        assert alert_condition_simple(
            P_u=0.1, max_confidentiality=0.9, has_risk_activity=True,
            c_min=0.8, b_2=0.5
        ) == False

    def test_full_alert_condition(self):
        """Test full alert_condition function with resources."""
        resources = {
            0: Resource(0, 0.2),  # Low conf
            1: Resource(1, 0.9),  # High conf
            2: Resource(2, 0.5),  # Medium conf
        }

        # Resources at risk includes high-conf resource
        assert alert_condition(
            P_u=0.6,
            resources_at_risk_set={1, 2},
            resources=resources,
            c_min=0.8, b_2=0.5
        ) == True

        # Resources at risk has only low-conf resources
        assert alert_condition(
            P_u=0.6,
            resources_at_risk_set={0, 2},
            resources=resources,
            c_min=0.8, b_2=0.5
        ) == False

        # Empty resources at risk
        assert alert_condition(
            P_u=0.9,
            resources_at_risk_set=set(),
            resources=resources,
            c_min=0.8, b_2=0.5
        ) == False


class TestGRUStageEstimator:
    """Tests for GRU stage estimator."""

    def test_output_shape(self):
        """Output should have correct shape."""
        model = GRUStageEstimator(
            n_behavior_features=N_BEHAVIOR_FEATURES,
            n_resource_features=N_USER_RESOURCE_FEATURES,
            hidden_size=16,
            use_resource_states=True
        )

        batch_size = 4
        h = torch.zeros(batch_size, 16)
        o = torch.randn(batch_size, N_BEHAVIOR_FEATURES)
        z = torch.randn(batch_size, N_BEHAVIOR_FEATURES)
        y = torch.randn(batch_size, N_USER_RESOURCE_FEATURES)

        h_new, out = model.forward(h, o, z, y)

        assert h_new.shape == (batch_size, 16)
        assert out.shape == (batch_size, 6)  # 5 stages + 1 P_u

    def test_sequence_processing(self):
        """Sequence processing should work correctly."""
        model = GRUStageEstimator(hidden_size=16, use_resource_states=True)

        batch_size, seq_len = 4, 10
        o_seq = torch.randn(batch_size, seq_len, N_BEHAVIOR_FEATURES)
        z_seq = torch.randn(batch_size, seq_len, N_BEHAVIOR_FEATURES)
        y_seq = torch.randn(batch_size, seq_len, N_USER_RESOURCE_FEATURES)

        h_seq, out_seq = model.forward_sequence(o_seq, z_seq, y_seq)

        assert h_seq.shape == (batch_size, seq_len, 16)
        assert out_seq.shape == (batch_size, seq_len, 6)

    def test_parameter_count(self):
        """Model should have expected parameter count."""
        model = GRUStageEstimator(
            n_behavior_features=5,
            n_resource_features=4,
            hidden_size=16,
            use_resource_states=True
        )

        n_params = model.count_parameters()
        assert n_params > 0
        assert n_params < 10000  # Should be small model


class TestEarlyWarning:
    """Tests for formula (15) early warning tuple."""

    def test_early_warning_creation(self):
        """Early warning tuple should be created correctly."""
        stage_probs = np.array([0.1, 0.3, 0.4, 0.15, 0.05])
        mean_times = np.array([10.0, 8.0, 5.0, 2.0, 0.0])
        observation = np.array([0, 1, 1, 0, 0])

        warning = create_early_warning(
            user_id=42,
            t=50,
            stage_probs=stage_probs,
            P_u=0.75,
            mean_times=mean_times,
            resources_at_risk_set={1, 5, 10},
            observation=observation
        )

        assert warning.user_id == 42
        assert warning.time == 50
        assert warning.estimated_stage == 2  # argmax of probs
        assert warning.exfil_probability == 0.75
        assert warning.expected_time > 0
        assert warning.resources_at_risk == {1, 5, 10}
        assert warning.triggered_indicators == {1, 2}  # Indices where obs > 0.5
