"""
Tests for the stronger baselines (same inputs as the proposed system).

Tests that:
1. Each detector runs without error
2. Output shapes are correct
3. FPR calibration produces reasonable thresholds
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest

from ied.simulate import generate_simulation, SimulationConfig
from ied.detectors import (
    resource_state_rule_detector,
    isolation_forest_detector,
    logistic_regression_detector,
    lstm_detector,
    run_robustness_detectors,
)
from ied.evaluate import evaluate_all_detectors


@pytest.fixture
def small_sim():
    """Generate a small simulation for testing."""
    config = SimulationConfig(
        n_users=50,
        n_insiders=5,
        n_resources=100,
        n_days=30,
        profile_period=10
    )
    return generate_simulation(config, seed=42)


@pytest.fixture
def train_test_split(small_sim):
    """Split users into train and test sets."""
    n_users = small_sim.config.n_users
    rng = np.random.default_rng(42)
    all_users = np.arange(n_users)
    rng.shuffle(all_users)
    train_users = all_users[:n_users // 2]
    test_users = all_users[n_users // 2:]
    return train_users, test_users


class TestResourceStateRule:
    """Tests for resource-state rule detector."""

    def test_runs_without_error(self, small_sim, train_test_split):
        train_users, test_users = train_test_split
        result = resource_state_rule_detector(
            small_sim, train_users, test_users, seed=42
        )
        assert result is not None
        assert result.name == "Resource-state rule"

    def test_output_shape(self, small_sim, train_test_split):
        train_users, test_users = train_test_split
        result = resource_state_rule_detector(
            small_sim, train_users, test_users, seed=42
        )
        assert result.scores.shape == (small_sim.config.n_users, small_sim.config.n_days)

    def test_scores_non_negative(self, small_sim, train_test_split):
        train_users, test_users = train_test_split
        result = resource_state_rule_detector(
            small_sim, train_users, test_users, seed=42
        )
        assert np.all(result.scores >= 0)


class TestIsolationForest:
    """Tests for Isolation Forest detector."""

    def test_runs_without_error(self, small_sim, train_test_split):
        train_users, test_users = train_test_split
        result = isolation_forest_detector(
            small_sim, train_users, test_users, seed=42
        )
        assert result is not None
        assert result.name == "Isolation Forest"

    def test_output_shape(self, small_sim, train_test_split):
        train_users, test_users = train_test_split
        result = isolation_forest_detector(
            small_sim, train_users, test_users, seed=42
        )
        assert result.scores.shape == (small_sim.config.n_users, small_sim.config.n_days)


class TestLogisticRegression:
    """Tests for Logistic Regression detector."""

    def test_runs_without_error(self, small_sim, train_test_split):
        train_users, test_users = train_test_split
        result = logistic_regression_detector(
            small_sim, train_users, test_users, seed=42
        )
        assert result is not None
        assert result.name == "Logistic Regression"

    def test_output_shape(self, small_sim, train_test_split):
        train_users, test_users = train_test_split
        result = logistic_regression_detector(
            small_sim, train_users, test_users, seed=42
        )
        assert result.scores.shape == (small_sim.config.n_users, small_sim.config.n_days)

    def test_scores_are_probabilities(self, small_sim, train_test_split):
        train_users, test_users = train_test_split
        result = logistic_regression_detector(
            small_sim, train_users, test_users, seed=42
        )
        # Logistic regression outputs probabilities in [0, 1]
        assert np.all(result.scores >= 0)
        assert np.all(result.scores <= 1)


class TestLSTM:
    """Tests for LSTM detector."""

    def test_runs_without_error(self, small_sim, train_test_split):
        train_users, test_users = train_test_split
        result = lstm_detector(
            small_sim, train_users, test_users, seed=42, device="cpu"
        )
        assert result is not None
        assert result.name == "LSTM"

    def test_output_shape(self, small_sim, train_test_split):
        train_users, test_users = train_test_split
        result = lstm_detector(
            small_sim, train_users, test_users, seed=42, device="cpu"
        )
        assert result.scores.shape == (small_sim.config.n_users, small_sim.config.n_days)
        assert result.stage_probs.shape == (small_sim.config.n_users, small_sim.config.n_days, 5)
        assert result.estimated_stages.shape == (small_sim.config.n_users, small_sim.config.n_days)

    def test_has_training_metrics(self, small_sim, train_test_split):
        train_users, test_users = train_test_split
        result = lstm_detector(
            small_sim, train_users, test_users, seed=42, device="cpu"
        )
        assert result.training_loss is not None
        assert result.n_parameters is not None
        assert result.training_time is not None


class TestRobustnessDetectors:
    """Tests for running all robustness detectors together."""

    def test_run_robustness_detectors(self, small_sim, train_test_split):
        train_users, test_users = train_test_split
        results = run_robustness_detectors(
            small_sim, train_users, test_users, seed=42, device="cpu"
        )

        # Should have 6 detectors
        expected_detectors = [
            "GRU, behavior only",
            "Proposed system",
            "Resource-state rule",
            "Isolation Forest",
            "Logistic Regression",
            "LSTM",
        ]

        for det in expected_detectors:
            assert det in results, f"Missing detector: {det}"
            assert results[det].scores.shape == (small_sim.config.n_users, small_sim.config.n_days)


class TestFPRCalibration:
    """Tests for FPR calibration of detectors."""

    def test_fpr_calibration(self, small_sim, train_test_split):
        """Test that FPR calibration produces reasonable results."""
        train_users, test_users = train_test_split

        results = run_robustness_detectors(
            small_sim, train_users, test_users, seed=42, device="cpu"
        )

        metrics = evaluate_all_detectors(results, small_sim, test_users, target_fpr=0.05)

        for det_name, det_metrics in metrics.items():
            fpr = det_metrics.detection.user_level_fpr
            # Out-of-sample FPR (calibrated on the training half) on 25 users: loose bound
            assert 0 <= fpr <= 40, f"{det_name} FPR {fpr:.1f}% out of range"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
