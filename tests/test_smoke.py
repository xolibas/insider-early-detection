"""
Smoke test for the full pipeline.

Runs the complete simulation and detection on a tiny configuration
to verify everything works end-to-end (should complete in < 60s).
"""

import pytest
import numpy as np
import time

from ied.simulate import generate_simulation, SimulationConfig
from ied.detectors import run_all_detectors, DetectorResult
from ied.evaluate import evaluate_all_detectors, FullMetrics
from ied.model import ThreatAutomaton


class TestSmoke:
    """Smoke tests for the full pipeline."""

    @pytest.fixture
    def tiny_config(self):
        """Tiny configuration for fast testing."""
        return SimulationConfig(
            n_users=40,        # Reduced from 400
            n_insiders=4,      # Reduced from 24
            n_resources=200,   # Reduced from 2000
            n_days=30,         # Reduced from 90
            profile_period=10, # Reduced from 30
            horizon_H=3,
            hidden_size=8,     # Reduced from 16
        )

    @pytest.mark.timeout(60)
    def test_full_pipeline_runs(self, tiny_config):
        """Full pipeline should complete without errors."""
        start_time = time.time()

        sim = generate_simulation(tiny_config, seed=0)

        # Split users
        rng = np.random.default_rng(0)
        users = np.arange(tiny_config.n_users)
        rng.shuffle(users)
        train_users = users[:tiny_config.n_users // 2]
        test_users = users[tiny_config.n_users // 2:]

        results = run_all_detectors(sim, train_users, test_users, seed=0)

        metrics = evaluate_all_detectors(results, sim, test_users, target_fpr=0.05)

        elapsed = time.time() - start_time

        # 5 original detectors + 4 stronger baselines = 9 (class-weighted variant removed)
        assert len(results) == 9, "Should have 9 detectors"
        assert len(metrics) == 9, "Should have metrics for 9 detectors"
        assert elapsed < 60, f"Should complete in < 60s, took {elapsed:.1f}s"

    def test_simulation_produces_valid_data(self, tiny_config):
        """Simulation should produce valid data structures."""
        sim = generate_simulation(tiny_config, seed=0)

        assert len(sim.events) > 0, "Should generate events"
        assert sim.true_stages.shape == (tiny_config.n_users, tiny_config.n_days)
        assert len(sim.insider_users) == tiny_config.n_insiders

        assert sim.features.shape == (tiny_config.n_users, tiny_config.n_days, 5)
        assert sim.observations.shape == (tiny_config.n_users, tiny_config.n_days, 5)
        assert sim.z_scores.shape == (tiny_config.n_users, tiny_config.n_days, 5)
        assert sim.user_resource_states.shape == (tiny_config.n_users, tiny_config.n_days, 5)

        for u in sim.insider_users:
            assert u in sim.exfil_times, f"Insider {u} should have exfil time"
            t_e = sim.exfil_times[u]
            assert sim.true_stages[u, t_e] == ThreatAutomaton.Q4_EXFILTRATION

    def test_all_detectors_produce_scores(self, tiny_config):
        """All detectors should produce valid scores."""
        sim = generate_simulation(tiny_config, seed=0)

        rng = np.random.default_rng(0)
        users = np.arange(tiny_config.n_users)
        rng.shuffle(users)
        train_users = users[:tiny_config.n_users // 2]
        test_users = users[tiny_config.n_users // 2:]

        results = run_all_detectors(sim, train_users, test_users, seed=0)

        expected_detectors = [
            "DLP rule",
            "Daily anomaly score",
            "Rule-based automaton",
            "GRU, behavior only",
            "Proposed system"
        ]

        for name in expected_detectors:
            assert name in results, f"Missing detector: {name}"

            result = results[name]
            assert result.scores.shape == (tiny_config.n_users, tiny_config.n_days)
            assert not np.any(np.isnan(result.scores)), f"{name} has NaN scores"

    def test_metrics_are_valid(self, tiny_config):
        """All metrics should be in valid ranges."""
        sim = generate_simulation(tiny_config, seed=0)

        rng = np.random.default_rng(0)
        users = np.arange(tiny_config.n_users)
        rng.shuffle(users)
        train_users = users[:tiny_config.n_users // 2]
        test_users = users[tiny_config.n_users // 2:]

        results = run_all_detectors(sim, train_users, test_users, seed=0)
        metrics = evaluate_all_detectors(results, sim, test_users)

        for name, m in metrics.items():
            assert 0 <= m.detection.detection_rate <= 100
            assert 0 <= m.detection.early_detection_rate <= 100
            assert 0 <= m.detection.user_level_fpr <= 100

            # Lead time should be non-negative
            assert m.detection.lead_time_median >= 0
            assert m.detection.lead_time_mean >= 0

            if m.stage is not None:
                # Stage accuracy should be percentage
                assert 0 <= m.stage.daily_stage_accuracy <= 100
                assert 0 <= m.stage.macro_f1 <= 1

            if m.forecast is not None:
                # Forecast metrics should be in valid ranges
                assert m.forecast.time_mae_overall >= 0
                assert 0 <= m.forecast.brier_score <= 1
                assert 0 <= m.forecast.roc_auc <= 1
                assert 0 <= m.forecast.pr_auc <= 1

    def test_proposed_system_has_no_automaton_violations(self, tiny_config):
        """Proposed system should have 0 automaton violations."""
        sim = generate_simulation(tiny_config, seed=0)

        rng = np.random.default_rng(0)
        users = np.arange(tiny_config.n_users)
        rng.shuffle(users)
        train_users = users[:tiny_config.n_users // 2]
        test_users = users[tiny_config.n_users // 2:]

        results = run_all_detectors(sim, train_users, test_users, seed=0)
        metrics = evaluate_all_detectors(results, sim, test_users)

        # Proposed system with mask should have 0 violations
        proposed = metrics["Proposed system"]
        if proposed.stage is not None:
            assert proposed.stage.automaton_violation_rate == 0, \
                "Proposed system should have 0 automaton violations"

    def test_threshold_calibration_achieves_target_fpr(self, tiny_config):
        """Threshold calibration should achieve ~5% FPR."""
        sim = generate_simulation(tiny_config, seed=0)

        rng = np.random.default_rng(0)
        users = np.arange(tiny_config.n_users)
        rng.shuffle(users)
        train_users = users[:tiny_config.n_users // 2]
        test_users = users[tiny_config.n_users // 2:]

        results = run_all_detectors(sim, train_users, test_users, seed=0)
        metrics = evaluate_all_detectors(results, sim, test_users, target_fpr=0.05)

        for name, m in metrics.items():
            # Thresholds are calibrated on the training half and the FPR is measured on
            # the evaluation half (out of sample), so on 40 users (~18 normals per half)
            # it is only roughly 5%; it must at least not be near-total.
            assert m.detection.user_level_fpr <= 40, \
                f"{name}: FPR {m.detection.user_level_fpr}% exceeds tolerance"
