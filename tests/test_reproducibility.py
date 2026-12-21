"""
Tests for reproducibility.

Verifies:
- Two runs with the same seed produce identical metrics
"""

import pytest
import numpy as np
import torch

from ied.simulate import generate_simulation, SimulationConfig
from ied.detectors import run_all_detectors
from ied.evaluate import evaluate_all_detectors


class TestReproducibility:
    """Tests for deterministic reproducibility."""

    def test_simulation_reproducibility(self):
        """Same seed should produce identical simulation data."""
        config = SimulationConfig(
            n_users=50,
            n_insiders=5,
            n_resources=200,
            n_days=30
        )

        sim1 = generate_simulation(config, seed=42)
        sim2 = generate_simulation(config, seed=42)

        assert len(sim1.events) == len(sim2.events)

        np.testing.assert_array_equal(sim1.true_stages, sim2.true_stages)
        np.testing.assert_array_equal(sim1.features, sim2.features)
        np.testing.assert_array_equal(sim1.observations, sim2.observations)
        np.testing.assert_array_equal(sim1.z_scores, sim2.z_scores)

        assert sim1.insider_users == sim2.insider_users
        assert sim1.exfil_times == sim2.exfil_times

    def test_different_seeds_differ(self):
        """Different seeds should produce different data."""
        config = SimulationConfig(
            n_users=50,
            n_insiders=5,
            n_resources=200,
            n_days=30
        )

        sim1 = generate_simulation(config, seed=42)
        sim2 = generate_simulation(config, seed=43)

        # Events should differ
        assert len(sim1.events) != len(sim2.events) or \
               sim1.insider_users != sim2.insider_users

    @pytest.mark.slow
    def test_full_pipeline_reproducibility(self):
        """Full pipeline should be reproducible."""
        config = SimulationConfig(
            n_users=50,
            n_insiders=5,
            n_resources=200,
            n_days=30,
            profile_period=10
        )

        seed = 42

        sim1 = generate_simulation(config, seed)
        rng1 = np.random.default_rng(seed)
        users1 = np.arange(config.n_users)
        rng1.shuffle(users1)
        train1, test1 = users1[:25], users1[25:]

        results1 = run_all_detectors(sim1, train1, test1, seed=seed, device="cpu")
        metrics1 = evaluate_all_detectors(results1, sim1, test1, target_fpr=0.05)

        sim2 = generate_simulation(config, seed)
        rng2 = np.random.default_rng(seed)
        users2 = np.arange(config.n_users)
        rng2.shuffle(users2)
        train2, test2 = users2[:25], users2[25:]

        results2 = run_all_detectors(sim2, train2, test2, seed=seed, device="cpu")
        metrics2 = evaluate_all_detectors(results2, sim2, test2, target_fpr=0.05)

        for name in metrics1:
            m1 = metrics1[name]
            m2 = metrics2[name]

            assert m1.detection.detection_rate == m2.detection.detection_rate, \
                f"Detection rate mismatch for {name}"
            assert m1.detection.early_detection_rate == m2.detection.early_detection_rate, \
                f"Early detection rate mismatch for {name}"

    def test_torch_reproducibility(self):
        """PyTorch operations should be reproducible."""
        torch.manual_seed(42)
        np.random.seed(42)

        t1 = torch.randn(10, 10)
        w1 = torch.randn(10, 5)
        r1 = t1 @ w1

        torch.manual_seed(42)
        np.random.seed(42)

        t2 = torch.randn(10, 10)
        w2 = torch.randn(10, 5)
        r2 = t2 @ w2

        torch.testing.assert_close(r1, r2)


class TestDeterministicFlag:
    def test_deterministic_mode_identical_scores(self):
        """With deterministic mode on, two runs of one seed give identical scores."""
        from ied import determinism
        from ied.detectors import proposed_system_detector, lstm_detector

        config = SimulationConfig(n_users=30, n_insiders=4, n_resources=100,
                                  n_days=30, profile_period=10)
        seed = 7
        sim = generate_simulation(config, seed)
        users = np.arange(config.n_users)
        np.random.default_rng(seed).shuffle(users)
        kw = dict(train_users=users[:15], test_users=users[15:], seed=seed,
                  device="cpu", verbose=False)
        determinism.enable(True)
        try:
            for det in (proposed_system_detector, lstm_detector):
                a = det(sim, **kw)
                b = det(sim, **kw)
                np.testing.assert_array_equal(a.scores, b.scores)
                np.testing.assert_array_equal(a.exfil_probs, b.exfil_probs)
        finally:
            determinism.enable(False)
