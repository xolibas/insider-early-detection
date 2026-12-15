"""
Tests that ied/ follows the paper: permission changes, per-resource state, gate, split, calibration.
"""

import numpy as np
import pytest
import torch

from ied.simulate import (
    generate_simulation,
    generate_normal_events,
    stratified_split,
    resources_at_risk_for,
    SimulationConfig,
    _window_pairs_and_counts,
    ACTION_CODES,
)
from ied.model import compute_resource_state, Resource, Event
from ied.stages import resources_at_risk, alert_condition
from ied.detectors import (
    DetectorResult,
    dlp_rule_detector,
    gru_behavior_only_detector,
    proposed_system_detector,
    isolation_forest_detector,
    logistic_regression_detector,
    lstm_detector,
    resource_state_rule_detector,
    LSTMStageEstimator,
    build_early_warnings,
)
from ied.stages import GRUStageEstimator
from ied.evaluate import calibrate_threshold, evaluate_detector


def small_config(**kw):
    base = dict(n_users=60, n_insiders=6, n_resources=150, n_days=40,
                profile_period=15, hidden_size=8)
    base.update(kw)
    return SimulationConfig(**base)


@pytest.fixture(scope="module")
def sim():
    return generate_simulation(small_config(), seed=3)


@pytest.fixture(scope="module")
def sim_n3():
    return generate_simulation(small_config(window_length=3), seed=3)


class TestBenignPermissionChanges:
    def test_normal_users_produce_permission_changes(self, sim):
        insiders = sim.insider_users
        normal_perm = [e for e in sim.events
                       if e.a == "permission_change" and e.u not in insiders]
        assert len(normal_perm) > 0

    def test_admin_rate_higher_than_other_roles(self):
        cfg = small_config(n_users=200, n_insiders=2, n_resources=200, n_days=60)
        s = generate_simulation(cfg, seed=0)
        role = s.system_config.role_assignment
        perm = np.zeros(cfg.n_users)
        for e in s.events:
            if e.a == "permission_change" and e.u not in s.insider_users:
                perm[e.u] += 1
        users = [u for u in range(cfg.n_users) if u not in s.insider_users]
        admin = np.mean([perm[u] for u in users if role[u] == 3]) / cfg.n_days
        other = np.mean([perm[u] for u in users if role[u] != 3]) / cfg.n_days
        assert 0.15 < admin < 0.5          # target 0.3/day
        assert other < 0.12                # target 0.05/day
        assert admin > 3 * other

    def test_role_profile_rates(self):
        rp = SimulationConfig().role_profiles
        assert rp.shape == (4, 6)
        assert rp[3, 5] == pytest.approx(0.3)
        assert np.allclose(rp[:3, 5], 0.05)

    def test_permission_changes_on_resources_already_accessed(self, sim):
        seen = {}
        by_day = {}
        for e in sim.events:
            by_day.setdefault((e.u, e.t), []).append(e)
        for (u, t), evs in sorted(by_day.items(), key=lambda kv: kv[0][1]):
            if u in sim.insider_users:
                continue
            before = seen.setdefault(u, set())
            today_non_perm = {e.r for e in evs if e.a != "permission_change"}
            for e in evs:
                if e.a == "permission_change":
                    assert e.r in before or e.r in today_non_perm
            before.update(e.r for e in evs)

    def test_sanctioned_days_archive_confidential_resources(self):
        resources = {r: Resource(r, c) for r, c in
                     enumerate([0.2] * 80 + [0.5] * 40 + [0.8] * 30)}
        profile = np.array([0.0, 0.0, 0.0, 8.0, 0.0, 0.0], dtype=np.float32)
        rng = np.random.default_rng(0)
        evs = generate_normal_events(0, 0, 5, resources, profile, set(), rng,
                                     is_sanctioned_copy=True)
        archives = [e for e in evs if e.a == "archive"]
        assert len(archives) > 3
        assert all(resources[e.r].confidentiality >= 0.8 for e in archives)


class TestPerResourceState:
    def test_default_mode(self):
        assert SimulationConfig().resource_state_mode == "per_resource"
        assert SimulationConfig().b3 == 2.0

    @pytest.mark.parametrize("fixture", ["sim", "sim_n3"])
    def test_raw_state_matches_model_compute_resource_state(self, fixture, request):
        s = request.getfixturevalue(fixture)
        n = s.config.window_length
        rng = np.random.default_rng(0)
        for t in (5, 20, 33):
            for r in rng.choice(s.config.n_resources, 6, replace=False):
                events = [e for e in s.events if e.r == r and t - n < e.t <= t]
                r2u = {r: {e.u for e in events}}
                expected = compute_resource_state(
                    s.resources[int(r)], s.events, t, r2u, window_start=t - n + 1)
                np.testing.assert_allclose(s.resource_states_raw[t, r], expected)

    def test_window_degree_counts_distinct_users_over_window(self, sim_n3):
        t = 20
        users, res = sim_n3.window_pairs[t]
        r = int(np.bincount(res).argmax())
        distinct = {e.u for e in sim_n3.events if e.r == r and t - 3 < e.t <= t}
        assert sim_n3.resource_states_raw[t, r, 1] == len(distinct)
        assert len(distinct) == int((res == r).sum())

    def test_user_state_is_componentwise_max_over_accessed_resources(self, sim):
        t = 25
        for u in (1, 7, 30):
            accessed = sorted({e.r for e in sim.events if e.u == u and e.t == t})
            expected = sim.resource_states[t, accessed].max(axis=0)
            np.testing.assert_allclose(sim.user_resource_states[u, t], expected, rtol=1e-5)

    def test_d_v_g_are_per_resource_not_per_user(self, sim):
        """y_u copies = max over resources of copies of that resource, not the user's total."""
        from collections import Counter
        found = False
        for u in range(sim.config.n_users):
            for t in (20, 25, 30):
                per_r = Counter(e.r for e in sim.events if e.u == u and e.t == t and e.a == "copy")
                if sum(per_r.values()) > 3:
                    accessed = sorted({e.r for e in sim.events if e.u == u and e.t == t})
                    copies_y = sim.resource_states_raw[t, accessed, 2].max()
                    # user's own total exceeds any per-resource count unless one resource got all
                    assert copies_y >= max(per_r.values())
                    if sum(per_r.values()) > copies_y:
                        found = True
                        norm = (copies_y - sim.y_norm_mean[2]) / sim.y_norm_std[2]
                        assert sim.user_resource_states[u, t, 2] == pytest.approx(norm, rel=1e-4)
        assert found

    def test_normalisation_uses_training_half_only(self):
        s = generate_simulation(small_config(y_norm_mode="train"), seed=3)
        u_arr = np.array([e.u for e in s.events]); t_arr = np.array([e.t for e in s.events])
        r_arr = np.array([e.r for e in s.events])
        a_arr = np.array([ACTION_CODES[e.a] for e in s.events])
        conf = np.array([s.resources[r].confidentiality for r in range(s.config.n_resources)],
                        dtype=np.float32)

        def stats(mask):
            Y, _ = _window_pairs_and_counts(
                t_arr[mask], u_arr[mask], r_arr[mask], a_arr[mask], conf,
                s.config.n_users, s.config.n_days, s.config.window_length)
            prof = Y[:s.config.profile_period].reshape(-1, 5)
            return prof.mean(0), prof.std(0)

        train_mask = np.isin(u_arr, s.train_users)
        m_train, sd_train = stats(train_mask)
        m_all, _ = stats(np.ones_like(train_mask))
        np.testing.assert_allclose(s.y_norm_mean, m_train, rtol=1e-5)
        np.testing.assert_allclose(s.y_norm_std, np.maximum(sd_train, 1e-6), rtol=1e-4)
        assert not np.allclose(s.y_norm_mean[1], m_all[1])   # deg: half vs all users

    def test_default_normalisation_uses_all_events(self, sim):
        prof = sim.resource_states_raw[:sim.config.profile_period].reshape(-1, 5)
        np.testing.assert_allclose(sim.y_norm_mean, prof.mean(0), rtol=1e-5)
        np.testing.assert_allclose(sim.y_norm_std, np.maximum(prof.std(0), 1e-6), rtol=1e-4)

    def test_user_counts_mode_available_for_ablation(self):
        s = generate_simulation(small_config(resource_state_mode="user_counts"), seed=3)
        np.testing.assert_array_equal(s.user_resource_states, s.user_resource_states_user_counts)
        d = generate_simulation(small_config(), seed=3)
        assert not np.allclose(d.user_resource_states, s.user_resource_states)
        np.testing.assert_array_equal(d.user_resource_states_user_counts,
                                      s.user_resource_states_user_counts)

    def test_unknown_mode_rejected(self):
        with pytest.raises(ValueError):
            generate_simulation(small_config(resource_state_mode="nope"), seed=0)


class TestResourcesAtRiskAndGate:
    def test_baseline_uses_all_profile_days_on_components_2_to_5(self, sim):
        P = sim.config.profile_period
        np.testing.assert_allclose(
            sim.resource_baselines, sim.resource_states[:P, :, 1:].mean(axis=0), rtol=1e-5)
        assert sim.resource_baselines.shape == (sim.config.n_resources, 4)

    def test_gate_matches_stages_functions(self, sim):
        """Vectorised gate == resources_at_risk() + alert_condition() from stages.py."""
        rng = np.random.default_rng(1)
        checked_open = checked_closed = 0
        for _ in range(400):
            u = int(rng.integers(0, sim.config.n_users)); t = int(rng.integers(0, sim.config.n_days))
            users, res = sim.window_pairs[t]
            lo, hi = np.searchsorted(users, u, "left"), np.searchsorted(users, u, "right")
            d_t = {(u, int(r)) for r in res[lo:hi]}
            states = {int(r): sim.resource_states[t, r, 1:] for r in res[lo:hi]}
            base = {int(r): sim.resource_baselines[r] for r in res[lo:hi]}
            rp = resources_at_risk(u, d_t, states, base, threshold=sim.config.b3)
            assert rp == resources_at_risk_for(sim, u, t)
            expected = alert_condition(1.0, rp, sim.resources, c_min=sim.config.c_min, b_2=0.5)
            assert bool(sim.resource_gate[u, t]) == expected
            checked_open += expected; checked_closed += (not expected)
        assert checked_open > 0 and checked_closed > 0

    def test_gate_requires_confidential_resource_in_R_prime(self, sim):
        for u in range(0, 60, 5):
            for t in (20, 30):
                rp = resources_at_risk_for(sim, u, t)
                has = any(sim.resources[r].confidentiality >= 0.8 for r in rp)
                assert bool(sim.resource_gate[u, t]) == has

    def test_proposed_score_is_P_times_gate(self, sim):
        tr, te = sim.train_users, sim.test_users
        res = proposed_system_detector(sim, tr, te, seed=0)
        np.testing.assert_allclose(res.scores, res.exfil_probs * sim.resource_gate, rtol=1e-6)
        assert np.all(res.scores[~sim.resource_gate] == 0)


class TestEarlyWarnings:
    def test_tuple_per_alert(self, sim):
        tr, te = sim.train_users, sim.test_users
        res = proposed_system_detector(sim, tr, te, seed=0)
        thr = float(np.quantile(res.scores[sim.test_users][:, 15:], 0.9))
        ws = build_early_warnings(sim, res, thr, te)
        alerts = {(u, t) for u in te for t in range(sim.config.profile_period, sim.config.n_days)
                  if res.scores[u, t] > thr}
        assert len(ws) == len(alerts) > 0
        for w in ws:
            assert (w.user_id, w.time) in alerts
            assert w.exfil_probability == pytest.approx(float(res.exfil_probs[w.user_id, w.time]))
            assert w.estimated_stage == int(np.argmax(res.stage_probs[w.user_id, w.time]))
            assert w.triggered_indicators == {
                i for i, o in enumerate(sim.observations[w.user_id, w.time]) if o > 0.5}
            assert w.resources_at_risk == resources_at_risk_for(sim, w.user_id, w.time)
            assert any(sim.resources[r].confidentiality >= 0.8 for r in w.resources_at_risk)
            assert w.expected_time >= 0

    def test_evaluate_detector_stores_warnings(self, sim):
        tr, te = sim.train_users, sim.test_users
        res = proposed_system_detector(sim, tr, te, seed=0)
        evaluate_detector(res, sim, te, 0.05, tr)
        assert res.early_warnings is not None
        assert res.threshold is not None


class TestBaselines:
    def test_dlp_uses_transferred_resource_confidentiality(self, sim):
        s = dlp_rule_detector(sim).scores
        expected = np.zeros_like(s)
        for e in sim.events:
            if e.a == "transfer" and sim.resources[e.r].confidentiality >= sim.config.c_min:
                expected[e.u, e.t] += 1
        np.testing.assert_array_equal(s, expected)
        # a user who transfers a low-c resource while having touched a confidential one
        # on the same day must NOT fire
        low = [e for e in sim.events if e.a == "transfer"
               and sim.resources[e.r].confidentiality < 0.8]
        assert low and all(
            s[e.u, e.t] == sum(1 for x in sim.events if x.u == e.u and x.t == e.t
                               and x.a == "transfer" and sim.resources[x.r].confidentiality >= 0.8)
            for e in low[:50])

    def test_gru_behavior_only_has_no_y_and_no_gate(self, sim):
        res = gru_behavior_only_detector(sim, sim.train_users, sim.test_users, seed=0)
        np.testing.assert_array_equal(res.scores, res.exfil_probs.astype(np.float32))
        assert (res.scores[~sim.resource_gate] > 0).any()   # not gated

    def test_gru_input_is_o_z5_y(self):
        m = GRUStageEstimator(use_resource_states=True)
        assert m.input_size == 15
        assert GRUStageEstimator(use_resource_states=False).input_size == 10

    def test_lstm_input_same_as_gru_and_z_scaled(self):
        m = LSTMStageEstimator(hidden_size=8)
        assert m.lstm.input_size == 15
        o = torch.zeros(2, 3, 5); y = torch.zeros(2, 3, 5)
        z = torch.ones(2, 3, 5) * 5.0
        _, out = m.forward_sequence(o, z, y)
        x = torch.cat([o, z / 5.0, y], dim=-1)
        ref, _ = m.lstm(x)
        _, out2 = m.forward_sequence(o, z, y)
        torch.testing.assert_close(out, m.output_layer(ref))
        assert not hasattr(m, "mask")

    @pytest.mark.parametrize("det", [isolation_forest_detector, logistic_regression_detector, lstm_detector])
    def test_gated_baselines_zero_outside_gate(self, sim, det):
        res = det(sim, sim.train_users, sim.test_users, seed=0)
        assert np.all(res.scores[~sim.resource_gate] == 0)
        assert (res.scores[sim.resource_gate] > 0).any()

    def test_resource_rule_has_no_network_and_uses_confidential_resources(self, sim):
        res = resource_state_rule_detector(sim, sim.train_users, sim.test_users)
        assert res.exfil_probs is None and res.stage_probs is None
        u, t = 4, 28
        users, rr = sim.window_pairs[t]
        lo, hi = np.searchsorted(users, u, "left"), np.searchsorted(users, u, "right")
        conf = [r for r in rr[lo:hi] if sim.resources[int(r)].confidentiality >= 0.8]
        exp = max([sim.resource_deviation[t, r] for r in conf], default=0.0)
        assert res.scores[u, t] == pytest.approx(exp, rel=1e-5)


class TestOutOfSampleCalibration:
    def test_threshold_from_training_normals_fpr_on_test_normals(self, sim):
        n, d = sim.config.n_users, sim.config.n_days
        rng = np.random.default_rng(0)
        scores = rng.random((n, d)).astype(np.float32)
        res = DetectorResult("x", scores, None, None, None, None)
        tr, te = sim.train_users, sim.test_users
        evaluate = evaluate_detector(res, sim, te, 0.05, calibration_users=tr)
        train_normals = [u for u in tr if u not in sim.insider_users]
        expected = np.quantile([scores[u, 15:].max() for u in train_normals], 0.95)
        assert res.threshold == pytest.approx(float(expected))
        test_normals = [u for u in te if u not in sim.insider_users]
        fpr = 100 * np.mean([(scores[u, 15:] > expected).any() for u in test_normals])
        assert evaluate.detection.user_level_fpr == pytest.approx(fpr)

    def test_default_calibration_uses_training_half(self, sim):
        n, d = sim.config.n_users, sim.config.n_days
        scores = np.random.default_rng(1).random((n, d)).astype(np.float32)
        a = DetectorResult("x", scores, None, None, None, None)
        b = DetectorResult("x", scores, None, None, None, None)
        evaluate_detector(a, sim, sim.test_users)
        evaluate_detector(b, sim, sim.test_users, calibration_users=sim.train_users)
        assert a.threshold == b.threshold


class TestStratifiedSplit:
    def test_each_half_has_half_of_the_insiders(self):
        s = generate_simulation(SimulationConfig(n_resources=100, n_days=35, profile_period=30),
                                seed=0)
        tr, te = set(s.train_users.tolist()), set(s.test_users.tolist())
        assert len(tr) == len(te) == 200 and not (tr & te)
        assert len(tr & s.insider_users) == len(te & s.insider_users) == 12

    @pytest.mark.parametrize("seed", range(5))
    def test_split_function(self, seed):
        ins = set(np.random.default_rng(seed).choice(100, 10, replace=False).tolist())
        tr, te = stratified_split(100, ins, seed)
        assert sorted(set(tr) | set(te)) == list(range(100))
        assert len(set(tr) & ins) == len(set(te) & ins) == 5
        assert len(tr) == len(te) == 50

    def test_split_deterministic(self):
        a = stratified_split(100, {1, 2, 3, 4}, 7); b = stratified_split(100, {1, 2, 3, 4}, 7)
        np.testing.assert_array_equal(a[0], b[0])
