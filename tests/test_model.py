"""
Tests for the formal model (formulas 1-9).

Verifies:
- Indicators (6) are 0/1 and observation vector has length m
- Resource state vector has 5 components and c(r) is in [0, 1]
- Role-based profiles give different indicators for different roles
- Event -> feature computation on hand-made examples
"""

import pytest
import numpy as np

from ied.model import (
    SystemConfig,
    Event,
    Resource,
    RoleProfile,
    ThreatAutomaton,
    build_access_graph,
    compute_resource_state,
    sliding_window,
    compute_indicator,
    observation_vector,
    extract_features_from_window,
    aggregate_user_resource_state,
    N_BEHAVIOR_FEATURES,
)


class TestEvent:
    """Tests for Event structure (formula 2)."""

    def test_event_creation(self):
        """Event should store all fields correctly."""
        e = Event(t=5, u=10, r=20, a="copy", is_off_hours=True)

        assert e.t == 5
        assert e.u == 10
        assert e.r == 20
        assert e.a == "copy"
        assert e.is_off_hours == True

    def test_event_tuple_behavior(self):
        """Event should behave like a tuple."""
        e = Event(t=1, u=2, r=3, a="read")

        # Should be hashable (for sets)
        s = {e}
        assert e in s


class TestResource:
    """Tests for Resource structure."""

    def test_resource_creation(self):
        """Resource should validate confidentiality."""
        r = Resource(resource_id=1, confidentiality=0.8)
        assert r.resource_id == 1
        assert r.confidentiality == 0.8

    def test_confidentiality_in_range(self):
        """c(r) must be in [0, 1]."""
        Resource(0, 0.0)
        Resource(1, 0.5)
        Resource(2, 1.0)

        with pytest.raises(ValueError):
            Resource(3, -0.1)

        with pytest.raises(ValueError):
            Resource(4, 1.1)


class TestAccessGraph:
    """Tests for access relation and bipartite graph (formula 3)."""

    def test_build_access_graph(self):
        """Access graph should contain (u, r) pairs from events."""
        events = [
            Event(t=1, u=0, r=10, a="read"),
            Event(t=1, u=0, r=11, a="copy"),
            Event(t=2, u=1, r=10, a="read"),
            Event(t=2, u=1, r=12, a="archive"),
        ]

        D_t, user_to_res, res_to_users = build_access_graph(events, t=2)

        assert (0, 10) in D_t
        assert (0, 11) in D_t
        assert (1, 10) in D_t
        assert (1, 12) in D_t
        assert (2, 10) not in D_t  # User 2 never accessed anything

        assert user_to_res[0] == {10, 11}
        assert user_to_res[1] == {10, 12}

        assert res_to_users[10] == {0, 1}  # Both users accessed resource 10
        assert res_to_users[11] == {0}

    def test_window_filtering(self):
        """Access graph should respect window boundaries."""
        events = [
            Event(t=1, u=0, r=10, a="read"),  # In window
            Event(t=5, u=0, r=11, a="read"),  # In window
            Event(t=10, u=0, r=12, a="read"), # Outside window
        ]

        D_t, _, _ = build_access_graph(events, t=5, window_start=1)

        assert (0, 10) in D_t
        assert (0, 11) in D_t
        assert (0, 12) not in D_t  # Event at t=10 is outside window


class TestResourceState:
    """Tests for resource state vector (formula 4)."""

    def test_resource_state_has_5_components(self):
        """y_r(t) must have 5 components: c(r), deg, d, v, g."""
        resource = Resource(resource_id=1, confidentiality=0.8)
        events = [
            Event(t=1, u=0, r=1, a="read"),
            Event(t=1, u=1, r=1, a="copy"),
            Event(t=1, u=0, r=1, a="archive"),
        ]

        y_r = compute_resource_state(resource, events, t=1)

        assert len(y_r) == 5, f"Resource state must have 5 components, got {len(y_r)}"

    def test_resource_state_values(self):
        """Test specific resource state computation."""
        resource = Resource(resource_id=1, confidentiality=0.8)
        events = [
            Event(t=1, u=0, r=1, a="read"),
            Event(t=1, u=1, r=1, a="read"),
            Event(t=1, u=0, r=1, a="copy"),
            Event(t=1, u=0, r=1, a="copy"),
            Event(t=1, u=0, r=1, a="archive"),
            Event(t=1, u=1, r=1, a="permission_change"),
        ]

        _, _, res_to_users = build_access_graph(events, t=1)

        y_r = compute_resource_state(resource, events, t=1, resource_to_users=res_to_users)

        # y_r = (c(r), deg, d, v, g)
        assert y_r[0] == 0.8  # Confidentiality
        assert y_r[1] == 2    # 2 users accessed
        assert y_r[2] == 2    # 2 copies
        assert y_r[3] == 1    # 1 archive
        assert y_r[4] == 1    # 1 permission change


class TestSlidingWindow:
    """Tests for sliding window (formula 5)."""

    def test_sliding_window_basic(self):
        """W_u(t) should contain events in (t-n, t]."""
        events = [
            Event(t=1, u=0, r=1, a="read"),
            Event(t=2, u=0, r=2, a="read"),
            Event(t=3, u=0, r=3, a="read"),
            Event(t=4, u=0, r=4, a="read"),
            Event(t=5, u=0, r=5, a="read"),
        ]

        # Window of length 2 ending at t=4: should include t=3, t=4
        window = sliding_window(events, user_id=0, t=4, n=2)

        assert len(window) == 2
        assert all(e.t in [3, 4] for e in window)

    def test_sliding_window_user_filtering(self):
        """Window should only include events for specified user."""
        events = [
            Event(t=1, u=0, r=1, a="read"),
            Event(t=1, u=1, r=2, a="read"),
            Event(t=2, u=0, r=3, a="read"),
            Event(t=2, u=1, r=4, a="read"),
        ]

        window_u0 = sliding_window(events, user_id=0, t=2, n=2)
        window_u1 = sliding_window(events, user_id=1, t=2, n=2)

        assert all(e.u == 0 for e in window_u0)
        assert all(e.u == 1 for e in window_u1)


class TestIndicators:
    """Tests for Iverson indicators (formula 6)."""

    def test_indicator_is_binary(self):
        """o_i(u, t) must be in {0, 1}."""
        for feature_val in [0, 1, 5, 10, 100]:
            for mean in [0, 1, 5]:
                for std in [0.5, 1, 2]:
                    indicator = compute_indicator(feature_val, mean, std, threshold=2.0)
                    assert indicator in [0, 1], f"Indicator must be 0 or 1, got {indicator}"

    def test_indicator_threshold(self):
        """Indicator should trigger when z-score > b_1."""
        # z-score = (5 - 1) / 1 = 4 > 2 -> should trigger
        assert compute_indicator(5, role_mean=1, role_std=1, threshold=2.0) == 1

        # z-score = (2 - 1) / 1 = 1 < 2 -> should not trigger
        assert compute_indicator(2, role_mean=1, role_std=1, threshold=2.0) == 0

        # z-score = (3 - 1) / 1 = 2 == 2 -> should not trigger (> not >=)
        assert compute_indicator(3, role_mean=1, role_std=1, threshold=2.0) == 0

        # z-score = (3.01 - 1) / 1 = 2.01 > 2 -> should trigger
        assert compute_indicator(3.01, role_mean=1, role_std=1, threshold=2.0) == 1


class TestObservationVector:
    """Tests for observation vector (formula 7)."""

    def test_observation_vector_length(self):
        """o_u(t) must have length m."""
        profile = RoleProfile(
            role_id=0,
            means=np.zeros(N_BEHAVIOR_FEATURES),
            stds=np.ones(N_BEHAVIOR_FEATURES)
        )
        features = np.zeros(N_BEHAVIOR_FEATURES)

        o = observation_vector(features, profile)

        assert len(o) == N_BEHAVIOR_FEATURES, \
            f"Observation vector must have {N_BEHAVIOR_FEATURES} components"

    def test_observation_vector_binary(self):
        """All components of o_u(t) must be in {0, 1}."""
        profile = RoleProfile(
            role_id=0,
            means=np.array([1, 2, 3, 0.5, 0.1]),
            stds=np.array([0.5, 1, 1, 0.5, 0.5])
        )

        for _ in range(100):
            features = np.random.rand(N_BEHAVIOR_FEATURES) * 10
            o = observation_vector(features, profile)

            assert all(val in [0, 1] for val in o), \
                f"All observation values must be 0 or 1, got {o}"


class TestRoleBasedProfiles:
    """Tests for role-based profiles in formula (6)."""

    def test_different_roles_different_indicators(self):
        """Same feature value should give different indicators for different roles."""
        profile_low = RoleProfile(
            role_id=0,
            means=np.array([0.1, 0.5, 1.0, 0.1, 0.01]),
            stds=np.array([0.5, 0.5, 0.5, 0.5, 0.5])
        )

        profile_high = RoleProfile(
            role_id=1,
            means=np.array([1.0, 5.0, 10.0, 1.0, 0.5]),
            stds=np.array([0.5, 1.0, 2.0, 0.5, 0.5])
        )

        features = np.array([2.0, 3.0, 5.0, 0.5, 0.2])

        o_low = observation_vector(features, profile_low, threshold=2.0)
        o_high = observation_vector(features, profile_high, threshold=2.0)

        assert o_low.sum() > o_high.sum(), \
            "Low-activity role should trigger more indicators for same behavior"

    def test_role_profile_validation(self):
        """Role profile should validate feature count."""
        with pytest.raises(ValueError):
            RoleProfile(role_id=0, means=np.zeros(3), stds=np.ones(5))


class TestEventToFeatures:
    """Tests for event -> feature computation on hand-made examples."""

    def test_feature_extraction_known_values(self):
        """Test feature extraction with known expected values."""
        events = [
            Event(t=5, u=0, r=1, a="read", is_off_hours=True),   # Off-hours
            Event(t=5, u=0, r=2, a="read", is_off_hours=False),  # New resource
            Event(t=5, u=0, r=3, a="copy", is_off_hours=False),  # Copy
            Event(t=5, u=0, r=3, a="copy", is_off_hours=False),  # Another copy
            Event(t=5, u=0, r=4, a="archive", is_off_hours=False),  # Archive
            Event(t=5, u=0, r=5, a="transfer", is_off_hours=False),  # Transfer
        ]

        historical = {1}

        window = [e for e in events if e.t == 5 and e.u == 0]
        features = extract_features_from_window(window, user_id=0, t=5, historical_resources=historical)

        # Expected: [off_hours, new_resources, copies, archives, transfers]
        expected = np.array([1, 4, 2, 1, 1], dtype=np.float32)  # 4 new resources (2,3,4,5)

        np.testing.assert_array_equal(features, expected)

    def test_feature_extraction_empty_window(self):
        """Empty window should give zero features."""
        features = extract_features_from_window([], user_id=0, t=1)
        np.testing.assert_array_equal(features, np.zeros(5))

    def test_aggregate_user_resource_state(self):
        """Test y_u(t) computation."""
        resources = {
            1: Resource(1, 0.3),  # Low conf
            2: Resource(2, 0.9),  # High conf
            3: Resource(3, 0.5),  # Medium conf
        }

        events = [
            Event(t=1, u=0, r=1, a="copy"),
            Event(t=1, u=0, r=2, a="archive"),
            Event(t=1, u=0, r=2, a="permission_change"),
        ]

        y_u = aggregate_user_resource_state(
            user_id=0, events=events, resources=resources, t=1
        )

        # y_u should be componentwise max of y_r for accessed resources
        # Accessed: resource 1, resource 2
        # Resource 1: (0.3, 1, 1, 0, 0) - 1 user, 1 copy
        # Resource 2: (0.9, 1, 0, 1, 1) - 1 user, 1 archive, 1 perm change
        # Max: (0.9, 1, 1, 1, 1)

        assert y_u[0] == 0.9  # Max confidentiality
        assert y_u[1] == 1    # Degree (max)
        assert y_u[2] == 1    # Copies (max)
        assert y_u[3] == 1    # Archives (max)
        assert y_u[4] == 1    # Permission changes (max)
