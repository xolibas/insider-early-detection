"""
Tests for the threat automaton (formulas 8-9).

Verifies:
- The automaton never allows forbidden transitions (only j >= i, return to q0, q4 absorbing)
- Admissible masks are correct
"""

import pytest
import numpy as np
from ied.model import ThreatAutomaton


class TestThreatAutomaton:
    """Tests for ThreatAutomaton class."""

    def test_initial_state(self):
        """Initial state should be q0."""
        automaton = ThreatAutomaton()
        assert automaton.initial_state == ThreatAutomaton.Q0_NORMAL

    def test_final_states(self):
        """Only q4 should be final."""
        automaton = ThreatAutomaton()
        assert automaton.final_states == frozenset({ThreatAutomaton.Q4_EXFILTRATION})

    def test_q4_absorbing(self):
        """Formula (9): f(q4, o) = {q4} - exfiltration is absorbing."""
        automaton = ThreatAutomaton()
        admissible = automaton.admissible_transitions(ThreatAutomaton.Q4_EXFILTRATION)
        assert admissible == {ThreatAutomaton.Q4_EXFILTRATION}

    def test_forward_transitions_allowed(self):
        """Formula (9): j >= i is always allowed."""
        automaton = ThreatAutomaton()

        for i in range(4):  # q0 to q3
            admissible = automaton.admissible_transitions(i)
            for j in range(i, 5):  # j >= i
                assert j in admissible, f"Forward transition q{i} -> q{j} should be allowed"

    def test_return_to_normal_allowed(self):
        """Formula (9): return to q0 is always allowed (except from q4)."""
        automaton = ThreatAutomaton()

        for i in range(4):  # q0 to q3
            admissible = automaton.admissible_transitions(i)
            assert ThreatAutomaton.Q0_NORMAL in admissible, f"Return to q0 from q{i} should be allowed"

    def test_backward_transitions_forbidden(self):
        """Formula (9): j < i is forbidden (except return to q0)."""
        automaton = ThreatAutomaton()

        for i in range(1, 5):  # q1 to q4
            admissible = automaton.admissible_transitions(i)
            for j in range(1, i):  # 0 < j < i (excluding q0)
                assert j not in admissible, f"Backward transition q{i} -> q{j} should be forbidden"

    def test_all_transitions_explicit(self):
        """Explicitly test all stage transitions."""
        automaton = ThreatAutomaton()

        assert automaton.admissible_transitions(0) == {0, 1, 2, 3, 4}

        assert automaton.admissible_transitions(1) == {0, 1, 2, 3, 4}

        assert automaton.admissible_transitions(2) == {0, 2, 3, 4}

        assert automaton.admissible_transitions(3) == {0, 3, 4}

        assert automaton.admissible_transitions(4) == {4}

    def test_is_valid_transition(self):
        """Test is_valid_transition method."""
        automaton = ThreatAutomaton()

        assert automaton.is_valid_transition(0, 0)  # Stay at q0
        assert automaton.is_valid_transition(0, 1)  # q0 -> q1
        assert automaton.is_valid_transition(1, 2)  # q1 -> q2
        assert automaton.is_valid_transition(2, 0)  # q2 -> q0 (return)
        assert automaton.is_valid_transition(4, 4)  # Stay at q4

        assert not automaton.is_valid_transition(2, 1)  # q2 -> q1 (backward)
        assert not automaton.is_valid_transition(3, 2)  # q3 -> q2 (backward)
        assert not automaton.is_valid_transition(4, 0)  # q4 -> q0 (absorbing)
        assert not automaton.is_valid_transition(4, 3)  # q4 -> q3 (absorbing)

    def test_admissible_mask(self):
        """Test that admissible mask is correct."""
        automaton = ThreatAutomaton()

        mask = automaton.get_admissible_mask(0)
        np.testing.assert_array_equal(mask, [1, 1, 1, 1, 1])

        mask = automaton.get_admissible_mask(2)
        np.testing.assert_array_equal(mask, [1, 0, 1, 1, 1])

        mask = automaton.get_admissible_mask(4)
        np.testing.assert_array_equal(mask, [0, 0, 0, 0, 1])

    def test_mask_sums_correctly(self):
        """Mask should have at least one admissible state."""
        automaton = ThreatAutomaton()

        for i in range(5):
            mask = automaton.get_admissible_mask(i)
            assert mask.sum() >= 1, f"Mask for q{i} should have at least one admissible state"

    def test_observation_does_not_affect_transitions(self):
        """Document that observation does not affect transitions (deviation)."""
        automaton = ThreatAutomaton()

        obs1 = np.array([0, 0, 0, 0, 0])
        obs2 = np.array([1, 1, 1, 1, 1])

        for i in range(5):
            t1 = automaton.admissible_transitions(i, obs1)
            t2 = automaton.admissible_transitions(i, obs2)
            assert t1 == t2, f"Transitions from q{i} should not depend on observation"
