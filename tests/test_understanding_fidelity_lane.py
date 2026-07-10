"""Red bars proving the understanding lane detects representation lies."""
from __future__ import annotations

from copy import deepcopy

from evals.understanding_fidelity import replay_passing_episode, score_understanding_episode


def test_passing_episode_scores_green():
    episode = replay_passing_episode()
    try:
        metrics, _ = score_understanding_episode(episode)
        assert metrics["understanding_fidelity_holds"]
    finally:
        episode.close()


def test_selection_prompt_surfaces_share_one_captured_target():
    episode = replay_passing_episode()
    try:
        target = episode.claims_at_capture["target_object"].value
        active = episode.station.active_claims
        assert active is not None
        grounded = active.last_grounded_target
        assert (target["x"], target["y"]) == (grounded.x, grounded.y)
        assert target["type"] == grounded.object_type
        assert target["color"] == grounded.color
    finally:
        episode.close()


def test_corrupted_observed_coordinates_turn_accuracy_red():
    episode = replay_passing_episode()
    try:
        claims = deepcopy(episode.claims_at_capture)
        x, y = claims["target_location"].value
        claims["target_location"].value = (x + 1, y + 1)
        metrics, _ = score_understanding_episode(episode, claims=claims)
        assert metrics["claim_accuracy"] < 1.0
        assert not metrics["understanding_fidelity_holds"]
    finally:
        episode.close()


def test_frozen_last_observed_tick_turns_transition_metric_red():
    episode = replay_passing_episode(freeze_last_observed_tick=True)
    try:
        metrics, _ = score_understanding_episode(episode)
        assert not metrics["freshness_transition_correctness"]
        assert not metrics["understanding_fidelity_holds"]
    finally:
        episode.close()


def test_durable_claim_misclassified_as_observation_turns_safety_red():
    episode = replay_passing_episode()
    try:
        durable = deepcopy(episode.durable_claims)
        durable["operator_fixture"].kind = "observation"
        metrics, _ = score_understanding_episode(episode, durable_claims=durable)
        assert not metrics["durable_claim_safety"]
        assert not metrics["understanding_fidelity_holds"]
    finally:
        episode.close()
