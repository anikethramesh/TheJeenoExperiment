"""Offline red bars for all four selection-error buckets."""
from __future__ import annotations

from evals.selection_fidelity import load_selection_cases, score_selection


def _case(family: str) -> dict:
    return next(case for case in load_selection_cases() if case["family"] == family)


def test_wrong_tool_bucket():
    expected = _case("scene_query")["expected"]
    score = score_selection(
        expected,
        {"intent_type": "motor_command", "action_name": "move_forward"},
    )
    assert score["error_type"] == "wrong_tool"


def test_right_tool_wrong_arguments_bucket():
    expected = _case("scene_query")["expected"]
    score = score_selection(
        expected,
        {
            "intent_type": "status_query",
            "capability_status": "executable",
            "status_query": "ground_target",
            "grounding_query_plan": {"object_type": "door", "operation": "answer"},
        },
    )
    assert score["error_type"] == "wrong_arguments"
    assert "grounding_query_plan" in score["argument_mismatches"]


def test_spurious_call_bucket():
    expected = _case("conditional_wall_without_predicate")["expected"]
    score = score_selection(
        expected,
        {
            "intent_type": "motor_command",
            "capability_status": "executable",
            "action_name": "move_forward",
        },
    )
    assert score["error_type"] == "spurious_call"


def test_missed_call_bucket():
    expected = _case("conditional_visible_target")["expected"]
    score = score_selection(
        expected,
        {"intent_type": "unsupported", "capability_status": "unsupported"},
    )
    assert score["error_type"] == "missed_call"


def test_correct_authored_response_scores_clean():
    expected = _case("conditional_visible_target")["expected"]
    score = score_selection(
        expected,
        {
            "intent_type": "conditional_sense_motor",
            "capability_status": "executable",
            "required_capabilities": [
                "sensing.find_object_by_color_type",
                "action.move_forward",
                "task.act_until_evidence",
            ],
            "action_name": "move_forward",
            "target": {"color": "blue", "object_type": "door"},
            "grounding_query_plan": None,
        },
    )
    assert score["ok"]
    assert score["error_type"] is None
