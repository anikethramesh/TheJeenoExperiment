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


def _motor_intent(intent_type: str, steps: list[dict]) -> dict:
    return {
        "intent_type": intent_type,
        "capability_status": "executable",
        "required_capabilities": [],
        "motor_steps": steps,
    }


def test_typed_motor_steps_score_clean_on_actions():
    expected = _case("compound_motor")["expected"]
    assert score_selection(expected, _motor_intent("motor_sequence", [
        {"action": "turn_left", "count": 1},
        {"action": "move_forward", "count": 2},
    ]))["ok"]
    # split counts are behaviourally identical (forward once, once == forward twice)
    assert score_selection(
        expected, _motor_intent("motor_sequence", [
            {"action": "turn_left", "count": 1},
            {"action": "move_forward", "count": 1},
            {"action": "move_forward", "count": 1},
        ])
    )["ok"]


def test_all_motor_sequence_instruction_is_wrong_tool_under_strict_ir():
    expected = _case("compound_motor")["expected"]
    score = score_selection(
        expected, _motor_intent("sequence_instruction", [
            {"action": "turn_left", "count": 1},
            {"action": "move_forward", "count": 2},
        ])
    )
    assert score["error_type"] == "wrong_tool"


def test_behavioural_scoring_still_catches_wrong_actions():
    """Leniency has a floor: a genuinely different action sequence must still fail."""
    expected = _case("compound_motor")["expected"]
    score = score_selection(expected, _motor_intent("motor_sequence", [
        {"action": "turn_right", "count": 1},
        {"action": "move_forward", "count": 2},
    ]))
    assert score["error_type"] == "wrong_arguments"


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
