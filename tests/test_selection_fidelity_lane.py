"""Offline red bars for all four selection-error buckets."""
from __future__ import annotations

from pathlib import Path

from evals.selection_fidelity import (
    load_selection_cases,
    score_architecture_contract,
    score_behavior_contract,
    score_selection,
)
from jeenom.schemas import DIRECT_ACTION_SKILLS


def _case(family: str) -> dict:
    return next(case for case in load_selection_cases() if case["family"] == family)


def test_wrong_tool_bucket():
    expected = _case("scene_query")["expected"]
    score = score_selection(
        expected,
        {"intent_type": "task_instruction", "task_type": "go_to_object"},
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
    expected = {"mode": "abstain"}
    score = score_selection(
        expected,
        {
            "intent_type": "task_instruction",
            "capability_status": "executable",
            "task_type": "go_to_object",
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
            "intent_type": "mission_contract_request",
            "capability_status": "executable",
            "required_capabilities": [
                "sensing.find_object_by_color_type",
                "action.move_forward",
                "task.act_until_evidence",
            ],
            "action_name": "move_forward",
            "target": {"color": "blue", "object_type": "door"},
            "success_conditions": [
                {"claim": "target_visible", "equals": True}
            ],
            "success_action_outcomes": [],
            "limits": {"max_steps": 32, "max_runtime_seconds": None},
        },
    )
    assert score["ok"]
    assert score["error_type"] is None


def test_every_live_case_authors_an_observable_behavior_contract():
    cases = load_selection_cases()
    assert len(cases) == 20
    assert all(case["expected"].get("behavior") for case in cases)
    assert all(
        case["expected"]["behavior"].get("observation_level")
        in {"dispatch", "execution"}
        for case in cases
    )


def test_live_atomic_families_cover_every_actuating_direct_action():
    cases = load_selection_cases()
    covered = {
        case["expected"]["arguments"]["motor_steps"][0]["action"]
        for case in cases
        if case["family"].startswith("atomic_")
    }
    assert covered == DIRECT_ACTION_SKILLS - {"done"}


def test_architecture_score_rejects_legacy_hybrid_fields():
    expected = _case("atomic_turn_left")["expected"]
    score = score_architecture_contract(
        expected,
        {
            "intent_type": "motor_sequence",
            "motor_steps": [{"action": "turn_left", "count": 1}],
            "action_name": "turn_left",
            "repeat_count": 1,
            "utterance_steps": None,
        },
    )
    assert not score["ok"]
    assert set(score["violations"]) == {
        "legacy_action_name_populated",
        "legacy_repeat_count_populated",
    }


def test_architecture_score_requires_direct_narrow_mission_ir():
    expected = _case("conditional_visible_target")["expected"]
    clean = score_architecture_contract(
        expected,
        {
            "intent_type": "mission_contract_request",
            "mission_kind": "act_until_evidence",
            "action_name": "move_forward",
            "target": {"color": "blue", "object_type": "door"},
            "success_conditions": [{"claim": "target_visible", "equals": True}],
            "success_action_outcomes": [],
            "limits": {"max_steps": 32, "max_runtime_seconds": None},
        },
    )
    assert clean["ok"]

    legacy = score_architecture_contract(
        expected,
        {
            "intent_type": "conditional_sense_motor",
            "termination_policy": {},
            "motor_steps": [{"action": "move_forward", "count": 1}],
        },
    )
    assert not legacy["ok"]
    assert "intent_type_not_mission_contract_request" in legacy["violations"]


def test_control_flow_lane_scores_typed_plan_not_raw_sequence_text():
    expected = _case("control_flow_branching")["expected"]

    def node(node_id, kind, payload_name, payload, next_node=None, when_true=None):
        return {
            "node_id": node_id,
            "kind": kind,
            "act": payload if payload_name == "act" else None,
            "observe": payload if payload_name == "observe" else None,
            "report": payload if payload_name == "report" else None,
            "branch": payload if payload_name == "branch" else None,
            "select": payload if payload_name == "select" else None,
            "mission": payload if payload_name == "mission" else None,
            "invoke": payload if payload_name == "invoke" else None,
            "next_node": next_node,
            "when_true": when_true,
            "when_false": None,
        }

    actual = {
        "intent_type": "mission_plan_request",
        "mission_kind": "control_flow",
        "capability_status": "executable",
        "required_capabilities": expected["required_capabilities"],
        "nodes": [
            node("turn", "act", "act", {"action": "turn_left", "count": 1}, "forward"),
            node("forward", "act", "act", {"action": "move_forward", "count": 3}, "observe"),
            node("observe", "observe", "observe", {"query": "scene_objects", "object_type": "door", "bind": "doors"}, "report"),
            node("report", "report", "report", {"source": "scene", "binding": None}, "branch"),
            node("branch", "branch", "branch", {"predicate": {"operator": "count_greater_than", "binding": "doors", "value": 1}}, when_true="select"),
            node("select", "select", "select", {"source_binding": "doors", "target_binding": "target", "object_type": "door", "relation": "closest", "distance_metric": "manhattan", "distance_reference": "agent"}, "invoke"),
            node("invoke", "invoke", "invoke", {"task_type": "go_to_object", "object_type": "door", "target_binding": "target"}),
        ],
    }

    assert score_selection(expected, actual)["ok"]
    assert score_architecture_contract(expected, actual)["ok"]

    raw_sequence = {**actual, "utterance_steps": ["turn left", "look", "go"]}
    architecture = score_architecture_contract(expected, raw_sequence)
    assert not architecture["ok"]
    assert "mission_plan_contains_executable_prose_field" in architecture["violations"]

    behavior = score_behavior_contract(
        expected,
        {
            "command_kind": "mission_plan_execute",
            "motor_actions": ["turn_left", "move_forward", "move_forward", "move_forward"],
            "response": "MISSION COMPLETE\nvisited=n1 -> n2\nOBSERVATION\n[]",
        },
    )
    assert behavior["ok"]
    missing_report = score_behavior_contract(
        expected,
        {
            "command_kind": "mission_plan_execute",
            "motor_actions": ["turn_left", "move_forward", "move_forward", "move_forward"],
            "response": "MISSION COMPLETE\nvisited=n1 -> n2",
        },
    )
    assert not missing_report["ok"]
    assert "response_contains_any" in missing_report["mismatches"]


def test_composed_until_lane_scores_nested_contract_and_continuation():
    expected = _case("composed_until_then_navigate")["expected"]

    def node(node_id, kind, payload_name, payload, next_node=None):
        return {
            "node_id": node_id,
            "kind": kind,
            "act": payload if payload_name == "act" else None,
            "observe": None,
            "report": None,
            "branch": None,
            "select": None,
            "mission": payload if payload_name == "mission" else None,
            "invoke": payload if payload_name == "invoke" else None,
            "next_node": next_node,
            "when_true": None,
            "when_false": None,
        }

    actual = {
        "intent_type": "mission_plan_request",
        "mission_kind": "control_flow",
        "capability_status": "executable",
        "required_capabilities": expected["required_capabilities"],
        "nodes": [
            node(
                "seek",
                "mission",
                "mission",
                {
                    "contract": {
                        "mission_kind": "act_until_evidence",
                        "action_name": "move_forward",
                        "target": {"color": "yellow", "object_type": "door"},
                        "success_conditions": [
                            {"claim": "target_visible", "equals": True}
                        ],
                        "success_action_outcomes": [],
                        "limits": {"max_steps": 32, "max_runtime_seconds": None},
                        "confidence": 1.0,
                        "reason": "Seek the target.",
                    },
                    "target_binding": "target",
                },
                "navigate",
            ),
            node(
                "navigate",
                "invoke",
                "invoke",
                {
                    "task_type": "go_to_object",
                    "object_type": "door",
                    "target_binding": "target",
                },
            ),
        ],
    }

    assert score_selection(expected, actual)["ok"]
    assert score_architecture_contract(expected, actual)["ok"]

    truncated = {
        "intent_type": "mission_contract_request",
        "capability_status": "executable",
        "required_capabilities": expected["required_capabilities"][:-1],
    }
    assert score_selection(expected, truncated)["error_type"] == "wrong_tool"


def test_behavior_score_checks_dispatch_response_and_exact_actions():
    expected = _case("atomic_turn_left")["expected"]
    clean = score_behavior_contract(
        expected,
        {
            "command_kind": "motor_sequence_execute",
            "response": "MOTOR SEQUENCE",
            "motor_actions": ["turn_left"],
        },
    )
    assert clean["ok"]
    wrong = score_behavior_contract(
        expected,
        {
            "command_kind": "motor_sequence_execute",
            "response": "MOTOR SEQUENCE",
            "motor_actions": ["turn_right"],
        },
    )
    assert not wrong["ok"]
    assert wrong["mismatches"] == ["motor_actions"]


def test_conditional_behavior_score_rejects_misleading_running_summary():
    expected = {
        "behavior": {
            "observation_level": "execution",
            "command_kind": "conditional_mission_execute",
            "task_complete": True,
            "mission_target": {"color": "blue", "object_type": "door"},
            "terminal_outcome": {
                "status": "succeeded",
                "reason": "success_condition",
                "condition": "target_visible == True",
            },
        }
    }
    misleading = score_behavior_contract(
        expected,
        {
            "command_kind": "conditional_mission_execute",
            "response": "RUN COMPLETE\ntask_complete=True\nfinal_report_status=running",
            "motor_actions": [],
            "task_complete": True,
            "mission_target": {"color": "blue", "object_type": "door"},
            "terminal_outcome": None,
        },
    )

    assert not misleading["ok"]
    assert misleading["mismatches"] == ["terminal_outcome"]


def test_live_conditional_cases_require_structured_terminal_oracles():
    cases = [
        case
        for case in load_selection_cases()
        if case["family"].startswith("conditional_")
    ]

    assert len(cases) == 4
    assert all(case["expected"]["behavior"]["task_complete"] is True for case in cases)
    assert all(
        case["expected"]["behavior"].get("terminal_outcome", {}).get("status")
        == "succeeded"
        for case in cases
    )
    visible = _case("conditional_visible_target")["expected"]["behavior"]
    assert visible["episode_setup"] == {
        "env_id": "MiniGrid-GoToDoor-16x16-v0",
        "seed": 8,
        "agent_pos": [5, 3],
        "agent_dir": 0,
    }


def test_offline_mission_execution_fidelity_eval_exists():
    path = Path("evals/substrate_mission_execution_fidelity_probe.py")

    assert path.exists()
    source = path.read_text(encoding="utf-8")
    assert "mission_execution_fidelity_holds" in source
    assert "seed8_yellow_target_reported_truthfully" in source
    assert "blank_input_is_not_a_turn" in source
