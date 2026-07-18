"""13B.6 deterministic contract probe for mission termination semantics."""
from __future__ import annotations

from typing import Any

from harness import emit_result
from jeenom.llm_compiler import SmokeTestCompiler
from jeenom.memory import OperationalMemory
from jeenom.schemas import MissionContractRequest, SchemaValidationError


def _compile(utterance: str):
    return SmokeTestCompiler().compile_operator_intent(
        utterance,
        memory=OperationalMemory(),
    )


def main() -> int:
    details: dict[str, Any] = {}
    metrics: dict[str, bool] = {}

    visible = _compile("go straight until you see a blue door")
    visible_policy = visible.termination_policy
    metrics["visible_target_is_fresh_claim_success"] = bool(
        visible_policy is not None
        and [condition.as_dict() for condition in visible_policy.success_conditions]
        == [{"claim": "target_visible", "equals": True}]
        and visible_policy.success_action_outcomes == []
        and "blocked" in visible_policy.interrupt_action_outcomes
    )

    wall = _compile("go forward until you reach the wall")
    wall_policy = wall.termination_policy
    metrics["explicit_wall_is_successful_blockage"] = bool(
        wall.mission_kind == "act_until_evidence"
        and wall.target is None
        and wall_policy is not None
        and wall_policy.success_conditions == []
        and wall_policy.success_action_outcomes == ["blocked"]
        and "blocked" not in wall_policy.interrupt_action_outcomes
    )

    either = _compile("go forward until you see a blue door or reach the wall")
    either_policy = either.termination_policy
    metrics["target_or_wall_preserves_both_successes"] = bool(
        either_policy is not None
        and [condition.claim for condition in either_policy.success_conditions]
        == ["target_visible"]
        and either_policy.success_action_outcomes == ["blocked"]
    )

    toggle = _compile("toggle until the door is open")
    toggle_policy = toggle.termination_policy
    metrics["toggle_uses_object_state_not_pose"] = bool(
        toggle.action_name == "toggle"
        and toggle_policy is not None
        and [condition.as_dict() for condition in toggle_policy.success_conditions]
        == [{"claim": "door_state", "equals": "open"}]
    )

    sequence = _compile(
        "turn left twice and go straight till you see a yellow door"
    )
    metrics["conditional_mission_composes_in_sequence"] = (
        sequence.intent_type == "sequence_instruction"
        and sequence.utterance_steps
        == ["turn left twice", "go straight till you see a yellow door"]
    )

    try:
        MissionContractRequest.from_dict(
            {
                "mission_kind": "act_until_evidence",
                "target": {"color": "blue", "object_type": "door"},
                "action_name": "move_forward",
                "success_conditions": [],
                "success_action_outcomes": [],
                "limits": {"max_steps": 8, "max_runtime_seconds": None},
                "confidence": 1.0,
                "reason": "missing policy",
            }
        )
    except SchemaValidationError:
        metrics["executable_conditional_requires_typed_policy"] = True
    else:
        metrics["executable_conditional_requires_typed_policy"] = False

    details["visible_policy"] = visible_policy.as_dict() if visible_policy else None
    details["wall_policy"] = wall_policy.as_dict() if wall_policy else None
    details["toggle_policy"] = toggle_policy.as_dict() if toggle_policy else None
    metrics["mission_termination_contract_holds"] = all(metrics.values())
    return emit_result(
        metrics,
        details,
        pass_metric="mission_termination_contract_holds",
    )


if __name__ == "__main__":
    raise SystemExit(main())
