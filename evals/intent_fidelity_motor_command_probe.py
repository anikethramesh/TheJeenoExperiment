"""Atomic motor canonical-IR and behavior probe.

The filename is retained for manifest/history compatibility. The old
``motor_command`` intent has been retired: one atomic action and a compound
sequence now cross the LLM boundary as the same typed ``motor_sequence`` IR.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from harness import emit_result, make_session

from jeenom.llm_compiler import SmokeTestCompiler
from jeenom.memory import OperationalMemory
from jeenom.schemas import (
    OPERATOR_INTENT_TYPES,
    OperatorIntent,
    SchemaValidationError,
    operator_intent_json_schema,
)


def _steps(intent: OperatorIntent) -> list[dict[str, object]]:
    return [step.as_dict() for step in (intent.motor_steps or [])]


def main() -> int:
    compiler = SmokeTestCompiler()
    memory = OperationalMemory(root=Path(tempfile.mkdtemp()))
    direct_cases = {
        "go straight for 3 steps": [{"action": "move_forward", "count": 3}],
        "turn right twice": [{"action": "turn_right", "count": 2}],
        "turn left 4 times": [{"action": "turn_left", "count": 4}],
    }
    compiled = {
        utterance: compiler.compile_operator_intent(utterance, memory=memory)
        for utterance in direct_cases
    }

    schema_enum = operator_intent_json_schema()["properties"]["intent_type"]["enum"]
    rejected_legacy = False
    try:
        OperatorIntent.from_dict(
            {
                "intent_type": "motor_command",
                "action_name": "turn_left",
                "repeat_count": 1,
            }
        )
    except SchemaValidationError:
        rejected_legacy = True

    session = make_session(seed=42)
    try:
        before = session.memory.scene_model
        response = session.handle_utterance("turn right twice")
        result = session.last_result or {}
        intent = session.last_operator_intent
        metrics = {
            "legacy_motor_intent_not_advertised": (
                "motor_command" not in OPERATOR_INTENT_TYPES
                and "motor_command" not in schema_enum
            ),
            "legacy_motor_intent_schema_rejected": rejected_legacy,
            "all_atomic_fixtures_use_typed_ir": all(
                intent.intent_type == "motor_sequence"
                and _steps(intent) == direct_cases[utterance]
                for utterance, intent in compiled.items()
            ),
            "atomic_request_dispatched_as_typed_sequence": (
                intent is not None
                and intent.intent_type == "motor_sequence"
                and _steps(intent) == direct_cases["turn right twice"]
                and session.last_approved_command is not None
                and session.last_approved_command.command_type == "execute_motor"
                and session.last_approved_command.payload.get("first_line")
                == "MOTOR SEQUENCE"
            ),
            "atomic_request_crossed_raw_motor_authority": (
                session.last_raw_motor_ticket is not None
                and session.last_raw_motor_ticket.action_name == "turn_right"
                and session.last_raw_motor_ticket.repeat_count == 2
            ),
            "atomic_behavior_executed_exact_actions": (
                "MOTOR SEQUENCE" in str(response)
                and result.get("actions_executed") == ["turn_right", "turn_right"]
                and result.get("steps_taken") == 2
            ),
            "atomic_behavior_has_executable_readiness": (
                session.last_request_plan is not None
                and session.last_request_plan.objective_type == "motor_control"
                and session.last_readiness_graph is not None
                and session.last_readiness_graph.graph_status == "executable"
                and session.last_readiness_graph.next_action == "execute_motor"
            ),
        }
        details = {
            "compiled": {key: _steps(value) for key, value in compiled.items()},
            "response_first_line": str(response).splitlines()[0],
            "actions_executed": result.get("actions_executed"),
            "scene_initialized_before_action": before is not None,
        }
    finally:
        session.close()

    metrics["atomic_motor_contract_holds"] = all(metrics.values())
    return emit_result(metrics, details, pass_metric="atomic_motor_contract_holds")


if __name__ == "__main__":
    raise SystemExit(main())
