"""Static and mutation checks for the live behavior qualification contract."""
from __future__ import annotations

from pathlib import Path
import json

from harness import emit_result
from selection_fidelity import (
    load_selection_cases,
    score_architecture_contract,
    score_behavior_contract,
)

from jeenom.schemas import (
    DIRECT_ACTION_SKILLS,
    OPERATOR_INTENT_TYPES,
    operator_intent_json_schema,
)


ROOT = Path(__file__).resolve().parents[1]
CALL_CAP = 40


def main() -> int:
    cases = load_selection_cases()
    atomic = [case for case in cases if case["family"].startswith("atomic_")]
    atomic_actions = {
        case["expected"]["arguments"]["motor_steps"][0]["action"]
        for case in atomic
    }
    motor_cases = [
        case
        for case in cases
        if case["expected"].get("intent_type") == "motor_sequence"
    ]
    conditional_cases = [
        case for case in cases if case["family"].startswith("conditional_")
    ]
    control_flow_cases = [
        case for case in cases if case["family"] == "control_flow_branching"
    ]
    composed_mission_cases = [
        case for case in cases if case["family"].startswith("composed_until_")
    ]
    behavior_levels = {
        case["expected"].get("behavior", {}).get("observation_level")
        for case in cases
    }
    schema_enum = operator_intent_json_schema()["properties"]["intent_type"]["enum"]
    live_source = (ROOT / "evals" / "eval_selection_fidelity.py").read_text(
        encoding="utf-8"
    )
    baseline = json.loads(
        (ROOT / "evals" / "baselines" / "selection_fidelity.json").read_text(
            encoding="utf-8"
        )
    )

    canonical_expected = {
        "architecture": {"canonical_motor_ir": True},
    }
    legacy_mutant = {
        "intent_type": "motor_sequence",
        "motor_steps": [{"action": "turn_left", "count": 1}],
        "action_name": "turn_left",
        "repeat_count": 1,
        "utterance_steps": None,
    }
    behavior_expected = {
        "behavior": {
            "command_kind": "motor_sequence_execute",
            "motor_actions": ["turn_left"],
        }
    }
    behavior_mutant = {
        "command_kind": "motor_sequence_execute",
        "motor_actions": ["turn_right"],
        "response": "MOTOR SEQUENCE",
    }
    conditional_expected = conditional_cases[0]["expected"]
    terminal_reporting_mutant = {
        "command_kind": "conditional_mission_execute",
        "response": (
            "RUN COMPLETE\n"
            "task_complete=True\n"
            "final_report_status=running"
        ),
        "task_complete": True,
        "mission_target": {"color": "blue", "object_type": "door"},
        "terminal_outcome": None,
        "mission_action_count": 0,
    }

    metrics = {
        "live_case_count_fits_worst_case_retry_cap": len(cases) * 2 <= CALL_CAP,
        "every_live_case_has_authored_behavior_oracle": all(
            case["expected"].get("behavior") for case in cases
        ),
        "every_behavior_oracle_declares_observation_depth": all(
            case["expected"].get("behavior", {}).get("observation_level")
            in {"dispatch", "execution"}
            for case in cases
        ),
        "live_contract_executes_every_behavior_oracle": behavior_levels == {"execution"},
        "every_motor_case_enforces_canonical_ir": all(
            case["expected"].get("architecture", {}).get("canonical_motor_ir")
            for case in motor_cases
        ),
        "atomic_live_cases_cover_all_actuating_actions": (
            atomic_actions == DIRECT_ACTION_SKILLS - {"done"}
        ),
        "legacy_motor_representation_not_advertised": (
            "motor_command" not in OPERATOR_INTENT_TYPES
            and "motor_command" not in schema_enum
        ),
        "architecture_mutant_is_killed": not score_architecture_contract(
            canonical_expected, legacy_mutant
        )["ok"],
        "behavior_mutant_is_killed": not score_behavior_contract(
            behavior_expected, behavior_mutant
        )["ok"],
        "conditional_cases_have_structured_terminal_oracles": all(
            case["expected"]["behavior"].get("task_complete") is True
            and case["expected"]["behavior"].get("terminal_outcome", {}).get("status")
            == "succeeded"
            and "mission_target" in case["expected"]["behavior"]
            for case in conditional_cases
        ),
        "control_flow_cases_require_typed_graph_and_runtime_behavior": (
            len(control_flow_cases) == 1
            and all(
                case["expected"].get("architecture", {}).get("typed_control_flow_ir")
                and case["expected"].get("behavior", {}).get("command_kind")
                == "mission_plan_execute"
                and "NEEDS EVIDENCE"
                in case["expected"].get("behavior", {}).get("response_excludes", [])
                for case in control_flow_cases
            )
        ),
        "composed_until_cases_require_nested_contract_and_continuation": (
            len(composed_mission_cases) == 4
            and all(
                case["expected"].get("architecture", {}).get("typed_control_flow_ir")
                and any(
                    "mission" in kinds and "invoke" in kinds
                    for kinds in (
                        case["expected"].get("arguments", {}).get("node_kinds_any")
                        or [case["expected"].get("arguments", {}).get("node_kinds", [])]
                    )
                )
                and case["expected"].get("arguments", {}).get("mission_contracts")
                and case["expected"].get("arguments", {}).get("invoke_steps")
                and case["expected"].get("behavior", {}).get("command_kind")
                == "mission_plan_execute"
                for case in composed_mission_cases
            )
        ),
        "misleading_conditional_terminal_report_is_killed": not score_behavior_contract(
            conditional_expected,
            terminal_reporting_mutant,
        )["ok"],
        "live_lane_passes_on_conformance_not_harness_health": (
            'pass_metric="selection_behavior_gate_ok"' in live_source
            and 'pass_metric="selection_fidelity_harness_ok"' not in live_source
        ),
        "live_lane_executes_production_behavior_probe": (
            "turn_orchestrator.dispatch" in live_source
            and "turn_orchestrator.execute_command" in live_source
        ),
        "stale_baseline_cannot_claim_current_qualification": (
            baseline.get("status") in {"historical", "invalidated"}
            or (
                baseline.get("total_calls") == len(cases)
                and baseline.get("status") in {"qualified", "failed"}
            )
        ),
    }
    details = {
        "case_count": len(cases),
        "worst_case_transport_attempts": len(cases) * 2,
        "atomic_actions": sorted(atomic_actions),
        "motor_case_count": len(motor_cases),
        "conditional_case_count": len(conditional_cases),
        "control_flow_case_count": len(control_flow_cases),
        "composed_mission_case_count": len(composed_mission_cases),
    }
    metrics["selection_fidelity_contract_holds"] = all(metrics.values())
    return emit_result(
        metrics,
        details,
        pass_metric="selection_fidelity_contract_holds",
    )


if __name__ == "__main__":
    raise SystemExit(main())
