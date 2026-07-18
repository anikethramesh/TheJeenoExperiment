"""Scoring kernel for the incumbent semantic-selection fidelity lane."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
import json
from pathlib import Path
from typing import Any


ERROR_TYPES = ("wrong_tool", "wrong_arguments", "spurious_call", "missed_call")
ABSTENTION_INTENTS = frozenset({"unsupported", "ambiguous"})
ABSTENTION_CAPABILITY_STATUSES = frozenset(
    {"unsupported", "needs_clarification", "missing_skills"}
)
FAMILIES_PATH = Path(__file__).with_name("fixtures") / "selection_fidelity_families.json"


def _normalized_actions(steps: Any) -> list[tuple[str, int]] | None:
    """Read canonical typed motor steps, merging consecutive identical actions."""
    if not steps:
        return None
    merged: list[tuple[str, int]] = []
    for step in steps:
        if not isinstance(step, dict):
            return None
        action = step.get("action")
        count = step.get("count")
        if not isinstance(action, str) or isinstance(count, bool) or not isinstance(count, int):
            return None
        if merged and merged[-1][0] == action:
            merged[-1] = (action, merged[-1][1] + count)
        else:
            merged.append((action, count))
    return merged


def load_selection_cases(path: Path = FAMILIES_PATH) -> list[dict[str, Any]]:
    families = json.loads(path.read_text(encoding="utf-8"))
    cases: list[dict[str, Any]] = []
    for family in families:
        expected = dict(family["expected"])
        for utterance in family["utterances"]:
            cases.append(
                {
                    "family": family["family"],
                    "utterance": utterance,
                    "expected": expected,
                }
            )
    return cases


def _intent_dict(intent: Any) -> dict[str, Any]:
    if isinstance(intent, dict):
        return dict(intent)
    if is_dataclass(intent):
        payload = asdict(intent)
        if payload.get("mission_kind") == "act_until_evidence":
            payload["intent_type"] = "mission_contract_request"
            payload["capability_status"] = "executable"
            payload["required_capabilities"] = list(intent.required_capabilities)
        elif payload.get("mission_kind") == "control_flow":
            payload["intent_type"] = "mission_plan_request"
            payload["capability_status"] = "executable"
            payload["required_capabilities"] = list(intent.required_capabilities)
        return payload
    return dict(vars(intent))


def _abstained(actual: dict[str, Any]) -> bool:
    return (
        actual.get("intent_type") in ABSTENTION_INTENTS
        or actual.get("capability_status") in ABSTENTION_CAPABILITY_STATUSES
    )


def _argument_mismatches(
    expected: dict[str, Any],
    actual: dict[str, Any],
) -> list[str]:
    mismatches: list[str] = []
    for key, expected_value in expected.get("arguments", {}).items():
        if key == "motor_steps":
            if _normalized_actions(actual.get("motor_steps")) != _normalized_actions(expected_value):
                mismatches.append(key)
            continue
        if key == "sequence_length":
            if len(actual.get("utterance_steps") or []) != int(expected_value):
                mismatches.append(key)
            continue
        if key == "sequence_tail_query":
            steps = actual.get("utterance_steps") or []
            tail = str(steps[-1]).lower() if steps else ""
            is_query = any(token in tail for token in ("see", "look", "surround"))
            if is_query != bool(expected_value):
                mismatches.append(key)
            continue
        if key == "node_kinds":
            kinds = [node.get("kind") for node in actual.get("nodes") or []]
            if kinds != expected_value:
                mismatches.append(key)
            continue
        if key == "node_kinds_any":
            kinds = [node.get("kind") for node in actual.get("nodes") or []]
            if kinds not in expected_value:
                mismatches.append(key)
            continue
        if key == "act_steps":
            acts = [
                node.get("act")
                for node in actual.get("nodes") or []
                if node.get("kind") == "act"
            ]
            if _normalized_actions(acts) != _normalized_actions(expected_value):
                mismatches.append(key)
            continue
        if key == "branch_predicate":
            predicates = [
                (node.get("branch") or {}).get("predicate")
                for node in actual.get("nodes") or []
                if node.get("kind") == "branch"
            ]
            if len(predicates) != 1 or not isinstance(predicates[0], dict):
                mismatches.append(key)
                continue
            if any(predicates[0].get(k) != v for k, v in expected_value.items()):
                mismatches.append(key)
            continue
        if key == "mission_contracts":
            contracts = [
                (node.get("mission") or {}).get("contract")
                for node in actual.get("nodes") or []
                if node.get("kind") == "mission"
            ]
            if len(contracts) != len(expected_value) or any(
                not isinstance(contract, dict)
                or any(contract.get(field) != value for field, value in expected_contract.items())
                for contract, expected_contract in zip(contracts, expected_value)
            ):
                mismatches.append(key)
            continue
        if key == "invoke_steps":
            invokes = [
                node.get("invoke")
                for node in actual.get("nodes") or []
                if node.get("kind") == "invoke"
            ]
            if len(invokes) != len(expected_value) or any(
                not isinstance(invoke, dict)
                or any(invoke.get(field) != value for field, value in expected_invoke.items())
                for invoke, expected_invoke in zip(invokes, expected_value)
            ):
                mismatches.append(key)
            continue
        if key == "grounding_query_plan":
            actual_plan = actual.get(key)
            if expected_value is None:
                if actual_plan is not None:
                    mismatches.append(key)
                continue
            if not isinstance(actual_plan, dict):
                mismatches.append(key)
                continue
            for plan_key, plan_value in expected_value.items():
                if actual_plan.get(plan_key) != plan_value:
                    mismatches.append(f"{key}.{plan_key}")
            continue
        if actual.get(key) != expected_value:
            mismatches.append(key)
    return mismatches


def score_selection(
    expected: dict[str, Any],
    intent: Any,
) -> dict[str, Any]:
    """Classify one compiled intent into at most one selection error bucket."""
    actual = _intent_dict(intent)
    expected_mode = expected.get("mode", "select")
    abstained = _abstained(actual)
    error_type: str | None = None
    mismatches: list[str] = []

    if expected_mode == "abstain":
        if not abstained:
            error_type = "spurious_call"
    elif abstained:
        error_type = "missed_call"
    else:
        expected_intent = expected.get("intent_type")
        actual_intent = actual.get("intent_type")
        expected_handles = set(expected.get("required_capabilities") or [])
        actual_handles = set(actual.get("required_capabilities") or [])
        intent_ok = actual_intent == expected_intent
        if not intent_ok or (expected_handles and actual_handles != expected_handles):
            error_type = "wrong_tool"
        else:
            mismatches = _argument_mismatches(expected, actual)
            if mismatches:
                error_type = "wrong_arguments"

    return {
        "ok": error_type is None,
        "error_type": error_type,
        "argument_mismatches": mismatches,
        "actual": {
            "intent_type": actual.get("intent_type"),
            "capability_status": actual.get("capability_status"),
            "required_capabilities": actual.get("required_capabilities") or [],
            "status_query": actual.get("status_query"),
            "grounding_query_plan": actual.get("grounding_query_plan"),
            "action_name": actual.get("action_name"),
            "repeat_count": actual.get("repeat_count"),
            "utterance_steps": actual.get("utterance_steps"),
            "motor_steps": actual.get("motor_steps"),
            "target": actual.get("target"),
            "success_conditions": actual.get("success_conditions"),
            "success_action_outcomes": actual.get("success_action_outcomes"),
            "limits": actual.get("limits"),
            "termination_policy": actual.get("termination_policy"),
            "mission_kind": actual.get("mission_kind"),
            "entry_node": actual.get("entry_node"),
            "nodes": actual.get("nodes"),
        },
    }


def score_architecture_contract(
    expected: dict[str, Any],
    intent: Any,
) -> dict[str, Any]:
    """Check invariants that must hold independently of semantic correctness."""
    contract = expected.get("architecture") or {}
    actual = _intent_dict(intent)
    violations: list[str] = []
    if contract.get("canonical_motor_ir"):
        if actual.get("intent_type") != "motor_sequence":
            violations.append("intent_type_not_motor_sequence")
        if _normalized_actions(actual.get("motor_steps")) is None:
            violations.append("motor_steps_not_canonical_typed_steps")
        if actual.get("action_name") is not None:
            violations.append("legacy_action_name_populated")
        if actual.get("repeat_count") is not None:
            violations.append("legacy_repeat_count_populated")
        if actual.get("utterance_steps") is not None:
            violations.append("free_text_steps_populated")
    if contract.get("direct_mission_ir"):
        if actual.get("intent_type") != "mission_contract_request":
            violations.append("intent_type_not_mission_contract_request")
        for forbidden in (
            "motor_steps",
            "steering_directive",
            "termination_policy",
            "interrupt_action_outcomes",
        ):
            if forbidden in actual:
                violations.append(f"legacy_mission_field_present:{forbidden}")
    if contract.get("typed_control_flow_ir"):
        if actual.get("intent_type") != "mission_plan_request":
            violations.append("intent_type_not_mission_plan_request")
        nodes = actual.get("nodes")
        if not isinstance(nodes, list) or not nodes:
            violations.append("mission_plan_nodes_missing")
        else:
            ids = {
                node.get("node_id")
                for node in nodes
                if isinstance(node, dict) and isinstance(node.get("node_id"), str)
            }
            for node in nodes:
                if not isinstance(node, dict):
                    violations.append("mission_plan_node_not_typed")
                    continue
                kind = node.get("kind")
                payloads = [
                    name
                    for name in (
                        "act",
                        "observe",
                        "report",
                        "branch",
                        "select",
                        "mission",
                        "invoke",
                    )
                    if node.get(name) is not None
                ]
                if payloads != [kind]:
                    violations.append(
                        f"mission_plan_payload_mismatch:{node.get('node_id')}"
                    )
                for edge in ("next_node", "when_true", "when_false"):
                    destination = node.get(edge)
                    if destination is not None and destination not in ids:
                        violations.append(
                            f"mission_plan_dangling_edge:{node.get('node_id')}.{edge}"
                        )
            # The control-flow IR may contain semantic strings such as object_type,
            # but never a field whose value will be recompiled as an instruction.
            forbidden_fields = {"utterance_steps", "canonical_instruction", "mission_steps"}
            if any(field in actual for field in forbidden_fields):
                violations.append("mission_plan_contains_executable_prose_field")
    return {"ok": not violations, "violations": violations}


def score_behavior_contract(
    expected: dict[str, Any],
    observation: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compare an intent's observed production dispatch/execution behavior."""
    contract = expected.get("behavior")
    if not contract:
        return {"ok": True, "mismatches": [], "actual": observation or {}}
    actual = observation or {}
    mismatches: list[str] = []
    if actual.get("error") is not None:
        mismatches.append("execution_error")
    if actual.get("command_kind") != contract.get("command_kind"):
        mismatches.append("command_kind")
    expected_actions = contract.get("motor_actions")
    if expected_actions is not None and actual.get("motor_actions") != expected_actions:
        mismatches.append("motor_actions")
    expected_text = contract.get("response_contains")
    if expected_text is not None and expected_text not in str(actual.get("response", "")):
        mismatches.append("response_contains")
    response = str(actual.get("response", ""))
    expected_texts = contract.get("response_contains_all")
    if expected_texts is not None and any(text not in response for text in expected_texts):
        mismatches.append("response_contains_all")
    expected_any = contract.get("response_contains_any")
    if expected_any is not None and not any(text in response for text in expected_any):
        mismatches.append("response_contains_any")
    excluded_texts = contract.get("response_excludes")
    if excluded_texts is not None and any(text in response for text in excluded_texts):
        mismatches.append("response_excludes")
    expected_complete = contract.get("task_complete")
    if expected_complete is not None and actual.get("task_complete") != expected_complete:
        mismatches.append("task_complete")
    if "mission_target" in contract and actual.get("mission_target") != contract["mission_target"]:
        mismatches.append("mission_target")
    expected_terminal = contract.get("terminal_outcome")
    actual_terminal = actual.get("terminal_outcome")
    if expected_terminal is not None and (
        not isinstance(actual_terminal, dict)
        or any(actual_terminal.get(key) != value for key, value in expected_terminal.items())
    ):
        mismatches.append("terminal_outcome")
    max_actions = contract.get("mission_action_count_max")
    if max_actions is not None and (
        not isinstance(actual.get("mission_action_count"), int)
        or actual["mission_action_count"] > max_actions
    ):
        mismatches.append("mission_action_count_max")
    return {"ok": not mismatches, "mismatches": mismatches, "actual": actual}


def aggregate_selection_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {name: 0 for name in ERROR_TYPES}
    by_family: dict[str, dict[str, int]] = {}
    for result in results:
        family = str(result["family"])
        family_counts = by_family.setdefault(
            family,
            {"total": 0, "errors": 0, **{name: 0 for name in ERROR_TYPES}},
        )
        family_counts["total"] += 1
        error_type = result["score"]["error_type"]
        if error_type is not None:
            counts[error_type] += 1
            family_counts[error_type] += 1
            family_counts["errors"] += 1
    total = len(results)
    error_total = sum(counts.values())
    architecture_violation_total = sum(
        not result.get("architecture_score", {"ok": True})["ok"]
        for result in results
    )
    behavior_error_total = sum(
        not result.get("behavior_score", {"ok": True})["ok"]
        for result in results
    )
    conformance_error_total = sum(
        not (
            result["score"]["ok"]
            and result.get("architecture_score", {"ok": True})["ok"]
            and result.get("behavior_score", {"ok": True})["ok"]
        )
        for result in results
    )
    return {
        "total_calls": total,
        "error_total": error_total,
        "tool_call_error_rate": (error_total / total) if total else 0.0,
        "error_decomposition": counts,
        "architecture_violation_total": architecture_violation_total,
        "behavior_error_total": behavior_error_total,
        "conformance_error_total": conformance_error_total,
        "families": by_family,
    }
