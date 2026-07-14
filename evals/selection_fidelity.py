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
# A compound-motor request dispatches identically whether the model labels it
# motor_sequence or an all-motor sequence_instruction (dispatch narrows the latter).
# The lane verifies behaviour, so it treats these as the same tool.
MOTOR_SEQUENCE_INTENTS = frozenset({"motor_sequence", "sequence_instruction"})
FAMILIES_PATH = Path(__file__).with_name("fixtures") / "selection_fidelity_families.json"


def _normalized_actions(steps: Any) -> list[tuple[str, int]] | None:
    """Decode motor-sequence step tokens into canonical ``(action, count)`` pairs with
    the same normalizer the runtime uses, merging consecutive identical actions.

    This is what makes the lane score *meaning*: ``['turn left', 'go straight:2']`` and
    ``['turn_left:1', 'move_forward:2']`` decode to the same actions and the same
    end-state, so they compare equal. Returns None if any step is not a motor action
    (so a non-motor step is a real mismatch, not silently equated).
    """
    from jeenom.llm_compiler import normalize_motor_step

    if not steps:
        return None
    merged: list[tuple[str, int]] = []
    for step in steps:
        decoded = normalize_motor_step(str(step))
        if decoded is None:
            return None
        action, count = decoded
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
        return asdict(intent)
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
        if key == "utterance_steps":
            # Compare decoded actions, not token spelling (behavioural scoring).
            if _normalized_actions(actual.get("utterance_steps")) != _normalized_actions(expected_value):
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
        intent_ok = actual_intent == expected_intent or (
            expected_intent in MOTOR_SEQUENCE_INTENTS
            and actual_intent in MOTOR_SEQUENCE_INTENTS
        )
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
            "target": actual.get("target"),
        },
    }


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
    return {
        "total_calls": total,
        "error_total": error_total,
        "tool_call_error_rate": (error_total / total) if total else 0.0,
        "error_decomposition": counts,
        "families": by_family,
    }
