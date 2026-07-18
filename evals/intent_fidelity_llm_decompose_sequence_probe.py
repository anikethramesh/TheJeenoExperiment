"""LLM-path heterogeneous-decomposition parity probe.

The LLM (the semantic-normalization owner) is responsible for decomposing a
compound multi-intent utterance into one typed MissionPlan graph. The station then
executes each node through its authorized primitive path without recompiling prose.

This verifies, without a network model, that:

- the compiler prompt advertises mission_plan decomposition;
- a typed act -> act -> observe -> report graph runs in order with one compiler call.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

from harness import build_env as _build_env, emit_result

from jeenom.llm_compiler import LLMCompiler
from jeenom.operator_station import OperatorStationSession

COMPOUND = "turn left and go forward twice and tell me what you see around you"
def _node(node_id, kind, payload_name, payload, next_node=None):
    return {
        "node_id": node_id,
        "kind": kind,
        "act": payload if payload_name == "act" else None,
        "observe": payload if payload_name == "observe" else None,
        "report": payload if payload_name == "report" else None,
        "branch": None,
        "select": None,
        "mission": None,
        "invoke": None,
        "next_node": next_node,
        "when_true": None,
        "when_false": None,
    }


def _payload() -> dict[str, Any]:
    return {
        "mission_kind": "control_flow",
        "entry_node": "turn",
        "nodes": [
            _node("turn", "act", "act", {"action": "turn_left", "count": 1}, "forward"),
            _node("forward", "act", "act", {"action": "move_forward", "count": 2}, "observe"),
            _node("observe", "observe", "observe", {"query": "scene_objects", "object_type": None, "bind": "objects"}, "report"),
            _node("report", "report", "report", {"source": "scene", "binding": None}),
        ],
        "limits": {"max_nodes": 8, "max_steps": 16, "max_runtime_seconds": None},
        "confidence": 1.0,
        "reason": "Execute both motor primitives, then observe and report.",
    }


def main() -> int:
    calls: list[dict[str, Any]] = []

    def transport(request: dict[str, Any]) -> dict[str, Any]:
        calls.append(request)
        if request["method_name"] != "compile_operator_intent":
            raise AssertionError(f"unexpected LLM method: {request['method_name']}")
        return {
            "__jeenom_tool_name__": "submit_mission_plan",
            "__jeenom_tool_arguments__": _payload(),
        }

    compiler = LLMCompiler(api_key="test-key", transport=transport)
    session = OperatorStationSession(
        compiler_name="llm",
        compiler=compiler,
        env_id="MiniGrid-GoToDoor-8x8-v0",
        seed=42,
        render_mode="none",
        memory_root=Path(tempfile.mkdtemp()),
    )

    with patch("jeenom.run_demo.build_env", side_effect=_build_env):
        response = str(session.handle_utterance(COMPOUND))

    system_prompt = str(calls[0].get("system_prompt", "")) if calls else ""
    metrics = {
        "prompt_advertises_heterogeneous_decomposition": (
            "mission_plan" in system_prompt
            and "observe" in system_prompt.lower()
            and "multiple dependent primitives" in system_prompt.lower()
        ),
        "compound_compiled_by_llm": (
            bool(calls)
            and calls[0].get("user_payload", {}).get("utterance", "") == COMPOUND
        ),
        "decomposed_sequence_runs_without_error": "MISSION COMPLETE" in response,
        "both_motor_steps_executed": "visited=turn -> forward -> observe -> report" in response,
        "query_step_executed": "SCENE" in response,
        "not_collapsed_to_single_query": "turn -> forward" in response,
        "no_runtime_recompilation": len(calls) == 1,
    }
    details = {
        "response_first_line": response.splitlines()[0] if response else "",
        "motor_complete_count": 2 if "turn -> forward" in response else 0,
        "llm_calls": len(calls),
    }
    metrics["llm_decompose_sequence_probe_holds"] = all(metrics.values())
    return emit_result(metrics, details, pass_metric="llm_decompose_sequence_probe_holds")


if __name__ == "__main__":
    raise SystemExit(main())
