"""13B.6 typed MissionPlan normalization and execution probe."""
from __future__ import annotations

from pathlib import Path
import tempfile

from harness import emit_result
from jeenom.llm_compiler import LLMCompiler
from jeenom.operator_station import OperatorStationSession
from jeenom.schemas import MissionPlanRequest, SchemaValidationError


UTTERANCE = (
    "turn left, go straight three times, tell me what you see. "
    "If you see multiple doors, go to the closest one."
)


def _node(node_id, kind, payload_name, payload, next_node=None, when_true=None):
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


def _payload() -> dict:
    return {
        "mission_kind": "control_flow",
        "entry_node": "turn",
        "nodes": [
            _node("turn", "act", "act", {"action": "turn_left", "count": 1}, "forward"),
            _node("forward", "act", "act", {"action": "move_forward", "count": 3}, "observe"),
            _node("observe", "observe", "observe", {"query": "scene_objects", "object_type": "door", "bind": "doors"}, "report"),
            _node("report", "report", "report", {"source": "scene", "binding": None}, "branch"),
            _node("branch", "branch", "branch", {"predicate": {"operator": "count_greater_than", "binding": "doors", "value": 1}}, when_true="select"),
            _node("select", "select", "select", {"source_binding": "doors", "target_binding": "target", "object_type": "door", "relation": "closest", "distance_metric": "manhattan", "distance_reference": "agent"}, "invoke"),
            _node("invoke", "invoke", "invoke", {"task_type": "go_to_object", "object_type": "door", "target_binding": "target"}),
        ],
        "limits": {"max_nodes": 16, "max_steps": 64, "max_runtime_seconds": None},
        "confidence": 1.0,
        "reason": "Execute, observe, report, branch, select, and invoke.",
    }


def main() -> int:
    calls: list[dict] = []

    def transport(request: dict) -> dict:
        calls.append(request)
        return {
            "__jeenom_tool_name__": "submit_mission_plan",
            "__jeenom_tool_arguments__": _payload(),
        }

    session = OperatorStationSession(
        compiler=LLMCompiler(api_key="test-key", transport=transport),
        compiler_name="llm",
        env_id="MiniGrid-GoToDoor-16x16-v0",
        seed=8,
        render_mode="none",
        memory_root=Path(tempfile.mkdtemp()),
        use_cache=False,
    )
    try:
        response = session.handle_utterance(UTTERANCE)
        compiled = session.compiler.compile_operator_intent(
            UTTERANCE,
            memory=session.memory,
            capability_manifest=session._compiler_manifest(),
        )
    finally:
        session.close()

    dangling = _payload()
    dangling["nodes"][0]["next_node"] = "missing"
    dangling_rejected = False
    try:
        MissionPlanRequest.from_dict(dangling, object_types=["door"])
    except SchemaValidationError:
        dangling_rejected = True

    metrics = {
        "single_compiler_result_enforced": all(
            [tool["function"]["name"] for tool in call["tools"]]
            == ["submit_operator_intent", "submit_mission_contract", "submit_mission_plan"]
            for call in calls
        ),
        "typed_control_flow_compiled": isinstance(compiled, MissionPlanRequest),
        "dangling_edge_rejected": dangling_rejected,
        "prefix_executed_before_observation": (
            "visited=turn -> forward -> observe -> report -> branch -> select" in response
        ),
        "initial_evidence_gate_not_taken": "NEEDS EVIDENCE" not in response,
        "scene_report_delivered": "SCENE" in response,
        "selector_tie_is_typed_clarification_not_runtime_failure": (
            "NEEDS CLARIFICATION" in response
            and "status=needs_clarification" in response
            and "MISSION FAILED" not in response
            and "RuntimeError" not in response
        ),
        # One compile for the real station turn and one explicit schema/manifest check;
        # execution itself must not make any compiler call.
        "no_runtime_recompilation": len(calls) == 2,
    }
    return emit_result(metrics, {"response": str(response), "compiler_calls": len(calls)})


if __name__ == "__main__":
    raise SystemExit(main())
