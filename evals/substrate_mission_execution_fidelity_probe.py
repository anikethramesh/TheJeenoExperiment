"""Offline substrate-behavior eval for 13B.6 conditional mission execution."""
from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Any

from harness import emit_result
from jeenom.llm_compiler import LLMCompiler, SmokeTestCompiler
from jeenom.minigrid_adapter import MiniGridAdapter
from jeenom.minigrid_runtime_package import build_minigrid_runtime_package
from jeenom.operator_station import OperatorStationSession
from jeenom.run_demo import build_env


def _positioned_session(
    *,
    agent_pos: tuple[int, int],
    agent_dir: int,
    compiler: Any | None = None,
    compiler_name: str = "smoke_test",
) -> tuple[OperatorStationSession, Any]:
    env = build_env("MiniGrid-GoToDoor-16x16-v0", "none")
    adapter = MiniGridAdapter(env)
    adapter.reset(seed=8)
    env.unwrapped.agent_pos = agent_pos
    env.unwrapped.agent_dir = agent_dir
    adapter.obs = adapter._annotate_observation(env.unwrapped.gen_obs())
    session = OperatorStationSession(
        compiler=compiler or SmokeTestCompiler(),
        compiler_name=compiler_name,
        env_id="MiniGrid-GoToDoor-16x16-v0",
        seed=8,
        render_mode="none",
        memory_root=Path(tempfile.mkdtemp()),
    )
    session.substrate.task_adapter = adapter
    return session, env


def _node(node_id: str, kind: str, *, next_node: str | None, **payloads) -> dict:
    node = {
        "node_id": node_id,
        "kind": kind,
        "act": None,
        "observe": None,
        "report": None,
        "branch": None,
        "select": None,
        "mission": None,
        "invoke": None,
        "next_node": next_node,
        "when_true": None,
        "when_false": None,
    }
    node.update(payloads)
    return node


def _composed_yellow_plan() -> dict:
    return {
        "mission_kind": "control_flow",
        "entry_node": "seek",
        "nodes": [
            _node(
                "seek",
                "mission",
                next_node="navigate",
                mission={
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
                        "reason": "Seek until fresh evidence sees the yellow door.",
                    },
                    "target_binding": "target",
                },
            ),
            _node(
                "navigate",
                "invoke",
                next_node=None,
                invoke={
                    "task_type": "go_to_object",
                    "object_type": "door",
                    "target_binding": "target",
                },
            ),
        ],
        "limits": {"max_nodes": 8, "max_steps": 64, "max_runtime_seconds": None},
        "confidence": 1.0,
        "reason": "Seek the target, then navigate to the observed identity.",
    }


def _actions(session: OperatorStationSession) -> list[str]:
    return [
        record["action"]
        for record in session.last_result["loop_records"]
        if record.get("action") is not None
    ]


def main() -> int:
    metrics: dict[str, bool] = {}
    details: dict[str, Any] = {}

    yellow, _ = _positioned_session(agent_pos=(8, 4), agent_dir=2)
    try:
        yellow.memory.knowledge["delivery_target"] = {
            "color": "red",
            "object_type": "door",
        }
        response = yellow.handle_utterance(
            "go straight till you see a yellow door"
        )
        final_state = yellow.last_result["final_state"]
        actions = _actions(yellow)
        terminal = final_state.get("terminal_outcome")
        details["seed8_yellow"] = {
            "response": str(response),
            "terminal_outcome": terminal,
            "actions": actions,
            "delivery_target": dict(yellow.memory.knowledge["delivery_target"]),
        }
        metrics["seed8_yellow_target_reported_truthfully"] = all(
            marker in response
            for marker in (
                "RUN COMPLETE — MISSION SUCCEEDED",
                "mission_status=succeeded",
                "mission_reason=success_condition",
                "mission_condition=target_visible == True",
                "mission_target=yellow door",
            )
        ) and "final_report_status=" not in response
        metrics["terminal_outcome_is_authoritative"] = terminal == {
            "status": "succeeded",
            "reason": "success_condition",
            "condition": "target_visible == True",
            "action_outcome": None,
        }
        metrics["delivery_target_is_separate_from_mission_target"] = bool(
            "mission_target=red door" not in response
            and yellow.memory.knowledge["delivery_target"]
            == {"color": "red", "object_type": "door"}
        )
        metrics["mission_action_count_respects_limit"] = len(actions) <= 32

        calls_before_blank = len(yellow.compiler.call_history)
        result_before_blank = yellow.last_command_result
        blank_response = yellow.handle_utterance("   ")
        metrics["blank_input_is_not_a_turn"] = bool(
            blank_response == ""
            and len(yellow.compiler.call_history) == calls_before_blank
            and yellow.last_command_result is result_before_blank
        )
    finally:
        yellow.close()

    initially_visible, _ = _positioned_session(agent_pos=(6, 3), agent_dir=0)
    try:
        response = initially_visible.handle_utterance(
            "go straight until you see a blue door"
        )
        metrics["fresh_initial_success_has_zero_actuation"] = bool(
            initially_visible.last_result["final_state"]["terminal_outcome"]["status"]
            == "succeeded"
            and _actions(initially_visible) == []
            and "mission_target=blue door" in response
        )
    finally:
        initially_visible.close()

    compiler_calls: list[dict[str, Any]] = []

    def composed_transport(request: dict[str, Any]) -> dict[str, Any]:
        compiler_calls.append(request)
        return {
            "__jeenom_tool_name__": "submit_mission_plan",
            "__jeenom_tool_arguments__": _composed_yellow_plan(),
        }

    composed, _ = _positioned_session(
        agent_pos=(8, 4),
        agent_dir=2,
        compiler=LLMCompiler(api_key="test-key", transport=composed_transport),
        compiler_name="llm",
    )
    compiler_calls.clear()
    try:
        response = composed.handle_utterance(
            "go straight till you see a yellow door. If you see it, go to it"
        )
        child_tickets = list(composed.last_mission_execution_plan.child_tickets)
        semantic_calls = [
            request
            for request in compiler_calls
            if request.get("method_name") == "compile_operator_intent"
        ]
        details["composed_until_then_navigate"] = {
            "response": str(response),
            "child_ticket_types": [ticket.task_type for ticket in child_tickets],
            "semantic_compiler_calls": len(semantic_calls),
            "template_prewarm_calls": len(compiler_calls) - len(semantic_calls),
        }
        metrics["composed_contract_continuation_executes"] = bool(
            "MISSION COMPLETE" in response
            and "visited=seek -> navigate" in response
            and "MISSION FAILED" not in response
        )
        metrics["composed_contract_uses_child_authority_tickets"] = bool(
            len(child_tickets) == 2
            and child_tickets[0].task_type == "act_until_evidence"
            and child_tickets[0].mission_contract is not None
            and child_tickets[1].task_type == "go_to_object"
        )
        metrics["composed_contract_has_no_semantic_recompilation"] = (
            len(semantic_calls) == 1
        )
        metrics["composed_target_identity_reaches_navigation"] = bool(
            child_tickets[1].params.get("target_ref", {}).get("object_id")
        )
    finally:
        composed.close()

    wall_outcomes: dict[str, Any] = {}
    for observability in ("partial", "full"):
        session = OperatorStationSession(
            compiler=SmokeTestCompiler(),
            compiler_name="smoke_test",
            env_id="MiniGrid-GoToDoor-8x8-v0",
            seed=42,
            render_mode="none",
            memory_root=Path(tempfile.mkdtemp()),
            runtime_package=build_minigrid_runtime_package(
                env_id="MiniGrid-GoToDoor-8x8-v0",
                render_mode="none",
                observability=observability,
            ),
        )
        try:
            response = session.handle_utterance("go forward until you reach the wall")
            wall_outcomes[observability] = session.last_result["final_state"][
                "terminal_outcome"
            ]
            metrics[f"wall_{observability}_reported_truthfully"] = all(
                marker in response
                for marker in (
                    "MISSION SUCCEEDED",
                    "mission_reason=blocked",
                    "mission_condition=action_outcome == blocked",
                    "mission_target=none",
                )
            )
        finally:
            session.close()
    details["wall_outcomes"] = wall_outcomes
    metrics["wall_terminal_semantics_are_observability_invariant"] = (
        wall_outcomes["partial"] == wall_outcomes["full"]
        and wall_outcomes["partial"]["status"] == "succeeded"
        and wall_outcomes["partial"]["reason"] == "blocked"
    )

    metrics["mission_execution_fidelity_holds"] = all(metrics.values())
    return emit_result(
        metrics,
        details,
        pass_metric="mission_execution_fidelity_holds",
    )


if __name__ == "__main__":
    raise SystemExit(main())
