from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import tempfile

import pytest

from jeenom.llm_compiler import LLMCompiler, SmokeTestCompiler
from jeenom.memory import OperationalMemory
from jeenom.minigrid_adapter import MiniGridAdapter
from jeenom.mission_runtime import MissionPlanMissionOutcome, execute_mission_plan
from jeenom.operator_station import OperatorStationSession
from jeenom.run_demo import build_env
from jeenom.schemas import (
    MissionPlanRequest,
    SchemaValidationError,
    mission_plan_request_json_schema,
)


UTTERANCE = (
    "turn left, go straight three times, tell me what you see. "
    "If you see multiple doors, go to the closest one."
)


def _node(node_id: str, kind: str, *, next_node: str | None, **payloads):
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


def mission_plan_payload() -> dict:
    return {
        "mission_kind": "control_flow",
        "entry_node": "turn",
        "nodes": [
            _node(
                "turn",
                "act",
                next_node="forward",
                act={"action": "turn_left", "count": 1},
            ),
            _node(
                "forward",
                "act",
                next_node="observe",
                act={"action": "move_forward", "count": 3},
            ),
            _node(
                "observe",
                "observe",
                next_node="report",
                observe={
                    "query": "scene_objects",
                    "object_type": "door",
                    "bind": "doors",
                },
            ),
            _node(
                "report",
                "report",
                next_node="branch",
                report={"source": "scene", "binding": None},
            ),
            _node(
                "branch",
                "branch",
                next_node=None,
                branch={
                    "predicate": {
                        "operator": "count_greater_than",
                        "binding": "doors",
                        "value": 1,
                    }
                },
                when_true="select",
                when_false=None,
            ),
            _node(
                "select",
                "select",
                next_node="navigate",
                select={
                    "source_binding": "doors",
                    "target_binding": "target",
                    "object_type": "door",
                    "relation": "closest",
                    "distance_metric": "manhattan",
                    "distance_reference": "agent",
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
        "limits": {"max_nodes": 16, "max_steps": 64, "max_runtime_seconds": None},
        "confidence": 1.0,
        "reason": "Execute the prefix, inspect the resulting scene, then conditionally navigate.",
    }


def _contract_payload(*, color: str) -> dict:
    return {
        "mission_kind": "act_until_evidence",
        "action_name": "move_forward",
        "target": {"color": color, "object_type": "door"},
        "success_conditions": [{"claim": "target_visible", "equals": True}],
        "success_action_outcomes": [],
        "limits": {"max_steps": 32, "max_runtime_seconds": None},
        "confidence": 1.0,
        "reason": f"Move until fresh evidence sees the {color} door.",
    }


def composed_until_payload(*, color: str = "purple", prefix_turns: int = 2) -> dict:
    seek = _node(
        "seek",
        "mission",
        next_node="navigate",
        mission={
            "contract": _contract_payload(color=color),
            "target_binding": "target",
        },
    )
    nodes = [seek]
    entry_node = "seek"
    if prefix_turns:
        nodes.insert(
            0,
            _node(
                "turn",
                "act",
                next_node="seek",
                act={"action": "turn_left", "count": prefix_turns},
            ),
        )
        entry_node = "turn"
    nodes.append(
        _node(
            "navigate",
            "invoke",
            next_node=None,
            invoke={
                "task_type": "go_to_object",
                "object_type": "door",
                "target_binding": "target",
            },
        )
    )
    return {
        "mission_kind": "control_flow",
        "entry_node": entry_node,
        "nodes": nodes,
        "limits": {"max_nodes": 8, "max_steps": 64, "max_runtime_seconds": None},
        "confidence": 1.0,
        "reason": "Execute the prefix, seek until visible, then navigate to that target.",
    }


def test_mission_plan_schema_can_compose_a_bounded_contract_with_a_continuation():
    payload = composed_until_payload()

    request = MissionPlanRequest.from_dict(payload, object_types=["door"])

    assert [node.kind for node in request.nodes] == ["act", "mission", "invoke"]
    assert request.nodes[1].mission.contract.action_name == "move_forward"
    assert request.nodes[1].mission.contract.target == {
        "color": "purple",
        "object_type": "door",
    }
    assert request.nodes[1].mission.target_binding == "target"
    assert "mission" in mission_plan_request_json_schema(object_types=["door"])[
        "properties"
    ]["nodes"]["items"]["properties"]


def test_exact_prompt_normalizes_to_one_typed_mission_plan_tool_call():
    requests: list[dict] = []

    def transport(request: dict) -> dict:
        requests.append(request)
        return {
            "__jeenom_tool_name__": "submit_mission_plan",
            "__jeenom_tool_arguments__": mission_plan_payload(),
        }

    compiler = LLMCompiler(api_key="test-key", transport=transport)
    compiled = compiler.compile_operator_intent(
        UTTERANCE,
        memory=OperationalMemory(),
    )

    assert isinstance(compiled, MissionPlanRequest)
    assert [node.kind for node in compiled.nodes] == [
        "act",
        "act",
        "observe",
        "report",
        "branch",
        "select",
        "invoke",
    ]
    assert compiled.nodes[1].act.count == 3
    assert compiled.nodes[4].branch.predicate.binding == "doors"
    assert len(requests) == 1
    assert [tool["function"]["name"] for tool in requests[0]["tools"]] == [
        "submit_operator_intent",
        "submit_mission_contract",
        "submit_mission_plan",
    ]
    assert "TOOL DECISION PRIORITY" in requests[0]["system_prompt"]
    assert "MUST call submit_mission_plan" in requests[0]["system_prompt"]


@pytest.mark.parametrize(
    "utterance,payload",
    [
        (
            "turn left twice and then go straight till you see a purple door, "
            "and then go to it",
            composed_until_payload(color="purple", prefix_turns=2),
        ),
        (
            "go straight till you see a yellow door. If you see it, go to it",
            composed_until_payload(color="yellow", prefix_turns=0),
        ),
    ],
)
def test_compound_until_requests_are_normalized_as_one_composed_mission_plan(
    utterance: str,
    payload: dict,
):
    requests: list[dict] = []

    def transport(request: dict) -> dict:
        requests.append(request)
        return {
            "__jeenom_tool_name__": "submit_mission_plan",
            "__jeenom_tool_arguments__": payload,
        }

    compiler = LLMCompiler(api_key="test-key", transport=transport)

    compiled = compiler.compile_operator_intent(
        utterance,
        memory=OperationalMemory(),
    )

    assert isinstance(compiled, MissionPlanRequest)
    assert any(node.kind == "mission" for node in compiled.nodes)
    assert compiled.nodes[-1].kind == "invoke"
    prompt = requests[0]["system_prompt"]
    assert "UNTIL/TILL plus any prefix or continuation" in prompt
    assert "mission nodes embed one bounded MissionContractRequest" in prompt


def test_structurally_multi_clause_request_retries_narrow_contract_as_a_plan():
    requests: list[dict] = []

    def transport(request: dict) -> dict:
        requests.append(request)
        if len(requests) == 1:
            return {
                "__jeenom_tool_name__": "submit_mission_contract",
                "__jeenom_tool_arguments__": _contract_payload(color="yellow"),
            }
        return {
            "__jeenom_tool_name__": "submit_mission_plan",
            "__jeenom_tool_arguments__": composed_until_payload(
                color="yellow", prefix_turns=0
            ),
        }

    compiler = LLMCompiler(api_key="test-key", transport=transport)

    compiled = compiler.compile_operator_intent(
        "go straight till you see a yellow door. If you see it, go to it",
        memory=OperationalMemory(),
    )

    assert isinstance(compiled, MissionPlanRequest)
    assert len(requests) == 2
    assert "structurally multiple clauses" in requests[1]["system_prompt"]


def test_nonmotor_clause_cannot_be_silently_truncated_into_motor_sequence():
    truncated = asdict(
        SmokeTestCompiler().compile_operator_intent(
            "turn left twice and move forward",
            memory=OperationalMemory(),
        )
    )
    requests: list[dict] = []

    def transport(request: dict) -> dict:
        requests.append(request)
        if len(requests) == 1:
            return {
                "__jeenom_tool_name__": "submit_operator_intent",
                "__jeenom_tool_arguments__": truncated,
            }
        return {
            "__jeenom_tool_name__": "submit_mission_plan",
            "__jeenom_tool_arguments__": composed_until_payload(),
        }

    compiler = LLMCompiler(api_key="test-key", transport=transport)

    compiled = compiler.compile_operator_intent(
        "turn left twice and then go straight till you see a purple door, "
        "and then go to it",
        memory=OperationalMemory(),
    )

    assert isinstance(compiled, MissionPlanRequest)
    assert len(requests) == 2
    assert "motor_sequence cannot cover the complete utterance" in requests[1][
        "system_prompt"
    ]


def test_mission_plan_schema_is_closed_and_contains_no_raw_utterance_steps():
    schema = mission_plan_request_json_schema(object_types=["door"])
    serialized = repr(schema)

    assert schema["additionalProperties"] is False
    assert "utterance_steps" not in serialized
    assert "canonical_instruction" not in serialized
    assert "scene_objects" in serialized
    assert "count_greater_than" in serialized


def test_mission_plan_rejects_dangling_control_flow_edge():
    payload = mission_plan_payload()
    payload["nodes"][0]["next_node"] = "missing"

    with pytest.raises(SchemaValidationError, match="unknown node"):
        MissionPlanRequest.from_dict(payload, object_types=["door"])


def test_mission_plan_rejects_payload_for_the_wrong_node_kind():
    payload = mission_plan_payload()
    payload["nodes"][0]["observe"] = {
        "query": "scene_objects",
        "object_type": "door",
        "bind": "doors",
    }

    with pytest.raises(SchemaValidationError, match="exactly its act payload"):
        MissionPlanRequest.from_dict(payload, object_types=["door"])


def test_mission_plan_rejects_undefined_dataflow_binding():
    payload = mission_plan_payload()
    payload["nodes"][4]["branch"]["predicate"]["binding"] = "invented_objects"

    with pytest.raises(SchemaValidationError, match="undefined binding"):
        MissionPlanRequest.from_dict(payload, object_types=["door"])


def test_mission_plan_rejects_unreachable_nodes():
    payload = mission_plan_payload()
    payload["nodes"][3]["next_node"] = None

    with pytest.raises(SchemaValidationError, match="unreachable nodes"):
        MissionPlanRequest.from_dict(payload, object_types=["door"])


@dataclass
class RecordingRuntime:
    events: list[tuple] = field(default_factory=list)
    bindings: dict = field(default_factory=dict)

    def act(self, action: str, count: int):
        self.events.append(("act", action, count))

    def observe(self, query: str, object_type: str | None):
        self.events.append(("observe", query, object_type))
        return [
            {"type": "door", "color": "red", "x": 7, "y": 7, "distance": 5},
            {"type": "door", "color": "blue", "x": 3, "y": 3, "distance": 2},
        ]

    def report(self, source: str, value):
        self.events.append(("report", source, value))
        return "scene report"

    def select(self, spec, candidates):
        self.events.append(("select", spec.relation, len(candidates)))
        return min(candidates, key=lambda item: item["distance"])

    def run_mission(self, contract):
        self.events.append(
            (
                "mission",
                contract.action_name,
                contract.target["color"],
                contract.limits.max_steps,
            )
        )
        return MissionPlanMissionOutcome(
            status="succeeded",
            reason="success_condition",
            target={
                "type": "door",
                "object_type": "door",
                "color": contract.target["color"],
                "x": 9,
                "y": 4,
                "object_id": "door:9:4",
            },
        )

    def invoke(self, task_type: str, object_type: str, target):
        self.events.append(("invoke", task_type, object_type, target["color"]))
        return "task complete"


def test_typed_mission_plan_executes_prefix_before_observation_and_true_branch():
    request = MissionPlanRequest.from_dict(mission_plan_payload(), object_types=["door"])
    runtime = RecordingRuntime()

    result = execute_mission_plan(request, runtime)

    assert result.status == "succeeded"
    assert runtime.events == [
        ("act", "turn_left", 1),
        ("act", "move_forward", 3),
        ("observe", "scene_objects", "door"),
        ("report", "scene", None),
        ("select", "closest", 2),
        ("invoke", "go_to_object", "door", "blue"),
    ]


def test_typed_mission_plan_false_branch_reports_and_does_not_navigate():
    request = MissionPlanRequest.from_dict(mission_plan_payload(), object_types=["door"])
    runtime = RecordingRuntime()
    runtime.observe = lambda query, object_type: [
        {"type": "door", "color": "yellow", "x": 1, "y": 1, "distance": 1}
    ]

    result = execute_mission_plan(request, runtime)

    assert result.status == "succeeded"
    assert not any(event[0] in {"select", "invoke"} for event in runtime.events)


def test_typed_mission_node_runs_contract_then_invokes_with_fresh_target_binding():
    request = MissionPlanRequest.from_dict(
        composed_until_payload(), object_types=["door"]
    )
    runtime = RecordingRuntime()

    result = execute_mission_plan(request, runtime)

    assert result.status == "succeeded"
    assert result.bindings["target"]["object_id"] == "door:9:4"
    assert runtime.events == [
        ("act", "turn_left", 2),
        ("mission", "move_forward", "purple", 32),
        ("invoke", "go_to_object", "door", "purple"),
    ]


def test_station_runs_until_visible_then_navigates_in_one_authorized_mission_plan():
    def transport(_request: dict) -> dict:
        return {
            "__jeenom_tool_name__": "submit_mission_plan",
            "__jeenom_tool_arguments__": composed_until_payload(
                color="yellow", prefix_turns=0
            ),
        }

    env = build_env("MiniGrid-GoToDoor-16x16-v0", "none")
    adapter = MiniGridAdapter(env)
    adapter.reset(seed=8)
    env.unwrapped.agent_pos = (8, 4)
    env.unwrapped.agent_dir = 2
    adapter.obs = adapter._annotate_observation(env.unwrapped.gen_obs())
    session = OperatorStationSession(
        compiler=LLMCompiler(api_key="test-key", transport=transport),
        compiler_name="llm",
        env_id="MiniGrid-GoToDoor-16x16-v0",
        seed=8,
        render_mode="none",
        memory_root=Path(tempfile.mkdtemp()),
        use_cache=False,
    )
    session.substrate.task_adapter = adapter
    try:
        response = session.handle_utterance(
            "go straight till you see a yellow door. If you see it, go to it"
        )
    finally:
        session.close()

    assert "MISSION COMPLETE" in response
    assert "visited=seek -> navigate" in response
    assert "MISSION FAILED" not in response
    assert len(session.last_mission_execution_plan.child_tickets) == 2


def test_exact_prompt_executes_prefix_before_evidence_gate_on_real_station():
    requests: list[dict] = []

    def transport(request: dict) -> dict:
        requests.append(request)
        return {
            "__jeenom_tool_name__": "submit_mission_plan",
            "__jeenom_tool_arguments__": mission_plan_payload(),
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
    finally:
        session.close()

    # Seed 8 produces a Manhattan-distance tie after the prefix, so the selector
    # must preserve both candidates and ask rather than projecting ambiguity as a
    # runtime crash.
    assert "NEEDS EVIDENCE" not in response
    assert "SCENE" in response
    assert "visited=turn -> forward -> observe -> report -> branch -> select" in response
    assert "multiple closest doors" in response
    assert "NEEDS CLARIFICATION" in response
    assert "status=needs_clarification" in response
    assert "MISSION FAILED" not in response
    assert "RuntimeError" not in response
    assert len(requests) == 1
    assert response.command is not None
    assert response.command.kind == "execute_task"
    assert response.envelope is not None
    assert response.envelope.request_plan is not None
    assert response.envelope.request_plan.objective_type == "control"


def test_bound_observation_report_is_human_readable_not_a_python_repr():
    payload = mission_plan_payload()
    payload["nodes"][3]["report"] = {"source": "binding", "binding": "doors"}

    def transport(_request: dict) -> dict:
        return {
            "__jeenom_tool_name__": "submit_mission_plan",
            "__jeenom_tool_arguments__": payload,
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
    finally:
        session.close()

    assert "OBSERVATION\nobjects=red door@(10,7), blue door@(12,3)" in response
    assert "[{'type':" not in response
