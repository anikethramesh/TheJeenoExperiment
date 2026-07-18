from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

from jeenom.capability_registry import CapabilityRegistry
from jeenom.cortex import Cortex
from jeenom.llm_compiler import LLMCompiler, SmokeTestCompiler
from jeenom.memory import OperationalMemory
from jeenom.minigrid_adapter import MiniGridAdapter
from jeenom.mission_cortex import MissionCortex
from jeenom.operator_station import OperatorStationSession, run_repl
from jeenom.planning_semantics import default_planning_semantics
from jeenom.run_demo import build_env
from jeenom.schemas import (
    ActionOutcome,
    ClaimPredicate,
    ExecutionReport,
    MissionLimits,
    MissionContract,
    MissionContractRequest,
    MissionTerminationPolicy,
    OperationalEvidence,
    OperatorIntent,
    OPERATOR_INTENT_TYPES,
    ProcedureRecipe,
    SchemaValidationError,
    TaskRequest,
    mission_contract_request_json_schema,
    operator_intent_json_schema,
)
from jeenom.side_effect_authority import SideEffectAuthority


def _termination_policy() -> MissionTerminationPolicy:
    return MissionTerminationPolicy(
        success_conditions=[ClaimPredicate(claim="target_visible", equals=True)],
        success_action_outcomes=[],
        interrupt_action_outcomes=[
            "blocked",
            "not_toggleable",
            "no_item",
            "inventory_full",
            "empty_inventory",
            "budget_exhausted",
            "environment_terminated",
            "environment_truncated",
            "controller_failure",
            "effect_not_observed",
        ],
        limits=MissionLimits(max_steps=8, max_runtime_seconds=None),
    )


def _contract_request_payload() -> dict:
    return {
        "mission_kind": "act_until_evidence",
        "action_name": "move_forward",
        "target": {"color": "blue", "object_type": "door"},
        "success_conditions": [
            {"claim": "target_visible", "equals": True},
        ],
        "success_action_outcomes": [],
        "limits": {"max_steps": 32, "max_runtime_seconds": None},
        "confidence": 1.0,
        "reason": "Move until fresh evidence says the blue door is visible.",
    }


def test_mission_contract_request_schema_excludes_legacy_operator_fields():
    schema = mission_contract_request_json_schema(object_types=["door"])

    assert set(schema["properties"]) == {
        "mission_kind",
        "action_name",
        "target",
        "success_conditions",
        "success_action_outcomes",
        "limits",
        "confidence",
        "reason",
    }
    assert schema["additionalProperties"] is False
    assert "motor_steps" not in schema["properties"]
    assert "steering_directive" not in schema["properties"]
    assert "required_capabilities" not in schema["properties"]
    assert "interrupt_action_outcomes" not in schema["properties"]


def test_mission_tool_schema_avoids_provider_rejected_unique_items_keyword():
    schema = mission_contract_request_json_schema(object_types=["door"])

    def keys(value):
        if isinstance(value, dict):
            for key, child in value.items():
                yield key
                yield from keys(child)
        elif isinstance(value, list):
            for child in value:
                yield from keys(child)

    assert "uniqueItems" not in set(keys(schema))

    duplicate = _contract_request_payload()
    duplicate["success_action_outcomes"] = ["blocked", "blocked"]
    try:
        MissionContractRequest.from_dict(duplicate, object_types=["door"])
    except SchemaValidationError:
        pass
    else:
        raise AssertionError("parser must still reject duplicate successful outcomes")


def test_general_operator_ir_has_no_conditional_mission_detour():
    schema = operator_intent_json_schema(object_types=["door"])

    assert "conditional_sense_motor" not in OPERATOR_INTENT_TYPES
    assert "action_name" not in schema["properties"]
    assert "repeat_count" not in schema["properties"]
    assert "termination_policy" not in schema["properties"]

    legacy = {
        "intent_type": "motor_sequence",
        "motor_steps": [{"action": "move_forward", "count": 1}],
        "action_name": "move_forward",
        "capability_status": "executable",
        "required_capabilities": [],
        "clear_memory": False,
        "confidence": 1.0,
        "reason": "legacy hybrid",
    }
    try:
        OperatorIntent.from_dict(legacy)
    except SchemaValidationError:
        pass
    else:
        raise AssertionError("parser must enforce the same closed general-intent schema")


def test_mission_contract_request_rejects_legacy_motor_steps():
    payload = {**_contract_request_payload(), "motor_steps": [{"action": "move_forward", "count": 1}]}

    try:
        MissionContractRequest.from_dict(payload, object_types=["door"])
    except SchemaValidationError:
        pass
    else:
        raise AssertionError("mission ingress must reject legacy OperatorIntent motor_steps")


def test_llm_conditional_route_returns_narrow_mission_request_in_one_call():
    calls: list[dict] = []

    def transport(request: dict) -> dict:
        calls.append(request)
        return {
            "__jeenom_tool_name__": "submit_mission_contract",
            "__jeenom_tool_arguments__": _contract_request_payload(),
        }

    compiler = LLMCompiler(api_key="test-key", transport=transport)
    compiled = compiler.compile_operator_intent(
        "go forward until you see the blue door",
        memory=OperationalMemory(),
    )

    assert isinstance(compiled, MissionContractRequest)
    assert compiled.action_name == "move_forward"
    assert compiled.target == {"color": "blue", "object_type": "door"}
    assert compiled.termination_policy.success_conditions == [
        ClaimPredicate(claim="target_visible", equals=True)
    ]
    assert compiled.required_capabilities == [
        "sensing.find_object_by_color_type",
        "action.move_forward",
        "task.act_until_evidence",
    ]
    assert len(calls) == 1
    assert [tool["function"]["name"] for tool in calls[0]["tools"]] == [
        "submit_operator_intent",
        "submit_mission_contract",
        "submit_mission_plan",
    ]


def test_openrouter_transport_uses_required_tool_choice_for_mission_ingress():
    captured: dict = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self) -> bytes:
            return json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "tool_calls": [
                                    {
                                        "function": {
                                            "name": "submit_mission_contract",
                                            "arguments": json.dumps(
                                                _contract_request_payload()
                                            ),
                                        }
                                    }
                                ]
                            }
                        }
                    ]
                }
            ).encode("utf-8")

    def fake_urlopen(request, timeout):
        captured["body"] = json.loads(request.data.decode("utf-8"))
        captured["timeout"] = timeout
        return Response()

    compiler = LLMCompiler(api_key="test-key")
    with patch("jeenom.llm_compiler.urllib.request.urlopen", fake_urlopen):
        compiled = compiler.compile_operator_intent(
            "go forward until you see the blue door",
            memory=OperationalMemory(),
        )

    assert isinstance(compiled, MissionContractRequest)
    assert captured["body"]["tool_choice"] == "required"
    assert captured["body"]["parallel_tool_calls"] is False
    assert "response_format" not in captured["body"]
    assert [
        tool["function"]["name"] for tool in captured["body"]["tools"]
    ] == ["submit_operator_intent", "submit_mission_contract", "submit_mission_plan"]


def test_mission_cortex_materializes_narrow_request_directly():
    request = MissionContractRequest.from_dict(
        _contract_request_payload(),
        object_types=["door"],
    )
    mission_cortex = MissionCortex(
        planning_semantics=default_planning_semantics(),
        registry=CapabilityRegistry.minigrid_default(),
    )

    plan = mission_cortex.plan_mission_contract(
        request,
        utterance="go forward until you see the blue door",
        active_claims=None,
        claims_valid=False,
        environment_identity=None,
    )

    assert plan.mission_contract is not None
    assert plan.mission_contract.params["action_name"] == "move_forward"
    assert [step.required_handle for step in plan.request_plan.steps] == [
        "sensing.find_object_by_color_type",
        "action.move_forward",
        "task.act_until_evidence",
    ]
    assert plan.readiness_graph.graph_status == "executable"


def test_station_routes_narrow_llm_mission_without_operator_intent_detour():
    def transport(_request: dict) -> dict:
        return {
            "__jeenom_tool_name__": "submit_mission_contract",
            "__jeenom_tool_arguments__": _contract_request_payload(),
        }

    session = OperatorStationSession(
        compiler=LLMCompiler(api_key="test-key", transport=transport),
        compiler_name="llm",
        env_id="MiniGrid-GoToDoor-16x16-v0",
        seed=8,
        render_mode="none",
        memory_root=Path(tempfile.mkdtemp()),
    )
    try:
        command = session.command_from_llm_intent(
            "go forward until you see the blue door"
        )

        assert command.kind == "conditional_mission_execute"
        assert command.payload["mission_plan"].mission_contract is not None
        assert session.last_operator_intent is None
    finally:
        session.close()


def _mission_request() -> MissionContractRequest:
    return MissionContractRequest(
        mission_kind="act_until_evidence",
        target={"color": "blue", "object_type": "door"},
        action_name="move_forward",
        success_conditions=[ClaimPredicate(claim="target_visible", equals=True)],
        success_action_outcomes=[],
        limits=MissionLimits(max_steps=8, max_runtime_seconds=None),
        confidence=1.0,
        reason="Move forward until the blue door is visible.",
    )


def _mission_plan():
    mission_cortex = MissionCortex(
        planning_semantics=default_planning_semantics(),
        registry=CapabilityRegistry.minigrid_default(),
    )
    return mission_cortex.plan_mission_contract(
        _mission_request(),
        utterance="go straight until you see a blue door",
        active_claims=None,
        claims_valid=False,
        environment_identity=None,
    )


def _runtime():
    memory = OperationalMemory()
    cortex = Cortex(memory, SmokeTestCompiler())
    task = TaskRequest(
        instruction="go straight until you see a blue door",
        task_type="act_until_evidence",
        params={
            "color": "blue",
            "object_type": "door",
            "action_name": "move_forward",
            "termination_policy": _termination_policy().as_dict(),
        },
        source="mission_cortex",
    )
    procedure = ProcedureRecipe(
        task_type="act_until_evidence",
        steps=["act_until_evidence"],
        source="mission_cortex",
        compiler_backend="deterministic",
        validated=True,
        rationale="Sense the target, evaluate the stop claim, then authorize one action.",
    )
    cortex.onboard_task(task, procedure)
    return cortex


def _evidence(*, visible: bool, pose: tuple[int, int, int]) -> OperationalEvidence:
    return OperationalEvidence(
        claims={
            "target_visible": visible,
            "target_location": (4, 0) if visible else None,
            "target_object": (
                {"type": "door", "color": "blue", "x": 4, "y": 0}
                if visible
                else None
            ),
            "agent_pose": {"x": pose[0], "y": pose[1], "dir": pose[2]},
        },
        source="sense",
    )


def test_mission_cortex_constructs_typed_sense_spine_procedure():
    plan = _mission_plan()

    assert isinstance(plan.mission_contract, MissionContract)
    contract = plan.mission_contract
    assert contract.procedure.task_type == "act_until_evidence"
    assert contract.procedure.steps == ["act_until_evidence"]
    assert contract.params == {
        "color": "blue",
        "object_type": "door",
        "action_name": "move_forward",
        "termination_policy": _termination_policy().as_dict(),
    }
    assert contract.termination_policy == _termination_policy()
    assert contract.required_capabilities == [
        "sensing.find_object_by_color_type",
        "action.move_forward",
        "task.act_until_evidence",
    ]
    assert plan.readiness_graph.graph_status == "executable"
    assert plan.readiness_graph.next_action == "execute_task"
    assert [step.required_handle for step in plan.request_plan.steps] == [
        "sensing.find_object_by_color_type",
        "action.move_forward",
        "task.act_until_evidence",
    ]


def test_execution_ticket_carries_the_approved_mission_contract():
    mission_plan = _mission_plan()
    contract = mission_plan.mission_contract

    ticket = SideEffectAuthority().issue_execution_ticket(
        instruction=contract.description,
        task_type=contract.procedure.task_type,
        params=contract.params,
        request_plan=mission_plan.request_plan,
        readiness_graph=mission_plan.readiness_graph,
        mission_id=contract.mission_id,
        mission_contract=contract,
    )

    assert ticket.mission_contract is contract
    assert ticket.task_type == "act_until_evidence"
    assert ticket.params["action_name"] == "move_forward"


def test_execution_ticket_rejects_params_that_do_not_match_mission_contract():
    mission_plan = _mission_plan()
    contract = mission_plan.mission_contract

    try:
        SideEffectAuthority().issue_execution_ticket(
            instruction=contract.description,
            task_type=contract.procedure.task_type,
            params={**contract.params, "action_name": "turn_left"},
            request_plan=mission_plan.request_plan,
            readiness_graph=mission_plan.readiness_graph,
            mission_id=contract.mission_id,
            mission_contract=contract,
        )
    except SchemaValidationError:
        pass
    else:
        raise AssertionError("mismatched mission parameters must not receive authority")


def test_cortex_stops_without_actuation_when_initial_evidence_matches():
    cortex = _runtime()

    frame = cortex.make_evidence_frame()
    assert frame.active_step == "act_until_evidence"
    assert "object_location" in frame.needs

    cortex.update_from_evidence(_evidence(visible=True, pose=(5, 4, 3)))

    assert cortex.choose_execution_contract() is None
    assert cortex.execution_state["task_complete"] is True
    assert not [
        event for event in cortex.trace if event.event == "execution_contract_issued"
    ]


def test_cortex_senses_then_issues_one_spine_contract_and_stops_on_new_evidence():
    cortex = _runtime()

    cortex.make_evidence_frame()
    cortex.update_from_evidence(_evidence(visible=False, pose=(5, 4, 3)))
    contract = cortex.choose_execution_contract()

    assert contract is not None
    assert contract.skill == "move_forward"
    assert contract.stop_conditions == ["target_visible == True"]
    assert contract.termination_policy == _termination_policy()
    assert contract.source == "cortex"

    cortex.update_from_report(
        ExecutionReport(
            status="running",
            progress={"executed_action": "move_forward", "step_count": 1},
            source="spine",
        )
    )
    next_frame = cortex.make_evidence_frame()
    assert next_frame.active_step == "act_until_evidence"

    cortex.update_from_evidence(_evidence(visible=True, pose=(5, 3, 3)))

    assert cortex.choose_execution_contract() is None
    assert cortex.execution_state["task_complete"] is True
    issued = [
        event.payload
        for event in cortex.trace
        if event.event == "execution_contract_issued"
    ]
    assert [payload["skill"] for payload in issued] == ["move_forward"]


def test_cortex_halts_on_normalized_post_action_blockage():
    cortex = _runtime()

    cortex.make_evidence_frame()
    cortex.update_from_evidence(_evidence(visible=False, pose=(5, 4, 3)))
    contract = cortex.choose_execution_contract()
    assert contract is not None
    cortex.update_from_report(
        ExecutionReport(
            status="failed",
            reason="blocked",
            progress={"executed_action": "move_forward", "step_count": 1},
            source="spine",
            action_outcome=ActionOutcome(
                action_name="move_forward",
                kind="blocked",
            ),
        )
    )

    assert cortex.choose_execution_contract() is None
    assert cortex.execution_state["task_complete"] is False
    assert cortex.execution_state["task_failed"] is True
    assert cortex.execution_state["failure_reason"] == "blocked"
    assert cortex.execution_state["terminal_outcome"]["status"] == "interrupted"


def test_smoke_compiler_preserves_until_condition_instead_of_motor_sequence():
    compiler = SmokeTestCompiler()
    request = compiler.compile_operator_intent(
        "go straight until you see a blue door",
        memory=OperationalMemory(),
    )

    assert isinstance(request, MissionContractRequest)
    assert request.target == {"color": "blue", "object_type": "door"}
    assert request.action_name == "move_forward"
    assert request.limits.max_steps > 0
    assert "task.act_until_evidence" in request.required_capabilities


def test_mission_contract_is_serializable_with_its_procedure():
    contract = _mission_plan().mission_contract
    payload = asdict(contract)

    assert payload["procedure"]["steps"] == ["act_until_evidence"]
    assert payload["termination_policy"]["success_conditions"] == [
        {"claim": "target_visible", "equals": True}
    ]


def test_station_executes_one_step_then_stops_when_blue_door_enters_fov():
    env = build_env("MiniGrid-GoToDoor-16x16-v0", "none")
    adapter = MiniGridAdapter(env)
    adapter.reset(seed=8)
    env.unwrapped.agent_pos = (5, 3)
    env.unwrapped.agent_dir = 0
    adapter.obs = adapter._annotate_observation(env.unwrapped.gen_obs())

    session = OperatorStationSession(
        compiler=SmokeTestCompiler(),
        compiler_name="smoke_test",
        env_id="MiniGrid-GoToDoor-16x16-v0",
        seed=8,
        render_mode="none",
        memory_root=Path(tempfile.mkdtemp()),
    )
    session.substrate.task_adapter = adapter
    try:
        command = session.command_from_llm_intent(
            "go straight until you see a blue door"
        )
        assert command.kind == "conditional_mission_execute"

        response = session.execute_command(command)

        assert "RUN COMPLETE — MISSION SUCCEEDED" in response
        assert "mission_status=succeeded" in response
        assert "mission_reason=success_condition" in response
        assert "mission_condition=target_visible == True" in response
        assert "mission_target=blue door" in response
        assert "last_action_status=running" in response
        assert "final_report_status=" not in response
        assert session.last_execution_ticket is not None
        assert session.last_execution_ticket.mission_contract is not None
        actions = [
            record["action"]
            for record in session.last_result["loop_records"]
            if record["action"] is not None
        ]
        assert actions == ["move_forward"]
        assert session.last_result["final_claims"]["target_visible"] is True
        assert session.last_result["final_state"]["task_complete"] is True
        assert env.unwrapped.agent_pos == (6, 3)
    finally:
        session.close()


def test_seed8_yellow_mission_reports_its_own_target_not_delivery_memory():
    env = build_env("MiniGrid-GoToDoor-16x16-v0", "none")
    adapter = MiniGridAdapter(env)
    adapter.reset(seed=8)
    env.unwrapped.agent_pos = (8, 4)
    env.unwrapped.agent_dir = 2
    adapter.obs = adapter._annotate_observation(env.unwrapped.gen_obs())

    session = OperatorStationSession(
        compiler=SmokeTestCompiler(),
        compiler_name="smoke_test",
        env_id="MiniGrid-GoToDoor-16x16-v0",
        seed=8,
        render_mode="none",
        memory_root=Path(tempfile.mkdtemp()),
    )
    session.substrate.task_adapter = adapter
    session.memory.knowledge["delivery_target"] = {
        "color": "red",
        "object_type": "door",
    }
    try:
        response = session.handle_utterance(
            "go straight till you see a yellow door"
        )

        assert "RUN COMPLETE — MISSION SUCCEEDED" in response
        assert "mission_target=yellow door" in response
        assert "mission_condition=target_visible == True" in response
        assert "mission_target=red door" not in response
        assert session.delivery_target_summary() == (
            "DELIVERY TARGET\ncolor=red\nobject_type=door"
        )
    finally:
        session.close()


def test_blank_utterance_is_not_a_turn_and_never_reaches_the_compiler():
    compiler = SmokeTestCompiler()
    session = OperatorStationSession(
        compiler=compiler,
        compiler_name="smoke_test",
        env_id="MiniGrid-GoToDoor-8x8-v0",
        seed=0,
        render_mode="none",
        memory_root=Path(tempfile.mkdtemp()),
    )
    try:
        prior_calls = len(compiler.call_history)
        prior_result = session.last_command_result

        response = session.handle_utterance("   ")

        assert response == ""
        assert len(compiler.call_history) == prior_calls
        assert session.last_command_result is prior_result
    finally:
        session.close()


def test_repl_ignores_blank_input_without_printing_or_dispatching(capsys):
    class FakeSession:
        handled: list[str] = []

        def startup(self):
            return "READY"

        def handle_utterance(self, utterance):
            self.handled.append(utterance)
            return "DELIVERY TARGET\ncolor=red\nobject_type=door"

        def close(self):
            return None

    session = FakeSession()
    with patch("builtins.input", side_effect=["", EOFError]):
        assert run_repl(session) == 0

    assert session.handled == []
    assert "DELIVERY TARGET" not in capsys.readouterr().out


def test_station_surfaces_blockage_as_a_typed_stuck_failure():
    session = OperatorStationSession(
        compiler=SmokeTestCompiler(),
        compiler_name="smoke_test",
        env_id="MiniGrid-GoToDoor-16x16-v0",
        seed=8,
        render_mode="none",
        memory_root=Path(tempfile.mkdtemp()),
    )
    try:
        result = session.handle_utterance(
            "go straight until you see a blue door"
        )

        assert "reason=blocked" in result
        assert result.failure_outcome is not None
        assert result.failure_outcome.category == "stuck"
    finally:
        session.close()
