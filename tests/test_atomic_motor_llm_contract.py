"""Contract tests for atomic motor requests on the real LLM compiler path.

These tests deliberately exercise the same boundary as the live operator station:
tool schema -> strict OperatorIntent parser -> retry policy -> dispatch -> substrate.
They guard against the observed hybrid emission where the model selected
``motor_command`` while also supplying typed ``motor_steps``.
"""
from __future__ import annotations

import copy
import importlib.util
import sys
import tempfile
from pathlib import Path

import pytest

from jeenom.llm_compiler import LLMCompiler, SmokeTestCompiler
from jeenom.memory import OperationalMemory
from jeenom.operator_station import OperatorStationSession
from jeenom.schemas import (
    DIRECT_ACTION_SKILLS,
    MissionContractRequest,
    OperatorIntent,
    SchemaValidationError,
)


def _payload(**overrides):
    payload = {
        "intent_type": "unsupported",
        "canonical_instruction": None,
        "task_type": None,
        "target": None,
        "knowledge_update": None,
        "reference": None,
        "status_query": None,
        "claim_reference": None,
        "control": None,
        "target_selector": None,
        "grounding_query_plan": None,
        "primitive_definition": None,
        "capability_status": "executable",
        "required_capabilities": [],
        "clear_memory": False,
        "confidence": 1.0,
        "reason": "atomic motor contract fixture",
        "concept_name": None,
        "concept_utterance": None,
        "concept_steps": None,
        "utterance_steps": None,
        "motor_steps": None,
        "mission_steps": None,
        "selection_objective": None,
        "steering_directive": None,
    }
    payload.update(overrides)
    return payload


def _session(responses):
    requests = []
    queued = [copy.deepcopy(response) for response in responses]

    def transport(request):
        requests.append(copy.deepcopy(request))
        return queued.pop(0)

    session = OperatorStationSession(
        compiler=LLMCompiler(api_key="test-key", transport=transport),
        compiler_name="llm",
        env_id="MiniGrid-GoToDoor-8x8-v0",
        seed=42,
        render_mode="none",
        memory_root=Path(tempfile.mkdtemp()),
        use_cache=False,
    )
    return session, requests


def test_llm_schema_has_one_canonical_motor_representation():
    """Atomic and compound motor requests share one typed representation."""
    session, requests = _session(
        [
            _payload(
                intent_type="motor_sequence",
                motor_steps=[{"action": "turn_left", "count": 1}],
            )
        ]
    )
    try:
        command = session.command_from_llm_intent("turn left")
        intent_enum = requests[0]["schema"]["properties"]["intent_type"]["enum"]
        supported = requests[0]["user_payload"]["supported"]["intent_types"]
        assert "motor_command" not in intent_enum
        assert "motor_command" not in supported
        assert command.kind == "motor_sequence_execute"
        assert command.payload["sequence"] == [{"action": "turn_left", "count": 1}]
    finally:
        session.close()


@pytest.mark.parametrize(
    "action",
    ["move_forward", "pickup", "toggle", "turn_left", "turn_right"],
)
def test_smoke_atomic_actions_use_the_same_typed_ir(action):
    compiler = SmokeTestCompiler()
    memory = OperationalMemory(root=Path(tempfile.mkdtemp()))
    utterance = {
        "turn_left": "turn left",
        "turn_right": "turn right",
        "move_forward": "move forward",
        "pickup": "pick up",
        "toggle": "toggle",
    }[action]
    intent = compiler.compile_operator_intent(utterance, memory=memory)
    assert intent.intent_type == "motor_sequence"
    assert [step.as_dict() for step in intent.motor_steps or []] == [
        {"action": action, "count": 1}
    ]


def test_observed_hybrid_payload_is_rejected_by_the_schema_boundary():
    with pytest.raises(SchemaValidationError, match="intent_type"):
        OperatorIntent.from_dict(
            _payload(
                intent_type="motor_command",
                motor_steps=[{"action": "turn_left", "count": 1}],
            )
        )


def test_two_rejected_hybrids_clarify_without_actuation():
    hybrid = _payload(
        intent_type="motor_command",
        motor_steps=[{"action": "turn_left", "count": 1}],
    )
    session, requests = _session([hybrid, hybrid])
    try:
        session._ensure_scene_model()
        before = session._scene_state_fingerprint(session.memory.scene_model)
        assert session.task_adapter is None
        response = session.handle_utterance("turn left")
        after = session._scene_state_fingerprint(session.memory.scene_model)
        assert len(requests) == 2
        assert "REQUEST NOT COMPILED" in str(response)
        assert before == after
        assert session.last_result is None
    finally:
        session.close()


def test_retry_from_rejected_hybrid_executes_exactly_once():
    hybrid = _payload(
        intent_type="motor_command",
        motor_steps=[{"action": "turn_left", "count": 1}],
    )
    canonical = _payload(
        intent_type="motor_sequence",
        motor_steps=[{"action": "turn_left", "count": 1}],
    )
    session, requests = _session([hybrid, canonical])
    try:
        session._ensure_scene_model()
        before_dir = session.memory.scene_model.agent_dir
        response = session.handle_utterance("turn left")
        after_dir = session.task_adapter.capture_action_state("turn_left")["agent_dir"]
        assert len(requests) == 2
        assert requests[1]["system_prompt"].count("previous response was rejected") == 1
        assert "MOTOR SEQUENCE" in str(response)
        assert session.last_result["steps_taken"] == 1
        assert after_dir == (before_dir - 1) % 4
    finally:
        session.close()


def test_live_behavior_observer_accumulates_every_motor_step():
    evals_dir = Path(__file__).resolve().parents[1] / "evals"
    sys.path.insert(0, str(evals_dir))
    try:
        spec = importlib.util.spec_from_file_location(
            "eval_selection_fidelity_for_test",
            evals_dir / "eval_selection_fidelity.py",
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)

    intent = OperatorIntent.from_dict(
        _payload(
            intent_type="motor_sequence",
            motor_steps=[
                {"action": "turn_left", "count": 1},
                {"action": "move_forward", "count": 2},
            ],
        )
    )
    observed = module._observe_behavior(
        intent,
        "turn left and go straight twice",
        {"observation_level": "execution"},
    )
    assert observed["motor_actions"] == [
        "turn_left",
        "move_forward",
        "move_forward",
    ]


def test_live_sequence_observer_stops_at_dispatch_boundary():
    evals_dir = Path(__file__).resolve().parents[1] / "evals"
    sys.path.insert(0, str(evals_dir))
    try:
        spec = importlib.util.spec_from_file_location(
            "eval_selection_fidelity_dispatch_test",
            evals_dir / "eval_selection_fidelity.py",
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)

    intent = OperatorIntent.from_dict(
        _payload(
            intent_type="sequence_instruction",
            utterance_steps=[
                "turn left",
                "go forward twice",
                "tell me what you see",
            ],
        )
    )
    observed = module._observe_behavior(
        intent,
        "turn left, go forward twice, then tell me what you see",
        {"observation_level": "dispatch"},
    )
    assert observed == {
        "command_kind": "sequence_execute",
        "response": "",
        "motor_actions": [],
    }


def test_live_conditional_observer_uses_authored_episode_setup():
    evals_dir = Path(__file__).resolve().parents[1] / "evals"
    sys.path.insert(0, str(evals_dir))
    try:
        spec = importlib.util.spec_from_file_location(
            "eval_selection_fidelity_conditional_test",
            evals_dir / "eval_selection_fidelity.py",
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)

    request = MissionContractRequest.from_dict(
        {
            "mission_kind": "act_until_evidence",
            "action_name": "move_forward",
            "target": {"color": "blue", "object_type": "door"},
            "success_conditions": [{"claim": "target_visible", "equals": True}],
            "success_action_outcomes": [],
            "limits": {"max_steps": 32, "max_runtime_seconds": None},
            "confidence": 1.0,
            "reason": "authored observer fixture",
        },
        object_types=["door"],
    )
    observed = module._observe_behavior(
        request,
        "go straight until you see a blue door",
        {
            "observation_level": "execution",
            "episode_setup": {
                "env_id": "MiniGrid-GoToDoor-16x16-v0",
                "seed": 8,
                "agent_pos": [5, 3],
                "agent_dir": 0,
            },
        },
    )

    assert observed["task_complete"] is True
    assert observed["terminal_outcome"]["status"] == "succeeded"
    assert observed["terminal_outcome"]["condition"] == "target_visible == True"
    assert observed["mission_target"] == {"color": "blue", "object_type": "door"}
    assert observed["mission_action_count"] == 1
