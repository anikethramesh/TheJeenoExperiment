from __future__ import annotations

from pathlib import Path
import tempfile

import pytest

from jeenom.cortex import Cortex
from jeenom.llm_compiler import SmokeTestCompiler
from jeenom.memory import OperationalMemory
from jeenom.minigrid_adapter import MiniGridAdapter
from jeenom.minigrid_runtime_package import build_minigrid_runtime_package
from jeenom.operator_station import OperatorStationSession, _SEQUENCE_STEP_KINDS
from jeenom.run_demo import build_env
from jeenom.schemas import (
    ActionOutcome,
    ActionPreflight,
    ClaimPredicate,
    ExecutionContract,
    ExecutionReport,
    MissionLimits,
    MissionContractRequest,
    MissionTerminationPolicy,
    OperationalEvidence,
    Percepts,
    ProcedureRecipe,
    SchemaValidationError,
    TaskRequest,
)
from jeenom.spine import MiniGridSpine


DEFAULT_INTERRUPTS = [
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
]


def _policy(
    *,
    claim: str = "target_visible",
    equals=True,
    success_action_outcomes: list[str] | None = None,
    max_steps: int = 8,
    max_runtime_seconds: float | None = None,
) -> MissionTerminationPolicy:
    successful = list(success_action_outcomes or [])
    return MissionTerminationPolicy(
        success_conditions=[ClaimPredicate(claim=claim, equals=equals)],
        success_action_outcomes=successful,
        interrupt_action_outcomes=[
            outcome for outcome in DEFAULT_INTERRUPTS if outcome not in successful
        ],
        limits=MissionLimits(
            max_steps=max_steps,
            max_runtime_seconds=max_runtime_seconds,
        ),
    )


def _runtime(
    policy: MissionTerminationPolicy,
    *,
    action_name: str = "move_forward",
    clock=None,
) -> Cortex:
    cortex = Cortex(OperationalMemory(), SmokeTestCompiler(), clock=clock)
    cortex.onboard_task(
        TaskRequest(
            instruction="conditional mission",
            task_type="act_until_evidence",
            params={
                "color": "blue",
                "object_type": "door",
                "action_name": action_name,
                "termination_policy": policy.as_dict(),
            },
            source="test",
        ),
        ProcedureRecipe(
            task_type="act_until_evidence",
            steps=["act_until_evidence"],
            source="test",
            compiler_backend="deterministic",
            validated=True,
        ),
    )
    return cortex


def _evidence(**claims) -> OperationalEvidence:
    payload = {
        "target_visible": False,
        "door_state": "closed",
        "agent_pose": {"x": 2, "y": 2, "dir": 0},
    }
    payload.update(claims)
    return OperationalEvidence(claims=payload, source="test")


def _llm_visible_payload() -> dict:
    return {
        "mission_kind": "act_until_evidence",
        "target": {"color": "blue", "object_type": "door"},
        "action_name": "move_forward",
        "success_conditions": [{"claim": "target_visible", "equals": True}],
        "success_action_outcomes": [],
        "limits": {"max_steps": 32, "max_runtime_seconds": None},
        "confidence": 1.0,
        "reason": "typed LLM route",
    }


def test_termination_policy_is_strict_and_success_interrupts_cannot_overlap() -> None:
    policy = _policy(success_action_outcomes=["blocked"])
    assert MissionTerminationPolicy.from_dict(policy.as_dict()) == policy

    payload = policy.as_dict()
    payload["interrupt_action_outcomes"].append("blocked")
    with pytest.raises(SchemaValidationError, match="both success and interrupt"):
        MissionTerminationPolicy.from_dict(payload)

    incomplete = policy.as_dict()
    incomplete["interrupt_action_outcomes"] = []
    with pytest.raises(SchemaValidationError, match="classify every non-executed"):
        MissionTerminationPolicy.from_dict(incomplete)

    executed_terminal = policy.as_dict()
    executed_terminal["interrupt_action_outcomes"].append("executed")
    with pytest.raises(SchemaValidationError, match="executed cannot terminate"):
        MissionTerminationPolicy.from_dict(executed_terminal)


def test_conditional_mission_request_enforces_canonical_policy_shape() -> None:
    unbounded = _llm_visible_payload()
    unbounded["limits"] = {"max_steps": None, "max_runtime_seconds": None}
    with pytest.raises(SchemaValidationError, match="finite step or runtime limit"):
        MissionContractRequest.from_dict(unbounded)

    invalid_action = _llm_visible_payload()
    invalid_action["action_name"] = "dance"
    with pytest.raises(SchemaValidationError, match="action_name must be one of"):
        MissionContractRequest.from_dict(invalid_action)

    unused_target = _llm_visible_payload()
    unused_target["success_conditions"] = []
    unused_target["success_action_outcomes"] = ["blocked"]
    with pytest.raises(SchemaValidationError, match="target must be null"):
        MissionContractRequest.from_dict(unused_target)

    legacy_policy = _llm_visible_payload()
    legacy_policy["termination_policy"] = _policy(max_steps=32).as_dict()
    with pytest.raises(SchemaValidationError, match="unsupported keys"):
        MissionContractRequest.from_dict(legacy_policy)


def test_fresh_initial_success_produces_typed_outcome_and_zero_actuation() -> None:
    cortex = _runtime(_policy())
    cortex.update_from_evidence(_evidence(target_visible=True))

    assert cortex.choose_execution_contract() is None
    assert cortex.execution_state["task_complete"] is True
    assert cortex.execution_state["terminal_outcome"] == {
        "status": "succeeded",
        "reason": "success_condition",
        "condition": "target_visible == True",
        "action_outcome": None,
    }
    assert not [event for event in cortex.trace if event.event == "execution_contract_issued"]


def test_retained_claim_cannot_satisfy_mission_before_fresh_evidence_cycle() -> None:
    cortex = _runtime(_policy())
    cortex.set_claim("target_visible", True, freshness="current")

    assert cortex.choose_execution_contract() is not None
    assert cortex.execution_state["terminal_outcome"] is None

    cortex.update_from_evidence(_evidence(target_visible=True))
    assert cortex.choose_execution_contract() is None
    assert cortex.execution_state["terminal_outcome"]["status"] == "succeeded"


def test_visible_blockage_preflight_halts_before_environment_actuation() -> None:
    env = build_env("MiniGrid-GoToDoor-8x8-v0", "none")
    adapter = MiniGridAdapter(env)
    try:
        adapter.reset(seed=42)
        env.unwrapped.agent_pos = (1, 1)
        env.unwrapped.agent_dir = 2  # west, directly into the border wall
        adapter.obs = adapter._annotate_observation(env.unwrapped.gen_obs())
        spine = MiniGridSpine(OperationalMemory(), adapter, SmokeTestCompiler())

        report = spine._execute_env_action(
            "move_forward",
            ExecutionContract(skill="move_forward"),
            runtime={},
        )

        assert adapter.step_count == 0
        assert report.status == "failed"
        assert report.action_outcome is not None
        assert report.action_outcome.kind == "blocked"
        assert report.action_outcome.preflight is True
    finally:
        adapter.close()


def test_post_action_blocked_report_halts_immediately_when_preflight_cannot_prove_it() -> None:
    env = build_env("MiniGrid-GoToDoor-8x8-v0", "none")
    adapter = MiniGridAdapter(env)
    try:
        adapter.reset(seed=42)
        env.unwrapped.agent_pos = (1, 1)
        env.unwrapped.agent_dir = 2
        adapter.obs = adapter._annotate_observation(env.unwrapped.gen_obs())
        adapter.obs["_jeenom_visible_cells"] = []  # preflight must abstain
        spine = MiniGridSpine(OperationalMemory(), adapter, SmokeTestCompiler())

        report = spine._execute_env_action(
            "move_forward",
            ExecutionContract(skill="move_forward"),
            runtime={},
        )

        assert adapter.step_count == 1
        assert report.action_outcome is not None
        assert report.action_outcome.kind == "blocked"
        assert report.action_outcome.preflight is False

        cortex = _runtime(_policy())
        cortex.update_from_evidence(_evidence())
        cortex.choose_execution_contract()
        cortex.update_from_report(report)
        assert cortex.execution_state["task_failed"] is True
        assert cortex.execution_state["terminal_outcome"]["reason"] == "blocked"
    finally:
        adapter.close()


def test_explicit_wall_exit_turns_blockage_into_success() -> None:
    cortex = _runtime(_policy(success_action_outcomes=["blocked"]))
    cortex.update_from_evidence(_evidence())
    cortex.choose_execution_contract()
    cortex.update_from_report(
        ExecutionReport(
            status="failed",
            reason="blocked",
            action_outcome=ActionOutcome(
                action_name="move_forward",
                kind="blocked",
                preflight=True,
            ),
        )
    )

    assert cortex.execution_state["task_complete"] is True
    assert cortex.execution_state["task_failed"] is False
    assert cortex.execution_state["terminal_outcome"]["status"] == "succeeded"
    assert cortex.execution_state["terminal_outcome"]["reason"] == "blocked"


def test_budget_runtime_environment_and_controller_termination_are_typed() -> None:
    budget_spine = MiniGridSpine(
        OperationalMemory(), None, SmokeTestCompiler(), step_budget=0
    )
    budget_report = budget_spine._budget_exhausted_report(
        ExecutionContract(skill="move_forward")
    )
    assert budget_report.action_outcome.kind == "budget_exhausted"

    now = [100.0]
    runtime_cortex = _runtime(
        _policy(max_runtime_seconds=1.0),
        clock=lambda: now[0],
    )
    now[0] = 101.5
    runtime_cortex.update_from_evidence(_evidence())
    assert runtime_cortex.choose_execution_contract() is None
    assert runtime_cortex.execution_state["terminal_outcome"]["reason"] == "runtime_limit"

    environment_cortex = _runtime(_policy())
    environment_cortex.update_from_evidence(_evidence())
    environment_cortex.choose_execution_contract()
    environment_cortex.update_from_report(
        ExecutionReport(
            status="failed",
            action_outcome=ActionOutcome(
                action_name="move_forward",
                kind="environment_terminated",
                effect="episode_terminated",
            ),
        )
    )
    assert environment_cortex.execution_state["terminal_outcome"]["reason"] == "environment_terminated"

    class ControllerFailureAdapter:
        def preflight_action(self, action_name: str) -> ActionPreflight:
            return ActionPreflight(action_name=action_name, allowed=True)

        def capture_action_state(self, action_name: str):
            return {}

        def act(self, action: int):
            raise RuntimeError("controller disconnected")

    controller_spine = MiniGridSpine(
        OperationalMemory(), ControllerFailureAdapter(), SmokeTestCompiler()
    )
    controller_report = controller_spine._execute_env_action(
        "move_forward",
        ExecutionContract(skill="move_forward"),
        runtime={},
    )
    assert controller_report.action_outcome.kind == "controller_failure"
    assert "controller disconnected" in controller_report.action_outcome.detail

    cancelled = _runtime(_policy())
    cancelled.cancel_mission()
    assert cancelled.execution_state["terminal_outcome"]["status"] == "interrupted"
    assert cancelled.execution_state["terminal_outcome"]["reason"] == "operator_cancelled"


def test_non_motion_action_does_not_inherit_pose_no_progress() -> None:
    cortex = _runtime(_policy(claim="door_state", equals="open"), action_name="toggle")
    cortex.update_from_evidence(_evidence(door_state="closed"))
    contract = cortex.choose_execution_contract()
    assert contract is not None and contract.skill == "toggle"

    cortex.update_from_report(
        ExecutionReport(
            status="running",
            progress={"executed_action": "toggle"},
            action_outcome=ActionOutcome(
                action_name="toggle",
                kind="executed",
                effect="object_state_changed",
            ),
        )
    )
    cortex.update_from_evidence(
        _evidence(door_state="open", agent_pose={"x": 2, "y": 2, "dir": 0})
    )

    assert cortex.execution_state["task_failed"] is False
    assert cortex.execution_state["task_complete"] is True
    assert cortex.execution_state["terminal_outcome"]["condition"] == "door_state == 'open'"


def test_deterministic_and_llm_routes_construct_equivalent_policies() -> None:
    deterministic = SmokeTestCompiler().compile_operator_intent(
        "go straight until you see a blue door",
        memory=OperationalMemory(),
    )
    llm = MissionContractRequest.from_dict(
        _llm_visible_payload()
    )

    assert deterministic.termination_policy == llm.termination_policy


@pytest.mark.parametrize("observability", ["partial", "full"])
def test_wall_terminal_semantics_are_observability_invariant(observability: str) -> None:
    package = build_minigrid_runtime_package(
        env_id="MiniGrid-GoToDoor-8x8-v0",
        render_mode="none",
        observability=observability,
    )
    session = OperatorStationSession(
        compiler=SmokeTestCompiler(),
        compiler_name="smoke_test",
        env_id="MiniGrid-GoToDoor-8x8-v0",
        seed=42,
        render_mode="none",
        memory_root=Path(tempfile.mkdtemp()),
        runtime_package=package,
    )
    try:
        result = session.handle_utterance("go forward until you reach the wall")
        assert "RUN COMPLETE" in result
        assert session.last_result["final_state"]["terminal_outcome"] == {
            "status": "succeeded",
            "reason": "blocked",
            "condition": "action_outcome == blocked",
            "action_outcome": {
                "action_name": "move_forward",
                "kind": "blocked",
                "effect": "none",
                "preflight": True,
                "detail": "front cell is not passable",
            },
        }
    finally:
        session.close()


def test_conditional_mission_is_an_executable_sequence_step() -> None:
    compiler = SmokeTestCompiler()
    intent = compiler.compile_operator_intent(
        "turn left twice and go straight till you see a yellow door",
        memory=OperationalMemory(),
    )

    assert intent.intent_type == "sequence_instruction"
    assert intent.utterance_steps == [
        "turn left twice",
        "go straight till you see a yellow door",
    ]
    assert "conditional_mission_execute" in _SEQUENCE_STEP_KINDS

    session = OperatorStationSession(
        compiler=compiler,
        compiler_name="smoke_test",
        env_id="MiniGrid-GoToDoor-8x8-v0",
        seed=42,
        render_mode="none",
        memory_root=Path(tempfile.mkdtemp()),
    )
    try:
        command = session.command_from_llm_intent(
            "turn left twice and go straight till you see a yellow door"
        )
        assert command.kind == "sequence_execute"
        response = session.execute_command(command)
        assert "SEQUENCE ERROR" not in response
        assert "PROCEDURE COMPLETE" in response
        assert session.last_execution_ticket is not None
        assert session.last_execution_ticket.mission_contract is not None
    finally:
        session.close()
