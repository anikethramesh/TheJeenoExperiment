from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

from jeenom.cortex import Cortex
from jeenom.llm_compiler import LLMCompiler, SmokeTestCompiler
from jeenom.memory import OperationalMemory
from jeenom.primitive_library import TASK_PRIMITIVES
from jeenom.schemas import (
    EvidenceAcquisitionPlan,
    ExecutionContract,
    ExecutionReport,
    MotorStep,
    OperationalEvidence,
    Percepts,
    PrimitiveCall,
    ProcedureRecipe,
    TaskRequest,
)
from jeenom.spine import MiniGridSpine


def _memory() -> OperationalMemory:
    return OperationalMemory(root=Path(tempfile.mkdtemp()))


def test_llm_cannot_mint_procedure_retention_policy() -> None:
    def transport(_request):
        return {
            "task_type": "go_to_object",
            "steps": ["locate_object", "navigate_to_object", "verify_adjacent", "done"],
            "retained_claims": ["agent_pose"],
            "source": "llm_compiler",
            "compiler_backend": "llm_compiler",
            "validated": True,
            "rationale": "retain a convenient value",
        }

    compiler = LLMCompiler(api_key="test-key", transport=transport)
    recipe = compiler.compile_procedure(
        TaskRequest(
            instruction="go to the blue door",
            task_type="go_to_object",
            params={"color": "blue", "object_type": "door"},
            source="test",
        ),
        TASK_PRIMITIVES,
        _memory(),
    )

    assert recipe.retained_claims == ["target_location"]
    assert any("retained_claims must exactly match" in log for log in compiler.logs)


def test_non_navigation_state_can_be_retained_without_kernel_interpretation() -> None:
    memory = _memory()
    cortex = Cortex(memory, SmokeTestCompiler())
    relation = {
        "subject_ref": "mug-7",
        "predicate": "inside",
        "object_ref": "cabinet-2",
    }
    cortex.onboard_task(
        TaskRequest(
            instruction="check whether the mug is in the cabinet",
            task_type="inspect_container",
            params={"target_ref": {"object_id": "mug-7"}},
            source="test",
        ),
        ProcedureRecipe(
            task_type="inspect_container",
            steps=["observe_container"],
            retained_claims=["containment_relation"],
            source="test",
        ),
    )

    cortex.update_from_evidence(
        OperationalEvidence(
            claims={"containment_relation": relation},
            confidence=1.0,
            source="ai2thor_test_adapter",
        ),
        world_sample=SimpleNamespace(step_count=0),
    )
    cortex.update_from_evidence(
        OperationalEvidence(claims={}, confidence=1.0, source="ai2thor_test_adapter"),
        world_sample=SimpleNamespace(step_count=1),
    )
    cortex.update_from_evidence(
        OperationalEvidence(claims={}, confidence=1.0, source="ai2thor_test_adapter"),
        world_sample=SimpleNamespace(step_count=16),
    )

    assert cortex.get_claim("containment_relation") is None
    assert cortex.get_mission_belief("containment_relation") == relation
    retained = memory.claims["mission_belief:containment_relation"]
    assert retained.kind == "belief"
    assert retained.provenance["retention"] == "mission"

    cortex.onboard_task(
        TaskRequest(
            instruction="inspect a different mug",
            task_type="inspect_container",
            params={"target_ref": {"object_id": "mug-8"}},
            source="test",
        ),
        ProcedureRecipe(
            task_type="inspect_container",
            steps=["observe_container"],
            retained_claims=["containment_relation"],
            source="test",
        ),
    )
    assert cortex.get_mission_belief("containment_relation") is None
    assert retained.freshness == "stale"


def test_substrate_proposes_bounded_recovery_and_cortex_enforces_the_bound() -> None:
    memory = _memory()
    compiler = SmokeTestCompiler()
    spine = MiniGridSpine(memory, None, compiler)
    contract = ExecutionContract(
        skill="navigate_to_object",
        params={
            "color": "blue",
            "object_type": "door",
            "target_location": (5, 5),
        },
        stop_conditions=["adjacent_to_target"],
        source="test",
    )
    report = spine.execute_plan(
        contract,
        [PrimitiveCall(name="plan_grid_path"), PrimitiveCall(name="execute_next_path_action")],
        Percepts(
            cues={
                "agent_pose": {"x": 1, "y": 1, "dir": 0},
                "target_location": (5, 5),
                "target_object": {"type": "door", "color": "blue"},
                "passable_positions": {(1, 1)},
                "grid_size": (8, 8),
            },
            source="test",
        ),
    )

    assert report.reason == "no_path_found"
    assert report.evidence_plan == EvidenceAcquisitionPlan(
        claim="reachability",
        actions=(MotorStep(action="turn_right", count=1),),
        max_attempts=4,
        reason="No route is supported by the currently observed topology.",
        source="minigrid_spine",
    )

    cortex = Cortex(memory, compiler)
    cortex.onboard_task(
        TaskRequest(
            instruction="go to the blue door",
            task_type="go_to_object",
            params={"color": "blue", "object_type": "door"},
            source="test",
        ),
        ProcedureRecipe(
            task_type="go_to_object",
            steps=["locate_object", "navigate_to_object", "verify_adjacent", "done"],
            retained_claims=["target_location"],
            source="test",
        ),
    )
    cortex.set_claim("target_location", (5, 5))
    cortex.execution_state["step_index"] = 1

    for _ in range(4):
        cortex.update_from_report(report)
        recovery = cortex.choose_execution_contract()
        assert recovery is not None
        assert recovery.skill == "turn_right"
        assert recovery.source == "cortex:evidence_recovery"
        cortex.update_from_report(ExecutionReport(status="running", source="spine"))

    cortex.update_from_report(report)

    assert cortex.execution_state["task_failed"] is True
    assert cortex.execution_state["failure_reason"] == "evidence_unavailable"
    assert cortex.execution_state["terminal_outcome"] == {
        "status": "failed",
        "reason": "evidence_unavailable",
        "condition": "reachability unresolved after 4 recovery actions",
        "action_outcome": None,
    }
