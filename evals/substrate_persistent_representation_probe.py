"""Persistent mission belief and bounded substrate recovery architecture gate."""
from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

from harness import emit_result
from jeenom.cortex import Cortex
from jeenom.llm_compiler import SmokeTestCompiler
from jeenom.memory import OperationalMemory
from jeenom.schemas import (
    EvidenceAcquisitionPlan,
    ExecutionReport,
    MotorStep,
    OperationalEvidence,
    ProcedureRecipe,
    TaskRequest,
)


def main() -> int:
    metrics: dict[str, bool] = {}
    details: dict[str, object] = {}
    memory = OperationalMemory(root=Path(tempfile.mkdtemp()))
    compiler = SmokeTestCompiler()
    cortex = Cortex(memory, compiler)
    relation = {
        "subject_ref": "mug-7",
        "predicate": "inside",
        "object_ref": "cabinet-2",
    }
    cortex.onboard_task(
        TaskRequest(
            instruction="inspect containment",
            task_type="inspect_container",
            params={"target_ref": {"object_id": "mug-7"}},
            source="probe",
        ),
        ProcedureRecipe(
            task_type="inspect_container",
            steps=["observe_container"],
            retained_claims=["containment_relation"],
            source="probe",
        ),
    )
    cortex.update_from_evidence(
        OperationalEvidence(
            claims={"containment_relation": relation},
            confidence=1.0,
            source="mock_non_navigation_substrate",
        ),
        world_sample=SimpleNamespace(step_count=0),
    )
    for tick in (1, 16):
        cortex.update_from_evidence(
            OperationalEvidence(
                claims={}, confidence=1.0, source="mock_non_navigation_substrate"
            ),
            world_sample=SimpleNamespace(step_count=tick),
        )

    metrics["observation_decay_remains_honest"] = (
        cortex.get_claim("containment_relation") is None
    )
    metrics["opaque_mission_belief_survives"] = (
        cortex.get_mission_belief("containment_relation") == relation
    )

    navigation = Cortex(OperationalMemory(root=Path(tempfile.mkdtemp())), compiler)
    navigation.onboard_task(
        TaskRequest(
            instruction="go to target",
            task_type="go_to_object",
            params={"color": "blue", "object_type": "door"},
            source="probe",
        ),
        ProcedureRecipe(
            task_type="go_to_object",
            steps=["locate_object", "navigate_to_object", "verify_adjacent", "done"],
            retained_claims=["target_location"],
            source="probe",
        ),
    )
    navigation.set_claim("target_location", (5, 5))
    navigation.execution_state["step_index"] = 1
    plan = EvidenceAcquisitionPlan(
        claim="reachability",
        actions=(MotorStep(action="turn_right", count=1),),
        max_attempts=2,
        reason="topology incomplete",
        source="mock_navigation_substrate",
    )
    report = ExecutionReport(status="failed", reason="no_path_found", evidence_plan=plan)
    issued: list[str] = []
    for _ in range(2):
        navigation.update_from_report(report)
        contract = navigation.choose_execution_contract()
        if contract is not None:
            issued.append(contract.skill)
        navigation.update_from_report(ExecutionReport(status="running"))
    navigation.update_from_report(report)

    details["recovery_actions"] = issued
    details["terminal_outcome"] = navigation.execution_state.get("terminal_outcome")
    metrics["recovery_is_substrate_proposed_and_bounded"] = (
        issued == ["turn_right", "turn_right"]
        and navigation.execution_state.get("failure_reason") == "evidence_unavailable"
    )
    metrics["persistent_representation_contract_holds"] = all(metrics.values())
    return emit_result(
        metrics,
        details,
        pass_metric="persistent_representation_contract_holds",
    )


if __name__ == "__main__":
    raise SystemExit(main())
