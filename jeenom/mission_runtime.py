from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Protocol

from .schemas import (
    MISSION_OUTCOME_STATUSES,
    MissionContractRequest,
    MissionPlanPredicate,
    MissionPlanRequest,
    SchemaValidationError,
)


class MissionPlanRuntime(Protocol):
    """Substrate-facing operations used by the deterministic plan interpreter."""

    def act(self, action: str, count: int) -> Any: ...

    def observe(self, query: str, object_type: str | None) -> Any: ...

    def report(self, source: str, value: Any) -> Any: ...

    def select(self, spec: Any, candidates: Any) -> Any: ...

    def run_mission(self, contract: MissionContractRequest) -> Any: ...

    def invoke(self, task_type: str, object_type: str, target: Any) -> Any: ...


class MissionPlanClarification(RuntimeError):
    """Expected control outcome when execution needs an operator choice."""

    def __init__(self, message: str, *, options: list[str] | None = None) -> None:
        super().__init__(message)
        self.options = list(options or [])


@dataclass(frozen=True)
class MissionPlanMissionOutcome:
    """Terminal projection returned by one embedded MissionContract execution."""

    status: str
    reason: str
    target: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.status not in MISSION_OUTCOME_STATUSES:
            raise SchemaValidationError(
                "MissionPlanMissionOutcome.status must be one of: "
                + ", ".join(MISSION_OUTCOME_STATUSES)
            )
        if not self.reason:
            raise SchemaValidationError("MissionPlanMissionOutcome.reason must be non-empty")


@dataclass(frozen=True)
class MissionPlanExecutionResult:
    status: str
    reason: str
    visited_nodes: list[str]
    reports: list[str] = field(default_factory=list)
    bindings: dict[str, Any] = field(default_factory=dict)
    clarification_options: list[str] = field(default_factory=list)


def _evaluate_predicate(predicate: MissionPlanPredicate, bindings: dict[str, Any]) -> bool:
    if predicate.binding not in bindings:
        raise SchemaValidationError(
            f"Mission predicate references unavailable binding {predicate.binding!r}"
        )
    value = bindings[predicate.binding]
    if predicate.operator == "count_greater_than":
        try:
            return len(value) > predicate.value
        except TypeError as exc:
            raise SchemaValidationError(
                f"Mission predicate binding {predicate.binding!r} is not countable"
            ) from exc
    raise SchemaValidationError(
        f"Unsupported mission predicate operator {predicate.operator!r}"
    )


def execute_mission_plan(
    plan: MissionPlanRequest,
    runtime: MissionPlanRuntime,
    *,
    clock=time.monotonic,
) -> MissionPlanExecutionResult:
    """Execute a validated MissionPlan without language interpretation or LLM calls."""
    nodes = {node.node_id: node for node in plan.nodes}
    current: str | None = plan.entry_node
    bindings: dict[str, Any] = {}
    reports: list[str] = []
    visited: list[str] = []
    started = clock()

    while current is not None:
        if len(visited) >= plan.limits.max_steps:
            return MissionPlanExecutionResult(
                status="interrupted",
                reason="step_limit",
                visited_nodes=visited,
                reports=reports,
                bindings=bindings,
            )
        if (
            plan.limits.max_runtime_seconds is not None
            and clock() - started >= plan.limits.max_runtime_seconds
        ):
            return MissionPlanExecutionResult(
                status="interrupted",
                reason="runtime_limit",
                visited_nodes=visited,
                reports=reports,
                bindings=bindings,
            )

        node = nodes[current]
        visited.append(current)
        next_node = node.next_node

        try:
            if node.act is not None:
                runtime.act(node.act.action, node.act.count)
            elif node.observe is not None:
                bindings[node.observe.bind] = runtime.observe(
                    node.observe.query,
                    node.observe.object_type,
                )
            elif node.report is not None:
                value = (
                    bindings.get(node.report.binding)
                    if node.report.source == "binding"
                    else None
                )
                reports.append(str(runtime.report(node.report.source, value)))
            elif node.branch is not None:
                next_node = (
                    node.when_true
                    if _evaluate_predicate(node.branch.predicate, bindings)
                    else node.when_false
                )
            elif node.select is not None:
                if node.select.source_binding not in bindings:
                    raise SchemaValidationError(
                        "Mission selector references unavailable binding "
                        f"{node.select.source_binding!r}"
                    )
                bindings[node.select.target_binding] = runtime.select(
                    node.select,
                    bindings[node.select.source_binding],
                )
            elif node.mission is not None:
                outcome = runtime.run_mission(node.mission.contract)
                if not isinstance(outcome, MissionPlanMissionOutcome):
                    raise SchemaValidationError(
                        "Mission runtime must return MissionPlanMissionOutcome"
                    )
                if outcome.status != "succeeded":
                    return MissionPlanExecutionResult(
                        status=outcome.status,
                        reason=outcome.reason,
                        visited_nodes=visited,
                        reports=reports,
                        bindings=bindings,
                    )
                if node.mission.target_binding is not None:
                    if outcome.target is None:
                        raise SchemaValidationError(
                            "Successful mission did not return its required target binding"
                        )
                    bindings[node.mission.target_binding] = dict(outcome.target)
            elif node.invoke is not None:
                if node.invoke.target_binding not in bindings:
                    raise SchemaValidationError(
                        "Mission invocation references unavailable binding "
                        f"{node.invoke.target_binding!r}"
                    )
                runtime.invoke(
                    node.invoke.task_type,
                    node.invoke.object_type,
                    bindings[node.invoke.target_binding],
                )
        except MissionPlanClarification as exc:
            return MissionPlanExecutionResult(
                status="needs_clarification",
                reason=str(exc),
                visited_nodes=visited,
                reports=reports,
                bindings=bindings,
                clarification_options=list(exc.options),
            )
        except Exception as exc:  # noqa: BLE001 - typed terminal projection boundary
            return MissionPlanExecutionResult(
                status="failed",
                reason=f"{type(exc).__name__}: {exc}",
                visited_nodes=visited,
                reports=reports,
                bindings=bindings,
            )

        current = next_node

    return MissionPlanExecutionResult(
        status="succeeded",
        reason="plan_complete",
        visited_nodes=visited,
        reports=reports,
        bindings=bindings,
    )
