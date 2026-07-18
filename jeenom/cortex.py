from __future__ import annotations

from dataclasses import asdict
import time
from typing import Any

from .claim_freshness import (
    FRESHNESS_CURRENT,
    FRESHNESS_UNVERIFIABLE,
    OBSERVATION_KIND,
    next_freshness,
)
from .command_registry import DIRECT_ACTION_SKILLS, evidence_needs_for_step
from .schemas import (
    ActionOutcome,
    ClaimRecord,
    EvidenceAcquisitionPlan,
    EvidenceFrame,
    ExecutionContract,
    MissionOutcome,
    MissionTerminationPolicy,
    ReadinessReport,
    TraceEvent,
)


# A claim is actionable on the hot path while it is either observed now
# (``current``) or believed-but-unconfirmable (``unverifiable``, e.g. out of
# view). Once it goes ``stale`` (world changed) or ``unknown`` (decayed past
# belief) it is treated as absent.
_USABLE_FRESHNESS = frozenset({FRESHNESS_CURRENT, FRESHNESS_UNVERIFIABLE})


class Cortex:
    def __init__(self, memory, compiler, plan_cache=None, *, clock=None):
        self.memory = memory
        self.compiler = compiler
        self.plan_cache = plan_cache
        self._clock = clock or time.monotonic
        self.termination_policy: MissionTerminationPolicy | None = None
        self.trace: list[TraceEvent] = []
        self.task_request = None
        self.procedure = None
        self.resolved_task_params = {}
        self.last_world_sample = None
        self.execution_state = {
            "step_index": 0,
            "task_complete": False,
            "current_skill": None,
            "last_report": None,
            "knowledge_override_active": False,
        }

    # ── Claim accessors ────────────────────────────────────────────────────────

    @property
    def _claims(self) -> dict[str, ClaimRecord]:
        """The single mission-scoped claim store, owned by OperationalMemory.

        Read through a property (not a captured reference) so a fresh Cortex over
        the same memory sees retained belief, and a typed reset that reassigns
        ``memory.claims`` is reflected here. The RepresentationStore shares this
        same dict.
        """
        return self.memory.claims

    @staticmethod
    def _is_usable(claim: ClaimRecord | None) -> bool:
        """A claim contributes to the hot path only while its freshness is usable."""
        return claim is not None and claim.freshness in _USABLE_FRESHNESS

    @property
    def claims(self) -> dict[str, Any]:
        """Raw-value view of the internal claim store (backward-compatible dict).

        Only usable (current/unverifiable) claims are exposed; a belief that has
        gone stale or decayed to unknown reads as absent.
        """
        return {k: v.value for k, v in self._claims.items() if self._is_usable(v)}

    def get_claim(self, key: str) -> Any:
        """Return the raw value of claim `key`, or None if absent or not usable."""
        claim = self._claims.get(key)
        return claim.value if self._is_usable(claim) else None

    def set_claim(
        self,
        key: str,
        value: Any,
        source: str = "sense",
        freshness: str = FRESHNESS_CURRENT,
        last_observed_tick: int | None = None,
    ) -> None:
        """Store a raw value as an observation ClaimRecord carrying a freshness state.

        Hot-path sensory facts are authored as ``kind="observation"`` claims in the
        shared mission store. Only these decay (see ``update_from_evidence``);
        durable claims sharing the store are left untouched.
        """
        self._claims[key] = ClaimRecord(
            claim_id=f"observation:{key}",
            key=key,
            value=value,
            kind="observation",
            status="observed",
            scope="grounding",
            authority="sense",
            source=source,
            freshness=freshness,
            last_observed_tick=last_observed_tick,
            # Bind the observation to the grounding frame that produced it so a
            # later task targeting a different object cannot read this as belief.
            provenance={"target_context": list(self._grounding_context())},
        )

    def _grounding_context(self) -> tuple[Any, Any, Any, Any]:
        """Opaque mission identity used to prevent cross-task belief leakage."""
        return (
            getattr(self.task_request, "task_type", None),
            self.resolved_task_params.get("color"),
            self.resolved_task_params.get("object_type"),
            self.resolved_task_params.get("target_ref"),
        )

    def _stale_grounding_on_context_change(self) -> None:
        """Invalidate grounding observations bound to a different target context.

        A new task targeting a different object is a grounding-frame change: prior
        target-bound observations (e.g. ``target_location``) are stale, not retained
        belief. Durable claims (operator assertions, facts, procedures) carry no
        ``target_context`` and are left untouched — they persist until typed reset.
        Same-target re-admission ("repeat the last task") leaves belief in place.
        """
        new_ctx = list(self._grounding_context())
        for claim in self._claims.values():
            recorded = claim.provenance.get("target_context")
            if recorded is None:
                continue
            if list(recorded) != new_ctx:
                claim.freshness = "stale"
                claim.status = "invalidated"

    def has_claim(self, key: str) -> bool:
        """Return True if claim `key` is present, usable, and its value is truthy."""
        claim = self._claims.get(key)
        return self._is_usable(claim) and bool(claim.value)

    @staticmethod
    def _mission_belief_key(key: str) -> str:
        return f"mission_belief:{key}"

    def _retained_claim_names(self) -> set[str]:
        """Claims whose latest supported value is mission state, not live sight.

        Procedure semantics declare the names; Cortex treats their values as
        opaque. A MiniGrid coordinate, an AI2-THOR object handle, and a PyBullet
        grasp relation therefore use the same retention mechanism without teaching
        the kernel how any substrate represents its state space.
        """
        return set(getattr(self.procedure, "retained_claims", []) or [])

    def _retain_mission_belief(
        self,
        key: str,
        value: Any,
        *,
        source: str,
        observed_tick: int | None,
    ) -> None:
        belief_key = self._mission_belief_key(key)
        self._claims[belief_key] = ClaimRecord(
            claim_id=belief_key,
            key=belief_key,
            value=value,
            kind="belief",
            status="inferred",
            scope="execution",
            authority="system",
            source="cortex",
            freshness=FRESHNESS_CURRENT,
            last_observed_tick=observed_tick,
            provenance={
                "supporting_claim": key,
                "supporting_source": source,
                "target_context": list(self._grounding_context()),
                "target_ref": self.resolved_task_params.get("target_ref"),
                "retention": "mission",
            },
        )

    def get_mission_belief(self, key: str) -> Any:
        belief = self._claims.get(self._mission_belief_key(key))
        return belief.value if self._is_usable(belief) else None

    def _execution_claim(self, key: str) -> Any:
        observed = self.get_claim(key)
        if observed is not None:
            return observed
        return self.get_mission_belief(key)

    # ── Task lifecycle ─────────────────────────────────────────────────────────

    def onboard_task(self, task_request, procedure):
        self.task_request = task_request
        self.procedure = procedure
        self.resolved_task_params = self.memory.resolve_target_params(task_request.params)
        self._stale_grounding_on_context_change()
        self.memory.reset_episode(clear_reference_context=False)
        self.execution_state.update(
            {
                "step_index": 0,
                "task_complete": False,
                "task_failed": False,
                "failure_reason": None,
                "current_skill": None,
                "last_report": None,
                "conditional_last_pose": None,
                "conditional_action_pending": False,
                "mission_evidence_seen": False,
                "mission_started_at": self._clock(),
                "terminal_outcome": None,
                "knowledge_override_active": False,
                "evidence_recovery": None,
                "evidence_recovery_signature": None,
                "evidence_recovery_attempts": 0,
            }
        )
        raw_policy = self.resolved_task_params.get("termination_policy")
        self.termination_policy = (
            MissionTerminationPolicy.from_dict(raw_policy)
            if raw_policy is not None
            else None
        )

        color_override = (
            task_request.params.get("color") is not None
            and self.resolved_task_params.get("color") != task_request.params.get("color")
        )
        type_override = (
            task_request.params.get("object_type") is not None
            and self.resolved_task_params.get("object_type") != task_request.params.get("object_type")
        )
        self.execution_state["knowledge_override_active"] = color_override or type_override

        readiness = ReadinessReport(
            status="executable",
            task_type=procedure.task_type,
            recipe_steps=list(procedure.steps),
        )
        self.record_trace(
            "task_onboarded",
            {
                "task_request": asdict(task_request),
                "resolved_task_params": dict(self.resolved_task_params),
                "procedure": list(procedure.steps),
                "readiness": asdict(readiness),
            },
        )
        return readiness

    def make_evidence_frame(self):
        self._advance_completed_steps()
        if self.execution_state.get("task_failed"):
            return EvidenceFrame(
                needs=[],
                context=dict(self.resolved_task_params),
                active_step=self._current_step_name(),
                step_index=self.execution_state["step_index"],
            )
        active_step = self._current_step_name()

        if active_step is None:
            return EvidenceFrame(
                needs=[],
                context=dict(self.resolved_task_params),
                step_index=self.execution_state["step_index"],
            )
        needs = evidence_needs_for_step(active_step)
        if active_step == "act_until_evidence" and self.termination_policy is not None:
            needs = ["agent_pose"]
            if self.termination_policy.success_conditions:
                needs.insert(0, "object_location")

        frame = EvidenceFrame(
            needs=needs,
            context=dict(self.resolved_task_params),
            active_step=active_step,
            step_index=self.execution_state["step_index"],
        )
        self.record_trace(
            "evidence_frame_created",
            {"evidence_needs": list(needs), "context": dict(frame.context)},
            step_name=active_step,
        )
        return frame

    def update_from_evidence(self, evidence, world_sample=None):
        active_step = self._current_step_name()

        # step_count is the decay clock. Belief now lives in the mission-scoped
        # memory.claims store (not rebuilt per task) and is cleared only by a typed
        # reset, so decay spans a mission across run_episode calls. The former
        # mission-clock and intra-task-decay debt is closed by claim unification.
        tick = getattr(world_sample, "step_count", None) if world_sample is not None else None
        observed_keys = set(evidence.claims.keys())

        if tick is not None:
            for key, claim in self._claims.items():
                if key in observed_keys:
                    continue  # re-observed this tick; refreshed below
                # Safety property of the unified store: only observations age.
                # Durable claims (operator assertions, facts, procedures) share
                # this dict and must NOT decay because the agent looked away.
                if claim.kind != OBSERVATION_KIND:
                    continue
                last_tick = claim.last_observed_tick
                steps_unseen = max(0, tick - last_tick) if last_tick is not None else 0
                # TECH-DEBT(uniform-decay): every carried observation ages at the
                # single UNVERIFIABLE_DECAY_STEPS rate; per-kind rates (ttl_for_kind)
                # stay dormant until a substrate with a changing world (AI2-THOR) can
                # falsify them. MiniGrid cannot.
                claim.freshness = next_freshness(
                    claim.freshness,
                    kind=OBSERVATION_KIND,
                    in_view=False,
                    steps_unseen=steps_unseen,
                )

        for k, v in evidence.claims.items():
            self.set_claim(k, v, source=evidence.source, last_observed_tick=tick)
            if k in self._retained_claim_names() and v is not None:
                self._retain_mission_belief(
                    k,
                    v,
                    source=evidence.source,
                    observed_tick=tick,
                )
        if world_sample is not None:
            self.last_world_sample = world_sample
        self.record_trace(
            "evidence_update",
            {"claims": evidence.claims},
            step_name=self._current_step_name(),
        )
        if active_step == "act_until_evidence":
            self.execution_state["mission_evidence_seen"] = True
        if not self.execution_state.get("task_failed"):
            self._advance_completed_steps()
        if (
            active_step == "act_until_evidence"
            and not self.execution_state.get("task_complete")
            and not self.execution_state.get("task_failed")
        ):
            self._evaluate_runtime_limit()

    def choose_execution_contract(self):
        self._advance_completed_steps()
        if self._current_step_name() == "act_until_evidence":
            self._evaluate_runtime_limit()
        if self.execution_state.get("task_failed"):
            return None
        active_step = self._current_step_name()
        if active_step is None:
            self.execution_state["task_complete"] = True
            return None

        if active_step == "done" and self.execution_state.get("knowledge_override_active"):
            self.execution_state["task_complete"] = True
            self.record_trace(
                "done_skipped_for_knowledge_override",
                {
                    "resolved_task_params": dict(self.resolved_task_params),
                    "reason": "MiniGrid mission reward disagrees with durable knowledge target.",
                },
                step_name=active_step,
            )
            return None

        params = dict(self.resolved_task_params)
        target_location = self._execution_claim("target_location")
        params["target_location"] = target_location

        recovery = self.execution_state.get("evidence_recovery")
        if isinstance(recovery, dict) and recovery.get("actions"):
            actions = list(recovery["actions"])
            action_name = str(actions.pop(0))
            recovery["actions"] = actions
            self.execution_state["evidence_recovery"] = recovery if actions else None
            self.execution_state["evidence_recovery_attempts"] = int(
                self.execution_state.get("evidence_recovery_attempts") or 0
            ) + 1
            contract = ExecutionContract(
                skill=action_name,
                params=params,
                stop_conditions=["evidence_acquired", "recovery_budget_exhausted"],
                source="cortex:evidence_recovery",
            )
            self.execution_state["current_skill"] = action_name
            self.record_trace(
                "evidence_recovery_action_issued",
                {
                    "claim": recovery.get("claim"),
                    "action": action_name,
                    "attempt": self.execution_state["evidence_recovery_attempts"],
                    "max_attempts": recovery.get("max_attempts"),
                },
                step_name=active_step,
            )
            return contract

        if active_step == "locate_object":
            skill = "turn_right"
        elif active_step in {"navigate_to_object", "verify_adjacent"}:
            skill = "navigate_to_object" if target_location is not None else "turn_right"
        elif active_step == "act_until_evidence":
            skill = str(self.resolved_task_params.get("action_name") or "")
            if skill not in DIRECT_ACTION_SKILLS or skill in {"done"}:
                self.execution_state["task_failed"] = True
                self.execution_state["failure_reason"] = "invalid_conditional_action"
                self.record_trace(
                    "conditional_mission_failed",
                    {"reason": "invalid_conditional_action", "action_name": skill},
                    step_name=active_step,
                )
                return None
        elif active_step == "done":
            skill = "done"
        else:
            skill = "abort"

        stop_conditions = ["adjacent_to_target", "task_complete"]
        if active_step == "act_until_evidence":
            if self.termination_policy is not None:
                stop_conditions = [
                    f"{condition.claim} == {condition.equals!r}"
                    for condition in self.termination_policy.success_conditions
                ] + [
                    f"action_outcome == {kind}"
                    for kind in self.termination_policy.success_action_outcomes
                ]
            else:
                stop_conditions = [
                    str(self.resolved_task_params.get("stop_claim") or "target_visible")
                ]
        contract = ExecutionContract(
            skill=skill,
            params=params,
            stop_conditions=stop_conditions,
            termination_policy=(
                self.termination_policy if active_step == "act_until_evidence" else None
            ),
            source="cortex",
        )
        self.execution_state["current_skill"] = skill
        self.record_trace(
            "execution_contract_issued",
            asdict(contract),
            step_name=active_step,
        )
        return contract

    def update_from_report(self, report):
        self.execution_state["last_report"] = asdict(report)
        if report.evidence_plan is not None and not self.execution_state.get("task_failed"):
            self._queue_evidence_recovery(report.evidence_plan)
        elif report.status == "failed" and self._current_step_name() != "act_until_evidence":
            self.execution_state["task_failed"] = True
            self.execution_state["failure_reason"] = report.reason or "execution_failed"
        if self._current_step_name() == "act_until_evidence":
            action_outcome = report.action_outcome
            if action_outcome is not None:
                self._apply_action_outcome(action_outcome)
            elif report.status == "failed":
                self._set_terminal_outcome(
                    status="failed",
                    reason="controller_failure",
                    action_outcome=ActionOutcome(
                        action_name=str(
                            self.resolved_task_params.get("action_name") or "unknown"
                        ),
                        kind="controller_failure",
                        detail=report.reason or "execution_failed",
                    ),
                )
        if self.execution_state["current_skill"] == "done" and report.status == "succeeded":
            self.execution_state["task_complete"] = True

        self.record_trace(
            "execution_report",
            asdict(report),
            step_name=self._current_step_name(),
        )

    def _queue_evidence_recovery(self, plan: EvidenceAcquisitionPlan) -> None:
        signature = (
            plan.claim,
            tuple((step.action, step.count) for step in plan.actions),
            plan.reason,
            plan.source,
        )
        previous = self.execution_state.get("evidence_recovery_signature")
        if previous != signature:
            self.execution_state["evidence_recovery_signature"] = signature
            self.execution_state["evidence_recovery_attempts"] = 0

        attempts = int(self.execution_state.get("evidence_recovery_attempts") or 0)
        if attempts >= plan.max_attempts:
            self._set_terminal_outcome(
                status="failed",
                reason="evidence_unavailable",
                condition=f"{plan.claim} unresolved after {attempts} recovery actions",
            )
            return

        actions: list[str] = []
        remaining = plan.max_attempts - attempts
        for step in plan.actions:
            actions.extend([step.action] * min(step.count, remaining - len(actions)))
            if len(actions) >= remaining:
                break
        self.execution_state["evidence_recovery"] = {
            "claim": plan.claim,
            "actions": actions,
            "max_attempts": plan.max_attempts,
            "reason": plan.reason,
            "source": plan.source,
        }
        self.record_trace(
            "evidence_recovery_planned",
            asdict(plan),
            step_name=self._current_step_name(),
        )

    def cancel_mission(self) -> None:
        """Record an operator cancellation as a typed terminal interruption."""
        if self._current_step_name() == "act_until_evidence":
            self._set_terminal_outcome(
                status="interrupted",
                reason="operator_cancelled",
            )

    def _fresh_claim_matches(self, predicate) -> bool:
        claim = self._claims.get(predicate.claim)
        return (
            claim is not None
            and claim.freshness == FRESHNESS_CURRENT
            and claim.value == predicate.equals
        )

    def _set_terminal_outcome(
        self,
        *,
        status: str,
        reason: str,
        condition: str | None = None,
        action_outcome: ActionOutcome | None = None,
    ) -> None:
        if self.execution_state.get("terminal_outcome") is not None:
            return
        outcome = MissionOutcome(
            status=status,
            reason=reason,
            condition=condition,
            action_outcome=action_outcome,
        )
        self.execution_state["terminal_outcome"] = asdict(outcome)
        self.execution_state["task_complete"] = status == "succeeded"
        self.execution_state["task_failed"] = status != "succeeded"
        self.execution_state["failure_reason"] = (
            None if status == "succeeded" else reason
        )
        self.record_trace(
            "conditional_mission_terminated",
            asdict(outcome),
            step_name=self._current_step_name(),
        )

    def _evaluate_runtime_limit(self) -> None:
        policy = self.termination_policy
        if policy is None or self.execution_state.get("terminal_outcome") is not None:
            return
        limit = policy.limits.max_runtime_seconds
        if limit is None:
            return
        started = float(self.execution_state.get("mission_started_at") or self._clock())
        if self._clock() - started >= limit:
            self._set_terminal_outcome(
                status="interrupted",
                reason="runtime_limit",
                condition=f"runtime_seconds >= {limit}",
            )

    def _apply_action_outcome(self, outcome: ActionOutcome) -> None:
        policy = self.termination_policy
        if policy is None:
            return
        if outcome.kind in policy.success_action_outcomes:
            self._set_terminal_outcome(
                status="succeeded",
                reason=outcome.kind,
                condition=f"action_outcome == {outcome.kind}",
                action_outcome=outcome,
            )
            return
        if outcome.kind not in policy.interrupt_action_outcomes:
            return
        failed_kinds = {"controller_failure", "effect_not_observed"}
        self._set_terminal_outcome(
            status="failed" if outcome.kind in failed_kinds else "interrupted",
            reason=outcome.kind,
            condition=f"action_outcome == {outcome.kind}",
            action_outcome=outcome,
        )

    def finalize(self):
        final_state = {
            "task_request": asdict(self.task_request) if self.task_request else None,
            "resolved_task_params": dict(self.resolved_task_params),
            "execution_state": dict(self.execution_state),
            "last_world_sample": self.last_world_sample.summary() if self.last_world_sample else None,
        }
        trace_payload = [asdict(event) for event in self.trace]
        updates = self.compiler.compile_memory_updates(
            final_state=final_state,
            final_claims=dict(self.claims),
            trace=trace_payload,
            memory=self.memory,
        )
        self.memory.apply_memory_updates(updates)
        self.record_trace(
            "memory_updates_applied",
            {"updates": [asdict(update) for update in updates]},
        )
        return updates

    def record_trace(self, event: str, payload: dict, step_name: str | None = None) -> None:
        self.trace.append(
            TraceEvent(
                event=event,
                payload=payload,
                loop_index=len(self.trace),
                step_name=step_name,
            )
        )

    def _advance_completed_steps(self):
        if self.execution_state.get("task_failed"):
            return
        while True:
            active_step = self._current_step_name()
            if active_step is None:
                self.execution_state["task_complete"] = True
                return
            if not self._step_complete(active_step):
                return
            self.execution_state["step_index"] += 1

    def _current_step_name(self):
        if self.procedure is None:
            return None
        idx = self.execution_state["step_index"]
        if idx >= len(self.procedure.steps):
            return None
        return self.procedure.steps[idx]

    def _step_complete(self, step_name):
        if step_name == "act_until_evidence":
            if self.termination_policy is not None:
                if not self.execution_state.get("mission_evidence_seen"):
                    return False
                for predicate in self.termination_policy.success_conditions:
                    if not self._fresh_claim_matches(predicate):
                        continue
                    condition = f"{predicate.claim} == {predicate.equals!r}"
                    self.record_trace(
                        "conditional_stop_condition_satisfied",
                        predicate.as_dict(),
                        step_name=step_name,
                    )
                    self._set_terminal_outcome(
                        status="succeeded",
                        reason="success_condition",
                        condition=condition,
                    )
                    return True
                return False
            stop_claim = str(
                self.resolved_task_params.get("stop_claim") or "target_visible"
            )
            stop_value = self.resolved_task_params.get("stop_value", True)
            condition_met = self.get_claim(stop_claim) == stop_value
            if condition_met:
                self.record_trace(
                    "conditional_stop_condition_satisfied",
                    {"claim": stop_claim, "value": stop_value},
                    step_name=step_name,
                )
            return condition_met
        if step_name == "locate_object":
            return self.has_claim("target_location")
        if step_name in {"navigate_to_object", "verify_adjacent"}:
            return self.has_claim("adjacency_to_target")
        if step_name == "done":
            return bool(self.execution_state.get("task_complete"))
        return False
