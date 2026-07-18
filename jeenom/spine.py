from __future__ import annotations

from collections import deque

from .command_registry import DIRECT_ACTION_SKILLS, canonical_primitives_for_skill
from .plan_cache import skill_key
from .primitive_library import ACTION_PRIMITIVES
from .schemas import (
    ActionOutcome,
    EvidenceAcquisitionPlan,
    ExecutionContext,
    ExecutionReport,
    MotorStep,
    PrimitiveCall,
    SkillPlanTemplate,
)
from .sense import _TRAVERSE_TO_ADJACENT


DIR_TO_VEC = {
    0: (1, 0),
    1: (0, 1),
    2: (-1, 0),
    3: (0, -1),
}
VEC_TO_DIR = {value: key for key, value in DIR_TO_VEC.items()}


class MiniGridSpine:
    def __init__(self, memory, adapter, compiler, plan_cache=None, step_budget=None):
        self.memory = memory
        self.adapter = adapter
        self.compiler = compiler
        self.plan_cache = plan_cache
        self.active_skill = None
        # Phase 13A: operator-steered cap on cumulative env actions for the task.
        # Enforced in the stepping loop (execute_plan), not at the authorization gate.
        self.step_budget = step_budget
        self._steps_taken = 0

    def tick(
        self,
        execution_contract,
        percepts,
        loop_index: int = 0,
        allow_llm_compile: bool = True,
    ):
        self.active_skill = execution_contract.skill
        template, cache_meta = self._resolve_template(
            execution_contract=execution_contract,
            percepts=percepts,
            loop_index=loop_index,
            allow_llm_compile=allow_llm_compile,
        )
        plan = self.instantiate_template(template, execution_contract)
        report = self.execute_plan(execution_contract, plan, percepts)

        if self.plan_cache is not None and self.plan_cache.enabled:
            cache_key = cache_meta["cache_key"]
            if report.status == "failed":
                invalidated = self.plan_cache.record_failure(
                    cache_key,
                    immediate=report.reason in {
                        "no_path_found",
                        f"unknown_action_primitive:{report.progress.get('contract')}",
                    }
                    or (report.reason or "").startswith("unknown_action_primitive:"),
                )
                cache_meta["invalidated"] = invalidated
            else:
                self.plan_cache.clear_failures(cache_key)
                cache_meta["invalidated"] = False

        context = ExecutionContext(
            active_skill=execution_contract.skill,
            params=dict(execution_contract.params),
        )
        return report, context, plan, cache_meta

    def _resolve_template(
        self,
        execution_contract,
        percepts,
        loop_index: int,
        allow_llm_compile: bool = True,
    ):
        cache_key = skill_key(execution_contract)
        if self.plan_cache is not None:
            entry = self.plan_cache.lookup(cache_key)
            if entry is not None:
                try:
                    self._validate_template(execution_contract, entry.template)
                except RuntimeError:
                    self.plan_cache.invalidate(cache_key)
                else:
                    return entry.template, {
                        "cache": "hit",
                        "source": "cache",
                        "compiler_source": entry.source,
                        "cache_key": cache_key,
                        "compiler_backend": entry.compiler_backend,
                        "runtime_compiler_call": False,
                    }

        compile_backend = self.compiler
        if not allow_llm_compile and getattr(self.compiler, "name", None) == "llm_compiler":
            compile_backend = getattr(self.compiler, "fallback", self.compiler)
            self.compiler.log(
                "Human render cache miss for skill plan; using local fallback instead of llm_compiler."
            )

        template = compile_backend.compile_skill_plan(
            execution_contract=execution_contract,
            percepts=percepts,
            available_action_primitives=ACTION_PRIMITIVES,
            memory=self.memory,
        )
        template = self._coerce_template_for_contract(execution_contract, template)
        self._validate_template(execution_contract, template)

        cache_status = "disabled"
        if self.plan_cache is not None and self.plan_cache.enabled:
            self.plan_cache.store(
                key=cache_key,
                template_type="skill",
                template=template,
                created_at_loop=loop_index,
            )
            cache_status = "miss"

        return template, {
            "cache": cache_status,
            "source": template.source,
            "compiler_source": template.source,
            "cache_key": cache_key,
            "compiler_backend": template.compiler_backend,
            "runtime_compiler_call": True,
        }

    def instantiate_template(self, template: SkillPlanTemplate, execution_contract):
        plan: list[PrimitiveCall] = []
        for primitive in template.primitives:
            if primitive == "plan_grid_path":
                plan.append(
                    PrimitiveCall(
                        name=primitive,
                        params={
                            "color": execution_contract.params.get("color"),
                            "object_type": execution_contract.params.get("object_type"),
                            "target_location": execution_contract.params.get("target_location"),
                        },
                    )
                )
            else:
                plan.append(PrimitiveCall(name=primitive))
        return plan

    def execute_plan(self, execution_contract, plan, percepts):
        runtime = {"planned_action_names": [], "path": []}

        if self._budget_exhausted():
            return self._budget_exhausted_report(execution_contract)

        for step in plan:
            if step.name not in ACTION_PRIMITIVES:
                return ExecutionReport(
                    status="failed",
                    reason=f"unknown_action_primitive:{step.name}",
                    progress={"contract": execution_contract.skill},
                )

            if step.name == "plan_grid_path":
                runtime = self._plan_grid_path(step.params, percepts)
                if not runtime["planned_action_names"]:
                    if runtime["path"]:
                        return ExecutionReport(
                            status="succeeded",
                            progress={
                                "contract": execution_contract.skill,
                                "path": runtime["path"],
                                "executed_action": None,
                                "already_at_navigation_goal": True,
                            },
                            source="spine",
                        )
                    return ExecutionReport(
                        status="failed",
                        reason="no_path_found",
                        progress={"contract": execution_contract.skill, "path": runtime["path"]},
                        evidence_plan=EvidenceAcquisitionPlan(
                            claim="reachability",
                            actions=(MotorStep(action="turn_right", count=1),),
                            max_attempts=4,
                            reason=(
                                "No route is supported by the currently observed topology."
                            ),
                            source="minigrid_spine",
                        ),
                    )
                continue

            if step.name == "execute_next_path_action":
                action_name = runtime["planned_action_names"][0]
                return self._execute_env_action(action_name, execution_contract, runtime)

            return self._execute_env_action(step.name, execution_contract, runtime)

        return ExecutionReport(status="failed", reason="empty_skill_plan")

    def _validate_template(self, execution_contract, template: SkillPlanTemplate) -> None:
        for primitive in template.primitives:
            if primitive not in ACTION_PRIMITIVES:
                raise RuntimeError(f"Unknown action primitive at runtime: {primitive}")
        skill = execution_contract.skill
        canonical = canonical_primitives_for_skill(skill)
        if canonical is not None and template.primitives != canonical:
            raise RuntimeError(
                f"{skill} skill templates must be exactly {canonical}"
            )

    def _coerce_template_for_contract(self, execution_contract, template: SkillPlanTemplate) -> SkillPlanTemplate:
        skill = execution_contract.skill
        canonical = canonical_primitives_for_skill(skill)
        if canonical is None or template.primitives == canonical:
            return template
        if skill in DIRECT_ACTION_SKILLS and skill != "done":
            self.compiler.log(f"corrected invalid direct action skill template: {skill}")
        else:
            self.compiler.log(f"corrected invalid {skill} skill template")
        from .command_registry import MOTOR_COMMANDS
        cmd = MOTOR_COMMANDS.get(skill)
        required_inputs = list(cmd.required_claims) if cmd else []
        return SkillPlanTemplate(
            primitives=canonical,
            required_inputs=required_inputs,
            produces=["execution_report", "execution_context"],
            source=template.source,
            compiler_backend=template.compiler_backend,
            validated=True,
            rationale=f"Corrected invalid {skill} template to canonical registry definition.",
        )

    def _budget_exhausted(self) -> bool:
        return self.step_budget is not None and self._steps_taken >= self.step_budget

    def _budget_exhausted_report(self, execution_contract) -> ExecutionReport:
        return ExecutionReport(
            status="failed",
            reason="budget_exhausted",
            progress={
                "contract": execution_contract.skill,
                "steps_taken": self._steps_taken,
                "step_budget": self.step_budget,
            },
            action_outcome=ActionOutcome(
                action_name=str(execution_contract.skill or "unknown"),
                kind="budget_exhausted",
                detail="steering step budget exhausted before actuation",
            ),
        )

    def _execute_env_action(self, action_name, execution_contract, runtime):
        action_spec = ACTION_PRIMITIVES.get(action_name)
        if action_spec is None or action_spec.runtime_kind != "env_action":
            return ExecutionReport(
                status="failed",
                reason=f"unknown_action_primitive:{action_name}",
                progress={"contract": execution_contract.skill},
            )

        # Steering budget: refuse to spend an env action once the cap is reached.
        if self._budget_exhausted():
            return self._budget_exhausted_report(execution_contract)

        try:
            preflight = self.adapter.preflight_action(action_name)
            if not preflight.allowed:
                outcome = ActionOutcome(
                    action_name=action_name,
                    kind=str(preflight.reason),
                    preflight=True,
                    detail=preflight.detail,
                )
                return ExecutionReport(
                    status="failed",
                    reason=outcome.kind,
                    progress={
                        "contract": execution_contract.skill,
                        "executed_action": None,
                        "path": runtime.get("path"),
                    },
                    source="spine",
                    action_outcome=outcome,
                )
            before = self.adapter.capture_action_state(action_name)
            observation, reward, terminated, truncated, info = self.adapter.act(
                int(action_spec.runtime_value)
            )
            outcome = self.adapter.normalize_action_outcome(
                action_name,
                before,
                terminated=terminated,
                truncated=truncated,
            )
        except Exception as exc:  # normalize substrate/controller faults at the boundary
            outcome = ActionOutcome(
                action_name=action_name,
                kind="controller_failure",
                detail=str(exc),
            )
            return ExecutionReport(
                status="failed",
                reason="controller_failure",
                progress={
                    "contract": execution_contract.skill,
                    "executed_action": None,
                    "path": runtime.get("path"),
                },
                source="spine",
                action_outcome=outcome,
            )
        self._steps_taken += 1
        done = terminated or truncated

        if execution_contract.skill == "done":
            if done and reward > 0:
                status = "succeeded"
            elif done:
                status = "failed"
            else:
                status = "running"
        elif outcome.kind != "executed":
            status = "failed"
        else:
            status = "running"

        return ExecutionReport(
            status=status,
            reason=outcome.kind if status == "failed" else None,
            progress={
                "reward": reward,
                "terminated": terminated,
                "truncated": truncated,
                "info": info,
                "executed_action": action_name,
                "path": runtime.get("path"),
                "step_count": observation.step_count,
            },
            source="spine",
            action_outcome=outcome,
        )

    def _plan_grid_path(self, params, percepts):
        agent_pose = percepts.cues.get("agent_pose")
        target_location = params.get("target_location") or percepts.cues.get("target_location")
        target_object = percepts.cues.get("target_object") or {}
        passable_positions = set(percepts.cues.get("passable_positions") or set())
        grid_size = percepts.cues.get("grid_size")

        if not agent_pose or target_location is None or grid_size is None:
            return {"planned_action_names": [], "path": []}

        start = (agent_pose["x"], agent_pose["y"])
        target_type = params.get("object_type") or target_object.get("type")
        goal_positions = self._navigation_goals(
            target_location=target_location,
            target_type=target_type,
            passable_positions=passable_positions,
            grid_size=grid_size,
        )
        path = self._bfs_path(start, goal_positions, passable_positions)
        if not path:
            return {"planned_action_names": [], "path": []}

        return {
            "planned_action_names": self._path_to_actions(path, agent_pose["dir"]),
            "path": path,
        }

    def _navigation_goals(self, target_location, target_type, passable_positions, grid_size):
        width, height = grid_size
        if target_type in _TRAVERSE_TO_ADJACENT:
            neighbors = []
            tx, ty = target_location
            for dx, dy in DIR_TO_VEC.values():
                nx, ny = tx + dx, ty + dy
                if not (0 <= nx < width and 0 <= ny < height):
                    continue
                if (nx, ny) in passable_positions:
                    neighbors.append((nx, ny))
            return neighbors
        return [tuple(target_location)]

    def _bfs_path(self, start, goals, passable_positions):
        goal_set = set(goals)
        if not goal_set:
            return []
        if start in goal_set:
            return [start]

        frontier = deque([start])
        parents = {start: None}

        while frontier:
            current = frontier.popleft()
            if current in goal_set:
                return self._reconstruct_path(current, parents)

            cx, cy = current
            for dx, dy in DIR_TO_VEC.values():
                nxt = (cx + dx, cy + dy)
                if nxt in parents or nxt not in passable_positions:
                    continue
                parents[nxt] = current
                frontier.append(nxt)

        return []

    def _reconstruct_path(self, goal, parents):
        path = [goal]
        current = goal
        while parents[current] is not None:
            current = parents[current]
            path.append(current)
        path.reverse()
        return path

    def _path_to_actions(self, path, direction):
        action_names = []
        current_dir = direction
        current_pos = path[0]

        for next_pos in path[1:]:
            move = (next_pos[0] - current_pos[0], next_pos[1] - current_pos[1])
            desired_dir = VEC_TO_DIR[move]
            action_names.extend(self._turn_actions(current_dir, desired_dir))
            current_dir = desired_dir
            action_names.append("move_forward")
            current_pos = next_pos

        return action_names

    def _turn_actions(self, current_dir, desired_dir):
        diff = (desired_dir - current_dir) % 4
        if diff == 0:
            return []
        if diff == 1:
            return ["turn_right"]
        if diff == 2:
            return ["turn_right", "turn_right"]
        return ["turn_left"]
