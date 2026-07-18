"""Live semantic, architecture, dispatch, and behavior qualification gate.

Every accepted model output is sent through the production orchestrator in an
isolated substrate session. Selection errors, architecture violations, rejected
model outputs, wrong dispatch, and wrong observed actions all fail this command.
The artifact remains append-only so stochastic model quality is still measurable.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from harness import emit_result
from selection_fidelity import (
    aggregate_selection_results,
    load_selection_cases,
    score_architecture_contract,
    score_behavior_contract,
    score_selection,
)
from understanding_fidelity import replay_passing_episode, score_understanding_episode


ARCHITECTURE_LABEL = "single-result typed MissionPlan with composable MissionContract nodes"
CALL_CAP = 40
BASELINE_PATH = Path(__file__).with_name("baselines") / "selection_fidelity.json"
HISTORY_PATH = Path(__file__).with_name("baselines") / "selection_fidelity_history.jsonl"


def history_record(artifact: dict[str, Any]) -> dict[str, Any]:
    """Compact, comparable one-line summary of a measured run.

    The lane's number swings with model nondeterminism (a 53.8% -> 38.5% run-to-run
    swing was observed at n=13), so a single overwrite-in-place artifact is not
    comparable across runs. This is the append-only record: it names the model and
    the error rate so trend, not a single sample, is what graduates the lane to a gate.
    """
    return {
        "generated_at": artifact.get("generated_at"),
        "model": artifact.get("model"),
        "architecture": artifact.get("architecture"),
        "total_calls": artifact.get("total_calls"),
        "tool_call_error_rate": artifact.get("tool_call_error_rate"),
        "retry_count": artifact.get("retry_count"),
        "retry_rate": artifact.get("retry_rate"),
        "schema_rejection_count": artifact.get("schema_rejection_count"),
        "transport_attempt_count": artifact.get("transport_attempt_count"),
        "error_decomposition": artifact.get("error_decomposition"),
        "architecture_violation_total": artifact.get("architecture_violation_total"),
        "behavior_error_total": artifact.get("behavior_error_total"),
        "conformance_error_total": artifact.get("conformance_error_total"),
        "source_episode_id": (artifact.get("source_episode") or {}).get("episode_id"),
    }


def _fallback_info(compiler: Any, prior_calls: int) -> tuple[bool, str | None]:
    calls = getattr(compiler, "call_history", [])[prior_calls:]
    compile_calls = [
        call for call in calls if call.get("method_name") == "compile_operator_intent"
    ]
    if not compile_calls:
        return True, "compiler emitted no compile_operator_intent provenance record"
    fallback = next((call for call in compile_calls if call.get("used_fallback")), None)
    return (
        fallback is not None,
        str(fallback.get("reason")) if fallback is not None else None,
    )


def _transport_failed(reason: str | None) -> bool:
    text = (reason or "").lower()
    return any(
        marker in text
        for marker in (
            "network error",
            "transport error",
            "http error",
            "api key",
            "timed out",
        )
    )


def _observe_behavior(
    intent: Any,
    utterance: str,
    contract: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a live-compiled intent through production dispatch in isolation."""
    from jeenom.llm_compiler import SmokeTestCompiler
    from jeenom.minigrid_adapter import MiniGridAdapter
    from jeenom.operator_station import OperatorStationSession
    from jeenom.run_demo import build_env
    from jeenom.schemas import MissionContractRequest, MissionPlanRequest

    setup = (contract or {}).get("episode_setup") or {}
    env_id = str(setup.get("env_id") or "MiniGrid-GoToDoor-8x8-v0")
    seed = int(setup.get("seed", 0))
    station = OperatorStationSession(
        compiler=SmokeTestCompiler(),
        compiler_name="smoke",
        env_id=env_id,
        seed=seed,
        render_mode="none",
        memory_root=Path(tempfile.mkdtemp()),
        use_cache=False,
    )
    if setup.get("agent_pos") is not None:
        env = build_env(env_id, "none")
        adapter = MiniGridAdapter(env)
        adapter.reset(seed=seed)
        env.unwrapped.agent_pos = tuple(setup["agent_pos"])
        env.unwrapped.agent_dir = int(setup["agent_dir"])
        adapter.obs = adapter._annotate_observation(env.unwrapped.gen_obs())
        station.substrate.task_adapter = adapter
    observed_actions: list[str] = []
    run_motor_actions = station.substrate.run_motor_actions

    def observing_run_motor_actions(*, seed: int, actions: list[str]) -> dict[str, Any]:
        result = run_motor_actions(seed=seed, actions=actions)
        observed_actions.extend(result.get("actions_executed") or [])
        return result

    station.substrate.run_motor_actions = observing_run_motor_actions
    try:
        compiled = deepcopy(intent)
        if isinstance(compiled, (MissionContractRequest, MissionPlanRequest)):
            command = station.turn_orchestrator.dispatch_mission(
                station,
                compiled,
                utterance,
            )
        else:
            command = station.turn_orchestrator.dispatch(
                station,
                compiled,
                utterance,
            )
        if (contract or {}).get("observation_level") == "dispatch":
            response = ""
        else:
            response = station.turn_orchestrator.execute_command(station, command)
        task_result = station.last_result if isinstance(station.last_result, dict) else {}
        final_state = task_result.get("final_state") or {}
        task = task_result.get("task") or {}
        params = task.get("params") or {}
        mission_target = None
        if params.get("color") is not None and params.get("object_type") is not None:
            mission_target = {
                "color": params["color"],
                "object_type": params["object_type"],
            }
        mission_actions = [
            record.get("action")
            for record in task_result.get("loop_records", [])
            if record.get("action") is not None
        ]
        observation = {
            "command_kind": command.kind,
            "response": str(response),
            "motor_actions": observed_actions,
        }
        if command.kind == "conditional_mission_execute":
            observation.update(
                {
                    "task_complete": final_state.get("task_complete"),
                    "terminal_outcome": final_state.get("terminal_outcome"),
                    "mission_target": mission_target,
                    "mission_action_count": len(mission_actions),
                }
            )
        return observation
    except Exception as exc:  # noqa: BLE001 - behavior failure is scored, not hidden
        return {
            "command_kind": None,
            "response": "",
            "motor_actions": [],
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        station.close()


def main() -> int:
    if not os.getenv("OPENROUTER_API_KEY"):
        print("SKIPPED: selection fidelity baseline requires OPENROUTER_API_KEY.")
        return 0

    from jeenom.operator_station import OperatorStationSession

    cases = load_selection_cases()
    metrics: dict[str, Any] = {
        "within_live_call_cap": len(cases) * 2 <= CALL_CAP,
        "lifted_representation_premise_holds": False,
        "all_calls_reached_live_backend": True,
        "baseline_artifact_written": False,
    }
    details: dict[str, Any] = {
        "architecture": ARCHITECTURE_LABEL,
        "call_cap": CALL_CAP,
        "case_count": len(cases),
        "infrastructure_errors": [],
    }
    if len(cases) * 2 > CALL_CAP:
        metrics["selection_fidelity_harness_ok"] = False
        metrics["selection_behavior_gate_ok"] = False
        return emit_result(metrics, details, pass_metric="selection_behavior_gate_ok")

    session = OperatorStationSession(
        compiler_name="llm",
        env_id="MiniGrid-GoToDoor-8x8-v0",
        seed=0,
        render_mode="none",
        memory_root=Path(tempfile.mkdtemp()),
        use_cache=False,
    )
    episode = None
    results: list[dict[str, Any]] = []
    try:
        episode = replay_passing_episode(station=session)
        premise_metrics, premise_details = score_understanding_episode(episode)
        metrics["lifted_representation_premise_holds"] = bool(
            premise_metrics["understanding_fidelity_holds"]
        )

        # The selection premise is the exact passing tick, not the later lifecycle
        # transitions the Step-1 scorer runs to test decay.
        session.memory.claims = deepcopy(episode.claims_at_capture)
        scene_summary = session._build_scene_summary_for_arbitrator()
        active_claims_summary = (
            session.active_claims.compact_summary()
            if session.active_claims is not None
            else None
        )
        if scene_summary is None or active_claims_summary is None:
            details["infrastructure_errors"].append(
                "passing episode did not derive all compiler prompt surfaces"
            )

        compiler_history_start = len(getattr(session.compiler, "call_history", []))
        for case in cases:
            prior_calls = len(getattr(session.compiler, "call_history", []))
            try:
                intent = session.compiler.compile_operator_intent(
                    case["utterance"],
                    memory=session.memory,
                    scene_summary=scene_summary,
                    capability_manifest=session._compiler_manifest(),
                    active_claims_summary=active_claims_summary,
                    pending_proposal=None,
                )
                fell_back, fallback_reason = _fallback_info(session.compiler, prior_calls)
                if fell_back and _transport_failed(fallback_reason):
                    metrics["all_calls_reached_live_backend"] = False
                    details["infrastructure_errors"].append(
                        f"{case['utterance']!r}: fallback: {fallback_reason}"
                    )
                score = score_selection(case["expected"], intent)
                architecture_score = score_architecture_contract(
                    case["expected"], intent
                )
                if fell_back and _transport_failed(fallback_reason):
                    architecture_score = {
                        "ok": False,
                        "violations": ["live_backend_unavailable"],
                    }
                    behavior_score = {
                        "ok": False,
                        "mismatches": ["live_backend_unavailable_before_dispatch"],
                        "actual": {},
                    }
                elif fell_back:
                    # The transport succeeded but the incumbent emitted a response
                    # that could not cross its own schema boundary.  That is a model
                    # selection failure, not a harness failure.  Do not score the
                    # deterministic fallback as though it were the model's choice.
                    score = {
                        **score,
                        "ok": False,
                        "error_type": (
                            "spurious_call"
                            if case["expected"].get("mode") == "abstain"
                            else "missed_call"
                        ),
                        "argument_mismatches": [],
                        "model_output_rejected": True,
                        "fallback_reason": fallback_reason,
                    }
                    architecture_score = {
                        "ok": False,
                        "violations": ["model_output_rejected"],
                    }
                    behavior_score = {
                        "ok": False,
                        "mismatches": ["model_output_rejected_before_dispatch"],
                        "actual": {},
                    }
                else:
                    behavior_score = score_behavior_contract(
                        case["expected"],
                        _observe_behavior(
                            intent,
                            case["utterance"],
                            case["expected"].get("behavior"),
                        ),
                    )
            except Exception as exc:  # noqa: BLE001 - report the live harness failure
                metrics["all_calls_reached_live_backend"] = False
                details["infrastructure_errors"].append(
                    f"{case['utterance']!r}: {type(exc).__name__}: {exc}"
                )
                score = {
                    "ok": False,
                    "error_type": "missed_call",
                    "argument_mismatches": [],
                    "actual": {"error": f"{type(exc).__name__}: {exc}"},
                }
                architecture_score = {
                    "ok": False,
                    "violations": ["live_compile_exception"],
                }
                behavior_score = {
                    "ok": False,
                    "mismatches": ["live_compile_exception"],
                    "actual": {},
                }
            results.append(
                {
                    **case,
                    "score": score,
                    "architecture_score": architecture_score,
                    "behavior_score": behavior_score,
                }
            )

        summary = aggregate_selection_results(results)
        compile_records = [
            call
            for call in getattr(session.compiler, "call_history", [])[compiler_history_start:]
            if call.get("method_name") == "compile_operator_intent"
        ]
        retry_count = sum(
            bool(call.get("used_retry") or call.get("schema_rejected"))
            for call in compile_records
        )
        schema_rejection_count = sum(
            bool(call.get("schema_rejected")) for call in compile_records
        )
        transport_attempt_count = len(compile_records) + retry_count
        metrics["within_live_call_cap"] = transport_attempt_count <= CALL_CAP
        artifact = {
            "architecture": ARCHITECTURE_LABEL,
            "scoring": "behavioural over canonical typed motor actions",
            "status": "qualified" if summary["conformance_error_total"] == 0 else "failed",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model": getattr(session.compiler, "model", None),
            "call_cap": CALL_CAP,
            "source_episode": {
                "episode_id": episode.episode_id,
                **episode.params,
            },
            "representation_premise": premise_metrics,
            "retry_count": retry_count,
            "retry_rate": retry_count / len(cases) if cases else 0.0,
            "schema_rejection_count": schema_rejection_count,
            "transport_attempt_count": transport_attempt_count,
            **summary,
            "results": results,
        }
        valid_live_run = (
            metrics["within_live_call_cap"]
            and metrics["lifted_representation_premise_holds"]
            and metrics["all_calls_reached_live_backend"]
            and not details["infrastructure_errors"]
        )
        if valid_live_run:
            BASELINE_PATH.write_text(
                json.dumps(artifact, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with HISTORY_PATH.open("a", encoding="utf-8") as history:
                history.write(json.dumps(history_record(artifact), sort_keys=True) + "\n")
            metrics["baseline_artifact_written"] = True
        details.update(
            {
                "source_episode": episode.episode_id,
                "representation_details": premise_details,
                "selection_summary": summary,
                "retry_count": retry_count,
                "retry_rate": artifact["retry_rate"],
                "schema_rejection_count": schema_rejection_count,
                "transport_attempt_count": transport_attempt_count,
                "baseline_path": str(BASELINE_PATH),
            }
        )
    finally:
        if episode is not None:
            episode.close()
        else:
            session.close()

    metrics["selection_fidelity_harness_ok"] = (
        metrics["within_live_call_cap"]
        and metrics["lifted_representation_premise_holds"]
        and metrics["all_calls_reached_live_backend"]
        and metrics["baseline_artifact_written"]
        and not details["infrastructure_errors"]
    )
    metrics["selection_behavior_gate_ok"] = (
        metrics["selection_fidelity_harness_ok"]
        and summary["conformance_error_total"] == 0
        and schema_rejection_count == 0
    )
    return emit_result(metrics, details, pass_metric="selection_behavior_gate_ok")


if __name__ == "__main__":
    raise SystemExit(main())
