"""Report-only live baseline for semantic capability-selection fidelity.

Gate G is currently NO: the incumbent compiler emits one schema-validated
``OperatorIntent`` from a prose manifest, rather than selecting an ORPI-derived
tool schema.  This lane therefore measures the incumbent architecture baseline;
selection errors are reported but do not fail the release gate.  Infrastructure
errors (fixture failure, fallback, transport failure, or exceeding the call cap)
do fail the lane.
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
    score_selection,
)
from understanding_fidelity import replay_passing_episode, score_understanding_episode


ARCHITECTURE_LABEL = "incumbent-prompt-adherence (pre-ORPI-tool-routing)"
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


def main() -> int:
    if not os.getenv("OPENROUTER_API_KEY"):
        print("SKIPPED: selection fidelity baseline requires OPENROUTER_API_KEY.")
        return 0

    from jeenom.operator_station import OperatorStationSession

    cases = load_selection_cases()
    metrics: dict[str, Any] = {
        "within_live_call_cap": len(cases) <= CALL_CAP,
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
    if len(cases) > CALL_CAP:
        metrics["selection_fidelity_harness_ok"] = False
        return emit_result(metrics, details, pass_metric="selection_fidelity_harness_ok")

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
                if fell_back and not _transport_failed(fallback_reason):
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
            results.append({**case, "score": score})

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
            "status": "measured",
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
    return emit_result(metrics, details, pass_metric="selection_fidelity_harness_ok")


if __name__ == "__main__":
    raise SystemExit(main())
