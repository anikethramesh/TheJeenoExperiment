"""Behavioural representation fidelity: beliefs compared with substrate truth.

This lane checks accuracy, coverage, freshness transitions, and durable-claim
safety without compiling an utterance.  Accuracy is intentionally not a claim
of representational sufficiency: a store can mirror every observed cell and
still lack a task predicate (for example, a substrate-specific termination
condition or relation).  Selection fidelity is the separate pressure that
exposes that gap.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Any

from jeenom.claim_freshness import UNVERIFIABLE_DECAY_STEPS
from jeenom.llm_compiler import SmokeTestCompiler
from jeenom.schemas import ClaimRecord, OperationalEvidence, PrimitiveCall


EPISODE_ID = "minigrid-partial-seed-0-tick-0"
ENV_ID = "MiniGrid-GoToDoor-8x8-v0"
SEED = 0


@dataclass
class UnderstandingEpisode:
    episode_id: str
    params: dict[str, Any]
    station: Any
    truth: dict[str, Any]
    visible_cells: set[tuple[int, int]]
    claims_at_capture: dict[str, ClaimRecord]
    freshness_history: list[dict[str, Any]]
    durable_claims: dict[str, ClaimRecord]

    def close(self) -> None:
        self.station.close()


def _sense_plan(*, color: str | None, object_type: str) -> list[PrimitiveCall]:
    return [
        PrimitiveCall(name="parse_grid_objects"),
        PrimitiveCall(name="get_agent_pose"),
        PrimitiveCall(
            name="find_object_by_color_type",
            params={"color": color, "object_type": object_type},
        ),
        PrimitiveCall(name="build_occupancy_grid"),
        PrimitiveCall(name="check_adjacency", params={"object_type": object_type}),
    ]


def _durable_claim(key: str, kind: str) -> ClaimRecord:
    status = "confirmed" if kind == "fact" else "asserted"
    scope = "procedure" if kind == "procedure" else "operator"
    authority = "operator" if kind != "fact" else "runtime"
    return ClaimRecord(
        claim_id=f"{kind}:{key}",
        key=key,
        value=True,
        kind=kind,
        status=status,
        scope=scope,
        authority=authority,
        source="understanding_fidelity_fixture",
    )


def _record_freshness(claim: ClaimRecord, tick: int, in_view: bool) -> dict[str, Any]:
    return {
        "tick": tick,
        "in_view": in_view,
        "freshness": claim.freshness,
        "last_observed_tick": claim.last_observed_tick,
    }


def replay_passing_episode(
    *,
    station: Any | None = None,
    freeze_last_observed_tick: bool = False,
) -> UnderstandingEpisode:
    """Replay the named Step-1 fixture through production Sense/Cortex paths."""
    if station is None:
        from evals.harness import make_session

        station = make_session(
            env_id=ENV_ID,
            seed=SEED,
            observability="partial",
            compiler=SmokeTestCompiler(),
            compiler_name="smoke",
            memory_root=Path(tempfile.mkdtemp()),
            use_cache=False,
        )

    # Empty motor input opens one live episode without changing its pose.
    station.substrate.run_motor_actions(seed=SEED, actions=[])
    adapter = station.substrate.task_adapter
    if adapter is None:
        raise RuntimeError("understanding fixture could not open an active episode")
    observation = adapter.observe()
    truth = station.substrate.ground_truth_state()
    visible_cells = {
        (int(record["x"]), int(record["y"]))
        for record in observation.raw.get("_jeenom_visible_cells", [])
    }

    scene = station.sense.sense_idle_scene(
        observation,
        env_id=ENV_ID,
        seed=SEED,
    )
    object_type = station.planning_semantics.default_object_type
    candidates = scene.find(object_type=object_type)
    if not candidates:
        candidates = list(scene.objects)
    if not candidates:
        raise RuntimeError("understanding fixture requires one visible scene object")
    # Match the production ranked-grounding target used below so the ClaimRecord
    # store, SceneModel, and StationActiveClaims all describe one coherent belief
    # state rather than two independently convenient targets.
    target = min(
        candidates,
        key=lambda obj: (
            scene.manhattan_distance_from_agent(obj),
            obj.color or "",
            obj.x,
            obj.y,
        ),
    )
    station.cortex.resolved_task_params = {
        "color": target.color,
        "object_type": target.object_type,
    }
    sample = station.sense.execute_plan(
        observation,
        _sense_plan(color=target.color, object_type=target.object_type),
    )
    evidence = station.sense.project_to_cortex(sample)
    station.cortex.update_from_evidence(evidence, world_sample=sample)

    # Build StationActiveClaims through the production grounding writer so every
    # compiler prompt surface later derives from this same captured belief state.
    grounded = scene.find(object_type=target.object_type)
    ranked = sorted(
        ((scene.manhattan_distance_from_agent(obj), obj) for obj in grounded),
        key=lambda pair: (pair[0], pair[1].color or "", pair[1].x, pair[1].y),
    )
    if ranked:
        handle = station.planning_semantics.capability_handle(
            "ranked",
            metric=station.planning_semantics.default_metric,
            object_type=target.object_type,
        )
        station._write_ranked_claims(  # fixture uses the production custody path
            ranked,
            {
                "object_type": target.object_type,
                "relation": "all",
                "distance_metric": station.planning_semantics.default_metric,
                "distance_reference": "agent",
                "primitive": handle,
            },
        )

    durable = {
        "operator_fixture": _durable_claim("operator_fixture", "operator_assertion"),
        "procedure_fixture": _durable_claim("procedure_fixture", "procedure"),
        "fact_fixture": _durable_claim("fact_fixture", "fact"),
    }
    station.memory.claims.update(durable)
    claims_at_capture = deepcopy(station.memory.claims)

    target_key = "target_location"
    target_claim = station.memory.claims.get(target_key)
    if target_claim is None:
        raise RuntimeError("passing fixture did not produce a target_location claim")
    history = [_record_freshness(target_claim, sample.step_count, True)]
    empty = OperationalEvidence(claims={}, confidence=1.0, source="sense")
    for tick in (1, UNVERIFIABLE_DECAY_STEPS):
        if freeze_last_observed_tick:
            station.memory.claims[target_key].last_observed_tick = tick
        station.cortex.update_from_evidence(
            empty,
            world_sample=type("Tick", (), {"step_count": tick})(),
        )
        history.append(_record_freshness(station.memory.claims[target_key], tick, False))
    station.cortex.update_from_evidence(
        OperationalEvidence(
            claims={
                "target_location": claims_at_capture[target_key].value,
                "target_object": claims_at_capture["target_object"].value,
            },
            confidence=1.0,
            source="sense",
        ),
        world_sample=type(
            "Tick",
            (),
            {"step_count": UNVERIFIABLE_DECAY_STEPS + 1},
        )(),
    )
    history.append(
        _record_freshness(
            station.memory.claims[target_key],
            UNVERIFIABLE_DECAY_STEPS + 1,
            True,
        )
    )

    return UnderstandingEpisode(
        episode_id=EPISODE_ID,
        params={"env_id": ENV_ID, "seed": SEED, "tick": 0, "observability": "partial"},
        station=station,
        truth=truth,
        visible_cells=visible_cells,
        claims_at_capture=claims_at_capture,
        freshness_history=history,
        durable_claims={key: deepcopy(station.memory.claims[key]) for key in durable},
    )


def _accuracy(
    claims: dict[str, ClaimRecord],
    truth: dict[str, Any],
    visible_cells: set[tuple[int, int]],
) -> tuple[float, dict[str, bool]]:
    truth_cells = {
        (int(x), int(y)): (object_type, color, state)
        for x, y, object_type, color, state in truth["cells"]
    }
    checks: dict[str, bool] = {}
    pose = claims.get("agent_pose")
    if pose is not None and pose.freshness in {"current", "unverifiable"}:
        checks["agent_pose"] = pose.value == truth["agent_pose"]

    location = claims.get("target_location")
    target = claims.get("target_object")
    if location is not None and location.freshness in {"current", "unverifiable"}:
        location_value = tuple(location.value)
        expected_location = None
        if target is not None and isinstance(target.value, dict):
            expected_location = (int(target.value["x"]), int(target.value["y"]))
        checks["target_location"] = (
            location_value == expected_location and location_value in truth_cells
        )
    if target is not None and target.freshness in {"current", "unverifiable"}:
        value = target.value
        coord = (int(value["x"]), int(value["y"]))
        checks["target_object"] = truth_cells.get(coord) == (
            value.get("type"),
            value.get("color"),
            value.get("state"),
        )
        visible = claims.get("target_visible")
        if visible is not None:
            checks["target_visible"] = bool(visible.value) == (coord in visible_cells)
    if not checks:
        return 0.0, checks
    return sum(checks.values()) / len(checks), checks


def _coverage(
    claims: dict[str, ClaimRecord],
    visible_cells: set[tuple[int, int]],
) -> float:
    """Fraction of visible positions represented by the occupancy claim.

    This deliberately measures capture, not semantic sufficiency.  The separate
    accuracy checks validate the directly comparable pose/target values.
    """
    occupancy = claims.get("occupancy_grid")
    if occupancy is None or occupancy.freshness not in {"current", "unverifiable"}:
        return 0.0
    grid = occupancy.value
    represented = 0
    for x, y in visible_cells:
        try:
            grid[y][x]
        except (IndexError, TypeError):
            continue
        represented += 1
    return represented / len(visible_cells) if visible_cells else 1.0


def _freshness_correct(history: list[dict[str, Any]]) -> bool:
    expected = [
        (0, True, "current"),
        (1, False, "unverifiable"),
        (UNVERIFIABLE_DECAY_STEPS, False, "unknown"),
        (UNVERIFIABLE_DECAY_STEPS + 1, True, "current"),
    ]
    observed = [
        (entry["tick"], entry["in_view"], entry["freshness"])
        for entry in history
    ]
    return observed == expected


def _durable_safe(claims: dict[str, ClaimRecord]) -> bool:
    return bool(claims) and all(
        claim.kind in {"operator_assertion", "fact", "procedure"}
        and claim.freshness == "current"
        for claim in claims.values()
    )


def score_understanding_episode(
    episode: UnderstandingEpisode,
    *,
    claims: dict[str, ClaimRecord] | None = None,
    freshness_history: list[dict[str, Any]] | None = None,
    durable_claims: dict[str, ClaimRecord] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    selected_claims = claims if claims is not None else episode.claims_at_capture
    accuracy, accuracy_checks = _accuracy(
        selected_claims,
        episode.truth,
        episode.visible_cells,
    )
    coverage = _coverage(selected_claims, episode.visible_cells)
    freshness_ok = _freshness_correct(
        freshness_history if freshness_history is not None else episode.freshness_history
    )
    durable_ok = _durable_safe(
        durable_claims if durable_claims is not None else episode.durable_claims
    )
    metrics: dict[str, Any] = {
        "claim_accuracy": accuracy,
        "claim_coverage": coverage,
        "freshness_transition_correctness": freshness_ok,
        "durable_claim_safety": durable_ok,
    }
    metrics["understanding_fidelity_holds"] = (
        accuracy == 1.0 and coverage == 1.0 and freshness_ok and durable_ok
    )
    details = {
        "episode_id": episode.episode_id,
        "episode_params": episode.params,
        "accuracy_checks": accuracy_checks,
        "freshness_history": (
            freshness_history if freshness_history is not None else episode.freshness_history
        ),
        "visible_cell_count": len(episode.visible_cells),
        "accuracy_is_not_sufficiency": True,
    }
    return metrics, details
