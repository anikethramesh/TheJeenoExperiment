"""The MiniGrid occupancy/passable belief follows substrate invalidation policy.

MiniGrid geometry is static within an episode, so looking away never invalidates a
known passable cell. A contradictory observation removes it immediately. Dynamic
substrates own different policies rather than inheriting Cortex's observation TTL.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

import jeenom.minigrid_operational_context  # noqa: F401  (registers MiniGrid index maps)
from jeenom.claim_freshness import UNVERIFIABLE_DECAY_STEPS
from jeenom.llm_compiler import SmokeTestCompiler
from jeenom.memory import OperationalMemory
from jeenom.minigrid_adapter import Observation
from jeenom.schemas import PrimitiveCall
from jeenom.sense import MiniGridSense

GRID = (6, 6)
CELL = (1, 1)        # a passable corridor cell we observe once
AGENT_XY = (3, 3)
_EMPTY, _WALL = 1, 2


def _image(*, blocked: list[tuple[int, int]] | None = None) -> np.ndarray:
    img = np.zeros((GRID[0], GRID[1], 3), dtype=int)
    img[:, :, 0] = _EMPTY
    for x, y in blocked or []:
        img[x, y, 0] = _WALL
    return img


def _obs(
    *,
    step_count: int,
    visible: list[tuple[int, int]],
    blocked: list[tuple[int, int]] | None = None,
) -> Observation:
    raw = {
        "image": _image(blocked=blocked),
        "mission": "go to the yellow door",
        "direction": 0,
        "_jeenom_grid_size": GRID,
        "_jeenom_agent_pos": AGENT_XY,
        "_jeenom_agent_dir": 0,
        "_jeenom_observation_model": "agent_fov",
        "_jeenom_visible_cells": [
            {"view_x": x, "view_y": y, "x": x, "y": y} for (x, y) in visible
        ],
    }
    return Observation(raw=raw, step_count=step_count)


def _plan() -> list[PrimitiveCall]:
    return [
        PrimitiveCall(name="parse_grid_objects"),
        PrimitiveCall(name="get_agent_pose"),
        PrimitiveCall(name="build_occupancy_grid"),
    ]


def _sense() -> MiniGridSense:
    return MiniGridSense(OperationalMemory(root=Path(tempfile.mkdtemp())), SmokeTestCompiler())


def _passable_after(sense: MiniGridSense, observation: Observation) -> set:
    sample = sense.execute_plan(observation, _plan())
    return set(sense.project_to_spine(sample).cues["passable_positions"])


def test_unseen_cell_survives_until_one_step_before_the_constant():
    sense = _sense()
    _passable_after(sense, _obs(step_count=0, visible=[AGENT_XY, CELL]))
    # CELL not observed again; just before the decay threshold it is still believed.
    passable = _passable_after(
        sense, _obs(step_count=UNVERIFIABLE_DECAY_STEPS - 1, visible=[AGENT_XY])
    )
    assert CELL in passable


def test_static_substrate_cell_does_not_decay_without_invalidation():
    sense = _sense()
    _passable_after(sense, _obs(step_count=0, visible=[AGENT_XY, CELL]))
    # MiniGrid geometry is static within an episode. Looking away is not evidence
    # that a corridor disappeared, so the substrate must retain it until a new
    # observation contradicts it or the episode is reset.
    passable = _passable_after(
        sense, _obs(step_count=UNVERIFIABLE_DECAY_STEPS, visible=[AGENT_XY])
    )
    assert CELL in passable


def test_reobserving_a_cell_refreshes_it_and_resets_decay():
    sense = _sense()
    _passable_after(sense, _obs(step_count=0, visible=[AGENT_XY, CELL]))
    _passable_after(sense, _obs(step_count=5, visible=[AGENT_XY, CELL]))  # refresh at tick 5
    # 15 ticks after the refresh (tick 20) it is still believed; expiry is from last sight.
    passable = _passable_after(
        sense, _obs(step_count=5 + UNVERIFIABLE_DECAY_STEPS - 1, visible=[AGENT_XY])
    )
    assert CELL in passable


def test_contradictory_substrate_observation_invalidates_static_belief():
    sense = _sense()
    _passable_after(sense, _obs(step_count=0, visible=[AGENT_XY, CELL]))
    passable = _passable_after(
        sense,
        _obs(step_count=1, visible=[AGENT_XY, CELL], blocked=[CELL]),
    )
    assert CELL not in passable
