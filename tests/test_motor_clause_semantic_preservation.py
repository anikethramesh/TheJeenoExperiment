"""Motor-clause semantic preservation — no silent dropping of actions or conditions.

Pressure (live operator transcript, 2026-07-04): "turn left and go straight twice.
then tell me what do you see" executed move_forward x2 and silently dropped the
turn. The sequence fast path resolves steps with the single-action
``parse_motor_command``, whose substring matching returns the FIRST motor alias in
the clause and discards the rest. The deterministic compiler decomposes the same
clause correctly (``motor_sequence [turn_left:1, move_forward:2]``) — the fast path
shadows it.

Worse, the same substring matching reads evidence-conditional clauses as motor:
"go forward until you reach the wall, then turn left" resolved to
``motor_sequence_execute [move_forward, turn_left]`` on the PRIMARY route,
discarding the stop condition and actuating unconditionally — the exact collapse
the 13B.5 conditional-mission contract exists to prevent.

Fix under test: ``parse_motor_command`` rejects clauses carrying conditional
markers (until/unless/while/when/if/as soon as), and the sequence fast path uses
full-coverage clause decomposition (every connective-split part must be a pure
motor command) instead of first-match.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jeenom.llm_compiler import parse_motor_command
from tests.test_heterogeneous_sequence import _build_env, _make_session


def _fresh_session():
    with patch("jeenom.run_demo.build_env", side_effect=_build_env):
        return _make_session()


def _agent_pose(sess) -> tuple:
    scene = sess.memory.scene_model
    return (scene.agent_x, scene.agent_y, scene.agent_dir)


def test_conditional_clause_is_not_a_motor_command():
    """An evidence-conditional clause must never parse as a bare motor command —
    discarding the stop condition converts a 13B.5 conditional mission into
    unconditional actuation."""
    assert parse_motor_command("go straight until you see a blue door") is None
    assert parse_motor_command("go forward until you reach the wall") is None
    assert parse_motor_command("move forward while the path is clear") is None
    # Pure motor phrases keep parsing.
    assert parse_motor_command("go straight twice") == ("move_forward", 2)
    assert parse_motor_command("turn left") == ("turn_left", 1)


def test_natural_sequence_does_not_strip_condition_from_clause():
    """The top-level natural-sequence route must not convert a conditional clause
    into unconditional motor actions."""
    sess = _fresh_session()
    cmd = sess._try_natural_sequence("go forward until you reach the wall, then turn left")
    if cmd is not None:
        assert cmd.kind != "motor_sequence_execute", (
            f"conditional clause silently became {cmd.payload}"
        )


def test_compound_motor_step_in_sequence_executes_all_actions():
    """The transcript bug: a compound motor clause inside a sequence must execute
    every action, not just the first alias match. turn_right changes agent_dir;
    move_forward x2 changes position (rightward turn faces the open interior in
    this fixture) — both must be observable."""
    sess = _fresh_session()
    with patch("jeenom.run_demo.build_env", side_effect=_build_env):
        sess.handle_utterance("what do you see")  # populate scene_model
        before = _agent_pose(sess)
        result = sess._run_sequence(
            ["turn right and go straight twice", "what do you see"],
            "turn right and go straight twice. then tell me what do you see",
        )
    assert "SEQUENCE ERROR" not in result
    after = _agent_pose(sess)
    assert after[2] != before[2], (
        f"turn_right was dropped: dir unchanged ({before} -> {after})"
    )
    assert (after[0], after[1]) != (before[0], before[1]), (
        f"move_forward was dropped: position unchanged ({before} -> {after})"
    )
