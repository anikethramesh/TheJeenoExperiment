"""Selection-fidelity remediation red bars (2026-07 baseline follow-up).

The selection lane surfaced four issues; this file pins the fixes:

1. Motor step tokens are non-canonical -> silent semantic loss. The LLM emits
   utterance_steps like ['turn left', 'move forward:2']; the runtime split(":")
   dropped the colon-less step and passed the space-form action name through.
2. Schema-rejected model output was silently replaced by the deterministic
   fallback's *semantics* (no retry, no loud failure). Now: retry once, then a
   typed clarification; the deterministic fallback is reserved for transport
   failures (availability), not model-selection failures.
3. Unsupported conditional guards ("until you reach the wall") must select
   abstention; the operator-intent prompt now advertises the available stop
   predicates and the abstention rule.
4. The baseline artifact must record the model id and keep run history so a
   variability-sensitive number is comparable across runs.
"""
from __future__ import annotations

import copy
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

from jeenom.llm_compiler import LLMCompiler, normalize_motor_step
from jeenom.memory import OperationalMemory
from jeenom.schemas import OperatorIntent
from tests.test_heterogeneous_sequence import _build_env, _make_session


def _memory() -> OperationalMemory:
    return OperationalMemory(root=Path(tempfile.mkdtemp()))


def _valid_intent_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "intent_type": "status_query",
        "canonical_instruction": None,
        "task_type": None,
        "target": None,
        "knowledge_update": None,
        "reference": None,
        "status_query": "scene",
        "claim_reference": None,
        "control": None,
        "target_selector": None,
        "grounding_query_plan": None,
        "primitive_definition": None,
        "capability_status": "executable",
        "required_capabilities": [],
        "clear_memory": False,
        "confidence": 1.0,
        "reason": "remediation fixture",
        "concept_name": None,
        "concept_utterance": None,
        "concept_steps": None,
        "utterance_steps": None,
        "action_name": None,
        "repeat_count": None,
        "mission_steps": None,
        "selection_objective": None,
        "steering_directive": None,
    }
    payload.update(overrides)
    return payload


class _SeqTransport:
    """Returns queued responses in order; the last one repeats. An Exception in
    the queue is raised (simulating a transport failure)."""

    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.system_prompts: list[str] = []
        self.calls = 0

    def __call__(self, request: dict[str, Any]) -> dict[str, Any]:
        self.system_prompts.append(str(request.get("system_prompt", "")))
        response = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        if isinstance(response, Exception):
            raise response
        return copy.deepcopy(response)


# ── Fix 1: motor step-token canonicalization ────────────────────────────────

def test_normalize_motor_step_accepts_token_and_free_text_forms():
    assert normalize_motor_step("turn_left:2") == ("turn_left", 2)
    assert normalize_motor_step("move forward:2") == ("move_forward", 2)  # space+colon
    assert normalize_motor_step("turn left") == ("turn_left", 1)          # free text
    assert normalize_motor_step("move forward two steps") == ("move_forward", 2)
    assert normalize_motor_step("what do you see") is None                # not motor


def test_motor_sequence_intent_executes_all_actions_from_mixed_tokens():
    """The baseline bug: motor_sequence with ['turn left', 'move forward:2'] must
    dispatch BOTH actions with canonical names, not drop the colon-less turn."""
    sess = _make_session_with_env()
    intent = OperatorIntent(
        intent_type="motor_sequence",
        utterance_steps=["turn left", "move forward:2"],
        capability_status="executable",
        confidence=1.0,
        reason="",
    )
    cmd = sess.turn_orchestrator.dispatch(sess, intent, "turn left and go straight twice")
    assert cmd.kind == "motor_sequence_execute"
    assert cmd.payload["sequence"] == [
        {"action": "turn_left", "count": 1},
        {"action": "move_forward", "count": 2},
    ]


def test_motor_sequence_with_unparseable_step_clarifies_not_partial():
    sess = _make_session_with_env()
    intent = OperatorIntent(
        intent_type="motor_sequence",
        utterance_steps=["turn left", "assemble the widget"],
        capability_status="executable",
        confidence=1.0,
        reason="",
    )
    cmd = sess.turn_orchestrator.dispatch(sess, intent, "x")
    assert cmd.kind == "clarification"


# ── Fix 2: schema-rejection retry, then clarify (no silent substitution) ─────

def test_schema_rejection_retries_once_then_succeeds():
    transport = _SeqTransport([{"intent_type": "not_a_real_type"}, _valid_intent_payload()])
    compiler = LLMCompiler(api_key="test-key", transport=transport)
    intent = compiler.compile_operator_intent("tell me what you see", memory=_memory())
    assert intent.intent_type == "status_query"
    assert transport.calls == 2  # one retry
    last = compiler.call_history[-1]
    assert last["used_fallback"] is False
    assert last.get("used_retry") is True
    # the retry prompt carried the validation error forward
    assert "rejected" in transport.system_prompts[1].lower()


def test_schema_rejection_twice_clarifies_and_does_not_substitute():
    transport = _SeqTransport([{"intent_type": "not_a_real_type"}, {"intent_type": "still_bad"}])
    sess = _make_session_with_env(
        compiler=LLMCompiler(api_key="test-key", transport=transport),
        compiler_name="llm",
    )
    with patch("jeenom.run_demo.build_env", side_effect=_build_env):
        cmd = sess.command_from_llm_intent("tell me what you see")
    assert cmd.kind == "clarification"
    last = sess.compiler.call_history[-1]
    assert last.get("schema_rejected") is True


def test_transport_failure_still_falls_back_for_availability():
    transport = _SeqTransport([RuntimeError("network error: connection refused")])
    compiler = LLMCompiler(api_key="test-key", transport=transport)
    intent = compiler.compile_operator_intent("go to the red door", memory=_memory())
    assert intent is not None  # deterministic fallback produced something
    last = compiler.call_history[-1]
    assert last["used_fallback"] is True
    assert last.get("schema_rejected") is not True
    assert transport.calls == 1  # no retry on a transport failure


# ── Fix 3: wall-guard abstention is advertised in the operator-intent prompt ─

def test_operator_prompt_advertises_stop_predicates_and_abstention():
    transport = _SeqTransport([_valid_intent_payload()])
    compiler = LLMCompiler(api_key="test-key", transport=transport)
    compiler.compile_operator_intent("go forward until you reach the wall", memory=_memory())
    prompt = transport.system_prompts[0].lower()
    assert "target_visible" in prompt          # the only wired stop predicate
    assert "unsupported" in prompt              # the abstention verdict
    assert "wall" in prompt                     # the specific unsupported guard


# ── Fix 5: fabricated capability handles on read-only scene queries ─────────

def test_scene_query_with_fabricated_handles_is_canonically_stripped():
    """Live transcript 2026-07-14: the LLM compiled 'tell me what do you see' as a
    scene status_query but fabricated required_capabilities; the premature capability
    gate arbitrated the junk handle into missing_skills and killed the sequence.
    A read-only station query (scene/status/help/...) has no manifest requirements by
    definition — canonical repair strips fabricated handles at the compile chokepoint
    (same precedent as answer-field aliases)."""
    transport = _SeqTransport([
        _valid_intent_payload(
            status_query="scene",
            required_capabilities=["sensing.describe_scene"],  # fabricated
        )
    ])
    compiler = LLMCompiler(api_key="test-key", transport=transport)
    intent = compiler.compile_operator_intent("tell me what do you see", memory=_memory())
    assert intent.intent_type == "status_query"
    assert intent.required_capabilities == []


def test_ground_target_status_query_keeps_its_handles():
    """The strip is narrow: grounded status queries keep real capability requirements."""
    transport = _SeqTransport([
        _valid_intent_payload(
            status_query="ground_target",
            grounding_query_plan={
                "object_type": "door",
                "operation": "rank",
                "required_capabilities": ["grounding.all_doors.ranked.manhattan.agent"],
            },
            required_capabilities=["grounding.all_doors.ranked.manhattan.agent"],
        )
    ])
    compiler = LLMCompiler(api_key="test-key", transport=transport)
    intent = compiler.compile_operator_intent("rank all doors by manhattan", memory=_memory())
    assert intent.required_capabilities == ["grounding.all_doors.ranked.manhattan.agent"]


# ── Fix 4: baseline artifact records model id and a comparable history line ──

def test_history_record_captures_model_and_rate_for_comparison():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evals"))
    from eval_selection_fidelity import history_record

    artifact = {
        "generated_at": "2026-07-04T00:00:00+00:00",
        "model": "openai/gpt-4o-mini",
        "architecture": "incumbent-prompt-adherence (pre-ORPI-tool-routing)",
        "total_calls": 13,
        "tool_call_error_rate": 0.3846,
        "error_decomposition": {"wrong_tool": 1, "wrong_arguments": 2},
        "source_episode": {"episode_id": "minigrid-partial-seed-0-tick-0"},
    }
    record = history_record(artifact)
    assert record["model"] == "openai/gpt-4o-mini"
    assert record["tool_call_error_rate"] == 0.3846
    assert record["source_episode_id"] == "minigrid-partial-seed-0-tick-0"


def _make_session_with_env(**kwargs: Any):
    with patch("jeenom.run_demo.build_env", side_effect=_build_env):
        return _make_session(**kwargs) if kwargs else _make_session()
