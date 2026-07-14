from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

from evals.harness import make_session
from jeenom.primitive_synthesizer import LLMSynthesizer
from jeenom.primitive_validator import PrimitiveValidator
from jeenom.schemas import OperatorIntent


EUCLIDEAN_HANDLE = "grounding.all_doors.ranked.euclidean.agent"


def _grounding_plan() -> dict[str, Any]:
    return {
        "object_type": "door",
        "operation": "rank",
        "primitive_handle": EUCLIDEAN_HANDLE,
        "metric": "euclidean",
        "reference": "agent",
        "order": "ascending",
        "ordinal": None,
        "color": None,
        "exclude_colors": [],
        "distance_value": None,
        "comparison": None,
        "tie_policy": "display",
        "answer_fields": ["ranked_doors", "distance"],
        "required_capabilities": [EUCLIDEAN_HANDLE],
        "preserved_constraints": ["rank", "door", "euclidean"],
    }


def test_post_registration_reroute_carries_selector_from_grounding_plan():
    session = make_session(env_id="MiniGrid-GoToDoor-16x16-v0", seed=8)
    captured: list[dict[str, Any]] = []

    def synthesized(scene: Any, selector: dict[str, Any]):
        captured.append(dict(selector))
        objects = scene.find(
            object_type=selector.get("object_type", "door"),
            color=selector.get("color"),
            exclude_colors=selector.get("exclude_colors") or [],
        )
        return [(scene.euclidean_distance_from_agent(obj), obj) for obj in objects]

    intent = OperatorIntent(
        intent_type="status_query",
        status_query="ground_target",
        grounding_query_plan=_grounding_plan(),
        required_capabilities=[EUCLIDEAN_HANDLE],
    )
    cap_match = MagicMock()
    cap_match.compact.return_value = {}

    with patch.object(
        session.capability_registry,
        "get_synthesized_callable",
        return_value=synthesized,
    ):
        session._execute_synthesized_grounding(
            EUCLIDEAN_HANDLE,
            "rank all doors by euclidean",
            intent,
            cap_match,
        )

    assert captured == [
        {
            "object_type": "door",
            "color": None,
            "exclude_colors": [],
            "relation": "all",
            "distance_metric": "euclidean",
            "distance_reference": "agent",
        }
    ]


def test_validator_rejects_generated_grounder_that_hard_indexes_selector():
    code = """\
def grounding_all_doors_ranked_euclidean_agent(scene, selector):
    doors = scene.find(
        object_type=selector['object_type'],
        color=selector.get('color'),
        exclude_colors=selector.get('exclude_colors') or [],
    )
    return sorted(
        [(geometry.euclidean(obj.coord, scene.agent_coord), obj) for obj in doors],
        key=lambda pair: pair[0],
    )
"""
    result = PrimitiveValidator().validate(
        EUCLIDEAN_HANDLE,
        "grounding_all_doors_ranked_euclidean_agent",
        code,
    )
    assert result.passed is False
    assert any("minimal_selector" in failure for failure in result.failures)


def test_synthesizer_reference_template_does_not_hard_index_selector():
    assert "selector['object_type']" not in LLMSynthesizer.MANHATTAN_EXAMPLE
