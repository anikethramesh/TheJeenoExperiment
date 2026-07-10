"""Standing offline representation-fidelity eval; no utterances and no LLM."""
from __future__ import annotations

from harness import emit_result
from understanding_fidelity import replay_passing_episode, score_understanding_episode


def main() -> int:
    episode = replay_passing_episode()
    try:
        metrics, details = score_understanding_episode(episode)
        return emit_result(metrics, details, pass_metric="understanding_fidelity_holds")
    finally:
        episode.close()


if __name__ == "__main__":
    raise SystemExit(main())
