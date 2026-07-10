# Eval Architecture Correction

Implemented 2026-07-10. This record preserves the binning decision and the two
behavioural lanes; suite membership remains orthogonal metadata in
`evals/manifest.py`.

## Falsification Criterion And Bin Table

If a probe can stay green while the live semantic route diverges on a
paraphrase, it is a **test**, not an eval. Fake-transport probes whose model
responses are authored by the probe are tests. Deterministic fallback behaviour
is still valuable regression evidence, but it is not evidence about live-model
understanding.

The manifest is the per-file canonical table. After both new lanes and the
proto-eval fold-ins landed, its 84 registered scripts partition as follows:

| Bin | Count | Files / groups | Reason |
|---|---:|---|---|
| eval | 6 | `eval_understanding_fidelity.py`; `eval_selection_fidelity.py`; `intent_fidelity_live_llm_probe.py`; `claim_custody_stale_claim_probe.py`; `claim_custody_unverifiable_freshness_probe.py`; `substrate_partial_observability_navigation_probe.py` | Beliefs are measured against substrate truth, or a real semantic backend can change the result |
| test | 78 | Every other entry in `EVAL_SPECS`/`LIVE_LLM_SPECS` | Contracts, typed shape, authority, deterministic behaviour, fake transport, routing mechanics, ORPI conformance, or regression armour |

The test group includes all `authority_*`, structural `claim_custody_*`,
fake-transport and deterministic `intent_fidelity_*`, `pipeline_*`,
`regression_*`, `repair_*`, conformance/adapter `substrate_*`, `synthesis_*`, and
the naming contract. `substrate_partial_observability_needs_evidence_probe.py`
remains a test because it asserts the typed readiness/clarification contract;
the navigation probe is an eval because the retained belief is exercised against
a scripted partial-observation world.

`eval_master.py --bin test|eval` filters any suite without changing suite
semantics. `--suite all` stays offline; live semantic measurements remain in
`--suite live_llm`.

## Capability-Based Test Names

The 14 phase-labelled pytest modules were renamed without content changes:

| Previous | Current |
|---|---|
| `test_phase9e_representation.py` | `test_representation_gates.py` |
| `test_phase10_command_authority.py` | `test_command_authority.py` |
| `test_phase10_context_planning.py` | `test_context_planning.py` |
| `test_phase10_domain_helper.py` | `test_domain_helper.py` |
| `test_phase10_live_operator_regressions.py` | `test_live_operator_regressions.py` |
| `test_phase10_operational_context.py` | `test_operational_context.py` |
| `test_phase10_runtime_package.py` | `test_runtime_package.py` |
| `test_phase10_side_effect_authority.py` | `test_side_effect_authority.py` |
| `test_phase10_substrate_adapter.py` | `test_substrate_adapter.py` |
| `test_phase10_turn_orchestrator.py` | `test_turn_orchestrator.py` |
| `test_phase10i_user_defined_metrics.py` | `test_user_defined_metrics.py` |
| `test_phase11_mission_flow.py` | `test_mission_flow.py` |
| `test_phase11b_primitive_ladder.py` | `test_primitive_ladder.py` |
| `test_phase12_orpi.py` | `test_orpi_conformance.py` |

## Representation / Understanding Lane

`eval_understanding_fidelity.py` replays a named partial-observation episode with
no utterances and scores:

- claim accuracy against `SubstrateAdapter.ground_truth_state()`;
- visible-state coverage;
- `current -> unverifiable -> unknown` at the exact imported decay threshold,
  plus re-observation back to current;
- safety of durable operator, fact, and procedure claims.

Its three offline meta-tests prove corrupted coordinates, a frozen
`last_observed_tick`, and a durable claim misclassified as an observation each
turn the corresponding metric red. The current passing fixture scores 1.0
accuracy, 1.0 coverage, correct transitions, and durable safety.

Accuracy is not sufficiency. A store can accurately mirror observed state while
lacking a predicate or relation a task needs. The selection lane is the pressure
that exposes that combination.

## Gate G And Selection Lane

Gate G answer: **NO**. The HTTP payload has no `tools` or `tool_choice`. The ORPI
manifest is JSON-in-prose context and the model emits one schema-validated
`OperatorIntent`. The baseline is therefore labelled:

`incumbent-prompt-adherence (pre-ORPI-tool-routing)`

`eval_selection_fidelity.py` lifts its memory, scene summary, and active-claims
summary from the passing representation episode through production custody and
summary paths. It measures the compiled intent at
`(intent_type, required_capabilities, grounding_query_plan/typed arguments)` and
decomposes wrong-tool, wrong-argument, spurious-call, and missed-call errors.
The scorer's four offline red bars pass.

The live lane is capped at 40 calls (the initial battery uses 13), skips without
an API key, and is report-only: model selection errors do not fail the release
gate, while fixture/transport failures do. Schema-rejected model output counts as
a selection error and is never laundered into a success by the deterministic
fallback.

The measured 2026-07-10 artifact is
`evals/baselines/selection_fidelity.json`: 7/13 errors (53.8%): 1 wrong tool,
2 wrong arguments, 2 spurious calls, and 2 missed calls. This is a sampled live
baseline, not a deterministic quality gate.

## Read-Only Findings

- Guarded motion already exists as `task.act_until_evidence`, but the only wired
  stop predicate is `target_visible`. There is no wall-reached/forward-blocked
  sense claim. Until 13B.6 adds that predicate, “go forward until the wall” must
  select abstention/clarification; choosing motion is a spurious call.
- The LLM is an intent-object compiler, not an ORPI tool caller. Manifest-derived
  tool routing is future production surgery; this baseline is its comparison
  point.
- `SmokeTestCompiler` is a competing regex semantic parser, not merely a
  degraded-mode selector. Its deterministic paraphrase probes remain useful
  fallback-route tests, but they are not live-understanding evals.
