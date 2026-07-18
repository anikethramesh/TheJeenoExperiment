# JEENOM Implementation Plan

This is the authoritative roadmap, phase-status, and implementation-history document. It keeps
current work and future ordering near the top, then preserves the detailed chronological record:
why work was ordered a certain way, which assumptions were challenged, what the red bars exposed,
which bugs changed the design, what landed, and what was deliberately deferred.

Enduring architecture and the operator-station target design live in
[blueprint.md](blueprint.md). The ORPI interface standard lives in
[orpi_spec.md](orpi_spec.md). The diagrams show the high-level architecture and detailed runtime
flow without owning phase status.

## Objective

Build a steerable cognition layer in which:

- the operator steers WHY: goals, constraints, scope, risk, authority, budget, and stopping rules;
- JEENOM owns WHAT: intent, evidence needs, claims, plans, procedures, readiness, execution
  authority, and reusable mission structure;
- each substrate owns HOW: sensors, actions, planners, controllers, environment calls, and
  validation hooks;
- the same typed cognition flow can survive a second substrate without moving substrate logic
  into the orchestration kernel.

Implementation rule: delete before adding, simplify before generalizing, and introduce a new
architecture object only when a red-bar test exposes a real representational gap.

## Current State

Current phase: **Phase 13B - Partial observability and evidence-governed execution**.

Current work item: **13B.7 - Bounded Evidence Gathering And Deterministic Meta-Primitives** is
active. Its persistent-representation and bounded-recovery foundation is implemented; the
general evidence-gathering meta-primitives remain.

Current work status: **13B.6 complete; 13B.7 foundation implemented and accepted;
the behavior/architecture qualification correction landed 2026-07-14, with the remainder of
13B.7 still in progress.**

**13B.5n decision (operator, 2026-07-14):** semantic normalization is the LLM's job — the
repeated silent-loss incidents all traced to regex interpreting meaning it was never entitled to.
The layer is: (1) a **strict typed IR** — motor steps as typed `{action: manifest-enum, count:
int}` objects, closed `status_query` enum, manifest-validated handles — so canonical form is
enforced by the schema, not repaired by parsers; (2) **rejection flows toward the LLM and the
operator, never toward regex** — schema rejection → retry-with-feedback (built 2026-07-14) →
typed clarification; deterministic code never guesses meaning; (3) **deterministic parsers only
shrink** — the anchored `parse_motor_command` (fires only on fully-explained clauses) stays as a
format-level recognizer; downstream defensive parses are deleted once the schema makes them
redundant. This is Gate G's first slice: constrained emission for the fields that keep biting.

**Accepted debt (greppable):** `TECH-DEBT(llm-normalization-quality)` — with a small model
(gpt-4o-mini) the strict schema raises rejection/retry rates and normalization quality is
bounded by model quality; measured continuously by the selection-fidelity lane, revisit on model
upgrade. `TECH-DEBT(llm-normalization-threat)` — an LLM normalizer is prompt-injectable; accepted
under the standing good-faith threat model until Phase 17.

**13B.5n completion (2026-07-14):** `OperatorIntent.motor_steps` is now a strict typed list of
`{action: DIRECT_ACTION_SKILLS enum, count: int>=1}`; string motor steps reject into the existing
retry/clarification flow. Status queries remain a closed enum, and a declared capability policy
rejects station-local handles plus any required handle absent from the supplied manifest. The
downstream motor normalizer and all motor-parser calls outside `llm_compiler.py` were deleted; the
anchored compiler recognizer remains. The new AST boundary probe is in the deterministic gate.
Live gpt-4o-mini measurement: **4/14 requests retried (28.6%)**, **1/14 terminal schema
rejections**, **18 transport attempts**, and **2/14 selection errors (14.3%)**. This is the
accepted `TECH-DEBT(llm-normalization-quality)` measurement, not a release regression.

**Atomic-motor contract correction (2026-07-14):** the live failure `turn left` exposed two
schema-advertised encodings for the same behavior: `motor_command` and a one-step
`motor_sequence`. The model emitted a hybrid and correctly hit reject→retry→clarify, but both
attempts failed. `motor_command` is now retired from the LLM and runtime intent vocabulary;
atomic and compound direct actions both use non-empty typed `motor_steps`. The deterministic
compiler, request planner, dispatch, raw-motor ticket path, fake transports, and evals use that
same IR. Red bars prove the observed hybrid rejects, two rejected attempts cause zero substrate
actuation, a corrected retry executes exactly once, and all six actuating direct-action enums are
covered by the live fixture set.

**Ordering rationale:** 13B.6 adds new typed shapes (termination policies, interrupt conditions,
action outcomes); landing them on the loose IR would breed the same scattered defensive parsing
the 2026-07 incidents came from. Strict IR first; 13B.6 types are born canonical. 13B.6 gains a
required example from the 2026-07-14 live transcript: a **conditional mission inside a sequence**
("turn left twice and go straight till you see a yellow door") — the sequence orchestrator needs
13B.6's typed terminal outcome to compose mission steps, after which `conditional_mission_execute`
joins `_SEQUENCE_STEP_KINDS`.

The **13B.5t target-identity spike (F13)** was inserted and completed before 13B.6: the kernel now
threads the chosen object's identity through to Sense instead of re-describing it in words, so
description-identical objects (colourless AI2-THOR-style targets) ground the object the kernel
actually chose. See the 13B.5t record below.

**13B.6 completion (2026-07-14):** conditional missions now carry a strict typed termination
policy with claim predicates, normalized action outcomes, and bounded runtime/step limits.
Fresh successful evidence wins before actuation; substrate-owned preflight can reject an action
without calling the environment; post-action effects normalize movement, orientation, object
state, inventory, environment termination/truncation, and controller failure. `blocked` is an
interrupt unless the operator explicitly names the wall as a successful exit. Conditional
missions are executable inside sequences via `conditional_mission_execute`; partial/full
observability and deterministic/LLM construction parity are covered. Acceptance: **430 pytest
passed + 12 subtests**, **84/84 deterministic evals**. Final gpt-4o-mini measurement on the
hardened schema: **7/14 requests retried (50%)**, **6/14 terminal schema rejections**, **21
transport attempts**, and **7/14 selection errors (50%; six missed calls, one wrong tool)**.
This volatile live score is the accepted `TECH-DEBT(llm-normalization-quality)` signal, not a
kernel regression.

**13B.6 direct-ingress correction (2026-07-15):** the runtime half was already the right
architecture (`MissionContract` → readiness → `ExecutionTicket` → Cortex/Sense/Spine), but the
compiler half still forced conditional missions through the catch-all `OperatorIntent`. That
duplicated action, steering, capability, termination, and interrupt fields and caused the live
model to emit invalid hybrids such as a conditional intent with `motor_steps`. Conditional
missions now have a separate one-call compiler tool, `submit_mission_contract`, whose strict
`MissionContractRequest` contains only semantic choices: mission kind, typed action, optional
target, successful claim/action exits, finite limits, confidence, and reason. Trusted code closes
the exhaustive interrupt policy, derives exact manifest handles, assigns the mission id, attaches
the validated procedure, builds readiness directly, and issues the existing authority ticket.
The legacy `conditional_sense_motor` intent, broad-schema action/count/policy fields, planner
branch, dispatch branch, and MissionCortex adapter were deleted. Static gates prove the detour is
absent and the two schemas are disjoint; parser-level closed-key validation prevents fake/custom
transports from bypassing the JSON-schema boundary. Offline acceptance is **458 pytest + 12
subtests** and **86/86 evals**. The first operator-local OpenRouter attempt on 2026-07-17 was not a
model measurement: all 20 cases were rejected by the provider before inference because
`uniqueItems` is unsupported in a function schema. The harness correctly classified the run as
infrastructure-only and wrote neither baseline nor history. A captured red bar now forbids that
provider-rejected keyword; the tool schema omits it while `MissionContractRequest.from_dict`
continues to reject duplicate successful outcomes. The corrected run then reached the model on
all 20 cases and wrote the direct-slice artifact/history: **5 retries (25%)**, **2 terminal schema
rejections**, **25 attempts**, and **12/20 conformance errors (60%; nine missed calls, three wrong
tools)**. Both target-visible conditional missions passed; both wall-exit paraphrases chose the
wrong tool. This is a valid failed model qualification, not an infrastructure or kernel failure.

**13B.6 terminal-reporting and behavioral-eval correction (2026-07-18):** the seed-8 yellow-door
transcript proved that execution completed correctly but the console presented the last action's
`running` report as though it were the mission result, then forwarded a blank prompt to the LLM,
which printed unrelated persistent delivery-target memory. Red bars now require the terminal
`MissionOutcome` to be authoritative in the response, label the subordinate action report as
`last_action_status`, keep the mission target distinct from durable delivery memory, and treat
blank input as no turn with zero compiler calls. A new offline substrate behavior eval executes
the exact seed-8 geometry, fresh-initial zero-actuation success, partial/full wall success, bounded
action count, target-memory separation, and blank-input isolation. The live observer now scores
structured target, terminal status/reason/condition, action bound, and truthful response text.
Its first stricter run exposed and invalidated a generic-seed fixture mismatch; the corrected
authored episode proves both blue-door paraphrases succeed after exactly one action. Current
acceptance: **465 pytest + 12 subtests**, **87/87 offline evals**. Current healthy live result:
**7 retries (35%)**, **3 terminal schema rejections**, **27 attempts**, and **14/20 conformance
errors (70%; ten missed calls, four wrong tools)**; both visible-target cases pass the full
structured behavior oracle, while both wall paraphrases still select the wrong semantics.

**13B.6 MissionPlan normalization correction (2026-07-18):** the compound request `turn left,
go straight three times, tell me what you see. If you see multiple doors, go to the closest one`
exposed the remaining representational gap: the compiler could choose one intent or emit raw
`sequence_instruction` strings, but could not express an observation-dependent continuation.
The semantic compiler now emits a strict bounded `MissionPlanRequest` control-flow graph whose
typed nodes are `act | observe | report | branch | select | invoke`; trusted MissionCortex code
materializes it into `MissionContract.control_flow`, derives capability closure from the active
`PlanningSemantics`, and sends it through readiness and authority before a deterministic runtime
interpreter executes it. Graph validation rejects wrong-kind payloads, dangling/unreachable
nodes, undefined or multiply-produced bindings, and dataflow consumption before production.
Visible observation bindings carry their observation tick; selection refuses a stale binding.
Typed task invocation carries the selected `target_ref` directly and does not reconstruct task
meaning by parsing prose. The graph interpreter performs no semantic recompilation; existing JIT
template prewarm may still compile primitive templates before a rendered child procedure runs.

The provider boundary advertises three narrow result tools (`submit_operator_intent`,
`submit_mission_contract`, `submit_mission_plan`) but sets `parallel_tool_calls=false`, so one
utterance yields exactly one typed semantic result. A first single-wrapper experiment was
rejected after the live red bar showed that gpt-4o-mini populated several nullable payload
branches at once; splitting the schemas while forbidding parallel calls preserved the one-result
contract and reduced ambiguity. The 20-case lane now replaces the legacy query-tail cases with
three authored control-flow paraphrases and executes every case through production behavior.
The exact triggering utterance passes selection, architecture, dispatch, exact motor-prefix, and
report oracles; seed 8 then truthfully refuses to guess because red and blue doors tie under the
declared Manhattan metric. Current acceptance: **475 pytest + 12 subtests**, **88/88 offline
evals**. Final gpt-4o-mini measurement: **9 retries (45%)**, **7 terminal schema rejections**,
**29 transport attempts**, and **9/20 conformance errors (45%; eight missed calls, one wrong
tool)**. The exact prompt passes end-to-end; two control-flow paraphrases fail closed because the
model violates the strict report-node contract. This remains the measured
`TECH-DEBT(llm-normalization-quality)` signal, not permission to weaken the IR.

**13B.6 composable-contract correction (2026-07-18):** the next live transcript exposed a
smaller but load-bearing hole in that graph: `MissionContractRequest` could express “act until
evidence” but not what happened afterwards, while `MissionPlanRequest` could express the
continuation but had no node that could execute the bounded contract. This allowed the compiler
to truncate `turn left twice -> move until purple is visible -> go to it` into a finite motor
sequence, and to truncate `move until yellow is visible -> go to it` into a mission that stopped
at visibility. `MissionPlan` now has a strict typed `mission` node embedding the existing
`MissionContractRequest`; readiness expands that node into its sensing/action/task capability
closure, authority issues a child ticket for the contract, fresh `target_object` identity becomes
the node's typed binding, and the following `invoke` consumes that identity without parsing
language. A failed/interrupted child mission terminates the parent and cannot fall through to the
continuation. Selector ties are now `candidate_choice` / `needs_clarification`, not
`RuntimeError` / `MISSION FAILED`, and bound observations render as objects rather than Python
dictionary reprs.

The compiler boundary now rejects a narrow `MissionContractRequest` for a structurally
multi-clause utterance and retries as a plan; a structurally multi-clause `motor_sequence` must
also pass the existing fully-explained motor-clause recognizer. These are fail-loud structural
coverage checks only: they do not interpret a clause's meaning, and single-clause typed motor
synonyms remain LLM-owned. The 20-case live lane keeps its 40-attempt cap and now contains four
composed-contract cases, including both triggering utterances. One intermediate run emitted and
executed both prefixed composed missions correctly (the scorer was then corrected to accept
equivalent split action nodes and arbitrary private binding names), demonstrating that the typed
path works end-to-end. The final gpt-4o-mini measurement was **9 retries (45%)**, **8 terminal
schema rejections**, **29 attempts**, and **10/20 conformance errors (50%; nine missed calls, one
wrong tool)**; all four composed cases failed closed after retry in that stochastic run. This is
not live-model qualification: the architecture and safety failure are fixed, while reliable
normalization still requires a stronger model or the full Gate G planner. Acceptance is **484
pytest + 12 subtests** and **88/88 offline evals**.

### Progress Ledger

| Work | Status | Evidence |
|---|---|---|
| Phase 13A | **complete** | steering, coordinate abstraction, consolidation spike, `TurnState`, and decomposition design landed |
| 13B.1 | **complete** | freshness state machine and live claim/map decay |
| 13B.2 | **complete** | native MiniGrid FOV plus separate full/partial eval lanes |
| 13B.3 | **complete** | `needs_evidence` and typed `ClarificationRequest` |
| 13B.4 | **complete** | LLM-default tool-call discipline and deterministic/LLM parity |
| 13B.5 | **complete** | conditional Sense/Cortex/Spine `MissionContract` execution |
| Pulled-forward Phase 14 object slice | **complete** | context-driven object routing with exact manifest authority |
| 13B.5t (F13) | **complete** | chosen-target identity threaded Cortex→Sense via `target_ref`; description-identical objects disambiguated |
| 13B.5n | **complete** | typed motor IR, closed status/manifest handle policy, downstream parses deleted, AST boundary green; live retry rate 28.6% |
| 13B.6 | **complete** | typed policy/outcomes plus strict `MissionPlan` graphs with composable bounded `MissionContract` nodes; current gate 484 pytest + 12 subtests, 88/88 evals |
| 13B.7 | **in progress** | persistent opaque mission beliefs, substrate-owned topology validity, and typed bounded recovery landed; general meta-primitives remain |
| Live behavior/architecture qualification | **implemented; gpt-4o-mini qualification failed** | current structured 20-case run: healthy harness, 9 retries, 8 terminal schema rejections, 29 attempts, and 10/20 conformance failures; all four composed cases failed closed; artifact/history recorded |
| 13C | **queued** | curriculum, scoped reuse, and MTBCI |

Completed in Phase 13:

- **13A:** typed steering, coordinate abstraction, shared helper consolidation, typed
  `TurnState`, and the accepted Phase 16 station-decomposition design;
- **13B.1:** claim freshness (`current | unverifiable | stale | unknown`);
- **13B.2:** native MiniGrid field-of-view sensing and explicit partial/full-observation eval
  lanes;
- **13B.3:** `needs_evidence` readiness and typed `ClarificationRequest`;
- **13B.4:** LLM-default semantic routing, strict schema/tool-call discipline, visible fallback,
  and deterministic/LLM parity evals;
- **13B.5:** typed conditional evidence missions such as
  `go straight until you see a blue door`.
- **13B.5n:** LLM-owned semantic normalization with strict typed motor steps, manifest-bound
  handles, reject→retry→clarify, and no downstream motor parsing.
- **13B.6:** typed mission termination policies, substrate-owned action preflight, normalized
  action outcomes/effects, and composable conditional mission sequence steps.

The 13B.1 freshness work has since been connected to the live hot path:

- `ObservationClaim` carries freshness and `last_observed_tick`;
- Cortex treats `current` and `unverifiable` as usable retained belief, and treats `stale` and
  `unknown` as absent;
- target claims stop being refreshed when the target leaves FOV, so they can age honestly;
- passable-cell belief persists across look-away but expires through the same step-based TTL
  instead of accumulating forever.

The later claim-unification pass collapsed `ObservationClaim`/`ExecutionClaim` into the single
`ClaimRecord` type and moved the cortex belief loop onto one mission-scoped store
(`OperationalMemory.claims`) shared with the `RepresentationStore`, closing the intra-task-storage
and mission-clock debt: belief now persists across `run_episode` task runs and decays across a
mission, while a new task targeting a different object stales the prior grounding observations
through the freshness model rather than contaminating the new target. Uniform decay and the
separate Sense-side occupancy decay site remain explicit debt documented in
[blueprint.md](blueprint.md#freshness-decay--known-debt-phase-13b-claim-decay-on-the-cortex-loop)
and in the 13B.1 record below.

The current 13B.5 runtime:

1. `MissionCortex` constructs a `MissionContract` carrying a validated `ProcedureRecipe`,
   parameters, and exact required capabilities.
2. Readiness validates the sensing, action, and task handles.
3. An `ExecutionTicket` preserves the approved contract.
4. Sense produces fresh target evidence.
5. Cortex evaluates the stop claim and issues at most one `ExecutionContract`.
6. Spine executes only that contract.
7. Cortex senses again before another action.
8. Success, budget exhaustion, and movement `no_progress` terminate finitely.

This is **not** autonomous search. The procedure may execute only the operator-authorized action.

Pulled-forward Phase 14 object-parametric slice:

- `OperationalContext.object_vocabulary` and `PlanningSemantics` now drive deterministic
  parsing, LLM tool schemas, task handles, grounding handles, mission continuations, and
  station task-plan construction;
- exact manifest handles remain the capability authority, so registering an object word does
  not fabricate executable support;
- active claims expose an object-generic view while preserving the legacy
  `ranked_scene_doors` field for compatibility.

### Verification Baseline

Last verified against the current Phase 13B hot path, including object-parametric routing and
claim decay:

- `python evals/eval_master.py`: **88/88** (offline; includes the understanding, mission
  termination, and persistent-representation lanes)
- `python evals/eval_master.py --suite orpi`: **10/10**
- `python evals/eval_master.py --suite cleanup`: **30/30**
- `python evals/eval_master.py --suite llm_path`: **8/8**
- `python evals/eval_master.py --suite live_llm`: **2 scripts** when a live backend is configured;
  the selection lane fails on selection, architecture, rejected-output, dispatch, or observed
  behavior errors as well as harness/transport failure
- `python -m pytest -q tests`: **465 passed**, 1 warning, 12 subtests passed (includes the
  exact atomic-hybrid incident, zero-actuation safety bar, live-contract mutation bars, 13B.6
  termination bars, and 13B.7 persistent-representation/recovery bars)

The deterministic gate runs without the live LLM key. The `live_llm` lane is opt-in and is not
part of the offline release gate. The corrected operator-run 20-case OpenRouter lane on 2026-07-15
had healthy infrastructure but failed model qualification: **9 retries (45%)**, **5 terminal
schema rejections**, **29 attempts**, and **9/20 conformance errors (45%)**. Selection,
architecture, behavior, and union totals all equal nine, proving the observer no longer adds
test-double failures. The deterministic contract probe also fails if a fixture-mismatched or stale
artifact presents itself as current qualification.

The current direct-mission-tool-routing run on 2026-07-17 also had healthy infrastructure and
wrote its artifact/history: **5 retries (25%)**, **2 terminal schema rejections**, **25 attempts**,
and **12/20 conformance errors (60%)**. The decomposition is nine missed calls and three wrong
tools. Architecture and observed-behavior totals are ten each; their union with selection errors
is twelve. Crucially, both target-visible conditional missions passed through the new narrow
mission ingress. The remaining conditional failures are the two wall-exit paraphrases choosing
the general operator tool, alongside compound/sequence, scene-query, and bare-action model errors.

The 2026-07-18 structured-behavior rerun supersedes that result for current qualification. One
intermediate run was invalidated because the target-visible cases used an unsuitable generic
seed-0 episode, where straight motion correctly reached a wall before the blue target became
visible. In the authored seed-8 episode, both blue-door paraphrases now complete after exactly one
action with matching target and terminal evidence. The healthy 20-case run recorded **7 retries
(35%)**, **3 terminal schema rejections**, **27 attempts**, and **14/20 conformance errors (70%)**.
The visible-target family is fully green under the stronger observer; gpt-4o-mini still fails
overall qualification, including both wall-exit paraphrases.

## Immediate Next Work

### 13B.6 - Mission Termination And Action Outcomes

Status: **complete (2026-07-14)**.

Before this slice, the 13B.5 contract had one string `success_condition` plus task parameters
such as `stop_claim=target_visible`. Wall handling was narrower: after a movement attempt,
Cortex compared the new pose with the previous pose and reported `no_progress`.

The 2026-07-10 eval-architecture investigation sharpened this boundary: guarded motion existed,
but `target_visible` was the only wired evidence predicate and there was no normalized
wall-reached/forward-blocked outcome. Therefore “go forward until you reach the wall” was
correctly scored as abstention/clarification before this slice. It is now an executable
conditional mission whose explicit `blocked` outcome means success. See
[eval_architecture_correction.md](eval_architecture_correction.md).

That behavior was finite, but it was not the general contract needed:

- success and interruption are different concepts;
- `ExecutionContract.stop_conditions` are descriptive and are not evaluated by Spine;
- primitive preconditions and validation hooks are registered but are not a general runtime
  preflight system;
- unchanged pose is a reasonable movement signal but is wrong for `toggle`, `pickup`, or `drop`;
- loop limits, environment termination, controller faults, and operator cancellation need typed
  terminal outcomes.

Target semantics:

1. Gather fresh evidence.
2. Evaluate successful exit conditions.
3. Evaluate interrupt and safety conditions.
4. Run substrate-owned action preflight.
5. Authorize and execute one action.
6. Normalize the action outcome and verify its expected effects.
7. Repeat or terminate with an explicit typed result.

Implemented schema responsibilities:

- a typed mission termination policy;
- typed claim predicates for successful exits;
- typed interrupt conditions and dispositions;
- substrate-owned action preflight;
- action-specific expected effects and normalized outcomes.

The red bars froze the smallest useful shape as `MissionTerminationPolicy`, `ClaimPredicate`,
`ActionPreflight`, `ActionOutcome`, and `MissionOutcome`.

Required examples:

**Go straight until the blue door is visible**

- success: fresh `target_visible == true`;
- interrupt: `move_forward` is blocked;
- limits: budget/runtime exhaustion;
- search/replan authority: none.

**Go straight until the blue door is visible or a wall is reached**

- success: either `target_visible == true` or forward motion is blocked;
- the wall is successful only because the operator explicitly named it as an exit.

**Toggle until the door is open**

- success: fresh `door_state == open`;
- interrupt: not toggleable or controller failure;
- progress is an object-state change, not a pose change.

Red bars before production edits:

- initial success causes zero actuation;
- visible blockage halts before environment actuation when preflight can prove it;
- a post-action blocked report halts immediately;
- a newly satisfied target condition wins before another action;
- budget, runtime limit, environment termination, and controller failure are typed;
- non-motion actions do not inherit movement-specific `no_progress`;
- partial and full observability produce equivalent terminal semantics;
- deterministic and LLM routes construct equivalent contracts.

Acceptance record:

- success predicates are evaluated from fresh evidence before action and initial success causes
  zero actuation;
- visible preflight rejection occurs before environment actuation, while post-action block,
  missing effect, environment termination/truncation, controller failure, budget, runtime, and
  operator cancellation each have typed outcomes;
- outcome policies are exhaustive: every non-`executed` action outcome is classified exactly
  once as success or interrupt, and `executed` cannot itself terminate a mission;
- non-motion actions verify their own object/inventory effects and do not inherit pose-based
  `no_progress` inference;
- explicit wall exits work under both partial and full observability;
- deterministic and LLM paths construct equivalent policies;
- “turn left twice and go straight till you see a yellow door” executes the conditional mission
  as a sequence step;
- `python -m pytest -q tests`: **430 passed**, 1 warning, 12 subtests passed;
- `python evals/eval_master.py`: **84/84 passed**;
- final live selection lane: **7 retries / 14 cases (50%)**, **6 terminal schema rejections**,
  **21 transport attempts**, **7/14 errors** (six missed calls, one wrong tool). The append-only
  history captures the run; variance remains the accepted LLM-normalization-quality debt.

Direct-ingress addendum (2026-07-15): `MissionContractRequest` is now a distinct narrow compiler
output selected by `submit_mission_contract`; `MissionCortex.plan_mission_contract` materializes
the executable contract and `build_mission_request_plan` constructs readiness without an
`OperatorIntent` intermediary. Capability handles and exhaustive interrupts are deterministic
closure, not model-authored duplication. The legacy conditional intent route is absent from
production code and guarded by static/schema/parser red bars. Offline re-acceptance: **458 pytest
and 12 subtests, 86/86 evals**. The first operator-local live attempt (2026-07-17) reached
OpenRouter, but the provider rejected every request before inference because the mission tool
schema used unsupported `uniqueItems`. The lane correctly treated this as infrastructure failure
and did not write its artifact or history. Red-bar coverage now excludes that keyword from the
provider schema while preserving duplicate rejection in the local parser. Corrected live
remeasurement then completed with healthy infrastructure: **5 retries**, **2 terminal schema
rejections**, **25 attempts**, and **12/20 conformance errors**. The artifact and append-only
history were written; gpt-4o-mini still does not qualify.

### 13B.7 - Bounded Evidence Gathering And Deterministic Meta-Primitives

Status: **in progress; persistent-representation foundation landed 2026-07-14**.

The first live pressure case was MiniGrid-GoToDoor-16x16 seed 8: after the blue door left the
field of view, the observation claim and the independently Sense-owned passability cache both
aged out under the same 16-step TTL. Cortex then dropped `target_location`, treated
`no_path_found` as an unhandled report, and fell back to repeated turning. The existing unit test
even encoded that behavior as correct.

The red bars now enforce the missing separation:

- a transient observation may honestly decay to `unknown` without erasing a procedure-declared
  mission belief;
- retained claim values are opaque to Cortex, demonstrated with both MiniGrid target state and
  an AI2-THOR-style `inside(mug, cabinet)` relation;
- procedure `retained_claims` must exactly match the task semantics record, so an LLM cannot mint
  retention policy;
- MiniGrid owns the validity of its static topology: cells persist until contradictory substrate
  evidence or episode reset, while dynamic substrates may declare different invalidation rules;
- a substrate may return a typed `EvidenceAcquisitionPlan`; Cortex authorizes its typed actions,
  counts them, and terminates with `evidence_unavailable` at the declared bound rather than
  spinning;
- ordinary failed execution reports now close the task unless they carry such an authorized
  recovery plan.

Acceptance for this foundation: the original target observation becomes `unknown` while its
mission belief remains usable; recovery is bounded in the deterministic architecture probe; the
seed-8 post-movement reproduction reaches the blue door in 7 loops; **434 pytest + 12 subtests**
and **85/85 evals** pass. This does not complete the broader 13B.7 scope below.

Add `search_allowed` procedures that may choose evidence-gathering actions only when the operator
grants that scope. Initial deterministic meta-primitives remain:

- `searched_region`
- `reachability`
- `behind`

They infer claims from observed claims and must not invoke an LLM inside the runtime loop.

Acceptance boundary:

- `visible_only` asks for help when evidence is absent;
- `search_allowed` executes a bounded typed evidence-gathering plan;
- search actions, coverage, limits, and completion evidence are represented in the plan and trace;
- no phrase-specific search branch or unbounded spin.

### 13C - Curriculum, Knowledge Reuse, And MTBCI

Status: **planned after 13B**.

- run a partial-observability curriculum across the MiniGrid size ladder;
- measure scoped knowledge and plan reuse;
- track mean turns between clarification/intervention;
- demonstrate improved reuse without weakening evidence or authority gates.

## Standing Architecture Decisions

- The Operator Station defaults to the LLM compiler for unresolved semantic input.
- Deterministic routes are bounded to controls, continuations, exact compatibility patterns,
  cache hits, and explicit fallback.
- LLM output is a strict typed decision, never executable prose.
- LLM and deterministic outputs converge before authority through canonicalization,
  `IntentVerifier`, planning, readiness, deterministic dispatch, and tickets.
- Fallback is allowed for availability but must be visible in logs, compiler history, and eval
  provenance.
- No LLM calls are allowed inside the rendered/runtime control loop.
- `OperatorIntent` is not an execution plan.
- `RequestPlan` and `ReadinessGraph` are the execution-control plane.
- Side effects require `ExecutionTicket`, `RawMotorTicket`, or `MemoryWriteTicket`.
- Observation claims are evidence, not durable operator truth.
- Search and replanning require explicit authority.
- Operator-station de-bloat is parked until Phase 16.

## Phase Index

| Phase | Status | Outcome |
|---|---|---|
| 0-6 | complete | MiniGrid vertical slice, typed runtime, cache/prewarm, CLI station, episodic references |
| 7-9 | complete | intent/readiness/synthesis, abstraction hierarchy, typed authority and representation gates |
| 10 | complete | first-cut context, domain, runtime-package, orchestrator, and primitive-assembly boundaries |
| 11 | complete | Cortex-owned mission flow, hostile mission ladder, architecture surgery |
| 12 | complete | MiniGrid ORPI v0.1 contract/manifest/procedure/trace boundary |
| 12D | complete | ORPI consolidation, labelled-episode completion, coupling audit |
| 13A | complete | steerable cognition core and supporting cleanup |
| 13B.1-13B.6 | complete | partial observability, evidence readiness, LLM parity, conditional execution, typed termination and action outcomes |
| 13B.7 | active | persistent representation/bounded recovery foundation landed; general meta-primitives remain |
| 13C | planned | curriculum, scoped reuse, MTBCI |
| 14 | later | remaining cheap substrate-leak removal and AI2-THOR spike |
| 15 | later | committed second-substrate port and ORPI v1 freeze |
| 16 | later | operational hardening and station decomposition |
| 17 | later | capability stress and adversarial hardening |

## Detailed Phase Record

The records below preserve six things:

- **Pressure:** the operator outcome or architectural failure that motivated the work.
- **Decision:** the boundary or representation chosen, including rejected shortcuts.
- **Implementation:** the concrete types, modules, routes, and probes that landed.
- **Discoveries:** assumptions disproved while working against the real code.
- **Regressions fixed:** bugs that revealed a missing architectural guarantee.
- **Carry:** debt intentionally left for a later phase.

## Phases 0-6 - Establishing The Vertical Slice

### Phase 0 - MiniGrid Smoke Test

**Pressure:** prove the environment wrapper, observation, action, render, and reset loop before
claiming any cognition architecture.

**Decision:** keep the first proof deliberately narrow. MiniGrid is a stress substrate, not the
product ontology.

**Implementation:** basic environment creation, sensing, action stepping, rendering, and a simple
GoToDoor task.

**Carry:** no typed compiler boundary, no runtime separation, and no reusable execution plan yet.

### Phase 1 - Cortex, Sense, And Spine Runtime Split

**Pressure:** a single loop that both interprets and executes would make later LLM integration
unsafe and impossible to cache.

**Decision:** establish architecture-native roles early:

- Sense converts substrate observations into evidence.
- Cortex owns procedure progress and chooses what should happen next.
- Spine executes a selected skill and reports the result.

**Implementation:** typed world samples, operational evidence, percepts, execution contracts, and
execution reports.

**Carry:** the split was architectural but still MiniGrid-bound in its concrete implementations.

### Phase 2 - Typed LLM Compiler Boundary

**Pressure:** an LLM that emits executable prose or raw environment actions would collapse intent,
planning, and authority.

**Decision:** the model compiles schema objects only. Deterministic code validates and executes.
Unknown primitives fail closed or fall back visibly.

**Implementation:** typed task, procedure, sense-plan, and skill-plan compilation.

**Carry:** semantic preservation and capability-aware readiness were not yet mature.

### Phase 3 - JIT Cache And Prewarm

**Pressure:** live model calls or compile misses inside a rendered control loop are nondeterministic
and too slow.

**Decision:** compile and prewarm before motion; runtime consumes cached templates only.

**Implementation:** procedure, sense, and skill template cache keys; startup/JIT prewarm; runtime
instrumentation for LLM calls and cache misses.

**Acceptance:** the rendered golden path reports zero runtime LLM calls and zero runtime cache
misses.

### Phase 4 - Same-Task Scale Pressure

**Pressure:** confirm the architecture was not accidentally fitted to one small grid.

**Implementation:** the same `go_to_object` task family was exercised on larger GoToDoor
environments without changing the cognitive structure.

### Phase 5 - Operator Station

**Pressure:** expose a real interactive surface so status, memory, clarification, execution, and
render continuity could be tested as one session.

**Implementation:** `OperatorStationSession` and `run_operator_station.py`.

**Discovery:** the station became the fastest place to add behavior and therefore accumulated
responsibilities faster than the architecture intended. That debt later drove Phases 9-11 and the
banked Phase 16 decomposition.

### Phase 6 - Memory-Grounded References And Live Episode Continuity

**Pressure:** operators need durable facts and episodic references such as "go there again" without
recompiling the world from scratch.

**Implementation:** delivery-target knowledge, `last_target`, `last_task`, and
`last_successful_instruction`.

**Important later regression:** preview motion and task execution initially used lifecycle paths
that could reset/recreate the environment at task admission. The accepted continuity rule became:

- preview, motor commands, idle sensing, and tasks share one live adapter;
- starting a task uses the current pose and does not call `adapter.reset()`;
- typed `reset` is the explicit episode boundary;
- `Ctrl+C` is the synchronous interruption/exit mechanism.

That fix intentionally did not introduce concurrency, a new episode schema, or autonomous search.

## Phase 7 - Intent, Grounding, Readiness, And Safe Synthesis

**Pressure:** natural language requests were richer than direct task strings. The system needed to
represent selectors, relational grounding, capability gaps, and clarification without silently
choosing a nearby action.

**Decision:** split interpretation from execution control:

- `OperatorIntent` describes the request.
- `TargetSelector` and `GroundingQueryPlan` describe what must be grounded.
- `CapabilityRegistry` and `CapabilityMatcher` decide whether exact handles exist.
- `CapabilityArbitrator` decides clarify, synthesize, substitute, or refuse.
- `RequestPlan` and `ReadinessGraph` become the actual execution-control plane.

**Implementation:** typed selectors, ranked/closest queries, capability matching, arbitration,
query-only synthesis scaffolding, request-plan steps, readiness nodes, and explicit blocking
verdicts.

**Semantic-normalization discovery:** valid schemas can still invert intent. Superlatives,
ordinals, cardinality, metric choice, and negation therefore needed deterministic preservation.
`IntentVerifier` was introduced so "farthest" cannot silently become "closest" and "all" cannot
become one candidate.

**Bug-fix context:** indirect phrasing and superlatives repeatedly exposed divergence between
regex and LLM routes. The durable lesson was not to add more phrase patches; both routes must
normalize into the same typed intent and exact capability requirements.

## Phase 8 - Operational Adaptation And Abstraction Hierarchy

**Pressure:** the system needed to reason about reuse, environment change, mismatch, named
procedures, and multi-level goals rather than treating every turn as isolated text.

**Implementation:**

- environment identity and assumptions;
- plan reuse and cross-session transfer;
- stale-claim detection and mismatch repair;
- named concepts and command registry;
- typed claims and mission contracts;
- five levels: primitive, command/template, procedure, grounded task, mission/goal.

**Claims decision:** facts, beliefs, hypotheses, observations, operator assertions, execution
results, and procedures need one custody model even if their storage remains transitional.
Authority, scope, confidence, provenance, freshness, and invalidation are the meaningful axes.

**Carry:** the station and readiness paths still consumed several storage pockets directly.

## Phase 9 - Authority And Structural Enforcement

### Phase 9A - Immediate Readiness And Safety Leaks

**Pressure:** some commands could reach execution without the full readiness/authority story.

**Decision:** no command shape or model output is authority by itself.

### Phase 9B - Primitive Contracts

**Implementation:** primitive metadata expanded to preconditions, postconditions, required and
produced claims, frames, units, safety class, authority level, failure modes, validation hooks, and
substrate fingerprints.

**Reasoning:** a primitive may exist and still be unsafe or inapplicable. Readiness must check its
contract, not only its name.

### Phase 9C - Structured Selection Objectives

**Pressure:** scattered vocabulary checks could not reliably preserve ranked selection intent.

**Implementation:** `SelectionObjective` captures attribute, maximum/minimum direction, ordinal,
and metric.

### Phase 9D - Typed Command And Side-Effect Authority

**Implementation:**

- `CorticalEnvelope` wraps the turn;
- `ApprovedCommand` is the typed command decision;
- `CommandResult` preserves the trace;
- `ExecutionTicket` gates task/runtime entry;
- `RawMotorTicket` gates explicit low-level movement;
- `MemoryWriteTicket` gates durable operator-claim mutation.

**Decision:** query answers and refusals may not need side-effect tickets, but they still need the
typed plan/readiness/command chain.

### Phase 9E - Block, Schema, And Knowledge Gates

**Pressure:** typed objects existed, but direct cross-block mutation and loose dictionaries could
still bypass them.

**Decision:** enforce three gates:

1. **Block gate:** station, Cortex, Sense, Spine, readiness, knowledge, and substrate boundaries
   have explicit ownership.
2. **Schema gate:** authority and control cross boundaries through typed messages.
3. **Knowledge gate:** claims, procedures, and provenance flow through one representation surface.

**Implementation:** `ClaimRecord`, `KnowledgeSnapshot`, `RepresentationStore`, representation-
backed active claims, request-plan/readiness provenance, and probes against direct station writes
to knowledge, episodic memory, and scene state.

**Rejected shortcut:** adding a large world-model or ontology subsystem. Existing claims and
representation were kept until evals prove they are too lossy.

## Phase 10 - First-Cut Extraction Boundaries

Phase 10 was not a file-size campaign. It extracted only the boundaries required to stop
substrate and authority logic from being born inside the station.

### 10A - CommandAuthority

**Purpose:** move "what happened this turn?" construction out of the facade.

**Implementation:** `command_authority.py` owns envelope, approved-command, command-result, and
trace construction. Station compatibility methods delegate.

### 10B - SideEffectAuthority

**Purpose:** give ticket minting one owner.

**Implementation:** `side_effect_authority.py` mints execution, raw-motor, sense, and memory-write
authority from validated plans/readiness.

### 10C - SubstrateAdapter

**Purpose:** move MiniGrid HOW out of the station.

**Implementation:** architecture-level `SubstrateAdapter`, concrete
`MiniGridSubstrateAdapter`, and adapter-owned sense/spine/runtime/render/reset/prewarm paths.

**Discovery:** construction still assembled MiniGrid pieces inside the station, so an adapter
interface alone was insufficient.

### 10D - OperationalContext

**Decision:** separate HOW from MEANING:

- `SubstrateAdapter` owns sensing, action, planning, control, environment calls, rendering, and
  validation hooks.
- `OperationalContext` owns object/attribute vocabulary, task families, references, grounding
  semantics, claim/display rules, environment identity fields, and procedure hints.

**Implementation:** typed context, MiniGrid context profile, compact context slices, and stable
context fingerprint.

### 10E - Domain Helper

**Purpose:** move obvious color/object parsing, labels, metric answers, and grounding display out
of orchestration.

**Implementation:** context-bound `MiniGridDomainHelper`.

**Discovery:** extraction of helpers did not by itself make behavior parametric; deeper compiler
and station paths still contained door-shaped assumptions. That later became Phase 14 work.

### 10F - TurnOrchestrator

**Purpose:** isolate one operator turn through pending state, intent, plan, readiness, command,
ticket, and result.

**Implementation:** top-level routing and pending clarification moved to `TurnOrchestrator`.

**Discovery:** the orchestrator still reached deeply into station-private methods. Moving methods
without moving state would multiply coupling. This became the central premise of the Phase 16
state-first decomposition.

### 10G - RuntimePackage

**Purpose:** make the station injectable with a substrate/context/helper/registry bundle.

**Implementation:** `RuntimePackage`, MiniGrid factory, and a non-MiniGrid injected fixture.

**Decision:** the fixture was only the proof vehicle. The architectural outcome was
substrate-neutral construction.

### 10H - PlanningSemantics

**Pressure:** planner and verifier still constructed MiniGrid-specific grounding handles.

**Implementation:** `PlanningSemantics` derives object vocabulary, metrics, pluralization,
capability handles, ranked claim outputs, and preservation signals from `OperationalContext`.
`RequestPlanner` and `IntentVerifier` accept the same bound semantics.

**Discovery:** the LLM compiler profile and deeper station paths remained object-specific. The
control-plane boundary was clean enough to proceed, but full vocabulary parameterization remained
future work.

### 10I - Operator-Defined Query Primitive Assembly

**Pressure:** the project goal includes just-in-time capability construction. Requests such as
"define convenientDistance as min(euclidean, manhattan)" could not remain unsupported.

**Decision:** start with pure query/grounding primitives only:

- structured formulas, never arbitrary operator code;
- dependency handles checked by readiness;
- operator approval required;
- deterministic fixtures validate the callable;
- registry promotion happens only after validation;
- the new primitive cannot authorize actuation by itself.

**Implementation:** `PrimitiveDefinitionRequest`, dependency planning, proposal/approval flow,
formula assembler, validation, dynamic registry insertion, context metric registration, ticketed
knowledge record, and inline use in later ranked tasks.

**Representative pressure cases:** min/max/sum, Euclidean modulo a constant, rejected proposals,
and unsafe expressions attempting to mix movement into a query metric.

**Discovery:** inline metric-plus-task requests were compound missions. Letting the station parse,
register, resume, and dispatch them flattened mission reason and authority. That triggered Phase
11.

## Phase 11 - Mission Ownership And Architecture Surgery

### Phase 11 - Mission Flow And Architecture Surgery

Status: **complete**.

### 11A - Cortex-Owned Inline Mission Flow

**Pressure:** an inline derived metric task could collapse to "go to the yellow door" and lose why
that target was selected.

**Decision:** compound work belongs to Cortex and must preserve lineage:

1. typed primitive definition;
2. dependency/readiness work;
3. evidence/ranking;
4. ordinal/selection claim;
5. task execution;
6. final ticket carrying parent mission provenance.

**Implementation:** `MissionCortex`, expanded `MissionExecutionPlan`, mission id,
parent-request id, provenance, continuation intent/plan/graph, and child tickets.

The concrete landing sites were `jeenom/mission_cortex.py`,
`evals/claim_custody_mission_flow_probe.py`, and `tests/test_mission_flow.py`.
The probe also guards against station-local resume payloads and requires the final
`ExecutionTicket` to retain mission lineage.

### 11B - Hostile Primitive And Mission Eval Ladder

**Pressure:** the eval suite was heavily deterministic/regex-shaped and could pass while the real
LLM or paraphrased operator path regressed.

**Decision:** test architecture roles through paraphrase matrices before production fixes.

The hostile ladder covered:

- front-cell Sense questions with no motion;
- explicit low-level Spine actions with `RawMotorTicket`;
- named query procedure teaching and recall through representation;
- multi-action sequences with child lineage;
- conditional Sense-before-Spine gating;
- ranked distance paraphrases;
- compound derived-metric missions;
- negative controls for ambiguous, unsupported, or random-policy requests.

**Acceptance rule:** equivalent surface language must converge to equivalent typed intent, plan,
readiness, claims, tickets, and outcome. An LLM-path feature without a fake-transport parity probe
does not count as implemented.

The focused artifacts were `evals/synthesis_primitive_ladder_probe.py` and
`tests/test_primitive_ladder.py`. Negative controls were as important as successful
paraphrases: ambiguous targets, unsupported pickup, and requests for random movement had to
clarify/refuse without minting task or raw-motor authority.

### 11C - Seven-Part Architecture Surgery

This was a strict sequence, each operation behind a red bar:

1. **Import partition and domain purge:** domain vocabulary registration replaced schema-level
   door comparisons; `GroundedDoorEntry` became `GroundedObjectEntry`; substrate constants moved
   behind domain registration.
2. **Dispatch extraction:** operator-intent dispatch moved to `TurnOrchestrator`.
3. **Knowledge-type routing:** the large intent-type chain collapsed into claim, procedure,
   provenance, action, and control paths.
4. **IntentCache:** bounded fast-path NLU moved into one cache/compatibility home and still passed
   through verification/dispatch.
5. **One readiness gate:** the shadow `Readiness` class was deleted; `ReadinessGraph` remained the
   real gate.
6. **Capability-based eval names:** evals were renamed around the contract they protect rather
   than archaeological phase numbers.
7. **Hardware-facing schema fields:** claim validity, postcondition checker, mission risk/cadence,
   and typed failure outcome fields were added.

**Decision:** no rewrite and no new feature work during the surgery. Preserve behavior while
removing alternative authority paths.

## Phase 12 - ORPI v0.1

The detailed interface is in [orpi_spec.md](orpi_spec.md).

### Phase 12 And 12D - ORPI v0.1

Status: **complete for MiniGrid**.

### 12A - Contract, Manifest, And Trace Boundary

**Pressure:** JEENOM needed an embodiment interface that exposes capabilities to cognition and
emits supervision/audit traces from cognition.

**Decision:** ORPI has two halves:

- inbound contract/manifest/procedure capabilities;
- outbound `LabelledEpisode` traces with intent, grounding, plan, authority, execution,
  verification, attribution, and steering.

### 12B - Procedures And Taxonomy Compatibility

**Decision:** expose OEM-vouched procedures without creating a second recipe hierarchy.
`OrpiProcedure` is an interface view over existing recipes and expands to primitive handles before
authority checks.

The ORPI classes are `sense | actuation | meta`, but v0.1 keeps a compatibility bridge from legacy
implementation layers until a second substrate proves the taxonomy.

### 12C - Knowledge Scope

**Implementation:** `site | embodiment | universal` scope, `KnowledgeChannel` writer policy,
labelled-episode KB writes, and per-scope reuse counters.

**Discovery:** `universal` is structurally supported but mostly degenerate in MiniGrid because
real plans still name concrete primitives rather than pure effect vocabulary. A second substrate
is required to prove useful universal transfer.

### 12D - Consolidation And Leak Audit

**Purpose:** close ORPI v0.1 without mixing substrate coupling and station bloat.

**Completed work:**

- unified the interface label at v0.1;
- corrected diagram trace ownership;
- wired named postcondition verification and failure-attribution mapping;
- classified substrate leaks by `{cheap | structural}` and
  `{curriculum-touching | not}`;
- moved MiniGrid grounding primitives out of the generic primitive library;
- derived ranked step ids from planning semantics.

**Crucial ordering decision:** substrate coupling is on the critical path to a second substrate;
station file size is not. Curriculum-touching leaks must be removed before the curriculum.
Non-curriculum leaks may wait for Phase 14. Station de-bloat remains Phase 16 and requires a
reviewed decomposition design first.

## Phase 13A - Constraint Steering And Supporting Cleanup

Status: **complete**.

### Phase 13A - Steering Core

Status: **complete**.

**Decision:** steering is a typed, separable constraint layer rather than prose mixed into task
intent.

`SteeringDirective` carries:

- budget;
- scope;
- risk;
- stopping rule.

The directive is attached at semantic verification only when coherent with an action intent.
Readiness treats insufficient risk authority as `needs_authorization`. Execution enforces the step
budget and emits typed `budget_exhausted`. `LabelledEpisode.steering` records the active directive.

### 13A.1 - Coordinate-System Abstraction

Status: **complete**.

**Pressure:** AI2-THOR preparation exposed integer-only 2D coordinates and hand-rolled distance
math across many files.

**Decision:** coordinate debt was distinct from station bloat and could be fixed immediately.

**Implementation:** `geometry.py`, N-dimensional Manhattan/Euclidean metrics, float-preserving
coordinate conversion, optional z coordinates, shared `.coord`/`.agent_coord`, and geometry-
backed synthesized primitive examples/validation.

**Regressions surfaced while testing:** uninitialized active steering on direct dispatch and a
stale ORPI version assertion.

### 13A.2 - Consolidation Spike

Status: **complete**.

The spike targeted the debt pattern "one concept hand-rolled in several files", not general
de-bloating.

#### 13A.2.1 - Fingerprint Helper

Status: **complete**.

Centralized canonical JSON, stable hashing, and fingerprints while preserving byte-for-byte cache
keys.

#### 13A.2.2 - Capability-Handle Grammar

Status: **complete for the scoped consolidation; remaining compiler-profile cleanup moved to
Phase 14**.

**Discovery:** the compiler's handle strings were entangled with the remaining object-vocabulary
leak. Only clean station construction sites were routed through `PlanningSemantics`; compiler
profile cleanup was deferred rather than forced into the wrong phase.

#### 13A.2.3 - Metric-Name Detection

Status: **complete for the behavior-preserving consolidation**.

Centralized behavior-preserving text detection while deliberately retaining behavior-laden default
metrics and supported lists. Euclidean-first behavior for ambiguous text was pinned rather than
accidentally changed.

#### 13A.2.4 - TurnState

Status: **complete**.

Moved the per-turn trace fields into one typed object while retaining compatibility properties.

**Architectural result:** the state map exposed that the station problem is state-first, not
method-first. This became the prerequisite design evidence for Phase 16.

### 13A.3 - Substrate Handle Routing Investigation

Status: **investigation complete; implementation folded into Phase 14**.

**Result:** effectively empty under the "routable now" constraint. Pulling more work forward would
have created churn that Phase 14 would redo. The work was folded into Phase 14.

### 13A.4 - Operator-Station Decomposition Design

Status: **complete as a design gate; implementation remains Phase 16**.

The accepted state model and service-boundary design is in
[blueprint.md](blueprint.md#operator-station-decomposition-design).

**Decision:** do not begin even the safe-leaf extractions. Partial observability, evidence
readiness, mission termination, bounded search, and second-substrate pressure must shape the
kernel first. `StationRuntime` is the seed of that kernel, not merely a collaborator bag.

## Phase 13B - Partial Observability And Evidence-Governed Execution

Status: **in progress; 13B.1-13B.6 complete, 13B.7 active**.

### 13B.1 - Claim Freshness

Status: **complete, including the later hot-path decay integration**.

**Pressure:** a single scene-fingerprint equality treated any agent motion as stale-world change.
Looking away from an observed object was indistinguishable from the world changing.

**Decision:** freshness and epistemic status stay separate. The freshness axis is:

| State | Meaning | Usable on hot path |
|---|---|---|
| `current` | supported by current observation | yes |
| `unverifiable` | previously observed, currently out of frame, world not known to have changed | yes, as retained belief |
| `stale` | invalidated by environment/world change | no |
| `unknown` | no usable claim remains after decay or absence | no |

Only spatial observation claims become `unverifiable` because of framing. Operator assertions,
facts, and procedures do not become unverifiable merely because the agent looks away.

**Transition decisions:**

- current + leaves view -> unverifiable;
- current + remains in view -> current;
- unverifiable + re-observed before decay -> current;
- unverifiable + unseen past TTL -> unknown;
- environment/world mutation -> stale;
- unknown + re-observation -> a new current grounding, not restoration of dead authority.

**Later hot-path implementation:** `ObservationClaim` gained freshness and
`last_observed_tick`; Cortex reads current/unverifiable claims and treats stale/unknown as absent.
`world_sample.step_count` drives decay. Sense stops refreshing target location when the target is
out of FOV, allowing the retained claim to age. Passable-cell belief persists with the same TTL
and expires rather than unioning forever.

**Concrete implementation surface:**

- `jeenom/claim_freshness.py` owns `UNVERIFIABLE_DECAY_STEPS`, `ClaimTTL`,
  `framing_satisfiable`, and `next_freshness`;
- `ClaimTTL` supports eternal, timed, and conditional validity, but the live decay edge currently
  uses the timed step budget;
- `ObservationClaim.last_observed_tick` records the substrate step at which supporting evidence
  was last in frame;
- `tests/test_claim_freshness.py` pins the state machine;
- `evals/claim_custody_unverifiable_freshness_probe.py` graduated from an expected red bar into
  the architecture gate;
- `tests/test_claim_freshness_hotpath.py`, `tests/test_claim_decay_on_loop.py`,
  `tests/test_target_belief_decay_on_loop.py`, and `tests/test_occupancy_belief_decay.py` protect
  the live integration and retained-map expiry.

The TTL constant is a tuning parameter, not an interface contract. Tests import the constant
rather than duplicating its current value.

**Deliberate debt:**

- uniform observation decay rate (still open);
- occupancy belief decays in Sense because planning consumes it before Cortex, leaving a second,
  Sense-side decay site (still open — deliberately deferred by the claim-unification pass below).

The intra-task Cortex claim store and the mission-clock dependency were **closed by claim
unification** (see the record below).

### Claim Unification — One Claim Type, One Mission-Scoped Store

Status: **complete**.

**Pressure:** two claim types (`ObservationClaim` hot-path, `ClaimRecord` representation) and two
stores (cortex `_claims` rebuilt per task, `RepresentationStore._claims`) duplicated the claim
custody model and made the intra-task-decay and mission-clock debt unfixable: belief was
reconstructed per `run_episode`, so decay could not span a mission.

**Decision:** the systemic unit is the store, not just the type. `ClaimRecord` becomes the single
claim type; the hot-path belief store and the representation store become one mission-scoped store
on `OperationalMemory.claims`, shared by reference. Belief is cleared only on a typed reset.
`ExecutionClaim` was dead and was deleted (folded by deletion; `kind="execution"` remains in the
enum).

**Implementation:**

- `ClaimRecord` gained `last_observed_tick`; cortex observations are authored as
  `kind="observation"`, `scope="grounding"`, `authority="sense"`;
- `OperationalMemory.claims` is the one store; `Cortex._claims` and `RepresentationStore._claims`
  are properties over it (same dict);
- `reset_episode` clears the store only on the typed-reset path
  (`clear_reference_context=True`); task admission preserves belief;
- the decay loop is **kind-aware** — only observations age, so durable claims (operator
  assertions, facts, procedures) sharing the store never decay from look-away (the merge's safety
  property);
- a new task whose resolved target context differs stales the prior grounding observations
  (they carry a `target_context` provenance stamp), preventing different-target contamination
  while preserving same-target continuity ("repeat the last task");
- prewarm warms the `{step}:idle` variants a warm start can begin on, so retained belief never
  forces a compile in the rendered loop.

**Regressions surfaced and fixed while testing:**

- different-target tasks on one session read the prior task's residual `target_location`
  (`go to the red door` then `go to the farthest door`) — fixed by grounding-context staling;
- a warm-start first tick landed on a non-`locate_object` step whose `:idle` sense template was
  unwarmed, causing one render-loop compile — fixed by prewarm warm-start coverage.

**Acceptance:** `tests/test_claim_unification.py` pins the unified type, the single store, the
typed-reset boundary, the durable-claim safety property, and grounding-context staling.
`evals/claim_custody_typed_claims_probe.py` was rewritten to assert the unified type (it had
pinned the now-reversed `ObservationClaim` duplication). Full gate green:
`pytest` 366, `eval_master` 78/78, orpi 10/10, cleanup 30/30, llm_path 5/5.

**Carry:** uniform decay and the Sense-side occupancy decay site remain (above).

### 13B.2 - Native MiniGrid FOV And Eval Lanes

Status: **complete**.

**Pressure:** human rendering could show the full grid while the agent's evidence should be
egocentric. Omniscient sensing would make partial-observability tests meaningless.

**Decision:** separate:

- full-observability evals for regression and architecture parity;
- partial-observability evals for FOV, unseen cells, evidence readiness, retained belief, and
  navigation.

Production partial sensing uses MiniGrid's native observation/FOV metadata, maps view coordinates
to global cells, and records visible/unseen sets. The agent must not answer global scene questions
from the human renderer.

**Concrete split:**

- `run_demo.build_env` creates the native partial-observation environment;
- `evals.harness.build_env` remains the legacy `FullyObsWrapper` lane;
- `evals.harness.build_partial_env` is the partial-observation lane;
- `build_minigrid_runtime_package(..., observability="full" | "partial")` makes the distinction
  explicit for station/session tests;
- `MiniGridAdapter` publishes pose, grid size, observation model, and visible-cell metadata;
- `MiniGridSense` projects local-view cells into global coordinates and creates occupancy only
  from observed cells;
- `SceneModel` and `WorldModelSample` carry the observation model and visibility boundary.

`evals/substrate_minigrid_fov_probe.py` is the boundary probe. The separate
`evals/substrate_partial_observability_navigation_probe.py` protects navigation/map behavior;
it is not interchangeable with the query/readiness probe.

**Navigation discovery:** using only the current FOV made passable knowledge disappear as the agent
turned, while unioning all observed cells forever would preserve incorrect beliefs. The accepted
model is persistence with freshness decay.

### 13B.3 - `needs_evidence` And Typed Clarification

Status: **complete**.

**Pressure:** an executable capability does not imply enough current evidence to answer or act.
Visible-only requests were either guessing or returning generic ambiguity.

**Implementation:** readiness gained `needs_evidence`; `ClarificationRequest` records prompt,
reason, resume kind, evidence scope, target, options, and provenance. Pending clarification carries
that typed request through the turn trace.

`RequestPlanStep.constraints` declares visible-only evidence dependencies, and readiness receives
a compact `evidence_state` so it can block a supported but currently unanswerable step before
execution. A new unrelated operator command cancels the pending evidence clarification instead of
being trapped by it. Raw motor movement refreshes the partial scene immediately so the next turn
uses the current point of view.

`evals/substrate_partial_observability_needs_evidence_probe.py` checks the schema, readiness
transition, pending state, operator response, and `LabelledEpisode.steering.pending_context`.

**Decision:** `visible_only` asks for help when evidence is absent. `search_allowed` is an explicit
future authority level, not permission to spin or explore by default.

### 13B.4 - LLM-Default Tool-Call Discipline And Parity

Status: **complete**.

**Pressure:** most evals exercised deterministic parsing while only a few forced the LLM path.
Regressions therefore appeared interactively even when the suite was green.

**Architecture decision:**

- unresolved semantic input defaults to `LLMCompiler`;
- the model emits a strict schema decision, never executable prose;
- deterministic controls, continuations, exact compatibility routes, and explicit fallback remain
  bounded;
- LLM and deterministic outputs converge through schema normalization, `IntentVerifier`, exact
  capability matching, planning, readiness, dispatch, and tickets;
- fallback must be visible.

**Eval lanes:**

- offline deterministic release gate;
- fake-transport `llm_path` matrix proving the LLM route and semantic parity;
- opt-in real `live_llm` probe.

`eval_master` removes `OPENROUTER_API_KEY` for every suite except `live_llm`, so the offline gate
cannot accidentally pay for or depend on a network call. The live probe skips without a key and
asserts stable structured facts: the LLM transport was used without fallback and the normalized
intent type is correct.

**Regressions that shaped this boundary:**

- a low `max_tokens` truncation caused malformed JSON and silent deterministic fallback;
- an LLM motor sequence such as "turn left twice and go forward once" was classified correctly
  but normalized into a task-sequence path that could not compile motor steps;
- a one-action motor sequence was rejected because execution incorrectly required two sequence
  entries;
- a visible door query reached a valid grounding plan but used a noncanonical answer field and
  dead-ended in result composition;
- LLM reason text was too tempting as a routing signal, so operator-facing behavior was restricted
  to structured fields.

**Fixes:** larger method budgets, visible fallback provenance, canonical answer-field aliases with
fail-closed unknown values, motor-sequence normalization, and parity probes for the real LLM route.

The truncation root cause was concrete: `compile_operator_intent` had a 256-token cap even though
the strict `OperatorIntent` schema emits a large complete object. The current method budgets are
1024 for `compile_operator_intent` and `compile_procedure`, and 768 for task, sense-plan,
skill-plan, and memory-update compilation. These are upper bounds, not requests to fill the
budget.

Answer-field repair lives at one parse chokepoint:
`schemas._ensure_canonical_answer_fields`. It maps conservative aliases such as
`distances -> distance` and `nearest -> closest`, preserves ordinal fields, and rejects unknown
values rather than letting them reach a dead-end composer. The corresponding tests are
`tests/test_answer_field_normalization.py`.

The LLM-path evidence is split deliberately:

- `evals/intent_fidelity_llm_path_parity_probe.py` proves route provenance and parity;
- `evals/intent_fidelity_llm_operator_matrix_probe.py` covers representative operator families
  and asserts that the advertised intent enum matches the schema;
- `evals/intent_fidelity_live_llm_probe.py` is the opt-in real-backend check;
- `tests/test_motor_sequence_single_step.py` pins the valid one-action repeated sequence.

**Threat-model decision:** these controls contain many model failures but are not a proof against
hostile prompts or crafted schema-valid side-effect attempts. The operator/backend remains
good-faith until Phase 17.

### Interactive Render And Episode Continuity Bug Fix

**Pressure:** after manual motor commands, starting a task could reset the environment, making
observed behavior look inconsistent and invalidating claims/pose continuity.

**Fix:** reuse the preview/task adapter with `skip_reset=True`; promote preview to task ownership;
typed `reset` closes adapters, clears episodic state, creates the fresh seeded environment, and
refreshes the scene; `Ctrl+C` closes the session cleanly.

**Scope fence:** spin/search prevention remained separate. Lifecycle repair did not add search
behavior.

### 13B.5 - Conditional Evidence MissionContract

Status: **complete**.

**Pressure:** "go straight until you see a blue door" must not become an unbounded repeated motor
command. The earlier "go to a blue door" behavior could look purposeful while actually relying on
a fixed search/spin loop and luck.

**Decision:** Cortex issues a mission contract that combines:

- a Sense primitive for the stop evidence;
- an operator-authorized Spine action primitive;
- a validated procedure that alternates fresh evidence and at most one action.

**Implemented flow:**

1. compile a narrow `MissionContractRequest` through `submit_mission_contract`;
2. `MissionCortex` materializes a `MissionContract` with procedure, target/action/stop parameters, and
   exact capabilities;
3. readiness validates sense, action, and task handles;
4. `ExecutionTicket` admits the approved mission;
5. Sense produces fresh target evidence;
6. Cortex checks the stop claim;
7. if false, Cortex issues one `ExecutionContract`;
8. Spine executes one action;
9. Cortex senses again before another action.

The first contract uses exact handles
`sensing.find_object_by_color_type`, the configured action handle such as
`action.move_forward`, and `task.act_until_evidence`. The task contract advertises actuation
authority, a validation hook, and finite `budget_exhausted` / `no_progress` failure modes.
`tests/test_conditional_mission_contract.py` protects the contract, readiness, zero-actuation
initial match, one-action cadence, live-pose continuity, and typed stuck result.

**Acceptance:** initial match causes zero actuation; false evidence permits one action; newly
visible target stops before the next action; deterministic and LLM routes build equivalent
contracts; current pose is preserved; budget and `no_progress` terminate finitely.

**Limit discovered:** unchanged pose is a movement-specific blockage signal, not a general action
outcome. Toggle, pickup, drop, controller faults, environment termination, and operator-defined
wall exits need typed mission termination and action outcomes. That is the next 13B slice.

### Pulled-Forward Phase 14 Slice - Parametric Object Types

Status: **complete for the scoped object-parametric routing slice**.

**Pressure:** door/key literals were scattered through generic compiler and station paths. Adding
another object type required edits across the kernel.

**Rejected proposal:** a new global `SUPPORTED_OBJECT_TYPES`. The repository already had the
correct sources of truth:

- `OperationalContext.object_vocabulary` for meaning;
- `PlanningSemantics` for handles/pluralization;
- exact `CapabilityRegistry`/manifest declarations for executable support.

A global list would create a second source of truth, and vocabulary registration alone must never
fabricate a capability.

**Implementation:** context-driven deterministic parsing, LLM tool schemas, task/grounding handles,
mission continuation, station plan construction, ranked display, mismatch checks, and generic
active-claim views. Exact manifest handles remain authoritative.

**Compatibility debt retained deliberately:** `ranked_scene_doors`, `ranked_doors`, `other_door`,
MiniGrid manifest declarations, validator fixtures, and illustrative prompts. Renaming those is a
cross-contract migration, not a string replacement.

### 13B.5t - Target Identity Threading (F13)

Status: **complete**.

**Pressure (F13):** when two objects are indistinguishable by description — same type, same colour,
e.g. two apples — the kernel correctly ranks them and picks one (say the nearest), then hands Sense
only a *re-description* ("the apple"). Sense re-grounds by description and returns the **first match
in scan order**, which need not be the object the kernel chose. On MiniGrid GoToDoor every object
has a unique colour, so the re-description round-trips losslessly and this never surfaced;
colourless objects (AI2-THOR apples) break it.

**Why it is a kernel bug, not a substrate/convention gap:** the identity is destroyed *inside the
brain*, before the body is ever told which target. No spine or substrate convention can recover an
identity it was never handed. The coordinates were not merely "dropped" at a few threading points —
they were structurally collapsed to an English string (`f"go to the {color} {object_type}"`) that
`compose_known_task` re-parses back into colour+type only. There was no structured target-identity
channel between grounding and Sense.

**Decision:** give every object an **adapter-minted `object_id`** — an opaque disambiguation handle
the kernel carries but never interprets — and thread the chosen object's id through a small
`target_ref` (`{"object_id": ...}`, with `coord` kept as a fallback) from grounding into the
`EvidenceFrame` context; Sense matches id-to-id, not by attributes. This is the architecturally-right
separation: **attributes are for selection, identity is for carry-through.** "Closest", "at this
point", "the second red door" are *selection queries* that resolve to an id; execution carries the
id. The substrate owns identity — MiniGrid mints its own (position is its only stable per-object
identity, since the world is static), AI2-THOR supplies native object ids — so the same kernel path
disambiguates two red doors on MiniGrid and two moving apples on AI2-THOR without change. `target_ref`
is a disambiguation hint kept distinct from the sensed `target_location` claim, so the freshness/decay
axis is untouched. It is stamped only when a valid grounding matches the task's colour+type, so a
stale grounding for a different request cannot mislabel the current one. Absent for the ordinary
unique-match case (zero behaviour change there).

**Rejected shortcut (and why the first cut was replaced):** the initial implementation stamped
`{"coord": (x, y)}` — but a coordinate is a positional *attribute*, not a stable identity, and the
kernel was *constructing* it, reaching into substrate geometry to fabricate an identity. That is the
exact leak this fix exists to close. On a static grid a coord and an id are behaviourally identical,
which is why it passed; it is wrong for a substrate where objects move. The id version makes the
kernel carry an opaque handle and moves identity-minting behind the adapter where it belongs.

**Red bar first (per stop rules):** `tests/test_target_identity_threading.py` places two
description-identical doors and asserts (a) the scenario is genuinely ambiguous without a hint,
(b) pointing `target_ref` at each door in turn grounds *that* door, and (c) the identity survives
the Cortex→Sense handoff through `EvidenceFrame.context`. Test (b)/(c) failed before the fix (Sense
returned the first door for both) and pass after.

**Implementation surface (identity minted at the adapter, carried opaquely by the kernel):**

- `jeenom/sense.py` (MiniGrid substrate layer): `_parse_grid_objects` mints an opaque `object_id`
  per object via `_mint_object_id` (position-derived, stable on the static grid); a substrate with
  native ids supplies its own here. `_find_object_by_color_type` matches the `target_ref` `object_id`
  first, then `coord`, then description (falling back when the chosen object is out of FOV or the
  world changed); `instantiate_template` binds `target_ref` from the merged context into the find
  primitive params; `_target_ref_object_id`/`_target_ref_coord` parse the hint;
- `jeenom/schemas.py`: `SceneObject` and `GroundedObjectEntry` gained an `object_id`, carried through
  `SceneModel.from_world_model_sample` and `GroundedObjectEntry.as_dict`;
- `jeenom/llm_compiler.py`: `canonical_task_params` gained an optional `target_ref`;
- `jeenom/operator_station.py`: grounding stamps `obj.object_id` onto each `GroundedObjectEntry`;
  `_stamp_target_ref` reads `active_claims.last_grounded_target` (still alive at ticket-mint time —
  it is nulled only once the task runs) and stamps `{"object_id": ..., "coord": ...}`; called once at
  the `_execution_ticket_from_plan` chokepoint; the run path restores `ticket.params["target_ref"]`
  after it re-composes the known task from the instruction string.

**AI2-THOR carry (Phase 14):** MiniGrid's `object_id` is position-derived because a static grid has
no motion to distinguish an id from a coordinate — so the id contract's most interesting property
(identity that survives motion) is dormant here and cannot be falsified until a moving-object
substrate exercises it. The kernel/Sense matching code is already substrate-neutral; only the
adapter's minting function changes for AI2-THOR (native `objectId`). The `coord` fallback in
`target_ref` is retained for paths/substrates where an id is unavailable.

**Acceptance:** `pytest` 380 passed + 12 subtests; `eval_master` full deterministic gate green.

### Selection-Fidelity Remediation And The Motor-Parse Anchor (2026-07-14)

The selection lane's 53.8% baseline decomposed into five issues; all fixed red-bar-first
(`tests/test_selection_remediation.py`, extensions to
`tests/test_motor_clause_semantic_preservation.py`):

1. **Motor step tokens** — `normalize_motor_step` canonicalizes `action:count`, space-form, and
   free-text steps in both dispatch branches; any unparseable step → clarification, never partial.
2. **Schema rejection ≠ availability** — `_compile_or_fallback` retries once with the validation
   error fed back, then falls back with `schema_rejected` provenance; the station answers that
   with a typed clarification instead of silently substituting deterministic semantics.
3. **Unsupported guards abstain** — the operator-intent prompt advertises the only wired stop
   predicate (`target_visible`) and instructs `unsupported` for unexpressible guards (wall).
4. **Baseline comparability** — artifact records the model id; `selection_fidelity_history.jsonl`
   is the append-only run history (a 53.8%→38.5% no-change swing motivated it).
5. **Scoring is behavioural** — the lane compares decoded actions (runtime's own normalizer),
   not token spelling; `motor_sequence`/all-motor `sequence_instruction` are one tool. A floor
   test pins that genuinely wrong actions still fail. Post-remediation live run: **0/13 errors**.

**The anchor (root-cause fix for the silent-loss family).** A second live incident
("turn left once, go straight twice and then tell me what do you see" → move_forward×1: comma
normalized away upstream, so the clause splitter had no connective, and the substring matcher
matched 'go straight' while borrowing the count word 'once' from the dropped turn) proved the
patched call sites shared one root: `parse_motor_command` fired when a clause *contained* a motor
phrase. It now fires only when it *is* one — the clause must be fully explained by one action
alias + its count expression + neutral filler (politeness/ordering/unit words); any residue
returns None and the clause falls through to compilation. The scrub set and the count extractor
must agree (bare number words, unit words `steps/cells/paces`, scaffolding `take/go`).
**Regression caught while fixing:** an existing sequence test passed only via the
schema-rejection→fallback substitution path (its fake payload omitted `clear_memory`); its
transport now emits a valid payload. Fabricated capability handles on read-only scene queries are
canonically stripped at the compile chokepoint (answer-field-alias precedent), so the premature
capability gate cannot arbitrate a junk handle into killing a scene question.

**Superseded by 13B.5n:** the remediation-era `normalize_motor_step` repair and read-only handle
strip were transitional defenses. They are now deleted: the model must emit typed motor steps,
and policy violations reject into retry/clarification instead of being repaired downstream.

### 13B.5n LLM Semantic-Normalization Layer And Synthesis Selector Fix (2026-07-14)

Status: **complete**. Implemented red-bar-first in `tests/test_selection_remediation.py` and
`tests/test_synthesis_selector.py`.

**Strict IR and policy boundary:** `MotorStep` owns the canonical `{action, count}` shape;
`action` is closed over `DIRECT_ACTION_SKILLS`, `count` is an integer >=1, and
`motor_sequence` rejects legacy `utterance_steps` strings. The OpenAI strict tool schema exposes
`motor_steps`; `SmokeTestCompiler` emits `MotorStep` objects directly. `status_query` remains
closed over `OPERATOR_STATUS_QUERIES`. `OperatorIntent.required_capability_policy` declares
station-local status queries as handle-free and grounded/other intents as manifest-bound;
`_normalize_compiler_output` validates the declaration and raises `SchemaValidationError` for
fabricated handles, so the existing schema reject→retry→typed clarification edge owns recovery.

**Parser shrink:** `normalize_motor_step` was deleted. `TurnOrchestrator` dispatches typed motor
steps directly and no longer interprets all-motor `sequence_instruction` strings. Station-side
motor parsing was deleted from the fallback guard, natural-sequence path, and heterogeneous
sequence runner. `parse_motor_command`/`parse_motor_clause` remain only in `llm_compiler.py` as
anchored full-clause format recognizers. `intent_fidelity_motor_parse_boundary_probe.py` walks the
AST and fails if motor parsing is imported or called anywhere else under `jeenom/`.
Its synthetic regression covers module-qualified relative imports as well as direct/from-import
aliases, so `llm_compiler.parse_motor_command(...)` cannot bypass the boundary check.

**Synthesis-selector incident:** the post-registration reroute now projects the triggering
intent's resolved `target_selector`/`grounding_query_plan` into the synthesized callable instead
of passing `{}`. `PrimitiveValidator` prepends a minimal-selector `{}` fixture to every grounding
fixture set, so hard-indexing candidates fail before registration. The synthesizer's Manhattan
reference template now uses `selector.get('object_type', 'door')`.

**Acceptance:** `pytest -q tests` **417 passed + 12 subtests**; `eval_master.py` **83/83**. The
live selection lane used gpt-4o-mini for 14 cases: **4 retries (28.6%)**, **1 terminal schema
rejection**, **18 total transport attempts** (below the 40-call cap), and **2/14 errors (14.3%;
one wrong-tool compound motor choice and the terminal conditional-motor rejection)**. The artifact
and append-only history now persist retry count/rate, terminal rejections, and actual attempts;
infrastructure-failed runs no longer write a false live measurement.

### Live Behavior And Architecture Qualification Correction (2026-07-14)

Status: **implemented; corrected live measurement recorded — gpt-4o-mini failed qualification**.

The triggering red bar was the exact live utterance `turn left`: gpt-4o-mini emitted
`intent_type=motor_command` with typed `motor_steps`, the strict cross-field validator rejected
both attempts, and the station correctly refused to actuate. Existing tests missed it because
fake transports authored ideal payloads and the live lane had no atomic-action fixtures. The live
artifact had already caught the same hybrid class for a compound request, but the lane's pass
metric intentionally ignored model behavior and gated only harness health. Thus a user-visible
failure could coexist with a green command.

Correction, red-bar-first:

- one canonical direct-motor representation: atomic and compound actions are both typed
  `motor_sequence`; the duplicate `motor_command` intent is absent from the schema, supported
  vocabulary, prompt, planner, and dispatch;
- exact end-to-end safety/behavior bars: legacy hybrid rejection, retry feedback, zero actuation
  after two rejected emissions, exactly one orientation change after a corrected retry, raw-motor
  ticket issuance, exact action list, and executable readiness;
- the live corpus grew from 14 to 20 cases while retaining the hard 40-attempt ceiling. Six
  atomic families cover `turn_left`, `turn_right`, `move_forward`, `pickup`, `drop`, and `toggle`;
- every live case has an authored behavior oracle. Accepted live intents run through production
  `TurnOrchestrator.dispatch` and `execute_command` in an isolated MiniGrid session; the scorer
  compares command kind, response contract where relevant, and exact motor actions;
- motor cases also carry an architecture oracle forbidding legacy action/count fields and
  free-text steps. Mutation tests prove a wrong action and a legacy hybrid both turn red;
- the lane now passes on `selection_behavior_gate_ok`, requiring zero conformance errors and zero
  terminal schema rejections. Harness health remains separately reported but cannot mask semantic
  or behavioral failure. Valid stochastic runs still append trend history, including selection,
  architecture, behavior, conformance, retry, and rejection counts.

The first operator-run live measurement had healthy infrastructure: **7/20 retries (35%)**, **5
terminal schema rejections**, **27 transport attempts**, and **10/20 model-selection errors**
(eight missed calls, two wrong tools). Its reported **13/20 conformance errors is invalid**: the
behavior observer read only `last_result`, so it omitted earlier actions from correct compound
sequences, and it executed heterogeneous child phrases through a deterministic Smoke compiler.
Red bars now require all actions to accumulate across sub-results. Each behavior oracle declares
`observation_level=execution|dispatch`; heterogeneous sequences stop at production dispatch, while
atomic/compound motor, query, and conditional cases execute in isolation. The invalidation is an
append-only history record, not a history rewrite; the corrected run below supersedes it.

**Corrected live measurement (2026-07-15):** harness and lifted-representation premise passed;
the baseline/history write succeeded; the behavior gate correctly failed. gpt-4o-mini made **9
retries (45%)**, **5 terminal schema rejections**, and **29 transport attempts**. Exactly **9/20
cases failed** at every reported level: selection errors = architecture violations = behavior
errors = conformance union = 9. The failures were one all-motor sequence emitted as free-text
`sequence_instruction`, one mixed-sequence schema rejection, all four conditional-mission
paraphrases rejected after retry, and bare `pickup`/`drop`/`toggle` misclassified. The eleven
passing cases include all four scene queries, atomic left/right/forward, two compound-motor
paraphrases, and two heterogeneous query-tail paraphrases. This is a clean measurement of
`TECH-DEBT(llm-normalization-quality)`: the kernel and deterministic gates remain green, while the
incumbent model does not qualify under the enforced contract. The next quality decision is a
stronger normalizer model or full Gate G, not weakening the schema or laundering failures through
regex fallback.

**Direct-mission-tool-routing measurement (2026-07-17):** the first operator-local attempt was
invalid because OpenAI rejected the mission function schema's unsupported `uniqueItems` before
inference. The harness reported infrastructure failure and correctly wrote nothing. After a
red-bar-first compatibility fix, all 20 cases reached the backend and the valid run wrote the
artifact/history: **5 retries (25%)**, **2 terminal schema rejections**, **25 transport attempts**,
and **12/20 conformance errors (60%; nine missed calls, three wrong tools)**. Both blue-door
conditional cases passed through `submit_mission_contract`; both wall-exit cases selected the
wrong tool. The remaining misses were three compound motors, all three query-tail sequences, one
scene query, `pickup`, and `drop`; bare `toggle` was the third wrong-tool case. This confirms the
new mission ingress works while preserving the broader `TECH-DEBT(llm-normalization-quality)`
failure signal.

**Structured mission-behavior correction (2026-07-18):** conditional behavior is no longer
credited merely because dispatch produced `conditional_mission_execute`. The observer requires
the expected target, `task_complete`, terminal status/reason/condition, bounded action count, and
truthful response fields; mutation coverage kills the exact stale
`final_report_status=running` output. The dedicated offline substrate eval pins the seed-8 yellow
target separately from the red delivery target and covers initial success, blank input, and
partial/full wall exits. The current live artifact records **14/20 conformance failures**, but
both visible-target cases now pass the complete structured oracle after one move. This separates
working 13B.6 execution from the remaining LLM selection failures.

### Motor-Clause Semantic Preservation Fix (2026-07-04)

**Pressure:** live transcript — "turn left and go straight twice. then tell me what do you see"
executed only `move_forward x2`, silently dropping the turn. `parse_motor_command` matches the
first motor alias substring and discards the rest of the clause; the sequence fast path (and the
natural-sequence route) trusted it on whole clauses. Worse, "go forward until you reach the wall,
then turn left" became unconditional `motor_sequence_execute` on the primary route — discarding the
stop condition 13B.5 exists to preserve.

**Fix:** `parse_motor_command` rejects clauses carrying conditional markers
(until/unless/while/when/if/as soon as); new full-coverage `parse_motor_clause` requires every
connective-split part to be a pure motor command (compound clauses decompose into all actions;
mixed/conditional clauses fall through to compilation); the `_run_sequence` fast path uses it,
emitting `motor_execute` for one action and `motor_sequence_execute` for several.
`tests/test_motor_clause_semantic_preservation.py` pins all three behaviors.

### Eval Architecture Correction (2026-07-10)

Status: **complete**. Full rationale, canonical binning rule, capability-based rename map, lane
designs, red bars, and findings live in
[eval_architecture_correction.md](eval_architecture_correction.md).

The manifest now records `bin=test|eval` for every script, and `eval_master.py --bin` filters
orthogonally to suites. The current 88 scripts partition into 81 tests and 7 evals after the
representation proto-evals and both new lanes are included.

The offline understanding lane compares claims with read-only substrate truth and passes at 1.0
accuracy/coverage with correct freshness transitions and durable-claim safety. Its three lie
injections turn the intended metrics red.

Full Gate G remains **NO**, but the 13B.6 correction now has three provider-native narrow result
schemas: `submit_operator_intent`, `submit_mission_contract`, and `submit_mission_plan`.
`parallel_tool_calls=false` makes the semantic result singular. The compiler still receives a
prose manifest rather than one provider tool per ORPI primitive, so this is not full ORPI-derived
tool routing. The selection lane is consequently labelled
`single-result typed MissionPlan control-flow routing`.
Its earlier 13-case prototype used calls lifted
from the passing understanding fixture and measured 7/13 errors (53.8%): 1 wrong tool, 2 wrong
arguments, 2 spurious calls, and 2 missed calls. The committed JSON artifact is
`evals/baselines/selection_fidelity.json`. Historically this was report-only for model/schema
errors; the 2026-07-14 behavior-qualification correction superseded that pass policy. The current
20-case lane includes atomic, conditional, and authored control-flow behavior. Its 2026-07-18
valid failed qualification is recorded above; the full Gate G decision remains open.

Read-only finding: `SmokeTestCompiler` is a competing regex semantic parser, not merely a
degraded-mode selector. Its pins remain valid fallback-route tests, but cannot stand in for
live-understanding evidence. No production compiler/routing fix was made in this correction.

## Phase 13C - Curriculum, Reuse, And MTBCI

Status: **planned after 13B**.

Planned longitudinal proof:

- partial-observability curriculum over increasing MiniGrid sizes;
- scoped knowledge and plan reuse;
- mean turns between clarification/intervention;
- proof that reuse improves intervention rate without weakening evidence or authority gates.

## Phase 14 - Remaining Leak Removal And AI2-THOR Spike

Status: **planned; the object-parametric routing slice was completed early**.

The remaining work is intentionally split:

- cheap generic leaks: prompt examples, color schemas, compatibility names, generic-station
  MiniGrid imports/defaults, and stronger static guards;
- structural bindings such as concrete Sense/Spine roles: validate through the second substrate
  rather than rename speculatively.

Named cheap leaks (found by the 2026-07 repo diagnostic; tagged in-code with greppable
`TECH-DEBT(...)` markers):

- `TECH-DEBT(minigrid-registry-import)` — the generic `capability_registry.py` hard-imports
  `MINIGRID_GROUNDING_PRIMITIVES` at module level and merges it into the manifest builder. The 12D
  move took MiniGrid grounding primitives out of `primitive_library.py` but they re-entered through
  the generic registry; registration should flow adapter → manifest → registry.
- `TECH-DEBT(operator-colors)` — `schemas.py` `OPERATOR_COLORS` hardcodes the MiniGrid palette as
  the schema-level validation enum and bakes it into the LLM tool schemas, bypassing
  `OperationalContext.object_vocabulary`. **Ordering caution:** this leak is plausibly
  curriculum-touching (vocabulary drives grounding and the enum feeds the LLM tool schemas the
  curriculum will exercise); the 12D rule says curriculum-touching leaks precede the curriculum, so
  this one may need to land before 13C rather than waiting for Phase 14.
- `TECH-DEBT(prompt-example-object-default)` — the generic primitive synthesizer's Manhattan
  example safely uses `selector.get(...)` but still teaches a literal `door` fallback. Phase 14
  should make synthesis examples object-parametric so prompt demonstrations cannot reintroduce
  substrate vocabulary after runtime routing has become context-driven.
- `TECH-DEBT(metric-query-dispatch-bypass)` — **closed (2026-07-03)**. `classify_utterance` had
  routed metric queries directly to `metric_query_summary`, skipping the IntentVerifier/dispatch
  chain "to avoid capability-matching regressions". The red bar
  (`tests/test_metric_query_dispatch_convergence.py`) showed the fear was stale for defined
  metrics — `metric_query_summary` already re-dispatched a grounding intent through the same gate,
  so both routes converged; the real hole was the undefined-metric path, which never constructed an
  `OperatorIntent` at all (verifier never ran, `last_operator_intent` stayed `None`). Fix: the
  metric-query patterns moved into the `IntentCache` (using its previously dead
  `_build_metric_query_from_match` builder), the classify bypass was deleted, and dispatch exempts
  `metric_query` from the premature capability gate because the metric owns its handle resolution
  downstream (defined → re-dispatched grounding intent through the same gate; undefined → typed
  `CUSTOM METRIC MISSING` definition flow, which premature arbitration would have flattened into a
  generic refusal). All three operator-visible behaviors (registered, synthesizable, undefined
  metric) are pinned unchanged. **Regression caught while fixing:** the first cut expressed the
  exemption as an `intent_type == "metric_query"` comparison inside `dispatch`, and
  `pipeline_dispatch_probe` correctly failed it against the 11C no-intent-type-chain invariant —
  the exemption moved to a schema-declared `OperatorIntent.owns_capability_resolution` property,
  the same layer where `knowledge_type` lives.

The AI2-THOR branch is a requirements-discovery spike, not the committed port. Every ORPI bend or
break becomes a concrete spec issue and Phase 15 requirement.

**Considered and rejected (2026-07-03):** pulling the AI2-THOR spike ahead of 13C. The 13B.5t
target-identity work and the decay TECH-DEBT tags all wait on a moving-object substrate to be
falsifiable, and 13C's reuse metrics risk being designed against the static-grid degenerate case —
but the operator decided to keep the spike parked at Phase 14 and proceed through 13B/13C on
MiniGrid first. Recorded so the ordering question is not re-litigated without new evidence.

## Phase 15 - Cross-Substrate Proof And ORPI v1

Status: **planned**.

The committed second-substrate port must preserve the same typed intent, plan, readiness, claims,
tickets, and orchestration flow. Differences should be confined to context/substrate bindings.
Only after both substrates conform may ORPI freeze to v1.

## Phase 16 - Operational Hardening And Station Decomposition

Status: **later; design accepted and banked**.

Execute the state-first design in
[blueprint.md](blueprint.md#operator-station-decomposition-design). File size is not the
motivation. The target is explicit shared ownership, a `StationRuntime` kernel seed, service
boundaries, and removal of `TurnOrchestrator` private facade reach-ins while preserving public API
and every authority/trace guarantee after each extraction.

Entry criteria:

- mission termination/action outcomes have stable typed shapes;
- bounded evidence-gathering authority is represented or consciously deferred behind a stable
  boundary;
- the second-substrate work has identified the runtime collaborators the kernel actually needs;
- the public session API and eval reach-ins are inventoried again;
- deterministic, ORPI, LLM-path, and focused pytest gates are green;
- a decomposition probe is ready to enforce each moved responsibility.

Ordered extraction:

0. Introduce frozen `StationRuntime` with collaborators, `TurnState`, and `PendingState`; retain
   compatibility properties on the facade.
1. Extract `EnvironmentTracker`.
2. Extract `ConceptService`.
3. Extract `GroundingService`.
4. Extract `TaskExecutor`.
5. Extract `CommandFactory`, then review value/risk before the highest-coupling work.
6. Extract `PendingFlowController`.
7. Rewire `TurnOrchestrator` through services and remove private facade reach-ins.
8. Thin `OperatorStationSession` to lifecycle, I/O, summaries, and delegation.

After every step:

- the facade delegates through the new service;
- no new service receives `OperatorStationSession`;
- public compatibility properties remain;
- tickets, `CommandResult`, `LabelledEpisode`, and no-LLM runtime guarantees remain unchanged;
- the full gate runs before continuing.

Risks and guards:

- mutation of `TurnState` or `PendingState` is explicit shared state; mutation of facade-local
  fields from a service is a boundary smell;
- delegating shims remain while tests or external callers use a moved method;
- `regression_live_operator_probe`, the golden path, and a decomposition anti-drift probe protect
  every extraction;
- a step that cannot stay green is re-sliced or parked rather than forcing the whole refactor.

## Phase 17 - Capability And Adversarial Stress

Status: **planned**.

Use harder robotics/ARC-like pressure tests to expose missing contracts, claims, evidence,
decomposition, and steering. Complete the audit of all LLM-controlled dispatch fields and prove
that hostile or crafted schema-valid output cannot mint unintended side-effect authority.

## Historical Documentation Lesson

The cleanup that made the roadmap concise also removed too much of this reasoning. The standing
documentation rule is now:

- streamline duplicate status;
- retain rationale, red bars, discoveries, bug context, rejected alternatives, and acceptance
  evidence;
- rewrite stale prose as history instead of deleting the architectural memory.

## Known Limitations

- MiniGrid is the only ORPI-conformant substrate.
- Mission termination and substrate action preflight are typed for the current conditional
  mission path; wider cross-task reuse will continue as new mission families are added.
- `search_allowed` does not yet construct bounded evidence-gathering behavior.
- Legacy compatibility names such as `ranked_scene_doors`, `ranked_doors`, and `other_door`
  remain even though runtime object routing is context-driven; Phase 14 owns their migration.
- Some generic-looking modules still contain MiniGrid examples or bindings tracked for Phases
  14-15.
- `OperatorStationSession` remains a large facade; its accepted decomposition is deliberately
  parked for Phase 16.
- Adversarial prompt and schema-valid side-effect containment are not yet proven.

## Stop Rules

- Red bar first for architectural changes.
- Keep the deterministic gate, focused tests, ORPI suite, and LLM-path parity green.
- Do not broaden deterministic semantic routing to bypass the LLM-default contract.
- Do not add autonomous search while implementing termination semantics.
- Do not begin station de-bloat before Phase 16 unless a concrete regression forces a boundary
  repair.
- Update this file when phase status, phase history, verification, or ordering changes.
- Preserve rationale, spikes, regressions, rejected alternatives, and acceptance evidence when
  streamlining; rewrite stale prose as history instead of deleting architectural memory.
