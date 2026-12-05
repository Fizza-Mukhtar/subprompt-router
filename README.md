# subrouter: a sub-prompt routing harness

A harness that takes one prompt, splits it into a dependency graph of subtasks,
routes every subtask (and every sub-prompt a subagent creates) to a model with an
explicit, configurable policy, runs them concurrently with timeouts, retries,
escalation, a budget and a call limit, verifies the outputs, and writes a final
answer that never hides a part that failed. Every decision is recorded in a JSON
trace.

```
uv sync
uv run subrouter demo --explain          # offline, scripted, free
uv run subrouter chat --file examples/chat.txt --policy compare --fake   # per-turn routing, offline
uv run pytest                            # 270+ tests, no API access needed
uv run subrouter run --file examples/bugs.txt --delegation prefer --explain   # real API
```

---

## 1. Background and scope

**Sub-prompt (intra-prompt) routing** splits one request into parts and sends
each part to the model suited to it: a smaller model, a larger one, or one
finetuned for that kind of task. **Inter-prompt routing** chooses a model for
each turn of a conversation. Most routers decide once, on the first prompt,
because moving a conversation to another model means the new model has to read
the whole context again (a full prefill). KV-cache transfer between models
targets that cost.

References: [OneTriangle vision](https://onetriangle.ai/vision) (sub-prompt and
inter-prompt routing) and the [Mapper API](https://onetriangle.ai/mapper-api) (a
small model reads a document and a trained mapper converts its KV cache for a
larger model).

Scope of this repository:

- **Sub-prompting at two levels.** The planner splits a prompt into subtasks, and
  a subagent may split its own subtask into sub-prompts, up to a depth limit
  (default 2). Every subtask and sub-prompt is routed on its own labels.
- **Inter-prompt routing** for chat sessions, with the switching cost included in
  each decision (section 12).
- **Finetuned models are a config entry.** No finetuned model is used here. The
  registry has one stand-in, `extract-ft` (claude-haiku-5-5 with an extraction
  system prompt), marked `[STAND-IN]` in every report and trace.
- **KV-cache transfer is not implemented.** The backend interface leaves room for
  it (section 11), and the trace measures the re-prefill it would remove
  (section 7).
- **Context size.** The three Claude models have 1M-token windows, so
  context-size routing applies to models that declare a smaller limit (the
  stand-in declares 32K) and through Haiku's long-prompt price above 100K tokens.

---

## 2. Architecture

```
                     user prompt
                          |
                          v
   +-------------------------------------------+
   | Planner (LLM, structured output)          |  labels each subtask: task_type,
   |  - schema + graph validation              |  difficulty, exact_output,
   |  - 1 retry with the errors as feedback    |  needs_user_prompt, depends_on
   |  - fallback: one subtask = whole prompt   |  (it never picks a model)
   +-------------------------------------------+
                          | validated DAG (layers run in parallel)
                          v
   +-------------------------------------------+          +---------------------------+
   | Executor                                  |          | Router (code, no LLM)     |
   |  for each ready subtask (concurrently):   |  labels  | policy from config:       |
   |   ask the Router for a model              |--------->| - min tier from labels    |
   |   Backend.generate (timeout, semaphore)   |<---------| - checks tier, context, $ |
   |   Verifier -> ok | retry | escalate | end | model +  | - specialist if eligible  |
   |   escalate: ask the Router again          | reasons  | - else cheapest eligible  |
   |   subagent may return sub-prompts:        |          | escalation: one tier up,  |
   |     each routed + run (depth 2), then the |          |   failed model excluded   |
   |     parent answers from their results     |          +---------------------------+
   |                                           |          +---------------------------+
   |                                           |<---------| RunLedger: $ budget,      |
   |                                           |          | synthesis reserve, total  |
   |                                           |          | call limit (every call)   |
   +-------------------------------------------+          +---------------------------+
                          | every subtask/sub-prompt in a terminal state
                          v
   +-------------------------------------------+
   | Synthesizer (routed like a subtask)       |  + code appends an "Incomplete"
   |  passthrough if 1 subtask; fallback lists |    section for anything that
   |  raw results if synthesis fails           |    did not succeed
   +-------------------------------------------+
                          |
                          v
              final answer  +  runs/<time>-<id>.json trace

   Backends: AnthropicBackend (Messages API) | FakeBackend (tests, demo)
             | DispatchBackend (by model.provider) | [future: KV-transfer backend]
```

| Module | Job |
|---|---|
| `config.py`, `config/default.toml` | All policy: task types, model registry, planner, routing rules, executor limits. Validated on load; typos fail loudly. |
| `registry.py` | `ModelSpec` (tier, latency rank, context limit, specialties, pricing incl. long-prompt rate card, effort). |
| `plan.py`, `dag.py`, `planner.py` | Plan schema, cycle/unknown-dependency/size checks, layers, the planner call with retry and fallback. |
| `router.py` | Deterministic, explainable routing and escalation. Pure code, no I/O. |
| `executor.py` | Concurrency, context passing, timeouts, retries, escalation, sub-prompts, terminal states. |
| `verifier.py` | Mechanical and requirement checks on every reply; reply schemas. |
| `synthesizer.py` | Final answer and the completeness section. |
| `ledger.py` | Budget and call counting for one run. |
| `backend.py`, `anthropic_backend.py`, `fake_backend.py` | Backend interface and implementations. |
| `trace.py`, `report.py`, `cli.py` | JSON trace, text report, commands. |
| `bench.py` | The benchmark. |
| `session.py` | Inter-prompt routing: per-turn model choice in a chat, with switching cost and a KV-transfer what-if. |

---

## 3. One run, step by step

`uv run subrouter demo --explain` runs a scripted scenario offline. Abridged:

```
PLAN  planner: sonnet, 1 attempt(s); decomposed into 4 subtasks
  runs as: [t1, t3] -> [t2] -> [t4]   (ids in one [...] run in parallel)
  t1  Extract line items  [extraction | medium | exact]
      -> SUCCEEDED on extract-ft [STAND-IN]
      why: specialist for extraction (prefer_specialists=true); meets required tier 2 with tier 2
  t2  Compute totals  [math | medium | exact]  needs: t1
      call 1: sonnet  delegated  created 2 sub-prompts: t2.1, t2.2
      call 2: sonnet  ok   (given its sub-prompts' results: subresult:t2.1, subresult:t2.2)
      | t2.2  Total for NW-1077  (sub-prompt of t2, depth 2)
      |     call 1: sonnet  invalid  an exact math answer must contain a number
      |     call 2: sonnet  ok
  t3  Summarize payment terms  [summarization | low]
      call 1: haiku   truncated  max_tokens=8000
      call 2: haiku   truncated  max_tokens=16000
      call 3: sonnet  ok      escalated because: haiku failed: truncated
TOTALS  calls 12/40 | 4 subtasks + 2 sub-prompts (max depth 2) | retries 2 | escalations 1
        re-prefill (est.): prompt re-read 710 tok, cross-model handoffs 93 tok
```

The same flow on the real API, where Sonnet itself chose to split (with
`--delegation prefer`, see section 6; the trace is saved in
`examples/real-traces/bugs-prefer-subprompts.json`, view it with
`uv run subrouter trace <file> --explain`):

```
t1  Analyze and fix four functions  [code | medium | exact]
    call 1: sonnet  delegated  created 2 sub-prompts: t1.1, t1.2
    call 2: sonnet  ok  (given its sub-prompts' results: subresult:t1.1, subresult:t1.2)
    | t1.1  Fix average and last_n       (sub-prompt of t1, depth 2) -> SUCCEEDED on sonnet
    | t1.2  Fix is_leap and merge_dicts  (sub-prompt of t1, depth 2) -> SUCCEEDED on sonnet
t2  Write team note on worst bug  [writing | low]  -> SUCCEEDED on haiku
TOTALS  calls 7/40 | cost $0.0610 | 2 subtasks + 2 sub-prompts (max depth 2)
```

---

## 4. Routing policy

**The LLM labels, code decides.** The planner (or a subagent creating
sub-prompts) only labels work. The router turns labels into a model with rules
from `[routing]` in `config/default.toml`:

1. **Required tier** = the highest floor that applies:
   `difficulty` (low 1, medium 2, high 3), `task_type` (code 2, math 2),
   `exact_output` (2), and an escalation floor after a failure.
2. **Every model is assessed** and every rejection is recorded: too weak,
   context too large for its window (90% headroom), a specialist for another task
   type, already failed on this subtask, worst-case cost above the remaining
   budget.
3. **Choice**: an eligible specialist for the task type if `prefer_specialists`;
   otherwise the cheapest eligible model (`objective = "cost"`) or the fastest
   (`objective = "latency"`).

A specialist gets `specialist_tier_credit = 1` on its own task type: a tier-1
finetuned extractor can take tier-2 extraction work, not hard work.
**Escalation** re-routes with the floor at the failed model's real tier + 1 and
the failed model excluded (extract-ft -> sonnet -> opus). **Budget never lowers
the floor**: if every model strong enough is too expensive, the subtask is
`SKIPPED (budget)` rather than silently sent to a weaker model.

Explain any decision offline:

```
uv run subrouter route --task-type extraction --difficulty medium --exact
[example] task_type=extraction difficulty=medium exact_output=yes ~1,000 input tokens
  required tier 2  <- difficulty=medium -> tier 2; exact_output -> tier 2
  decision: extract-ft [STAND-IN]: specialist for extraction (prefer_specialists=true); meets required tier 2 with tier 2; est $0.00060
    * extract-ft [STAND-IN]  tier 2  est $0.00060  eligible
    - haiku                  tier 1  est $0.00060  tier 1 < required 2
    + sonnet                 tier 2  est $0.01200  eligible
    + opus                   tier 3  est $0.02400  eligible

If it fails, escalation goes to: sonnet
```

**Adding a finetuned model is config only**: a `[[models]]` entry with
`kind = "finetuned"`, `specialties`, `tier`, `context_limit`, `pricing`, and a
`provider`. A new provider needs one backend class (`DispatchBackend` picks it
by `provider`). Tests add a summarization model through config and check that
the router uses it without code changes.

---

## 5. Executor, failures and completeness

Ready subtasks run concurrently; a semaphore caps model calls in flight. It is
held per call, not per subtask, so a parent waiting for its sub-prompts cannot
deadlock the pool. Each subtask receives **only** its dependencies' outputs, and
the user prompt only if the plan sets `needs_user_prompt`.

| Failure | Detected by | Same-model retry | Then |
|---|---|---|---|
| timeout | `asyncio.timeout` per call | yes | escalate |
| provider error | SDK exception (429/5xx/connection = transient) | only if transient | escalate |
| truncated | `stop_reason == max_tokens` | yes, with double `max_tokens` up to a cap | escalate |
| invalid | bad JSON, empty answer, fenced Python that does not parse, invalid JSON block, exact math answer without a number, bad sub-prompt list | yes, with the error fed back | escalate |
| refused | `stop_reason == refusal` | no | escalate; two refusals = `REFUSED` |

Every subtask and sub-prompt ends in exactly one terminal state:
`SUCCEEDED`, `FAILED`, `REFUSED`, or `SKIPPED` with a cause (`upstream_failed`,
`budget`, `call_limit`). Dependents of a failed subtask are skipped; independent
siblings continue. An unexpected exception becomes `FAILED`, never a hang.

**The completeness guarantee is enforced in code, not requested from a model.**
Whatever the synthesis model writes, the final answer ends with a section that
lists everything that did not succeed:

```
Everything went great!

---
Incomplete: 2 of 3 subtasks did not complete.
- t2 "Subtask t2": FAILED: provider_error: server down; no stronger model left to escalate to (tried haiku -> sonnet -> opus)
- t3 "Subtask t3": SKIPPED (upstream_failed): depends on subtasks that did not succeed: t2 (failed)
```

Two randomized tests (70 random plans with random failures, with and without
sub-prompts and random call limits) check that every item is terminal, every
non-success is named in the answer, and the call limit is never exceeded.

**Budget (simple version, by choice).** One `spent` counter; before each call the
router rejects models whose worst-case cost (estimated input + `max_tokens`
output) exceeds what is left; the final synthesis has a reserve (10%). Known gap:
calls that start at the same moment can overshoot by the cost of the calls in
flight. A reservation scheme would close it (section 13).

---

## 6. Sub-prompting

- Below `max_depth` (default 2), a subagent's output schema has two fields:
  `subprompts` and `answer`. It either answers, or returns 2 to
  `max_subprompts` (4) sub-prompts, each with its own labels.
- Each sub-prompt becomes a child run (`t2.1`, depth 2), is **routed on its own
  labels**, and runs concurrently through the same retry, escalation, budget and
  call-limit machinery. It sees the parent's context only if it asks for it.
- The parent is called again (same model) with the children's results and must
  answer; it cannot split twice. Failed children are named in that call and in
  the final answer.
- **Depth limit, enforced twice**: at the limit the option is removed from the
  schema and the prompt, and a reply that splits anyway is rejected and retried.
- **Total call limit** counts every call at every depth (planner, subagents,
  sub-prompts, retries, synthesis).

**Observed behaviour.** Under the default `delegation = "when_useful"`,
Sonnet 5.5 did not split any subtask in real runs; a diagnostic call showed it
returning `"subprompts": []` because the task was small. Two prompt issues
contributed and have been fixed: the base prompt also said "put your complete
answer in answer", and `answer` came first in the schema (the model writes fields
in schema order, so it answered before deciding). With `delegation = "prefer"`
(a firm rule: independent parts must be split) it split. In that run splitting
**did not pay off**: the sub-prompts were code, the code floor kept them on
Sonnet, and the subtask cost $0.022 instead of about $0.009. Sub-prompting pays
off only when the pieces can go to cheaper or specialist models.

---

## 7. Observability

Every run writes `runs/<time>-<id>.json` (`uv run subrouter trace FILE --explain`
re-renders it). Per call: model, API model id, stand-in flag, the full route
decision (required tier with reasons, every candidate with its rejections),
`max_tokens`, outcome, detail, input/output tokens, cost, latency, and the
context it received with each item's producing model. Per subtask: status, cause,
models tried, retries, escalations, children. Per run: plan, layers, planner
attempts, synthesis, totals, and two re-prefill estimates:

- `prompt_tokens`: the user prompt read again by subagents/synthesis after the
  planner already read it;
- `cross_model_tokens`: text written by one model and prefilled by another.

These are the prefills that a KV-cache transfer would target (section 11).

---

## 8. Benchmark

**Method.** 8 tasks, each with deterministic graders that check only what can be
checked automatically; ground truth was computed in Python, not taken from a
model. Score = fraction of checks passed. Strategies: `routed` (the full harness,
default config) vs `direct:haiku` and `direct:opus` (one plain call: always-small,
always-large). One run per task and strategy, executed one at a time; cost =
API token usage x registry prices; latency = wall clock per run.

| task | category | what is checked |
|---|---|---|
| capital | simple fact | "Canberra" |
| invoices | extraction + math + dates | 3 totals, 3 dates |
| orders | exact extraction | 6 exact strings |
| isbn | code | unit tests run in an isolated subprocess |
| dates | date reasoning | weekday, day count |
| reviews | per-item extraction + summary | names+dates, a verbatim sentence per review |
| tickets | classification | 5 labels |
| trains | reasoning | "13:47" |

**Results** (real API, 2026-12-05; full file with every answer and routed trace:
`benchmark/results/20261205-081857-anthropic.md` / `.json`):

| strategy | mean score | fully correct | total cost | mean latency | model calls |
|---|---|---|---|---|---|
| routed | 1.00 | 8/8 | $0.1243 | 8.2s | 22 |
| direct:haiku | 1.00 | 8/8 | $0.0018 | 2.3s | 8 |
| direct:opus | 1.00 | 8/8 | $0.0747 | 4.3s | 8 |

| task | routed | direct:haiku | direct:opus |
|---|---|---|---|
| capital | $0.0062 / 4.1s | $0.000008 / 0.9s | $0.0003 / 0.6s |
| invoices | $0.0509 / 21.3s | $0.0006 / 5.1s | $0.0271 / 11.1s |
| orders | $0.0061 / 4.1s | $0.0001 / 1.2s | $0.0033 / 1.8s |
| isbn | $0.0104 / 5.1s | $0.0002 / 1.8s | $0.0134 / 5.8s |
| dates | $0.0140 / 7.7s | $0.0002 / 2.4s | $0.0095 / 4.4s |
| reviews | $0.0196 / 14.3s | $0.0005 / 5.1s | $0.0141 / 6.4s |
| tickets | $0.0082 / 4.4s | $0.00003 / 0.8s | $0.0018 / 1.5s |
| trains | $0.0088 / 4.6s | $0.0001 / 1.2s | $0.0052 / 2.5s |

(all scores 1.00)

**Analysis.**

- **Quality:** every strategy solved every task. This benchmark is too easy to
  separate the models, so it cannot show a quality benefit from routing. It only
  measures what routing costs.
- **Routing did worse on cost and latency almost everywhere.** Routed cost 1.7x
  always-Opus and about 69x always-Haiku, and was about 2x slower than Opus. It
  was cheaper than Opus on one task (isbn). The automatic "where routing did
  worse" list in the results file has an entry for every task.
- **Why (from the traces):**
  1. The Sonnet planner call costs $0.004-0.0125 and 2.4-6.4s on every prompt:
     $0.054 of routed's $0.124 (43%).
  2. The planner marked 11 of 12 subtasks `exact_output`, and the
     `exact_output_min_tier = 2` floor (plus math/code floors) sent 6 of 8
     single-subtask prompts to Sonnet. Haiku 5.5 solved all 8 directly. The floors
     are too conservative for this model generation.
  3. Decomposed prompts pay for more calls, a synthesis call and re-reading
     shared context (invoices: 6 calls, $0.051, 21s, vs one Opus call at $0.027).
  4. Where routing did what it should: extraction went to the cheap stand-in in 3
     tasks and was correct each time.
- **Changes to evaluate next:** skip or cheapen the planner for short
  single-ask prompts (a Haiku planner, or no planner below a size threshold);
  calibrate floors from traces (Haiku handled the exact/math/code tasks here);
  add tasks hard enough that small models fail (long documents, multi-hop
  reasoning, larger code), which is where a router can trade cost for quality;
  repeat runs to get variance. The policy was not tuned on these results; the
  numbers above are for the policy as designed before the run.

**Follow-up, chosen after seeing the results (post hoc, not a held-out test).**
`config/lean.toml` changes only the two causes found above: the planner runs on
Haiku, and the exact-output and math/code floors are removed (difficulty floors
stay). Routed only, real API, same 8 tasks
(`benchmark/results/20261205-082416-anthropic-lean.md`); baselines are from the
first run (different time, so latency comparisons are rough):

| task | routed (default) | routed (lean) | direct:haiku | direct:opus |
|---|---|---|---|---|
| capital | $0.0062 / 4.1s | $0.0003 / 2.8s | $0.000008 / 0.9s | $0.0003 / 0.6s |
| invoices | $0.0509 / 21.3s | $0.0200 / 16.8s | $0.0006 / 5.1s | $0.0271 / 11.1s |
| orders | $0.0061 / 4.1s | $0.0004 / 2.4s | $0.0001 / 1.2s | $0.0033 / 1.8s |
| isbn | $0.0104 / 5.1s | $0.0044 / 3.6s | $0.0002 / 1.8s | $0.0134 / 5.8s |
| dates | $0.0140 / 7.7s | $0.0108 / 11.1s | $0.0002 / 2.4s | $0.0095 / 4.4s |
| reviews | $0.0196 / 14.3s | $0.0109 / 11.9s | $0.0005 / 5.1s | $0.0141 / 6.4s |
| tickets | $0.0082 / 4.4s | $0.0004 / 2.3s | $0.00003 / 0.8s | $0.0018 / 1.5s |
| trains | $0.0088 / 4.6s | $0.0038 / 4.6s | $0.0001 / 1.2s | $0.0052 / 2.5s |
| **total / mean** | **$0.1243 / 8.2s** | **$0.0511 / 6.9s** | **$0.0018 / 2.3s** | **$0.0747 / 4.3s** |

All four columns scored 8/8. With the lean policy, routing was cheaper than
always-Opus on 7 of 8 tasks (0.68x in total) and the planner's share fell from
$0.054 to $0.003. It was still about 28x the cost of always-Haiku and slower
than both baselines on 7 of 8 tasks. It lost to Opus on `dates`, where the Haiku
planner split a one-question prompt into two subtasks plus a synthesis call.
On tasks this easy the small model alone is the best choice; the router can only
earn its overhead where small models fail, which this benchmark does not test.

---

## 9. Design decisions and why

1. **Deterministic router, LLM only for labels.** Routing is free, repeatable,
   unit-testable and explainable line by line. The cost: label quality limits
   routing quality, and the policy is hand-written (see limitations).
2. **Tiers + floors + specialist credit** instead of a learned router. Easy to
   explain, easy to extend through config, and it keeps a quality floor that
   budget pressure cannot lower.
3. **Escalate by model size** after the configured same-model retries; each
   failure kind gets the remedy that can help (more tokens for truncation,
   feedback for invalid output, no retry for refusals).
4. **Completeness in code.** A model can forget to mention a failure; the
   appended section cannot.
5. **Structured outputs for planner and subagents** (`output_config.format`).
   Opus 5.5 and Sonnet 5.5 reject forced `tool_choice`, and parsing free text is
   fragile. Lengths and counts are checked in code because the schema subset does
   not support them.
6. **No server-side refusal fallbacks**; the harness owns escalation so the trace
   always shows the model that really answered. The SDK still retries transport
   errors (429/5xx) with backoff; those inner retries are not in the trace.
7. **Pinned API endpoint.** The SDK honours an inherited `ANTHROPIC_BASE_URL`,
   and some developer tools set that variable for their own traffic.
   `make_client` always targets `https://api.anthropic.com` (override:
   `SUBROUTER_ANTHROPIC_BASE_URL`). Credentials use a project-specific variable,
   `SUBROUTER_ANTHROPIC_API_KEY`, so setting it does not affect other tools that
   read `ANTHROPIC_API_KEY`.
8. **Plain stdlib where possible**: TOML via `tomllib`, CLI via `argparse`, no
   framework, no database, no queue. Dependencies: `anthropic`, `pydantic`.
9. **Effort is set per model in config** (`low` for Haiku, `medium` for
   Sonnet/Opus). Thinking cannot be disabled on Opus 5.5, so effort is the knob.

---

## 10. Tradeoffs and limitations

- **Planner overhead.** Every prompt pays one planner call (Sonnet). On simple
  prompts that is pure overhead compared with calling one model directly.
- **Hand-written policy.** Tiers, floors and the latency ranks are set by hand,
  not learned from data. The benchmark is far too small to tune them.
- **Model-initiated sub-prompting is rare** with current models unless the policy
  insists (section 6), and it only helps if the pieces can use cheaper models.
- **Token estimates** before a call are `chars / 4`; real usage is used after.
- **Budget** can overshoot by in-flight calls (no reservation).
- **Verifier** is mechanical; it cannot judge prose quality. No LLM judge.
- **Stand-in, not a finetuned model.** Results on `extract-ft` say nothing about
  a real finetuned model.
- **Cost of timeouts** is recorded as 0 (no usage is returned); the API may still
  bill a call that the harness abandoned.
- **Prompt caching** is used in chat sessions only (section 12); parallel
  subtasks do not share a cached prompt yet.
- **Benchmark**: 8 tasks, one run each, deterministic graders only.

---

## 11. KV-cache transfer (not implemented)

Nothing here transfers KV caches. The interface leaves room for it:

- Context is passed to a backend as `ContextItem(label, text, produced_by)`, not
  as one pre-rendered string. A text backend renders the items (so the receiving
  model prefills them again). A cache-transfer backend could, for an item whose
  producer it serves, import that producer's KV cache through a mapper and skip
  the prefill; for the user prompt it could prefill once with a small model and
  map the cache into each larger model that needs it (the Mapper API approach,
  section 1).
- The trace already measures what this would save: `prompt_tokens` and
  `cross_model_tokens` re-prefill estimates.
- It would change the economics of routing: today every handoff between models
  costs a full prefill, which pushes a router to keep work on one model. Cheap
  transfer makes it cheaper to send each piece to the model best suited for it,
  and makes mid-conversation model switches (section 12) affordable.

---

## 12. Inter-prompt routing (chat sessions)

`src/subrouter/session.py`, `subrouter chat`. In a multi-turn chat the model is
re-decided on **every** turn, and the cost of a new model re-reading the history
is part of the decision:

1. A Haiku labeller labels the new message (task type, difficulty, exact output);
   the same `Router` gives the required tier and which models are eligible.
2. Each eligible model is priced over `horizon_turns` (default 3):
   - **stay**: the current model reads the history from the prompt cache
     (0.1x input price; 0.05x on Sonnet/Opus 5.5);
   - **switch**: the new model reads the whole history again and writes it to its
     cache (1.25x input price) before later turns can read it cheaply;
   - histories below the provider's cache minimum (512 tokens) are read at full
     price either way; Haiku's long-prompt rate applies above 100K.
   History size is measured from the previous turn's usage (prompt + reply).
3. A model below the turn's required tier is never kept (forced switch up).
   Otherwise the cheapest model over the horizon wins; ties keep the current one.
4. **KV-transfer what-if** (not implemented, recorded per turn): the choice if every
   model could read the history at its cache-read price, i.e. if the cache could be
   moved instead of rebuilt.
5. The history is append-only context with an explicit cache breakpoint at its
   end, so a model that stays really does read it from cache (visible as
   `cache_read` tokens in the trace). Only text is carried between turns, so
   model-bound thinking blocks never cross a switch. A failed reply escalates once;
   a failed turn is reported and left out of the history.

Policies to compare: `per_turn` (above), `first_turn` (decide once, keep it: what
most routers do), `fixed:<model>`. Each turn can carry deterministic checks
(`>>> check:` lines in the script).

```
uv run subrouter chat --file examples/chat.txt --policy compare --fake --explain
```

A unit test shows why routers tend to keep the first model: after a 200K-token
turn on Sonnet, a low-difficulty follow-up **stays on Sonnet**, because re-reading
the history on Haiku (long-prompt rate plus cache write) costs more over three
turns than reading it from Sonnet's cache, even though Haiku is the cheaper model.
The what-if for the same turn picks Haiku: with cheap cache transfer, switching
down would pay.

**Real run** (`examples/chat.txt`, 5 turns, real API, 2026-12-05; files:
`benchmark/results/20261205-083938-chat-anthropic-chat.md` / `.json`):

| policy | cost | latency | checks | switches |
|---|---|---|---|---|
| per_turn | $0.0332 | 24.3s | 5/5 | 3 (sonnet -> opus -> haiku -> haiku -> sonnet) |
| first_turn | $0.0147 | 12.7s | 4/5* | 0 (sonnet throughout) |
| fixed:haiku | $0.0007 | 9.4s | 5/5 | 0 |
| fixed:opus | $0.0427 | 16.9s | 5/5 | 0 |

\* A grader artifact: Sonnet translated "ball" as "ballon", which is also correct;
the literal check looked for "balle". Left as measured.

- **Prompt caching took effect.** Turns that stay on a model read the history from
  its cache (per_turn turn 4: 1,332 tokens `cache_read` on Haiku; fixed:opus turns
  4-5 likewise); switches show the cache write on the new model.
- **Per-turn routing behaved as designed**: forced switch up for the hard turn
  (Opus), back down to Haiku once the reasoning was done, up to Sonnet for code.
  It cost 0.78x always-Opus, but 47x always-Haiku, which also passed every check.
  It was the slowest (24.3s): a labeller call every turn plus Opus on the hard
  turn.
- **Same weakness as the benchmark**: the labeller marked "capital of Japan, one
  word" as exact output, and the exact-output floor sent it to Sonnet.
- **Switching cost was negligible here**: histories stayed under 1,700 tokens, so
  re-reading cost at most $0.004 and the KV what-if never changed a decision.
  Switching cost matters for long histories; the 200K-token test above is where
  it flips the decision. A real long-document chat is the next measurement.

---

## 13. Next steps

1. Run the benchmark several times and add tasks; report variance.
2. Chat sessions with long documents, where the switching cost dominates, and a
   history-growth model in the per-turn cost estimate.
3. Learn floors from traces (which labels/models fail) instead of hand-tuning.
4. Prompt caching for a shared long user prompt across parallel subagents on the
   same model.
5. Reservation-based budget; an optional LLM judge for prose.
6. A real cache-transfer backend behind `ModelBackend` (for example the Mapper
   API for long-document subtasks, registered with `context_limit = 32000`).

---

## 14. Running it

```
uv sync                                   # Python 3.11+; installs anthropic, pydantic, dev tools
uv run pytest                             # all tests, offline (fake backend)
uv run mypy                               # strict type checking
uv run subrouter demo --explain           # scripted offline run
uv run subrouter models                   # the registry
uv run subrouter route --task-type math --difficulty low
uv run subrouter bench --fake             # benchmark pipeline, scripted (measures nothing)
```

Real API (costs money): set `SUBROUTER_ANTHROPIC_API_KEY` to a Claude Console API
key, open a new terminal, then:

```
uv run subrouter run "What is the capital of France?" --budget 0.10
uv run subrouter run --file examples/invoices.txt --budget 0.40 --explain
uv run subrouter run --file examples/bugs.txt --delegation prefer --budget 0.40 --explain
uv run subrouter plan --file examples/reviews.txt        # planner + routing dry run (1 call)
uv run subrouter bench --max-usd 1.00                    # 8 tasks x 3 strategies
uv run subrouter --config config/lean.toml bench --strategies routed --max-usd 0.30
uv run subrouter chat --file examples/chat.txt --policy compare --budget 0.30 --explain
```
