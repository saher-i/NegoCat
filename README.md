# NegoCat

> Current routing: [Arch-Router through LM Studio](../YourMeow/docs/arch-router.md). Earlier classifier defaults below are historical.
Your personal negotiation pet agent.

Independent YourMeow consumer. M1 demonstrates a negotiation prompt using an explicit
offline mock; it performs no production negotiations or model calls. Python 3.11+.
With YourMeow checked out beside this repository:

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e ../YourMeow
pip install -e ".[dev]"
python examples/demo.py
pytest
ruff check .
ruff format --check .
python -m build
```

NegoCat owns its prompt and model configuration. Its historical M1 default was ollama / qwen3:8b; current development uses only LM Studio Qwen as described below.
Supply config=AgentConfig(...) and a different backend to customize it. Imports use
only public YourMeow exports; the declared dependency contains no machine paths.
For wheel installation, install the local YourMeow wheel before the NegoCat wheel.

## M2 interactive chat

Use persistent Python 3.13 environments:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
pip install -e '../YourMeow[llm]' -e '.[dev]'
python examples/chat.py --provider lmstudio --model qwen/qwen3.5-9b
python examples/chat.py --provider lmstudio --model qwen/qwen3.5-9b --base-url http://localhost:1234/v1
python examples/chat.py --mock
python examples/demo.py
```

The CLI manages explicit in-memory history; type quit or use Ctrl-C/Ctrl-D to exit.
Partial failed turns are not added to history. Tool requests are reported but not executed;
the demo clears history after such a request to avoid unresolved tool calls on later turns.
YourMeow supports cloud providers, but NegoCat currently restricts real inference to local LM Studio Qwen. No cloud request is made by these examples or unit tests.

Connection errors: check server port, selected model ID, and server availability.
List LM Studio model IDs with `curl http://localhost:1234/v1/models`. Start its server
through the Developer screen and select the already installed Qwen model. No automatic model downloading or server startup occurs.
Install the llm extra if the connector reports missing LiteLLM. Unsupported tools depend
on the model/server capability; no hidden prompt-based fallback is provided.

Verify live M2 tool calling against the existing LM Studio model (no tools execute):

```sh
python examples/verify_tools.py
```

This explicitly uses `qwen/qwen3.5-9b` at `http://127.0.0.1:1234/v1`.
It asserts the outbound function schema, normalized completion and streamed calls,
fragment reconstruction, cancellation cleanup, and typed unreachable-endpoint failures.
A local unreachable endpoint may surface as RequestTimeoutError or ProviderUnavailableError,
depending on LiteLLM/HTTP transport behavior. No server is stopped for the failure probe.

## M3 tool-assisted runtime

```sh
source .venv/bin/activate
pip install -e '../YourMeow[llm,runtime]' -e '.[dev]'
python examples/verify_runtime.py --provider lmstudio --model qwen/qwen3.5-9b --base-url http://127.0.0.1:1234/v1
# Optional two-calculation model capability check:
python examples/verify_runtime.py --provider lmstudio --model qwen/qwen3.5-9b --base-url http://127.0.0.1:1234/v1 --multi
```

The demonstration measures actual calculate_savings executions, asserts the result and
original call ID appear in the next LLM request, and checks that a subsequent model
response terminates the graph. It checks both run and streaming, without hardcoding a
final assistant sentence. A weak model may repeat tool requests until runtime limits
stop execution; this is reported as a failed verification, never hidden by model retries.

Construct `NegoCat(backend=..., runtime=LangGraphRuntime())` for full execution.
Without runtime, the M1/M2 single-completion interfaces and examples are preserved.
Runtime mode supplies calculate_savings, compare_offers (first-year cost includes fees),
and validate_offer (explicit budget/contract constraints). No tool contacts a bill
provider or invents policy. Sync functions are executed in worker threads.

YourMeow owns graph construction, validation and execution; NegoCat owns these arithmetic
tools and its prompt. Check RunResult.status before using the response as a successful
answer. For stream consumers, model_event deltas are provisional and final_response
marks a completed answer. Context is explicit and run-local; no sessions are stored.
If imports fail after Finder marks editable .pth files hidden, clear their hidden flags
with `chflags nohidden .venv/lib/python3.13/site-packages/__editable__*.pth`.

Interactive runtime mode is opt-in; existing CLI behavior remains the default:

```sh
python examples/chat.py --runtime --provider lmstudio --model qwen/qwen3.5-9b --base-url http://127.0.0.1:1234/v1
```

This mode shows tool activity followed by the certified final answer, omitting provisional
model drafts. It carries the complete assistant/tool protocol history into the next turn.

## YourMeow Studio · graphical chat

Build the reusable frontend once in the framework repository:

```sh
cd /Users/kitty333/Desktop/YourMeow/apps/studio
npm ci
npm run build
```

Then start NegoCat's registration host:

```sh
cd /Users/kitty333/Desktop/NegoCat
source .venv/bin/activate
pip install -e '../YourMeow[llm,runtime,studio]' -e '.[dev]'
python examples/studio.py --provider lmstudio --model qwen/qwen3.5-9b --base-url http://127.0.0.1:1234/v1
```

Open **http://127.0.0.1:8000**. Your existing LM Studio server must be running on 1234.
Studio itself does not start inference servers or download models. `--mock` selects an
explicit offline echo backend. `--port` changes the local Studio port.

Try the supplied savings, comparison and budget-check prompts. Tool cards show real
arguments/results and measured durations. Budget-only offer checks no longer require
an unrelated contract-length limit; an explicitly supplied limit still works unchanged.
The final prose comes from the model and may contain mistakes even when tool results
are correct—expand the actual result card to inspect calculations.

Settings apply to subsequent runs. Credentials stay in Python; cloud execution requires
explicit acknowledgement. New chats are isolated; histories are temporary and discarded
on disconnect. Stop cancels the run, though synchronous threads or server-side inference
may continue underneath. CLI examples remain unchanged.

For frontend development, run `npm run dev` in YourMeow/apps/studio while this host runs,
and open http://127.0.0.1:5173. For missing imports, confirm .venv is active and repeat the
editable install. If macOS marks editable .pth files hidden, clear their flags using
`chflags nohidden .venv/lib/python3.13/site-packages/__editable__*.pth`.
See the framework's docs/studio.md for registration, protocol, test commands and limits.

The current local environment uses built wheels to avoid macOS hiding generated editable
.pth import files. The Studio launcher finds the built assets in the adjacent YourMeow
checkout; `--frontend-dir` overrides that asset path. Framework/agent source edits require
rebuilding and reinstalling local wheels in this mode. See YourMeow/docs/studio.md for
commands; editable installation remains available where .pth flags are not being changed.

## M4 · recorded sessions

Recording remains **off** unless explicitly selected. The current macOS `.venv` uses local
wheels because generated editable `.pth` files repeatedly become hidden. Rebuild/reinstall
after framework source changes; no import-path hacks are required:

```sh
cd /Users/kitty333/Desktop/YourMeow
.venv/bin/python -m pip install -e '.[llm,runtime,studio,sessions,dev]'
.venv/bin/python -m build
cd apps/studio
npm ci
npm run build
cd /Users/kitty333/Desktop/NegoCat
.venv/bin/python -m pip install 'aiosqlite>=0.22,<0.23'
.venv/bin/python -m build
.venv/bin/python -m pip install --no-deps --force-reinstall ../YourMeow/dist/yourmeow-0.1.0-py3-none-any.whl dist/negocat-0.1.0-py3-none-any.whl
.venv/bin/python examples/studio.py --session-db ~/.yourmeow/sessions.sqlite3 --provider lmstudio --model qwen/qwen3.5-9b --base-url http://127.0.0.1:1234/v1
```

Open **http://127.0.0.1:8000**. Choose **Full · saved locally** before creating a new chat.
Saved conversations survive refresh and application restart. Expand historical tool cards,
select a recorded turn's run details, rename/delete conversations, or download session/run
JSON. Metadata-only sessions retain metrics without transcripts and reopen read-only.
Temporary chats still disappear on disconnect. Models may choose incorrect arguments:
inspect the actual result cards; recording preserves errors rather than correcting history.

CLI recording uses exactly the same framework service, independently of Studio:

```sh
# Explicit recording also selects runtime execution:
.venv/bin/python examples/chat.py --runtime --recording full --session-db ~/.yourmeow/sessions.sqlite3 --provider lmstudio --model qwen/qwen3.5-9b --base-url http://127.0.0.1:1234/v1
# Independent session command; prints the new session ID:
.venv/bin/python examples/sessions.py --session-db ~/.yourmeow/sessions.sqlite3 chat --recording full --mock
.venv/bin/python examples/sessions.py --session-db ~/.yourmeow/sessions.sqlite3 list
.venv/bin/python examples/sessions.py --session-db ~/.yourmeow/sessions.sqlite3 chat --session SESSION_ID --provider lmstudio --model qwen/qwen3.5-9b --base-url http://127.0.0.1:1234/v1
.venv/bin/python examples/sessions.py --session-db ~/.yourmeow/sessions.sqlite3 show SESSION_ID
.venv/bin/python examples/sessions.py --session-db ~/.yourmeow/sessions.sqlite3 export SESSION_ID --format jsonl
.venv/bin/python examples/sessions.py --session-db ~/.yourmeow/sessions.sqlite3 run RUN_ID
.venv/bin/python examples/sessions.py --session-db ~/.yourmeow/sessions.sqlite3 replay RUN_ID
.venv/bin/python examples/sessions.py --session-db ~/.yourmeow/sessions.sqlite3 delete SESSION_ID
```

`show`, `export`, `run` and `replay` do not load a model or execute a tool. Replay prints
explicitly labelled recorded historical events. Use `quit`/EOF to exit chat; stop Studio
before starting another execution-service process against the same database. Read-only
inspection/export can run while Studio is open. Failed/cancelled turns retain traces but
are excluded from future model context. Deletion removes logical records, not external
backups/exports or guaranteed forensic traces. Credentials remain backend-owned.

Opt-in live verification uses a dedicated temporary database and checks streaming,
non-streaming, actual tool results in model inputs, reopen, offline replay and deletion:

```sh
.venv/bin/python examples/verify_sessions.py --provider lmstudio --model qwen/qwen3.5-9b --base-url http://127.0.0.1:1234/v1
```

See **YourMeow/docs/sessions.md** for public APIs/privacy/recovery and
**YourMeow/docs/m4-verification.md** for actual results, screenshots and limitations.

## M4.5 · Preference Lab

After rebuilding/reinstalling the YourMeow wheel and rebuilding the Studio frontend using
the M4 commands above, start the same server:

```sh
cd /Users/kitty333/Desktop/NegoCat
.venv/bin/python examples/studio.py --session-db ~/.yourmeow/sessions.sqlite3 --provider lmstudio --model qwen/qwen3.5-9b --base-url http://127.0.0.1:1234/v1
```

Open **http://127.0.0.1:8000 → Preferences**. Create a dataset, select an exact model
invocation from a full recorded chat (or enter a custom prompt), configure candidates,
acknowledge saving the context, and generate. Candidate tool requests are proposals only:
none of NegoCat's tools run in this workspace. Select A/B, tie, neither or skip and save.
Provenance is revealed after saving; the stored choice uses candidate IDs rather than
left/right positions. Reopen comparisons, edit labels, inspect export exclusions, or delete.

The generic implementation, SQLite migration, APIs and export schemas belong entirely to
YourMeow. See **YourMeow/docs/preferences.md** and **YourMeow/docs/m45-verification.md**.
To compare a recorded invocation without Studio, stop the Studio writer and run the
framework's interactive example:

```sh
cd /Users/kitty333/Desktop/YourMeow
.venv/bin/python examples/preferences.py --session-db ~/.yourmeow/sessions.sqlite3 --invocation-id INVOCATION_ID --provider lmstudio --model qwen/qwen3.5-9b --base-url http://127.0.0.1:1234/v1 --output /YOUR/LOCAL/EXPORT/DIRECTORY
```

An independent, explicitly **synthetic** NegoCat smoke check records a source, audits two
model-only requests, verifies identical inputs and no additional tool execution, tests
orientation/exports and deletes its temporary records:

```sh
cd /Users/kitty333/Desktop/NegoCat
.venv/bin/python examples/verify_preferences.py --mock
# Opt-in local live check; does not start/download a model:
.venv/bin/python examples/verify_preferences.py --provider lmstudio --model qwen/qwen3.5-9b --base-url http://127.0.0.1:1234/v1
```

Verification selections are synthetic, excluded from normal exports, and are not real
human judgments for training. Identical outputs are excluded even when tool call IDs
differ. Native JSONL preserves tool proposals; DPO-oriented export supports text-only
contexts and explains exclusions. The 1.2B model may invent a target bill or truncate an
answer; inspect actual candidates rather than assuming either is suitable training data.

## Reliability baseline and model inspection

The current prompt tells NegoCat to distinguish information from requested actions and ask
for missing arguments. Tool descriptions identify established amounts/constraints and the
existing optional fee/contract calculation assumptions. These are instructions, not a
semantic enforcement boundary: the 1.2B model still invented a target of zero in verification.
Supported zero-priced offers remain valid.

In Studio, open Run details → **Invocations**, expand a model call, and inspect Input/Output,
tool correlations, Decision and Metrics. Full recording is required to retain private inputs.
Choose recording mode **before** clicking New chat. Restart an already-running Studio after
reinstalling wheels so it loads the updated Python prompt/backend code.

The reproducible model-only ablation script is `examples/evaluate_reliability.py`:

```sh
# Inspect preserved observations without inference:
.venv/bin/python examples/evaluate_reliability.py --output ../YourMeow/docs/examples/reliability --summarize
# For a NEW ablation, capture A before changing prompts/descriptions:
.venv/bin/python examples/evaluate_reliability.py --output /YOUR/TEMP/ABLATION --experiments A
# After changing only the intended prompt/schema variables:
.venv/bin/python examples/evaluate_reliability.py --output /YOUR/TEMP/ABLATION --experiments B,C,D
```

The script refuses to overwrite observations, only permits a loopback probe and never
executes tools. Running A after this improvement creates a baseline of the current
configuration, not a recreation of the old one. Original A–D observations are preserved in
YourMeow's report artifacts. Do not use ablation outputs with different system prompts as
same-context DPO pairs. See **YourMeow/docs/reliability-observability.md** and the living
**YourMeow/docs/engineering-lessons.md** for actual results, unresolved failures and trade-offs.

### Local inference profiling

The reusable profiler belongs to YourMeow; NegoCat does not implement a second connector. See [the framework benchmark report](../YourMeow/docs/inference-benchmark-report.md). To repeat the unchanged 18-case combined prompt/tool regression with an explicit supported setting, use a new output directory containing a copy of the baseline snapshot:

```bash
.venv/bin/python examples/evaluate_reliability.py \
  --output /tmp/new-quality-run --experiments A \
  --model qwen/qwen3.5-9b --thinking off
```

`--experiments A` captures the current configuration as that new run's baseline; use `D` with the original preserved ablation snapshot to reproduce M4.6 exactly. No registered tools execute in this model-only evaluation. Studio Settings → Thinking mode controls subsequent requests where LM Studio advertises support; provider default remains unchanged.

Historical M4.6 default policy (superseded by the Qwen-only development policy below): NegoCat defaults the verified LM Studio model `qwen/qwen3.5-9b` to thinking **off** when inference options are omitted. This applies to programmatic agents, chat, and Studio startup; the Studio registration exposes the same explicit default. Liquid and other providers/models keep their existing behavior. YourMeow's framework default remains unset.

Override with `ModelConfig(..., inference=InferenceOptions(thinking="on"))`, or explicitly pass `inference=None` (or `InferenceOptions(thinking=None)`) for the provider default. Studio's Thinking mode selector can override the registered setting for subsequent runs. No server settings are changed. The model-only evaluation script deliberately retains its explicit `--thinking` flag and unchanged baseline behavior.

For the LM Studio Qwen testing preset, omitted model settings now default to **4096 maximum output tokens**, **180s request timeout**, and **temperature 0**. Studio uses a **300s total runtime limit** for Qwen (other models retain 60s). Explicit model settings and caller-injected runtimes remain overridable. Restart Studio to load the preset; saved conversation settings may retain earlier explicit values, so update Max tokens in Settings or start a new conversation. These are execution limits, not measured performance improvements; longer output can increase latency.

### M4.6.1 current development model

The executor policy established here permits only LM Studio `qwen/qwen3.5-9b` for real executor inference (M4.8 adds a separate Liquid planner). Offline mock remains available. Studio registers a model allowlist enforced by the server; this policy is not imposed on other YourMeow agents. Liquid remains installed and historical artifacts are unchanged. At this milestone thinking defaulted off (superseded by Adaptive in M4.8); override with Studio Settings, `--thinking on` in chat/Studio/session/evaluation commands, or `InferenceOptions(thinking="on")` in Python. No fallback model is selected.

### M4.7.1 clean reasoning baseline

Thinking OFF remains a **temporary** development baseline, not a long-term routing policy. The previous phased runtime, control tool, runner and scorer are archived outside the repositories; their historical fixtures, results and report remain available. No phase-control architecture is active or required by NegoCat.

The current model-only replay harness belongs to YourMeow. It compares exactly retained original-loop inputs, without executing NegoCat tools or advancing the conversation. See [the report, archive location and reproduction commands](../YourMeow/docs/offline-reasoning-evaluation-report.md). The optional consumer scorer is `examples/score_reasoning_replay.py`; subjective judgments remain separately attributed.

## Historical PlanCat baseline (M4.8; superseded by M4.8.1 below)

The M4.8 full-runtime/Studio default superseded the temporary OFF policy above:
**PlanCat enabled + Adaptive executor reasoning**. The executor remains Qwen 3.5 9B only;
Qwen 3.5 9B is now also the default planner, with planner thinking explicitly OFF. Liquid 1.2B remains in the independent planner dropdown for comparison. Direct model-only use and `--mock`
preserve their earlier lightweight behavior. Original reliability/replay experiments retain
explicit settings; historical Liquid/phase artifacts are unchanged.

```bash
cd /Users/kitty333/Desktop/NegoCat
source .venv/bin/activate
python examples/studio.py --session-db ~/.yourmeow/sessions.sqlite3
# Open http://127.0.0.1:8000
```

Settings → PlanCat controls enablement and planner model; Executor reasoning offers Adaptive,
Always ON and Always OFF. Adaptive follows a valid plan and requests **ON on planner failure**.
Explicit overrides win. Cancellation stops execution; no planner inference is silently retried.
Changes apply to subsequent runs, preserving conversation history.

```bash
python examples/studio.py --thinking on
python examples/studio.py --thinking off
python examples/studio.py --no-planner --thinking on
python examples/studio.py --no-planner --thinking off
python examples/chat.py --runtime --recording full   # enabled + Adaptive
```

Planner overrides: `--planner-model MODEL --planner-base-url URL`. The planner is advisory;
its checklist never forces tools or proves completion. Open Run details → PlanCat for its
recommendation, applied executor setting, fallback, latency and retained checklist. Select
Full recording to inspect historical plans after refresh.

Python: pass `planning=NegoCat.planning_config(reasoning_mode="adaptive"|"on"|"off", enabled=True|False)`
to a runtime-enabled NegoCat; inject `planner=PlanCat(...)` for another backend. Disabled planning
requires explicit ON/OFF. Plain `ModelConfig(..., inference=InferenceOptions(thinking="on"))`
remains an explicit override when no separate planning policy is supplied.

See [framework design and manual prompts](../YourMeow/docs/plancat.md) and
[actual verification, including poor Liquid planner outputs](../YourMeow/docs/plancat-verification.md).

### Qwen planner default update

Planner and executor both address the existing `qwen/qwen3.5-9b` model identifier; separate
HTTP backend clients do not request additional loaded model instances. Planner thinking OFF
is independent of Adaptive/Always ON/Always OFF executor settings. Select Liquid in Settings
→ Planner model to compare; its preset clears Qwen's unsupported thinking option.

```bash
python examples/studio.py                            # Qwen planner OFF + Adaptive executor
python examples/studio.py --planner-model liquid/lfm2.5-1.2b
python examples/studio.py --planner-thinking on       # explicit planner override only
python examples/verify_plancat.py --output /private/tmp/new-qwen-plancat-verification
```

The verification output directory must be new; earlier evidence is never overwritten.
Actual outputs, timings and token counts: [Qwen planner report](../YourMeow/docs/qwen-planner-verification.md).

## M4.8.1 — current Reasoning Router defaults

The **Reasoning Router is ON**, PlanCat is **OFF**, and Qwen execution is **Adaptive**.
Liquid returns only `requires_thinking`; it does not decide whether PlanCat runs. Explicit
Always ON/OFF skips router inference. Router failure uses ON. If PlanCat is explicitly enabled,
it runs once as advisory context; planner failure also uses ON. No silent retries or pipelining.

```bash
cd /Users/kitty333/Desktop/NegoCat
source .venv/bin/activate
python examples/studio.py --session-db ~/.yourmeow/sessions.sqlite3
# Open http://127.0.0.1:8000; restart older Studio processes to load the update.

python examples/studio.py --thinking off              # skip router; explicit OFF
python examples/studio.py --thinking on               # skip router; explicit ON
python examples/studio.py --no-router                 # preserve configured executor thinking
python examples/studio.py --planner                   # opt-in advisory Qwen plan
python examples/studio.py --no-router --planner        # original PlanCat-based Adaptive
python examples/studio.py --planner --planner-thinking on
# Retired Liquid smoke source: YourMeow/docs/examples/reasoning-router/legacy/
```

The verification script uses a fresh temporary database and six executions: four routed turns,
including a correction of the preceding negotiation, plus two direct-OFF simple controls. It
never overwrites an existing output directory or retries a failed run.

Python policy examples: `NegoCat.planning_config()` gives router-only Adaptive;
`NegoCat.planning_config(router_enabled=False)` preserves configured thinking;
`NegoCat.planning_config(enabled=True, router_enabled=False)` selects PlanCat-only Adaptive.
Router, planner and executor models/backends remain independently injectable.

Settings expose Reasoning Router, PlanCat, planner thinking and executor policy independently.
Run details shows router status/decision/latency/tokens/applied thinking separately from disabled
or active PlanCat and executor model/tool calls. Full recording restores historical traces.

**Observed limitation:** Liquid returned true for both simple smoke cases. This did not reduce
observed latency; do not treat schema-valid classification as demonstrated routing quality.
See [full report](../YourMeow/docs/reasoning-router-verification.md) and
[current framework guide](../YourMeow/docs/reasoning-router.md).

## Current router: Arch-Router through LM Studio

The default router is now `arch-router-1.5b.gguf` (Arch-Router 1.5B Q4_K_M), served by LM Studio.
Qwen remains the executor, reasoning is Adaptive, and PlanCat remains OFF. The old Transformers
classifier, dependency extra, CPU/MPS controls and candidate service have been removed.
Historical reports/results remain unchanged; the previous default descriptions above are historical.

```bash
cd /Users/kitty333/Desktop/NegoCat
source .venv/bin/activate
python examples/studio.py --session-db ~/.yourmeow/sessions.sqlite3
# http://127.0.0.1:8000
```

Keep Arch-Router and Qwen available in LM Studio. Settings → Router model selects the loaded model;
Routing now uses named-route output exclusively; the old Boolean mode is retired. Run details → Reasoning Router shows
its selected route, applied executor mode and actual latency. Router failure selects thinking ON;
explicit `--thinking off` / `--thinking on` skips routing. `--no-router` disables it; `--planner`
independently enables advisory PlanCat. No tools are executed by routing.

See [framework guide](../YourMeow/docs/arch-router.md) and
[full verification report](../YourMeow/docs/arch-router-verification.md).

## Advisor and Negotiator modes

```sh
source .venv/bin/activate
python examples/studio.py --session-db ~/.yourmeow/sessions.sqlite3
```

Open http://127.0.0.1:8000. Advisor remains the default. Choose **Negotiator** in the
mode selector to start a separate simulated call. Review an authorized customer brief,
then begin the call and play the provider representative one message at a time.
Private constraints, tracked offers and approval controls appear separately from spoken replies.
Enable full recording before creating the conversation to restore private state after reload.
Simulated approval performs no account action or binding acceptance.

The existing Arch-Router/Adaptive Qwen loop and optional PlanCat settings are unchanged.
Tracking depends on the model calling the offered tools; live Qwen failures remain documented.
See [usage and privacy](../YourMeow/docs/negotiator-mode.md) and
[actual tests and transcript](../YourMeow/docs/m483-verification.md).

For programmatic use, construct `NegotiationState`, set an explicitly authorized brief,
start it and pass `mode="negotiator", negotiation=state` to NegoCat. All negotiation-specific
models, prompts, eligibility logic and Studio views live in this repository.


### Optional structured tool calling (M4.8.4)

Use `python examples/studio.py --session-db ~/.yourmeow/sessions.sqlite3 --tool-calling structured --thinking off` after activating the local environment. Native remains the default; omit `--thinking off` to retain Adaptive routing. Current Qwen structured/thinking-ON probes returned unusable empty outputs, so inspect failures before adopting Adaptive with this strategy. Structural validity does not guarantee correct negotiation or approval tracking. See [YourMeow configuration](../YourMeow/docs/constrained-tool-calling.md) and [verification](../YourMeow/docs/m484-verification.md).


### MLX Serve executor with the existing Arch-Router

With MLX Serve already running on11234 and LM Studio serving Arch-Router on1234:

```bash
source .venv/bin/activate
python examples/studio.py --provider mlxserve --tool-calling structured --session-db ~/.yourmeow/sessions.sqlite3
```

Qwen uses MLX Serve's discovered `lmstudio-community/Qwen3.5-9B-MLX-4bit` identifier; its weights
can remain in LM Studio's model directory. Adaptive reasoning remains enabled, PlanCat disabled.
The router stays on LM Studio by default; its provider/model/endpoint are independently configurable.
An unavailable router is recorded and conservatively falls back to executor thinking ON.
Strict post-generation validation rejects invalid batches without execution or coercion.
See [current protocol](../YourMeow/docs/constrained-tool-calling.md) and
[verification](../YourMeow/docs/structured-envelope-verification.md). No model/server download is automatic.


Negotiator setup now defaults to a JSON editor for manual testing. Edit the prefilled brief or paste
its JSON object directly (without a `brief` wrapper), then choose **Review and save brief**.
**Expected JSON format** shows the template and full validation schema. Use **Setup input → Form**
for the existing controls. Unknown amounts remain null and permission defaults remain false;
backend validation and explicit negotiation authorization still apply.

Simulation approval is tied to the reviewed offer. Approving records a deterministic,
representative-facing confirmation of the exact price, fees, term and known restrictions,
then completes the simulation. It performs no inference or external account action.
Changed reviewed terms require fresh review; historical completed simulations are not rewritten.

Negotiator guidance distinguishes aspirational targets from hard limits and permits customer
review of satisfactory eligible above-target offers. Recorded-offer tool results include
actual-price recurring savings when current-bill disclosure is authorized; hypothetical
counteroffer savings must remain separate. These instructions guide model behavior, not
semantic correctness guarantees.

### Representative confirmation versus customer approval

The model-facing offer tool uses `representative_confirmed`: true means the representative
explicitly proposed those terms, not that the customer accepted them. Historical offer records
retain `confirmed` with that same meaning; they are not rewritten. Hypothetical terms remain
unconfirmed. Customer review rejects unconfirmed offers with `offer_not_confirmed` and actionable
instructions. Repeating a rejected recommendation against unchanged state returns
`unchanged_recommendation_blocked`; a supported correction must be recorded as a superseding
offer before recommendation. These are domain results (`success: false`, `retryable: false`)
inside the tool output, distinct from transport/executor failure. They cannot force the model
to ask the right question, and do not automatically confirm an offer or approve it for the customer.

### First-person Negotiator simulation

Negotiator Mode now role-plays the customer in first person (`I`, `my bill`) rather than
introducing a separate agent. This applies only to the text simulation, not identity verification
or real account actions. Advisor Mode is unchanged. It uses concise, selective Voss-inspired
empathy, tentative labels, mirrors and calibrated questions rather than a fixed script.
The private approval gate remains: the spoken turn asks for a moment to review; approval
then records a first-person, explicitly simulation-only acceptance of the exact reviewed terms.
These prompt instructions do not guarantee improved negotiation outcomes.

Technique reference: [Black Swan Group — negotiating contracts](https://www.blackswanltd.com/never-split-the-difference-negotiating-contracts).

Router fallback: NegoCat uses Arch-Router through LM Studio. If routing fails,
Adaptive execution falls directly back to thinking ON; Qwen is not called as a secondary router.
Explicit Always ON/OFF bypasses routing. No inference-server settings or residency policies change.

Offer fee recording distinguishes explicit no/waived fees (`0`) from genuinely unknown fees
(`null`). Negotiator instructions require checking the source statement and correcting a
mistaken record with `supersedes` before asking for facts already supplied. Spoken responses
should not expose internal bookkeeping. Validation remains strict; no automatic null-to-zero
conversion occurs. These are prompt/schema descriptions, not guaranteed semantic grounding.

NegoCat permits one same-settings model retry per user turn for an empty completion whose
reported output usage exhausted its token budget. Thinking mode and context remain unchanged.
Run details records both invocations and the retry event. There is no tool retry, no automatic
budget increase, and no new deadline; repeated failure ends the run. Generic framework users
can configure `RuntimeConfig.max_empty_response_retries` (default zero).

### Trusted source references in Negotiator tools

The model-facing `record_negotiation_offer` uses `source_ref="current"` by default, or a
`turn:N` reference for a prior representative statement. NegoCat resolves this reference to
the actual persisted statement UUID; the model no longer copies UUIDs for source attribution.
References are session-local, numbered only over representative statements, and stable when
restored. Unknown references are rejected with `invalid_source_reference` without changing offers.
Historical `source_turn_id` fields remain unchanged in stored offers and exports.

Offer tools also return stable session-local `offer:N` references. Use these for `supersedes`
and approval recommendations; the application resolves them to stored UUIDs. Exact historical
UUIDs remain readable, but malformed references are rejected rather than repaired. Approval
results separate `representative_message` from private control instructions.

Run the three synthetic local-model scenarios (temporary database, no external actions):

```bash
python examples/verify_negotiation_sources.py --output /tmp/negocat-source-check-new
```

Each output directory must be new. These checks use the local MLX Serve executor and the
configured Adaptive router policy; unavailable Arch-Router falls directly to thinking ON.

### Longer negotiation latency measurements

Three fixed six-turn scenarios (greeting, offer, hold, fee negotiation, above-budget fee waiver,
final offer) can be profiled with streaming and existing opt-in memory sampling:

```bash
python examples/verify_negotiation_sources.py \
  --fixtures examples/fixtures/negotiation-timeouts-v1.json \
  --stream --memory --output /tmp/negocat-timeout-profile-new
python examples/summarize_negotiation_timeouts.py /tmp/negocat-timeout-profile-new
```

Use a fresh output directory. These runs may take many minutes with thinking ON. They preserve
actual outputs, budget retries and deadline failures; a failed turn stops that scenario rather
than silently retrying it manually or pretending subsequent final-offer turns were tested.
The database is temporary and separate from normal Studio sessions. No timeout presets are changed.

### Current executor deadline and offer feedback

NegoCat provisionally uses a **90-second total executor-call deadline**, independent of the
backend request timeout (180s) and whole-turn deadline (300s). A timeout may trigger **one** retry
with the same model, thinking mode, messages and token budget. Timeout and empty-budget recovery
share this one allowance per user turn. A second failure ends the run; a retry is skipped when
insufficient overall time remains. User cancellation never triggers recovery. Configure these
through `RuntimeConfig.model_timeout_seconds`, `max_model_timeout_retries`, and the existing
`max_empty_response_retries`; defaults in the generic framework remain disabled.

Model-facing offer feedback now distinguishes recording_status from assessment.eligibility,
violations, can_recommend and next_actions. Deterministic cost figures separate the current bill,
quoted monthly price, recurring savings, twelve-month cost including known upfront fees, and net
savings. Comparisons explicitly identify cost increases versus the previous recorded offer.
Twelve-month projections are not full-contract liability calculations or confirmation of unknown
fees. Private maxima remain outside model context; full records and UUIDs remain in session state.

For a fresh streaming comparison using the same fixed scenarios:

```bash
python examples/verify_negotiation_sources.py \
  --fixtures examples/fixtures/negotiation-timeouts-v1.json \
  --stream --memory --continue-after-failure --output /tmp/negocat-feedback-profile-new
```

The continue flag sends the next predefined representative statement after a failed turn; it does
not silently retry that input. Historical baseline data is never overwritten.

## CacheCat and delayed acknowledgments

The current Studio launcher shares one application-owned CacheCat across runs. It serves only
five authored neutral starter replies from [`negocat/data/cache_seed.json`](negocat/data/cache_seed.json).
Offer decisions, tools and approval actions still use the existing runtime. Negotiator Mode emits a context-selected authored acknowledgment after about one second
without visible output (see the contextual wording update below). It is shown and
recorded separately from the final answer; it does not claim a faster Qwen completion.

Start with exact caching and acknowledgments (no embedding model required):

```bash
cd /Users/kitty333/Desktop/NegoCat
source .venv/bin/activate
python examples/studio.py --provider mlxserve --tool-calling structured \
  --session-db ~/.yourmeow/sessions.sqlite3
```

Optional BGE semantic **shadow** lookup, with the already installed native MLX model served on11234:

```bash
python examples/studio.py --provider mlxserve --tool-calling structured \
  --session-db ~/.yourmeow/sessions.sqlite3 \
  --embedding-model mlx-community/bge-small-en-v1.5-4bit \
  --embedding-dimensions 384 --cache-collection bge-small-v15-4bit-384-similarity-v1
```

Open http://127.0.0.1:8000. Arch-Router remains on **LM Studio1234**; Qwen and BGE use MLX Serve11234.
If LM Studio is unavailable, existing Adaptive thinking ON fallback still applies. PlanCat stays off.
The failed experimental move of Arch-Router to MLX Serve was reverted; no second router was added.

Semantic matching does not serve unseen replies: inspect candidate scores and latency in Run details.
Exact holds such as `hmm i can check, just a min` can return `Sure, take your time.` without inference.
Use a new chat and Full recording to inspect/restore acknowledgment and cache provenance.
A long uncached representative greeting or offer should show the acknowledgment first, followed by
actual streaming/final output. New offers must still execute their required tools.

- `--no-cache`: disable exact and semantic cache lookup.
- `--no-acknowledgements`: disable delayed filler.
- `--cache-db`: defaults to `~/.yourmeow/cache.sqlite3`, separate from session data.
- `--qdrant-path`: defaults to `~/.yourmeow/cache-vectors` (embedded Qdrant; one process owns it).
- `--qdrant-url http://127.0.0.1:6333`: use an existing local Qdrant server instead.
- `--cache-lookup-timeout`: defaults to0.25seconds; failure continues to ordinary execution.
- `--embedding-prefix`: explicit model-documented symmetric similarity prefix, empty for BGE.
  Use a fresh collection when changing embedding models, prefixes or quantization.

No session content is mined or promoted automatically. JudgeCat is an optional framework verifier;
NegoCat disables cache-write consent and automatic verification. Do not label bundled seeds as human
preference data. Review changed entries before marking them approved. A base prompt change requires
re-reviewing/updating seed scope fingerprints; old scopes safely stop matching.

Nomic Q8_0 GGUF is **not compatible** with this MLX Serve version's embeddings endpoint. The native
BGE model works; do not use a generative model or silently replace the requested embedder.
If a model was downloaded after server startup, the server's supported `/v1/models/rescan` operation
registers it without restart; the launcher verifies the exact registered model before embedding.

Run small isolated functional checks (new output directory required):

```bash
python examples/verify_cachecat.py --output /tmp/negocat-cache-check
python examples/verify_cachecat.py --live --output /tmp/negocat-cache-live-check
```

See [CacheCat guide](../YourMeow/docs/cachecat.md) and
[implementation/verification report](../YourMeow/docs/cachecat-implementation-report.md).

### Contextual acknowledgment wording

With the BGE flags above, Studio now selects short authored acknowledgments based on the latest
representative statement: offers, corrections, objections and greetings receive different wording;
hold requests and courtesies can suppress filler. This adds an embedding request, **not another LLM
call**, before the executor. Selection times out after 150ms and uses neutral wording. Without BGE,
neutral phrases rotate. The delivery delay remains about one second, with at most one filler per
request. Restart Studio after updating the wheel; the already running process keeps its old code.

Wording/examples: [`negocat/data/acknowledgements.json`](negocat/data/acknowledgements.json).
Selection adapter: [`negocat/acknowledgements.py`](negocat/acknowledgements.py).
This does not classify full conversation state or change Adaptive thinking, tools or approvals.
See [the implementation and live simulation report](../YourMeow/docs/contextual-acknowledgements-report.md).

```bash
python examples/verify_contextual_negotiation.py --output /tmp/negocat-contextual-check
```

This opt-in live script runs three isolated recorded scenarios. It never uses your real session
DB, changes inference settings, manually retries failed turns, or performs real account actions.
Synthetic private approval is applied only if the simulation actually reaches the approval state.

### Immediate reviewed hold replies

`Please wait a moment while I check.` and the ten reviewed phrases in
[`negocat/data/reviewed_holds.json`](negocat/data/reviewed_holds.json) now return
`Of course, take your time.` immediately through CacheCat, with no router, planner, executor or
transient filler. Whole-phrase case/whitespace variations are accepted; the original conversation
text and existing offer state are preserved. Added terms, corrections or questions do not match.
Unknown paraphrases still use normal execution; BGE similarity alone cannot authorize a reply.
This is reviewed static coverage, not automatic Apple/Krites dynamic promotion. JudgeCat remains off.
Restart Studio with the same launch command to load the expanded catalog. `--no-cache` opts out.
See [verification and limits](../YourMeow/docs/reviewed-hold-fast-path.md).

When `recommend_for_customer_approval` successfully enters `awaiting_customer_approval`,
the tool's reviewed hold message becomes the final representative-facing turn immediately.
There is no extra executor call to paraphrase it. Failed recommendations retain normal error
handling. Private customer approval and simulated acceptance remain separate actions.
