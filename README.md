# NegoCat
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

NegoCat owns its prompt and defaults (ollama / qwen3:8b), which are metadata in M1.
Supply config=AgentConfig(...) and a different backend to customize it. Imports use
only public YourMeow exports; the declared dependency contains no machine paths.
For wheel installation, install the local YourMeow wheel before the NegoCat wheel.

## M2 interactive chat

Use persistent Python 3.13 environments:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
pip install -e '../YourMeow[llm]' -e '.[dev]'
python examples/chat.py --provider ollama --model qwen3:8b
python examples/chat.py --provider lmstudio --model liquid/lfm2.5-1.2b --base-url http://localhost:1234/v1
python examples/chat.py --mock
python examples/demo.py
```

The CLI manages explicit in-memory history; type quit or use Ctrl-C/Ctrl-D to exit.
Partial failed turns are not added to history. Tool requests are reported but not executed;
the demo clears history after such a request to avoid unresolved tool calls on later turns.
Cloud providers use OPENAI_API_KEY, ANTHROPIC_API_KEY or GEMINI_API_KEY; requesting cloud
execution may incur charges. No cloud request is made by default or by unit tests.

Connection errors: check server port, selected model ID, and server availability.
List LM Studio model IDs with `curl http://localhost:1234/v1/models`. Start its server
through the Developer screen. For an already installed Ollama, run `ollama serve` and
select an already available model. No automatic model downloading or server startup occurs.
Install the llm extra if the connector reports missing LiteLLM. Unsupported tools depend
on the model/server capability; no hidden prompt-based fallback is provided.

Verify live M2 tool calling against the existing LM Studio model (no tools execute):

```sh
python examples/verify_tools.py
```

This explicitly uses `liquid/lfm2.5-1.2b` at `http://127.0.0.1:1234/v1`.
It asserts the outbound function schema, normalized completion and streamed calls,
fragment reconstruction, cancellation cleanup, and typed unreachable-endpoint failures.
A local unreachable endpoint may surface as RequestTimeoutError or ProviderUnavailableError,
depending on LiteLLM/HTTP transport behavior. No server is stopped for the failure probe.

## M3 tool-assisted runtime

```sh
source .venv/bin/activate
pip install -e '../YourMeow[llm,runtime]' -e '.[dev]'
python examples/verify_runtime.py --provider lmstudio --model liquid/lfm2.5-1.2b --base-url http://127.0.0.1:1234/v1
# Optional two-calculation model capability check:
python examples/verify_runtime.py --provider lmstudio --model liquid/lfm2.5-1.2b --base-url http://127.0.0.1:1234/v1 --multi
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
python examples/chat.py --runtime --provider lmstudio --model liquid/lfm2.5-1.2b --base-url http://127.0.0.1:1234/v1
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
python examples/studio.py --provider lmstudio --model liquid/lfm2.5-1.2b --base-url http://127.0.0.1:1234/v1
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
.venv/bin/python examples/studio.py --session-db ~/.yourmeow/sessions.sqlite3 --provider lmstudio --model liquid/lfm2.5-1.2b --base-url http://127.0.0.1:1234/v1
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
.venv/bin/python examples/chat.py --runtime --recording full --session-db ~/.yourmeow/sessions.sqlite3 --provider lmstudio --model liquid/lfm2.5-1.2b --base-url http://127.0.0.1:1234/v1
# Independent session command; prints the new session ID:
.venv/bin/python examples/sessions.py --session-db ~/.yourmeow/sessions.sqlite3 chat --recording full --mock
.venv/bin/python examples/sessions.py --session-db ~/.yourmeow/sessions.sqlite3 list
.venv/bin/python examples/sessions.py --session-db ~/.yourmeow/sessions.sqlite3 chat --session SESSION_ID --provider lmstudio --model liquid/lfm2.5-1.2b --base-url http://127.0.0.1:1234/v1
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
.venv/bin/python examples/verify_sessions.py --provider lmstudio --model liquid/lfm2.5-1.2b --base-url http://127.0.0.1:1234/v1
```

See **YourMeow/docs/sessions.md** for public APIs/privacy/recovery and
**YourMeow/docs/m4-verification.md** for actual results, screenshots and limitations.
