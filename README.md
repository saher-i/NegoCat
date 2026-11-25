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
