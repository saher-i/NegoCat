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
