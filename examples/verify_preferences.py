"""Synthetic verification only: actual model requests, immutable context, no preference tools.

--studio exposes local verification instrumentation for browser checks. Normal users should
use examples/studio.py; this host is for dedicated temporary test databases.
"""

import argparse
import asyncio
import json
import tempfile
import threading
from contextlib import asynccontextmanager
from functools import wraps
from pathlib import Path

from yourmeow import AgentConfig, AgentResponse, MockBackend, ModelConfig, ToolCallRequest
from yourmeow.preferences import PreferenceService
from yourmeow.preferences.export import export_dataset
from yourmeow.preferences.generator import context_fingerprint
from yourmeow.preferences.sqlite import SQLitePreferenceRepository
from yourmeow.runtime.graph import LangGraphRuntime
from yourmeow.sessions import RecordingPolicy, SessionService
from yourmeow.sessions.sqlite import SQLiteRepository
from yourmeow.tools import ExecutableTool

from negocat import NegoCat


class Audit:
    def __init__(self):
        self.requests = []
        self.tool_count = 0
        self.lock = threading.Lock()


class AuditedBackend:
    def __init__(self, backend, audit):
        self.backend, self.audit = backend, audit

    def request_provenance(self, *, tools):
        inspect = getattr(self.backend, "request_provenance", None)
        return inspect(tools=tools) if callable(inspect) else None

    def observe(self, mode, params):
        self.audit.requests.append(
            {
                "mode": mode,
                "context_fingerprint": context_fingerprint(
                    tuple(params["messages"]), tuple(params["tools"])
                ),
                "messages": [m.model_dump(mode="json") for m in params["messages"]],
                "tools": [t.model_dump(mode="json") for t in params["tools"]],
                "model": params["config"].model.model_dump(mode="json"),
            }
        )

    async def run(self, **params):
        self.observe("run", params)
        return await self.backend.run(**params)

    async def stream(self, **params):
        from contextlib import aclosing

        self.observe("stream", params)
        async with aclosing(self.backend.stream(**params)) as events:
            async for event in events:
                yield event

    async def aclose(self):
        await self.backend.aclose()


class AuditedNegoCat(NegoCat):
    def __init__(self, *, audit, **kwargs):
        self.audit = audit
        super().__init__(**kwargs)

    def get_tools(self):
        wrapped = []
        for entry in super().get_tools():

            def observe(function):
                @wraps(function)
                def call(*args, **kwargs):
                    with self.audit.lock:
                        self.audit.tool_count += 1
                    return function(*args, **kwargs)

                return call

            wrapped.append(ExecutableTool(entry.definition, observe(entry.function), entry.timeout))
        return tuple(wrapped)


def connector(args):
    if args.mock:
        return MockBackend()
    from yourmeow.backends.litellm import LiteLLMBackend

    return LiteLLMBackend(max_retries=0)


def configuration(args):
    if args.provider not in ("lmstudio", "ollama", "ollama_chat"):
        raise ValueError("Verification is restricted to explicitly selected local providers")
    return ModelConfig(
        provider="mock" if args.mock else args.provider,
        name="fixture" if args.mock else args.model,
        base_url=None if args.mock else args.base_url,
        temperature=0,
        max_tokens=512,
        request_timeout=45,
    )


async def verify(args):
    audit = Audit()
    model = configuration(args)
    with tempfile.TemporaryDirectory(prefix="negocat-preference-verification-") as temp:
        source = SQLiteRepository(Path(temp) / "verification.sqlite3")
        sessions = SessionService(source)
        await sessions.start()
        service = PreferenceService(SQLitePreferenceRepository(source), sources=source)
        try:
            handle = await sessions.create(
                "negocat", "NegoCat", policy=RecordingPolicy(mode="full")
            )
            async with AuditedNegoCat(
                audit=audit,
                config=AgentConfig(name="NegoCat", model=model),
                backend=AuditedBackend(connector(args), audit),
                runtime=LangGraphRuntime(),
                owns_backend=True,
            ) as agent:
                result = await sessions.execution(
                    handle, agent, "My current internet bill is $90 per month."
                ).run()
            assert result.status == "completed", (
                f"Source run was {result.status}; no retry performed"
            )
            invocation = (await source.list("model_invocations", parent_id=result.run_id))[0]
            dataset = await service.create_dataset(
                "Synthetic NegoCat preference verification", agent_filter="negocat", synthetic=True
            )
            example = await service.create_from_invocation(dataset.id, invocation.id)
            comparison = await service.create_comparison(
                example.id, model, model.model_copy(update={"temperature": 0.8})
            )
            baseline = audit.tool_count
            request_start = len(audit.requests)
            fixture_index = 0

            @asynccontextmanager
            async def backend(agent_id, selected):
                nonlocal fixture_index
                fixture_index += 1
                if args.mock:
                    response = (
                        AgentResponse(
                            content="",
                            tool_calls=(
                                ToolCallRequest(
                                    id="fixture-proposal",
                                    name="calculate_savings",
                                    arguments={"current_bill": 90, "target_bill": 0},
                                ),
                            ),
                        )
                        if fixture_index == 1
                        else AgentResponse(content="What monthly rate are you targeting?")
                    )

                    class Fixture(MockBackend):
                        async def run(self, **params):
                            return response

                    inner = Fixture()
                else:
                    inner = connector(args)
                wrapper = AuditedBackend(inner, audit)
                try:
                    yield wrapper
                finally:
                    await wrapper.aclose()

            await service.generate(comparison.id, backend)
            observed = audit.requests[request_start:]
            assert len(observed) == 2 and {r["mode"] for r in observed} == {"run"}
            assert (
                observed[0]["context_fingerprint"]
                == observed[1]["context_fingerprint"]
                == example.context_fingerprint
            )
            assert audit.tool_count == baseline, "A tool executed during candidate generation"
            candidates = [
                await service.required("preference_candidates", i) for i in comparison.display_order
            ]
            print(
                json.dumps(
                    {
                        "synthetic_verification": True,
                        "context_fingerprint": example.context_fingerprint,
                        "tool_executions_before": baseline,
                        "tool_executions_after": audit.tool_count,
                        "candidates": [c.model_dump(mode="json") for c in candidates],
                    },
                    indent=2,
                )
            )
            if all(c.status == "completed" for c in candidates):
                await service.label(
                    comparison.id,
                    outcome="preferred",
                    chosen_candidate_id=comparison.display_order[0],
                    reason="Synthetic programmatic orientation check; not a genuine human quality judgment.",
                )
            for format in ("native", "dpo"):
                payload = await export_dataset(
                    service, dataset.id, format=format, include_synthetic=True
                )
                print(format + ": " + json.dumps(payload["statistics"]))
                if args.output:
                    args.output.mkdir(parents=True, exist_ok=True)
                    (args.output / f"negocat-verification-{format}.jsonl").write_text(
                        payload["jsonl"]
                    )
            await service.delete_dataset(dataset.id)
            await source.delete(handle.session.id)
        finally:
            await service.aclose()
            await sessions.aclose()


def studio(args):
    from yourmeow.studio import Studio

    audit = Audit()
    model = configuration(args)
    with tempfile.TemporaryDirectory(prefix="negocat-preference-studio-") as temp:
        database = args.session_db or Path(temp) / "verification.sqlite3"
        host = Studio(
            sessions=SessionService(SQLiteRepository(database)),
            frontend_dir=args.frontend_dir,
            allowed_origins=(f"http://127.0.0.1:{args.port}", f"http://localhost:{args.port}"),
        )
        host.register_agent(
            agent_id="negocat",
            name="NegoCat",
            model=model,
            factory=lambda selected: AuditedNegoCat(
                audit=audit,
                config=AgentConfig(name="NegoCat", model=selected),
                backend=AuditedBackend(connector(args), audit),
                runtime=LangGraphRuntime(),
                owns_backend=True,
            ),
            description="Dedicated synthetic preference verification; actual local model responses.",
        )
        host.app.get("/verification/audit")(
            lambda: {
                "synthetic_verification": True,
                "tool_count": audit.tool_count,
                "requests": audit.requests,
            }
        )
        print(f"SYNTHETIC VERIFICATION HOST → http://127.0.0.1:{args.port}", flush=True)
        host.run(port=args.port)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("lmstudio",), default="lmstudio")
    parser.add_argument("--model", choices=("qwen/qwen3.5-9b",), default="qwen/qwen3.5-9b")
    parser.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--studio", action="store_true")
    parser.add_argument("--session-db", type=Path)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--frontend-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "YourMeow" / "apps" / "studio" / "dist",
    )
    args = parser.parse_args()
    if args.studio:
        studio(args)
    else:
        asyncio.run(verify(args))
