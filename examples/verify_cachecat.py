"""Two isolated functional checks; live is opt-in. Never uses the user's session DB."""

import argparse
import asyncio
import json
from contextlib import AsyncExitStack
from pathlib import Path
from time import monotonic

from yourmeow import AgentConfig, MockBackend, ModelConfig
from yourmeow.cache import CacheCat, CacheStore, LocalEmbedder
from yourmeow.runtime.graph import LangGraphRuntime
from yourmeow.sessions import RecordingPolicy, SessionService
from yourmeow.sessions.export import export_session
from yourmeow.sessions.sqlite import SQLiteRepository

from negocat import NegoCat
from negocat.cache import seed_entries
from negocat.negotiation import NegotiationState

BRIEF = {
    "provider": "Xfinity",
    "service_type": "Internet",
    "current_monthly_bill": 90,
    "target_monthly_bill": 60,
    "maximum_monthly_bill": 70,
    "maximum_contract_months": 12,
    "maximum_upfront_fee": 0,
    "preferences": ["Prefer to stay with Xfinity"],
    "permissions": {
        "authorized_to_negotiate": True,
        "disclose_current_bill": True,
        "disclose_target": True,
    },
}


async def verify(output: Path, live: bool):
    output.mkdir(parents=True, exist_ok=False)
    async with AsyncExitStack() as stack:
        cache = CacheCat(CacheStore(output / "cache.sqlite3"))
        await cache.seed(seed_entries())
        if live:
            import httpx
            from qdrant_client import AsyncQdrantClient
            from yourmeow.cache.qdrant import QdrantIndex

            http = await stack.enter_async_context(httpx.AsyncClient(timeout=10))
            cache.embedder = LocalEmbedder(
                http,
                endpoint="http://127.0.0.1:11234/v1/embeddings",
                model="mlx-community/bge-small-en-v1.5-4bit",
            )
            await cache.embedder.verify_model()
            vectors = AsyncQdrantClient(path=str(output / "vectors"))
            stack.push_async_callback(vectors.close)
            cache.index = QdrantIndex(
                vectors, collection="bge-small-v15-4bit-384-similarity-v1", dimensions=384
            )
            await cache.index.initialize()
            await cache.reindex()
        service = SessionService(
            SQLiteRepository(output / "sessions.sqlite3"), deletion_hooks=(cache.delete_source,)
        )
        await service.start()
        stack.push_async_callback(service.aclose)
        observations = []
        for name, text in (
            ("exact-hold", "hmm i can check, just a min"),
            ("uncached-greeting", "Hi, this is Alex from Xfinity. How can I help?"),
        ):
            state = NegotiationState()
            state.set_brief(BRIEF)
            state.control("start", {})
            backend = MockBackend()
            model = ModelConfig(provider="mock", name="echo")
            if live:
                from yourmeow.backends.litellm import LiteLLMBackend

                backend = LiteLLMBackend(max_retries=0)
                model = ModelConfig(
                    provider="mlxserve",
                    name="lmstudio-community/Qwen3.5-9B-MLX-4bit",
                    base_url="http://127.0.0.1:11234/v1",
                    tool_calling="structured",
                )
            agent = NegoCat(
                mode="negotiator",
                negotiation=state,
                config=AgentConfig(name="NegoCat", model=model),
                backend=backend,
                owns_backend=True,
                owns_runtime=True,
                runtime=LangGraphRuntime(NegoCat.runtime_config(model)),
                cache=cache,
            )
            handle = await service.create("negocat", "NegoCat", policy=RecordingPolicy(mode="full"))
            handle.session.metadata["interaction"] = agent.get_session_state()
            events = []
            started = monotonic()
            async with agent:
                async for event in service.execution(handle, agent, text).stream():
                    events.append(event)
            elapsed = monotonic() - started
            result = events[-1].result
            exported = await export_session(service.repository, handle.session.id)
            (output / f"{name}-session.json").write_text(json.dumps(exported, indent=2))
            observed = {
                "case": name,
                "input": text,
                "live": live,
                "elapsed_seconds": elapsed,
                "result": result.model_dump(mode="json"),
                "acknowledgements": [
                    e.model_dump(mode="json") for e in events if e.type == "acknowledgement"
                ],
            }
            observations.append(observed)
            print(
                json.dumps(
                    {
                        "case": name,
                        "status": result.status,
                        "model_calls": result.model_calls,
                        "tool_calls": result.tool_calls,
                        "elapsed_seconds": elapsed,
                        "response": result.response.content if result.response else None,
                    }
                )
            )
        (output / "observations.json").write_text(json.dumps(observations, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory; never overwrites earlier evidence",
    )
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    asyncio.run(verify(args.output, args.live))


if __name__ == "__main__":
    main()
