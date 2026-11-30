"""Three small isolated live simulations. Preserve failures; never manually retry turns."""

import argparse
import asyncio
import json
from contextlib import AsyncExitStack
from pathlib import Path
from time import monotonic

import httpx
import psutil
from qdrant_client import AsyncQdrantClient
from yourmeow import AgentConfig, ModelConfig
from yourmeow.backends.litellm import LiteLLMBackend
from yourmeow.cache import CacheCat, CacheStore, LocalEmbedder
from yourmeow.cache.qdrant import QdrantIndex
from yourmeow.inference.profiler import ProfilingBackend
from yourmeow.planning import ReasoningRouter
from yourmeow.runtime.graph import LangGraphRuntime
from yourmeow.sessions import RecordingPolicy, SessionService
from yourmeow.sessions.export import export_session
from yourmeow.sessions.sqlite import SQLiteRepository

from negocat import NegoCat
from negocat.acknowledgements import catalog, semantic_acknowledgements
from negocat.cache import seed_entries
from negocat.interaction import NegotiationInteraction


def fixtures():
    base = json.loads((Path(__file__).parent / "fixtures/negotiation-timeouts-v1.json").read_text())
    first = base["cases"][0]
    return {
        "brief": base["brief"],
        "cases": [
            first,
            {
                "id": "missing_fee",
                "expected": {"final_monthly": 63, "monthly_savings": 27, "annual_savings": 324},
                "turns": [
                    "Hi, this is Alex from Xfinity. How can I help?",
                    "I can offer $63 per month with a 12-month contract. I have not checked the upfront fee yet.",
                    "Please wait a moment while I check.",
                    "I confirmed there is no upfront fee. The $63 monthly price and 12-month contract are confirmed, with no other restrictions. This is our final offer.",
                ],
            },
            {
                "id": "contract_correction",
                "expected": {"final_monthly": 64, "monthly_savings": 26, "annual_savings": 312},
                "turns": [
                    "Hi, this is Alex from Xfinity. How can I help?",
                    "There are no promotions available at the moment. Your current service is already discounted.",
                    "I have a confirmed $64 per month offer, no upfront fees, but a 24-month contract.",
                    "Correction: I misread the contract. That same $64 per month offer is for 12 months, not 24. No upfront fees or other restrictions. These are confirmed final terms.",
                ],
            },
        ],
    }


async def main(output, fixture_path=None):
    output.mkdir(parents=True, exist_ok=False)
    data = json.loads(fixture_path.read_text()) if fixture_path else fixtures()
    (output / "fixtures.json").write_text(json.dumps(data, indent=2))
    (output / "acknowledgement-catalog.json").write_text(json.dumps(catalog(), indent=2))
    observations = []
    interaction = NegotiationInteraction()
    model = NegoCat.configure_model(
        ModelConfig(
            provider="mlxserve",
            name="lmstudio-community/Qwen3.5-9B-MLX-4bit",
            base_url="http://127.0.0.1:11234/v1",
            tool_calling="structured",
        )
    )
    pids = tuple(
        p.info["pid"]
        for p in psutil.process_iter(["pid", "name"])
        if "mlx-serve" in (p.info["name"] or "").lower()
    )
    async with AsyncExitStack() as stack:
        http = await stack.enter_async_context(httpx.AsyncClient(timeout=15))
        environment = {}
        for port in (11234, 1234):
            response = await http.get(f"http://127.0.0.1:{port}/v1/models")
            response.raise_for_status()
            environment[str(port)] = response.json()
        if not any(item["id"] == model.name for item in environment["11234"]["data"]):
            raise ValueError("Configured executor is not registered; no model substitution allowed")
        (output / "environment.json").write_text(json.dumps(environment, indent=2))
        cache = CacheCat(CacheStore(output / "cache.sqlite3"))
        await cache.seed(seed_entries())
        cache.embedder = LocalEmbedder(
            http,
            endpoint="http://127.0.0.1:11234/v1/embeddings",
            model="mlx-community/bge-small-en-v1.5-4bit",
        )
        await cache.embedder.verify_model()
        vectors = AsyncQdrantClient(path=str(output / "vectors"))
        stack.push_async_callback(vectors.close)
        cache.index = QdrantIndex(
            vectors, collection="bge-context-ack-verification", dimensions=384
        )
        await cache.index.initialize()
        await cache.reindex()
        acknowledgements = semantic_acknowledgements(cache.embedder)
        await acknowledgements.initialize()
        # Excluded selector-only preflight. No executor warmup/repeated failed turns.
        selection_rows = []
        for text in (
            "Thank you.",
            "Please wait a moment while I check.",
            "Correction: it is twelve months, not twenty-four.",
        ):
            selected = await acknowledgements.select(text, fallback="One moment, please.")
            selection_rows.append({"input": text, "choice": selected.model_dump(mode="json")})
        (output / "selector-preflight.json").write_text(json.dumps(selection_rows, indent=2))
        service = SessionService(
            SQLiteRepository(output / "sessions.sqlite3"), deletion_hooks=(cache.delete_source,)
        )
        await service.start()
        stack.push_async_callback(service.aclose)
        for case in data["cases"]:
            handle = await service.create("negocat", "NegoCat", policy=RecordingPolicy(mode="full"))
            state = interaction.apply(
                interaction.initialize("negotiator", case.get("brief", data["brief"])), "start", {}
            )
            await service.update_metadata(
                handle, lambda metadata, state=state: {**metadata, "interaction": state}
            )
            for turn, text in enumerate(case["turns"], 1):
                if not interaction.view(handle.session.metadata["interaction"])["can_send"]:
                    break
                backend = ProfilingBackend(
                    LiteLLMBackend(max_retries=0), memory=True, process_ids=pids, owns_backend=True
                )
                router_backend = ProfilingBackend(
                    LiteLLMBackend(max_retries=0), memory=True, owns_backend=True
                )
                events = []
                before = monotonic()
                async with NegoCat(
                    config=AgentConfig(name="NegoCat", model=model),
                    backend=backend,
                    owns_backend=True,
                    owns_runtime=True,
                    runtime=LangGraphRuntime(NegoCat.runtime_config(model)),
                    planning=NegoCat.planning_config(),
                    router=ReasoningRouter(router_backend, owns_backend=True),
                    cache=cache,
                    acknowledgement_provider=acknowledgements,
                ) as agent:
                    interaction.bind(agent, handle.session.metadata["interaction"])
                    async for event in service.execution(handle, agent, text).stream():
                        events.append(
                            {
                                "elapsed_seconds": monotonic() - before,
                                **event.model_dump(
                                    mode="json",
                                    exclude={
                                        "model_input",
                                        "response",
                                        "response_schema",
                                        "tool_definitions",
                                        "model_config_snapshot",
                                        "result",
                                    },
                                ),
                            }
                        )
                        if event.result:
                            result = event.result
                row = {
                    "case": case["id"],
                    "turn": turn,
                    "input": text,
                    "elapsed_seconds": monotonic() - before,
                    "result": result.model_dump(mode="json"),
                    "events": events,
                    "state": handle.session.metadata["interaction"]["state"],
                }
                observations.append(row)
                (output / "observations.json").write_text(json.dumps(observations, indent=2))
                (output / f"{case['id']}-session.json").write_text(
                    json.dumps(
                        await export_session(service.repository, handle.session.id), indent=2
                    )
                )
                print(
                    json.dumps(
                        {
                            "case": case["id"],
                            "turn": turn,
                            "status": result.status,
                            "latency": row["elapsed_seconds"],
                            "model_calls": result.model_calls,
                            "tool_calls": result.tool_calls,
                            "acknowledgements": [
                                e["acknowledgement"]
                                for e in events
                                if e["type"] == "acknowledgement"
                            ],
                            "response": result.response.content if result.response else None,
                        }
                    ),
                    flush=True,
                )
                if result.status != "completed":
                    break
            state = handle.session.metadata["interaction"]
            if state["state"]["status"] == "awaiting_customer_approval":
                approved = interaction.apply(
                    state, "approve", {"offer_id": state["state"]["recommended_offer_id"]}
                )
                await service.update_metadata(
                    handle,
                    lambda metadata, approved=approved: {**metadata, "interaction": approved},
                )
            (output / f"{case['id']}-session.json").write_text(
                json.dumps(await export_session(service.repository, handle.session.id), indent=2)
            )
        (output / "manifest.json").write_text(
            json.dumps(
                {
                    "simulations": len(data["cases"]),
                    "planned_turns": sum(len(c["turns"]) for c in data["cases"]),
                    "actual_turns": len(observations),
                    "model": model.model_dump(mode="json"),
                    "synthetic_customer_approval": True,
                    "manual_retries": False,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, help="Optional explicit simulation fixture file")
    args = parser.parse_args()
    asyncio.run(main(args.output, args.fixtures))
