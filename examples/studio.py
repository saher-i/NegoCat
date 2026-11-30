"""Register NegoCat in the generic local Studio. No model server is started."""

import argparse
from pathlib import Path

from yourmeow import AgentConfig, InferenceOptions, MockBackend, ModelConfig
from yourmeow.runtime.graph import LangGraphRuntime
from yourmeow.studio import Studio

from negocat import NegoCat


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("lmstudio", "mlxserve"), default="lmstudio")
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--tool-calling", choices=("native", "structured"), default="native")
    parser.add_argument(
        "--thinking",
        choices=("off", "on"),
        default=None,
        help="Explicit executor override; otherwise Adaptive",
    )
    parser.add_argument(
        "--planner", action="store_true", help="Opt in to one advisory PlanCat call"
    )
    parser.add_argument("--no-planner", action="store_true")
    parser.add_argument("--no-router", action="store_true")
    parser.add_argument("--router-model", default=None)
    parser.add_argument("--router-provider", choices=("lmstudio", "mlxserve"), default=None)
    parser.add_argument("--router-base-url", default=None)
    parser.add_argument("--planner-model", default=None)
    parser.add_argument("--planner-provider", choices=("lmstudio", "mlxserve"), default=None)
    parser.add_argument("--planner-thinking", choices=("off", "on"), default=None)
    parser.add_argument("--planner-base-url", default=None)
    parser.add_argument(
        "--session-db",
        type=Path,
        help="Enable opt-in local recording; new chats remain temporary by default",
    )
    parser.add_argument("--no-cache", action="store_true", help="Disable bundled exact replies")
    parser.add_argument("--cache-db", type=Path, default=Path.home() / ".yourmeow/cache.sqlite3")
    parser.add_argument("--no-acknowledgements", action="store_true")
    parser.add_argument(
        "--embedding-model",
        help="Explicitly loaded local model; enables semantic shadow lookup only",
    )
    parser.add_argument("--embedding-url", default="http://127.0.0.1:11234/v1/embeddings")
    parser.add_argument("--embedding-dimensions", type=int)
    parser.add_argument(
        "--embedding-prefix",
        default="",
        help="Model-documented symmetric similarity prefix; included for both queries and seeds",
    )
    parser.add_argument("--qdrant-url", help="Local Qdrant server; otherwise use embedded mode")
    parser.add_argument("--qdrant-path", type=Path, default=Path.home() / ".yourmeow/cache-vectors")
    parser.add_argument(
        "--cache-collection", help="Use a unique collection per embedding model/version"
    )
    parser.add_argument("--cache-lookup-timeout", type=float, default=0.25)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--frontend-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "YourMeow" / "apps" / "studio" / "dist",
        help="Built YourMeow Studio assets (defaults to the adjacent YourMeow checkout)",
    )
    args = parser.parse_args()
    if args.embedding_model and (
        args.no_cache or not args.embedding_dimensions or not args.cache_collection
    ):
        parser.error(
            "Semantic shadow lookup requires cache enabled, --embedding-dimensions and --cache-collection"
        )
    # Consumer-owned model identities; the framework remains model-agnostic.
    executors = {
        "lmstudio": "qwen/qwen3.5-9b",
        "mlxserve": "lmstudio-community/Qwen3.5-9B-MLX-4bit",
    }
    endpoints = {"lmstudio": "http://127.0.0.1:1234/v1", "mlxserve": "http://127.0.0.1:11234/v1"}
    args.model = args.model or executors[args.provider]
    if args.model != executors[args.provider] and not args.mock:
        parser.error("Only the registered Qwen3.5-9B executor is supported; no fallback is enabled")
    args.base_url = args.base_url or endpoints[args.provider]
    args.router_provider = args.router_provider or "lmstudio"
    args.router_model = args.router_model or (
        "katanemo/Arch-Router-1.5B.gguf"
        if args.router_provider == "mlxserve"
        else "arch-router-1.5b.gguf"
    )
    args.router_base_url = args.router_base_url or endpoints[args.router_provider]
    args.planner_provider = args.planner_provider or args.provider
    args.planner_model = args.planner_model or executors[args.planner_provider]
    args.planner_base_url = args.planner_base_url or endpoints[args.planner_provider]
    model = NegoCat.configure_model(
        ModelConfig(
            provider="mock" if args.mock else args.provider,
            name="echo" if args.mock else args.model,
            tool_calling=args.tool_calling,
            base_url=None if args.mock else args.base_url,
            inference=InferenceOptions(thinking=args.thinking or "off") if not args.mock else None,
        )
    )
    model = model.model_copy(
        update={
            "request_timeout": model.request_timeout if model.request_timeout is not None else 45,
            "temperature": model.temperature if model.temperature is not None else 0,
            "max_tokens": model.max_tokens if model.max_tokens is not None else 512,
        }
    )

    planner_model = ModelConfig(
        provider=args.planner_provider,
        name=args.planner_model,
        base_url=args.planner_base_url,
    )
    if args.planner_thinking:
        planner_model = planner_model.model_copy(
            update={"inference": InferenceOptions(thinking=args.planner_thinking)}
        )
    router_options = NegoCat.router_config(
        enabled=not (args.no_router or args.mock),
        model=ModelConfig(
            provider=args.router_provider, name=args.router_model, base_url=args.router_base_url
        ),
    )
    planning = NegoCat.planning_config(
        enabled=args.planner and not (args.no_planner or args.mock),
        reasoning_mode=args.thinking
        or (
            "off"
            if args.mock
            else "configured"
            if not router_options.enabled and not args.planner
            else "adaptive"
        ),
        model=planner_model,
        router=router_options,
    )

    cache = None
    if not args.no_cache:
        from yourmeow.cache import CacheCat, CacheStore

        # One application-owned cache shared by fresh run agents. No session ingestion.
        cache = CacheCat(
            CacheStore(args.cache_db), lookup_timeout_seconds=args.cache_lookup_timeout
        )

    acknowledgement_provider = None

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def resources():
        nonlocal acknowledgement_provider
        from contextlib import AsyncExitStack

        async with AsyncExitStack() as stack:
            if cache:
                from negocat.cache import seed_entries

                await cache.seed(seed_entries())
                if args.embedding_model:
                    import httpx
                    from qdrant_client import AsyncQdrantClient
                    from yourmeow.cache import LocalEmbedder
                    from yourmeow.cache.qdrant import QdrantIndex

                    client = await stack.enter_async_context(httpx.AsyncClient(timeout=10))
                    vectors = (
                        AsyncQdrantClient(url=args.qdrant_url)
                        if args.qdrant_url
                        else AsyncQdrantClient(path=str(args.qdrant_path))
                    )
                    stack.push_async_callback(vectors.close)
                    cache.embedder = LocalEmbedder(
                        client,
                        endpoint=args.embedding_url,
                        model=args.embedding_model,
                        prefix=args.embedding_prefix,
                    )
                    cache.index = QdrantIndex(
                        vectors,
                        collection=args.cache_collection,
                        dimensions=args.embedding_dimensions,
                    )
                    await cache.embedder.verify_model()
                    await cache.index.initialize()
                    await cache.reindex()
                    if not args.no_acknowledgements:
                        from negocat.acknowledgements import semantic_acknowledgements

                        acknowledgement_provider = semantic_acknowledgements(cache.embedder)
                        await acknowledgement_provider.initialize()
            yield

    def factory(selected: ModelConfig) -> NegoCat:
        if args.mock:
            backend = MockBackend()
        else:
            from yourmeow.backends.litellm import LiteLLMBackend

            backend = LiteLLMBackend(max_retries=0)
        planner = None
        router = None
        if not args.mock:
            from yourmeow.planning import PlanCat, ReasoningRouter

            planner = PlanCat(LiteLLMBackend(max_retries=0), owns_backend=True)
            router = ReasoningRouter(LiteLLMBackend(max_retries=0), owns_backend=True)
        agent = NegoCat(
            config=AgentConfig(name="NegoCat", model=selected),
            backend=backend,
            runtime=LangGraphRuntime(NegoCat.runtime_config(selected)),
            owns_backend=True,
            planning=planning,
            planner=planner,
            router=router,
            owns_runtime=True,
            cache=cache,
            acknowledgement_provider=acknowledgement_provider,
            acknowledgements=not args.no_acknowledgements,
        )

        return agent

    sessions = None
    if args.session_db:
        from yourmeow.sessions import SessionService
        from yourmeow.sessions.sqlite import SQLiteRepository

        sessions = SessionService(
            SQLiteRepository(args.session_db),
            deletion_hooks=(cache.delete_source,) if cache else (),
        )
    studio = Studio(
        resources=resources,
        sessions=sessions,
        frontend_dir=args.frontend_dir,
        allowed_origins=(
            f"http://127.0.0.1:{args.port}",
            f"http://localhost:{args.port}",
            "http://127.0.0.1:5173",
            "http://localhost:5173",
        ),
    )
    from negocat.interaction import NegotiationInteraction

    studio.register_agent(
        agent_id="negocat",
        interaction=NegotiationInteraction(),
        allowed_models=((model.provider, model.name),),
        name="NegoCat",
        factory=factory,
        model=model,
        planning=planning if not args.mock else None,
        router_models=(router_options.model,) if not args.mock else (),
        planner_models=tuple(
            NegoCat.planner_model_config(
                ModelConfig(
                    provider=args.planner_provider, name=name, base_url=args.planner_base_url
                )
            )
            for name in (
                (
                    "lmstudio-community/Qwen3.5-9B-MLX-4bit",
                    "lmstudio-community/LFM2.5-1.2B-Instruct-MLX-8bit",
                )
                if args.planner_provider == "mlxserve"
                else ("qwen/qwen3.5-9b", "liquid/lfm2.5-1.2b")
            )
        )
        if not args.mock
        else (),
        description=(
            "An offline NegoCat preview. Echo responses; no model server is contacted."
            if args.mock
            else "A little clarity. A better deal. Your personal negotiation companion."
        ),
        examples=(
            "Calculate my savings if my $90 internet bill drops to $65.",
            "Compare $65 and $75 monthly offers against my current $90 bill.",
            "Check whether a $75 offer meets my $70 monthly budget.",
        ),
    )
    print(f"YourMeow Studio → http://127.0.0.1:{args.port}")
    studio.run(port=args.port)


if __name__ == "__main__":
    main()
