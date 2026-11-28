"""Register NegoCat in the generic local Studio. No model server is started."""

import argparse
from pathlib import Path

from yourmeow import AgentConfig, InferenceOptions, MockBackend, ModelConfig
from yourmeow.runtime.graph import LangGraphRuntime
from yourmeow.studio import Studio

from negocat import NegoCat


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("lmstudio",), default="lmstudio")
    parser.add_argument("--model", choices=("qwen/qwen3.5-9b",), default="qwen/qwen3.5-9b")
    parser.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--mock", action="store_true")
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
    parser.add_argument("--router-model", default="arch-router-1.5b.gguf")
    parser.add_argument("--router-base-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--planner-model", default="qwen/qwen3.5-9b")
    parser.add_argument("--planner-thinking", choices=("off", "on"), default=None)
    parser.add_argument("--planner-base-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument(
        "--session-db",
        type=Path,
        help="Enable opt-in local recording; new chats remain temporary by default",
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--frontend-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "YourMeow" / "apps" / "studio" / "dist",
        help="Built YourMeow Studio assets (defaults to the adjacent YourMeow checkout)",
    )
    args = parser.parse_args()
    model = NegoCat.configure_model(
        ModelConfig(
            provider="mock" if args.mock else args.provider,
            name="echo" if args.mock else args.model,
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
        provider="lmstudio",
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
            provider="lmstudio", name=args.router_model, base_url=args.router_base_url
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
        )

        return agent

    sessions = None
    if args.session_db:
        from yourmeow.sessions import SessionService
        from yourmeow.sessions.sqlite import SQLiteRepository

        sessions = SessionService(SQLiteRepository(args.session_db))
    studio = Studio(
        sessions=sessions,
        frontend_dir=args.frontend_dir,
        allowed_origins=(
            f"http://127.0.0.1:{args.port}",
            f"http://localhost:{args.port}",
            "http://127.0.0.1:5173",
            "http://localhost:5173",
        ),
    )
    studio.register_agent(
        agent_id="negocat",
        allowed_models=((model.provider, model.name),),
        name="NegoCat",
        factory=factory,
        model=model,
        planning=planning if not args.mock else None,
        router_models=(router_options.model,) if not args.mock else (),
        planner_models=tuple(
            NegoCat.planner_model_config(
                ModelConfig(provider="lmstudio", name=name, base_url=args.planner_base_url)
            )
            for name in ("qwen/qwen3.5-9b", "liquid/lfm2.5-1.2b")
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
