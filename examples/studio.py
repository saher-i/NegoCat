"""Register NegoCat in the generic local Studio. No model server is started."""

import argparse
from pathlib import Path

from yourmeow import AgentConfig, MockBackend, ModelConfig
from yourmeow.runtime.graph import LangGraphRuntime
from yourmeow.studio import Studio

from negocat import NegoCat


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", default="lmstudio")
    parser.add_argument("--model", default="liquid/lfm2.5-1.2b")
    parser.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--frontend-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "YourMeow" / "apps" / "studio" / "dist",
        help="Built YourMeow Studio assets (defaults to the adjacent YourMeow checkout)",
    )
    args = parser.parse_args()
    model = ModelConfig(
        provider="mock" if args.mock else args.provider,
        name="echo" if args.mock else args.model,
        base_url=None if args.mock else args.base_url,
        request_timeout=45,
        temperature=0,
        max_tokens=512,
    )

    def factory(selected: ModelConfig) -> NegoCat:
        if args.mock:
            backend = MockBackend()
        else:
            from yourmeow.backends.litellm import LiteLLMBackend

            backend = LiteLLMBackend(max_retries=0)
        return NegoCat(
            config=AgentConfig(name="NegoCat", model=selected),
            backend=backend,
            runtime=LangGraphRuntime(),
            owns_backend=True,
        )

    studio = Studio(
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
        name="NegoCat",
        factory=factory,
        model=model,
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
