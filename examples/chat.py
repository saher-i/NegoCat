"""Interactive caller-managed history. Credentials are read from the selected environment."""

import argparse
import asyncio
from contextlib import aclosing

from yourmeow import AgentConfig, Message, MockBackend, ModelConfig
from yourmeow.llm.errors import LLMError

from negocat import NegoCat


async def chat(args: argparse.Namespace) -> None:
    if args.mock:
        backend = MockBackend()
    else:
        from yourmeow.backends.litellm import LiteLLMBackend

        backend = LiteLLMBackend()
    config = AgentConfig(
        name="NegoCat",
        model=ModelConfig(
            provider=args.provider, name=args.model, base_url=args.base_url, request_timeout=120
        ),
    )
    history: list[Message] = []
    async with NegoCat(config=config, backend=backend, owns_backend=True) as agent:
        while True:
            try:
                text = input("You> ")
            except EOFError:
                break
            if text.strip().lower() in {"exit", "quit", "/quit"}:
                break
            if not text.strip():
                continue
            result = None
            print("NegoCat> ", end="", flush=True)
            try:
                async with aclosing(agent.stream(text, history=history)) as events:
                    async for event in events:
                        if event.type == "text_delta":
                            print(event.delta, end="", flush=True)
                        elif event.type == "completed":
                            result = event.response
                print()
                if result:
                    history.extend(
                        [
                            Message(role="user", content=text),
                            Message(
                                role="assistant",
                                content=result.content,
                                tool_calls=result.tool_calls,
                            ),
                        ]
                    )
                    if result.tool_calls:
                        print("Tool calls returned; execution is not implemented in M2.")
                        history.clear()
            except LLMError as exc:
                print(f"\n{type(exc).__name__}: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", default="ollama")
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--base-url")
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()
    try:
        asyncio.run(chat(args))
    except KeyboardInterrupt:
        print("\nGoodbye.")
    except (ImportError, LLMError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
