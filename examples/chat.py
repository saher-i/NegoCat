"""Interactive caller-managed history. Credentials are read from the selected environment."""

import argparse
import asyncio
from contextlib import aclosing

from yourmeow import AgentConfig, Message, MockBackend, ModelConfig
from yourmeow.llm.errors import LLMError

from negocat import NegoCat


async def chat(args: argparse.Namespace) -> None:
    if args.recording != "off" or args.session:
        from sessions import recorded_chat

        await recorded_chat(args)
        return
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
    runtime = None
    if args.runtime:
        from yourmeow.runtime.graph import LangGraphRuntime

        runtime = LangGraphRuntime()
    history: list[Message] = []
    async with NegoCat(config=config, backend=backend, owns_backend=True, runtime=runtime) as agent:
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
                        if args.runtime:
                            if event.type == "tool_started":
                                print(f"[tool: {event.tool_name}]", flush=True)
                            elif event.type in {"run_completed", "run_failed"}:
                                result = event.result
                            continue
                        if event.type == "text_delta":
                            print(event.delta, end="", flush=True)
                        elif event.type == "completed":
                            result = event.response
                print()
                if result and args.runtime:
                    if result.status == "completed":
                        print(result.response.content)
                        # Keep the full protocol history; the agent prepends its own system prompt.
                        history = list(result.messages[1:])
                    else:
                        print(f"Run {result.status}: {result.error or 'execution limit reached'}")
                    continue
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
    parser.add_argument("--runtime", action="store_true", help="Execute tools through LangGraph")
    parser.add_argument("--recording", choices=("off", "metadata", "full"), default="off")
    parser.add_argument("--session-db", default="~/.yourmeow/sessions.sqlite3")
    parser.add_argument(
        "--session", help="Continue a saved full session; implies runtime execution"
    )
    args = parser.parse_args()
    try:
        asyncio.run(chat(args))
    except KeyboardInterrupt:
        print("\nGoodbye.")
    except (ImportError, LLMError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
