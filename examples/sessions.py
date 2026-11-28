"""Persistent NegoCat sessions; inspection/export/replay never load or call a model."""

import argparse
import asyncio
from contextlib import aclosing
from pathlib import Path

from yourmeow.sessions import RecordingPolicy, SessionService, StorageError
from yourmeow.sessions.export import (
    export_run,
    export_session,
    invocation_jsonl,
    json_export,
    replay,
)
from yourmeow.sessions.sqlite import SQLiteRepository


async def recorded_chat(args: argparse.Namespace) -> None:
    from yourmeow import AgentConfig, InferenceOptions, MockBackend, ModelConfig
    from yourmeow.runtime.graph import LangGraphRuntime

    from negocat import NegoCat

    repository = SQLiteRepository(args.session_db)
    service = SessionService(repository)
    await service.start()
    try:
        handle = (
            await service.attach(args.session)
            if args.session
            else await service.create(
                "negocat", "NegoCat", policy=RecordingPolicy(mode=args.recording)
            )
        )
        if handle.session.agent_id != "negocat":
            raise StorageError("This CLI only registers NegoCat")
        print(f"Session: {handle.session.id} · {handle.session.recording_mode}")
        if handle.readonly:
            raise StorageError("Original context is unavailable or archived. Start a new session.")
        if args.mock:
            backend = MockBackend()
        else:
            from yourmeow.backends.litellm import LiteLLMBackend

            backend = LiteLLMBackend(max_retries=0)
        model = ModelConfig(
            provider="mock" if args.mock else args.provider,
            name="echo" if args.mock else args.model,
            base_url=None if args.mock else args.base_url,
            inference=InferenceOptions(thinking=getattr(args, "thinking", None)),
        )
        async with NegoCat(
            config=AgentConfig(name="NegoCat", model=model),
            backend=backend,
            runtime=LangGraphRuntime(NegoCat.runtime_config(model)),
            owns_backend=True,
            planning=NegoCat.planning_config(
                enabled=getattr(args, "planner", False)
                and not (getattr(args, "no_planner", False) or args.mock),
                router_enabled=not (getattr(args, "no_router", False) or args.mock),
                reasoning_mode=getattr(args, "thinking", None)
                or (
                    "off"
                    if args.mock
                    else "configured"
                    if getattr(args, "no_router", False) and not getattr(args, "planner", False)
                    else "adaptive"
                ),
            ),
        ) as agent:
            while True:
                try:
                    message = await asyncio.to_thread(input, "You> ")
                except EOFError:
                    break
                if message.strip().lower() in ("quit", "exit", "/quit"):
                    break
                if not message.strip():
                    continue
                execution = service.execution(handle, agent, message)
                async with aclosing(execution.stream()) as events:
                    async for event in events:
                        if event.type == "tool_started":
                            print(f"[tool: {event.tool_name}]")
                        if event.type == "run_completed":
                            print(f"NegoCat> {event.result.response.content}")
                        elif event.type == "run_failed":
                            print(f"Run {event.result.status}: {event.result.error}")
                print(f"Run: {execution.result.run_id} · recording: {execution.recording_status}")
                if execution.warning:
                    print(f"Recording warning: {execution.warning}")
    finally:
        await service.aclose()


async def inspect(args: argparse.Namespace) -> None:
    repository = SQLiteRepository(args.session_db)
    await (
        repository.open()
    )  # Read/inspection does not acquire an execution-service lease or recover.
    try:
        if args.command == "list":
            for session in await repository.list("sessions", agent_id="negocat", limit=args.limit):
                print(
                    f"{session.id}  {session.recording_mode:8}  {session.updated_at.isoformat()}  {session.title}"
                )
        elif args.command in ("show", "export"):
            data = await export_session(repository, args.id)
            print(invocation_jsonl(data) if args.format == "jsonl" else json_export(data), end="")
        elif args.command == "run":
            print(json_export(await export_run(repository, args.id)), end="")
        elif args.command == "replay":
            print("RECORDED HISTORICAL DATA · no models or tools will be invoked")
            async for event in replay(repository, args.id):
                print(event.model_dump_json())
        elif args.command == "delete":
            await repository.delete(args.id)
            print("Deleted logical session records. Existing exports and backups are unaffected.")
    finally:
        await repository.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--session-db", type=Path, default=Path("~/.yourmeow/sessions.sqlite3").expanduser()
    )
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list")
    listing.add_argument("--limit", type=int, default=50)
    for command in ("show", "export", "run", "replay", "delete"):
        cmd = sub.add_parser(command)
        cmd.add_argument("id")
        cmd.add_argument("--format", choices=("json", "jsonl"), default="json")
    chat = sub.add_parser("chat")
    chat.add_argument("--session")
    chat.add_argument("--recording", choices=("off", "metadata", "full"), default="off")
    chat.add_argument("--provider", choices=("lmstudio",), default="lmstudio")
    chat.add_argument("--model", choices=("qwen/qwen3.5-9b",), default="qwen/qwen3.5-9b")
    chat.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    chat.add_argument("--mock", action="store_true")
    chat.add_argument("--thinking", choices=("off", "on"), default=None)
    chat.add_argument("--no-planner", action="store_true")
    chat.add_argument("--planner", action="store_true")
    chat.add_argument("--no-router", action="store_true")
    args = parser.parse_args()
    try:
        asyncio.run(recorded_chat(args) if args.command == "chat" else inspect(args))
    except KeyboardInterrupt:
        print("\nGoodbye.")
    except (StorageError, ImportError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
