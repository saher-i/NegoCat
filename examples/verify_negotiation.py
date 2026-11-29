"""Five-turn local call simulation. Actual model output, no retries or external actions."""

import argparse
import asyncio
import json
import tempfile
from pathlib import Path
from time import monotonic

from yourmeow import AgentConfig, InferenceOptions, ModelConfig
from yourmeow.backends.litellm import LiteLLMBackend
from yourmeow.runtime.graph import LangGraphRuntime
from yourmeow.sessions import RecordingPolicy, SessionService
from yourmeow.sessions.export import export_session
from yourmeow.sessions.sqlite import SQLiteRepository

from negocat import NegoCat
from negocat.interaction import NegotiationInteraction


async def verify(args):
    import litellm

    fixture = json.loads((Path(__file__).parent / "fixtures/negotiation.json").read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    previous = json.loads(args.resume.read_text()) if args.resume else None
    database = (
        Path(previous["database"])
        if previous
        else Path(tempfile.mkdtemp(prefix="negocat-call-")) / "verification.sqlite3"
    )
    service = SessionService(SQLiteRepository(database))
    extension = NegotiationInteraction()
    if previous:
        handle = await service.attach(previous["session_id"])
    else:
        state = extension.initialize("negotiator", fixture["brief"])
        state = extension.apply(state, "start", {})
        handle = await service.create("negocat", "NegoCat", policy=RecordingPolicy(mode="full"))
        await service.update_metadata(handle, lambda metadata: {**metadata, "interaction": state})
    requests = []
    rows = []
    original = litellm.acompletion
    turn_number = 0

    async def capture(**params):
        schema = params.get("response_format", {}).get("json_schema", {}).get("schema", {})
        requests.append(
            {
                "turn": turn_number,
                "phase": "router" if "route" in schema.get("properties", {}) else "executor",
                "model": params.get("model"),
                "reasoning_effort": params.get("extra_body", {}).get("reasoning_effort"),
                "messages": params.get("messages"),
                "tools": params.get("tools"),
                "response_format": params.get("response_format"),
            }
        )
        return await original(**params)

    litellm.acompletion = capture
    try:
        for turn_number, text in enumerate(fixture["representative_turns"], 1):
            if turn_number < args.start_turn:
                continue
            application = handle.session.metadata["interaction"]
            if not extension.view(application)["can_send"]:
                rows.append(
                    {"turn": turn_number, "blocked_by_state": application["state"]["status"]}
                )
                break
            model = ModelConfig(
                provider="lmstudio",
                name="qwen/qwen3.5-9b",
                base_url=args.base_url,
                tool_calling=args.tool_calling,
                inference=InferenceOptions(thinking=args.thinking) if args.thinking else None,
            )
            async with NegoCat(
                config=AgentConfig(name="NegoCat", model=model),
                backend=LiteLLMBackend(max_retries=0),
                runtime=LangGraphRuntime(NegoCat.runtime_config(model)),
                owns_backend=True,
            ) as agent:
                extension.bind(agent, application)
                started = monotonic()
                result = await service.execution(handle, agent, text).run()
                elapsed = monotonic() - started
                row = {
                    "turn": turn_number,
                    "representative": text,
                    "response": result.response.content if result.response else None,
                    "run_id": result.run_id,
                    "status": result.status,
                    "error": result.error,
                    "elapsed_seconds": elapsed,
                    "model_calls": result.model_calls,
                    "tool_calls": result.tool_calls,
                    "planning": result.planning.model_dump(mode="json")
                    if result.planning
                    else None,
                    "interaction": handle.session.metadata["interaction"],
                }
                rows.append(row)
                (args.output / "turns.json").write_text(json.dumps(rows, indent=2))
                print(
                    json.dumps(
                        {
                            k: row[k]
                            for k in ["turn", "status", "response", "elapsed_seconds", "tool_calls"]
                        }
                    ),
                    flush=True,
                )
                if result.status != "completed" and not args.continue_after_failure:
                    break
        exported = await export_session(service.repository, handle.session.id)
        (args.output / "session.json").write_text(json.dumps(exported, indent=2))
    finally:
        litellm.acompletion = original
        (args.output / "requests.json").write_text(json.dumps(requests, indent=2))
        (args.output / "fixture.json").write_text(json.dumps(fixture, indent=2))
        (args.output / "manifest.json").write_text(
            json.dumps(
                {
                    "synthetic_verification": True,
                    "tool_calling": args.tool_calling,
                    "thinking_override": args.thinking,
                    "continue_after_failure": args.continue_after_failure,
                    "database": str(database),
                    "session_id": handle.session.id,
                    "completed_turn_records": len(rows),
                    "final_interaction": handle.session.metadata.get("interaction"),
                    "start_turn": args.start_turn,
                    "resumed_from": str(args.resume) if args.resume else None,
                    "method": "Sequential simulation, no retries or rewritten outputs. Failed turns do not enter subsequent active model context.",
                },
                indent=2,
            )
        )
        await service.aclose()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tool-calling", choices=("native", "structured"), default="native")
    p.add_argument("--thinking", choices=("on", "off"), default=None)
    p.add_argument(
        "--continue-after-failure",
        action="store_true",
        help="Send later new representative statements once; never retry failed turns",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--resume",
        type=Path,
        help="Continue a verification session, without retrying earlier turns",
    )
    p.add_argument("--start-turn", type=int, default=1)
    p.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    asyncio.run(verify(p.parse_args()))
