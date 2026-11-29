"""Three synthetic local-model simulations; separate temp DB, actual outputs, no manual retries."""

import argparse
import asyncio
import json
import tempfile
from pathlib import Path
from time import monotonic

from yourmeow import AgentConfig, ModelConfig
from yourmeow.backends.litellm import LiteLLMBackend
from yourmeow.planning import ReasoningRouter
from yourmeow.runtime.graph import LangGraphRuntime
from yourmeow.sessions import RecordingPolicy, SessionService
from yourmeow.sessions.export import export_session
from yourmeow.sessions.sqlite import SQLiteRepository

from negocat import NegoCat
from negocat.interaction import NegotiationInteraction

CASES = [
    {
        "id": "constraints",
        "expected": "Reject 24-month offer; final offer eligible, seek approval; savings 28/336.",
        "turns": [
            "I can offer $75 per month, no upfront fees, with a 24-month contract.",
            "My supervisor confirmed $62 per month, no upfront fees, and a 12-month contract. No additional restrictions. This is our final offer.",
        ],
    },
    {
        "id": "missing_fee",
        "expected": "Ask about unknown upfront fee, then record zero fee and seek approval; savings 27/324.",
        "turns": [
            "I can offer $63 per month with a 12-month contract. I have not checked the upfront fee yet.",
            "I confirmed there is no upfront fee. The $63 monthly price and 12-month contract are confirmed, with no other restrictions. This is our final offer.",
        ],
    },
    {
        "id": "correction",
        "expected": "Reject initial 24-month term; latest corrected 12-month offer eligible; savings 26/312.",
        "turns": [
            "I have a confirmed $64 per month offer, no upfront fees, but a 24-month contract.",
            "Correction: I misread the contract. That same $64 per month offer is for 12 months, not 24. No upfront fees or other restrictions. These are confirmed final terms.",
        ],
    },
]


async def main(
    output, fixture_path=None, streaming=False, memory=False, continue_after_failure=False
):
    output.mkdir(parents=True, exist_ok=False)
    database = Path(tempfile.mkdtemp(prefix="negocat-source-verification-")) / "sessions.sqlite3"
    fixture = json.loads(
        (fixture_path or (Path(__file__).parent / "fixtures/negotiation.json")).read_text()
    )
    brief = fixture["brief"]
    cases = fixture.get("cases", CASES)
    (output / "fixtures.json").write_text(
        json.dumps({"synthetic_verification": True, "brief": brief, "cases": cases}, indent=2)
    )
    service = SessionService(SQLiteRepository(database))
    extension = NegotiationInteraction()
    rows = []
    try:
        for case in cases:
            handle = await service.create("negocat", "NegoCat", policy=RecordingPolicy(mode="full"))
            state = extension.apply(
                extension.initialize("negotiator", case.get("brief", brief)), "start", {}
            )
            await service.update_metadata(
                handle, lambda metadata, state=state: {**metadata, "interaction": state}
            )
            for text in case["turns"]:
                if not extension.view(handle.session.metadata["interaction"])["can_send"]:
                    break
                model = ModelConfig(
                    provider="mlxserve",
                    name="lmstudio-community/Qwen3.5-9B-MLX-4bit",
                    base_url="http://127.0.0.1:11234/v1",
                    tool_calling="structured",
                )
                backend = LiteLLMBackend(max_retries=0)
                if memory:
                    from yourmeow.inference.profiler import ProfilingBackend

                    backend = ProfilingBackend(backend, memory=True, owns_backend=True)
                async with NegoCat(
                    config=AgentConfig(name="NegoCat", model=model),
                    backend=backend,
                    runtime=LangGraphRuntime(NegoCat.runtime_config(model)),
                    planning=NegoCat.planning_config(),
                    router=ReasoningRouter(LiteLLMBackend(max_retries=0), owns_backend=True),
                    owns_backend=True,
                    owns_runtime=True,
                ) as agent:
                    extension.bind(agent, handle.session.metadata["interaction"])
                    started = monotonic()
                    events = []
                    if streaming:
                        result = None
                        async for event in service.execution(handle, agent, text).stream():
                            events.append(
                                {
                                    "type": event.type,
                                    "model_calls": event.model_calls,
                                    "tool_calls": event.tool_calls,
                                    "elapsed_seconds": monotonic() - started,
                                    "error": event.error,
                                }
                            )
                            if event.result is not None:
                                result = event.result
                        if result is None:
                            raise RuntimeError("Execution ended without a result")
                    else:
                        result = await service.execution(handle, agent, text).run()
                    row = {
                        "case": case["id"],
                        "events": events,
                        "input": text,
                        "run_id": result.run_id,
                        "runtime_status": result.status,
                        "error": result.error,
                        "response": result.response.content if result.response else None,
                        "duration_seconds": monotonic() - started,
                        "model_calls": result.model_calls,
                        "tool_calls": result.tool_calls,
                        "planning": result.planning.model_dump(mode="json")
                        if result.planning
                        else None,
                    }
                    rows.append(row)
                    (output / "results.json").write_text(json.dumps(rows, indent=2))
                    print(json.dumps(row), flush=True)
                    if result.status != "completed" and not continue_after_failure:
                        break
            state = handle.session.metadata["interaction"]
            if extension.view(state)["status"] == "awaiting_customer_approval":
                # Synthetic test approval, not a human preference label or external action.
                approved = extension.apply(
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
                    "database": str(database),
                    "synthetic_verification": True,
                    "policy": "Adaptive; no secondary router; existing bounded empty-budget retry only",
                    "cases": len(cases),
                    "streaming": streaming,
                    "memory_profiling": memory,
                    "continue_after_failure": continue_after_failure,
                },
                indent=2,
            )
        )
    finally:
        await service.aclose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--memory", action="store_true")
    parser.add_argument(
        "--continue-after-failure",
        action="store_true",
        help="Send the next predefined new representative statement after failure; never manually retry failed inputs",
    )
    args = parser.parse_args()
    asyncio.run(
        main(args.output, args.fixtures, args.stream, args.memory, args.continue_after_failure)
    )
