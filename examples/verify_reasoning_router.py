"""Four sequential local smoke turns plus two direct-executor latency controls. No retries."""

import argparse
import asyncio
import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic

from verify_plancat import CASES, catalogue
from yourmeow import AgentConfig, ModelConfig
from yourmeow.backends.litellm import LiteLLMBackend
from yourmeow.runtime.graph import LangGraphRuntime
from yourmeow.sessions import RecordingPolicy, SessionService
from yourmeow.sessions.export import export_session
from yourmeow.sessions.sqlite import SQLiteRepository

from negocat import NegoCat

GREETING = "Hello! How are you?"
CALCULATION = "Calculate my savings if my internet bill decreases from $90 to $65."
CORRECTION = (
    "Correction: my maximum monthly budget is now $70, not $85, and offer C's upfront fee "
    "is $120, not $300. My 12-month contract limit is unchanged. Re-evaluate all the confirmed "
    "offers using the corrected information. Which eligible offer now has the lowest first-year "
    "cost? Does the hypothetical $75 counteroffer fit the revised budget? Keep confirmed and "
    "hypothetical offers separate."
)


async def verify(args):
    import litellm

    args.output.mkdir(parents=True, exist_ok=False)
    database = Path(tempfile.mkdtemp(prefix="negocat-reasoning-router-")) / "verification.sqlite3"
    service = SessionService(SQLiteRepository(database))
    original = litellm.acompletion
    requests = []
    summaries = []
    current_case = None

    async def capture(**params):
        schema = params.get("response_format", {}).get("json_schema", {}).get("schema", {})
        phase = (
            "router"
            if "requires_thinking" in schema.get("properties", {})
            else "planner"
            if schema
            else "executor"
        )
        requests.append(
            {
                "case": current_case,
                "phase": phase,
                "model": params.get("model"),
                "api_base": params.get("api_base"),
                "reasoning_effort": params.get("extra_body", {}).get("reasoning_effort"),
                "response_format": params.get("response_format", {}).get("type"),
                "tools_enabled": bool(params.get("tools")),
                "messages": params.get("messages"),
            }
        )
        return await original(**params)

    litellm.acompletion = capture
    try:
        complex_handle = None
        cases = [
            ("greeting", GREETING, True),
            ("calculation", CALCULATION, True),
            ("complex_negotiation", CASES["complex_negotiation"], True),
            ("correction", CORRECTION, True),
            ("direct_greeting", GREETING, False),
            ("direct_calculation", CALCULATION, False),
        ]
        for current_case, message, routing in cases:
            model = ModelConfig(provider="lmstudio", name="qwen/qwen3.5-9b", base_url=args.base_url)
            options = NegoCat.planning_config(
                enabled=False,
                router=NegoCat.router_config(
                    enabled=routing,
                    model=ModelConfig(
                        provider="lmstudio", name="liquid/lfm2.5-1.2b", base_url=args.base_url
                    ),
                ),
            )
            # Explicit endpoint override applies independently to each local component.
            options = options.model_copy(
                update={
                    "router": options.router.model_copy(
                        update={
                            "model": options.router.model.model_copy(
                                update={"base_url": model.base_url}
                            )
                        }
                    )
                }
            )
            before = await asyncio.to_thread(catalogue, args.base_url)
            async with NegoCat(
                config=AgentConfig(name="NegoCat", model=model),
                backend=LiteLLMBackend(max_retries=0),
                runtime=LangGraphRuntime(NegoCat.runtime_config(model)),
                planning=options,
                owns_backend=True,
            ) as agent:
                handle = (
                    complex_handle
                    if current_case == "correction"
                    else await service.create(
                        "negocat", "NegoCat", policy=RecordingPolicy(mode="full")
                    )
                )
                if current_case == "complex_negotiation":
                    complex_handle = handle
                execution = service.execution(handle, agent, message)
                started = monotonic()
                result = await execution.run()
                elapsed = monotonic() - started
                exported = await export_session(service.repository, handle.session.id)
                run = next(row for row in exported["runs"] if row["run"]["id"] == result.run_id)
            after = await asyncio.to_thread(catalogue, args.base_url)
            row = {
                "case": current_case,
                "user_message": message,
                "wall_execution_seconds": elapsed,
                "loaded_models_before": before,
                "loaded_models_after": after,
                "recorded": exported,
                "selected_run": run,
            }
            (args.output / f"{current_case}.json").write_text(json.dumps(row, indent=2) + "\n")
            trace = result.planning
            summary = {
                "case": current_case,
                "run_id": result.run_id,
                "status": result.status,
                "error": result.error,
                "routing": trace.router.model_dump(mode="json") if trace.router else None,
                "planner_invoked": trace.planner_invoked,
                "applied_thinking": trace.applied_thinking,
                "wall_execution_seconds": elapsed,
                "model_calls": result.model_calls,
                "tool_calls": result.tool_calls,
                "final_response": result.response.content if result.response else None,
            }
            summaries.append(summary)
            print(json.dumps(summary), flush=True)
    finally:
        litellm.acompletion = original
        await service.aclose()
        (args.output / "requests.json").write_text(json.dumps(requests, indent=2) + "\n")
        (args.output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
        (args.output / "manifest.json").write_text(
            json.dumps(
                {
                    "synthetic_verification": True,
                    "database": str(database),
                    "created_at": datetime.now(UTC).isoformat(),
                    "completed_executions": len(summaries),
                    "method": "four routed turns; two single direct-OFF controls afterward, no repetitions or hidden retries; residency not controlled",
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory; historical evidence is never overwritten",
    )
    asyncio.run(verify(parser.parse_args()))
