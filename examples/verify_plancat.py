"""Two explicit local PlanCat smoke cases. Preserve outputs; no retry or model-load commands."""

import argparse
import asyncio
import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from urllib.request import urlopen

from yourmeow import AgentConfig, InferenceOptions, ModelConfig
from yourmeow.backends.litellm import LiteLLMBackend
from yourmeow.runtime.graph import LangGraphRuntime
from yourmeow.sessions import RecordingPolicy, SessionService
from yourmeow.sessions.export import export_session
from yourmeow.sessions.sqlite import SQLiteRepository

from negocat import NegoCat

CASES = {
    "greeting": "Hello.",
    "complex_negotiation": (
        "My current service bill is $120 per month. I have three confirmed offers: "
        "A costs $70 per month with a $180 upfront fee and a 24-month contract; "
        "B costs $80 per month with no upfront fee and a 12-month contract; "
        "C costs $65 per month with a $300 upfront fee and a 12-month contract. "
        "My hard constraints are at most $85 monthly and a contract no longer than 12 months. "
        "Use the available tools to compare all offers, validate eligibility, and recommend "
        "the eligible offer with the lowest first-year total cost including upfront fees. "
        "Also calculate savings for a hypothetical counteroffer of $75 monthly, no upfront fee, "
        "and 12 months. Distinguish confirmed offers from that hypothetical counteroffer."
    ),
}


def catalogue(base_url):
    url = base_url.rstrip("/").removesuffix("/v1") + "/api/v1/models"
    try:
        with urlopen(url, timeout=5) as response:
            rows = json.load(response)["models"]
        return [
            {"key": row["key"], "loaded_instances": row.get("loaded_instances", [])}
            for row in rows
            if row["key"] in ("qwen/qwen3.5-9b", "liquid/lfm2.5-1.2b")
        ]
    except Exception as exc:  # noqa: BLE001 - metadata optional, sanitized category only
        return {"unavailable": type(exc).__name__}


async def verify(args):
    import litellm

    args.output.mkdir(parents=True, exist_ok=False)
    db = Path(tempfile.mkdtemp(prefix="negocat-qwen-planner-")) / "verification.sqlite3"
    service = SessionService(SQLiteRepository(db))
    records = []
    requests = []
    original = litellm.acompletion

    async def capture(**params):
        # Metadata allowlist only; never retain headers, credentials, SDK objects or hidden reasoning.
        requests.append(
            {
                "case": current_case,
                "phase": "planner" if params.get("response_format") else "executor",
                "model": params.get("model"),
                "api_base": params.get("api_base"),
                "reasoning_effort": params.get("extra_body", {}).get("reasoning_effort"),
                "response_format": params.get("response_format", {}).get("type"),
                "tools_enabled": bool(params.get("tools")),
            }
        )
        return await original(**params)

    litellm.acompletion = capture
    try:
        for current_case, message in CASES.items():
            model = ModelConfig(provider="lmstudio", name="qwen/qwen3.5-9b", base_url=args.base_url)
            planner_model = ModelConfig(
                provider="lmstudio", name=args.planner_model, base_url=args.base_url
            )
            if args.planner_thinking:
                planner_model = planner_model.model_copy(
                    update={"inference": InferenceOptions(thinking=args.planner_thinking)}
                )
            planning = NegoCat.planning_config(
                enabled=True, model=planner_model, router_enabled=False
            )
            before = await asyncio.to_thread(catalogue, args.base_url)
            async with NegoCat(
                config=AgentConfig(name="NegoCat", model=model),
                backend=LiteLLMBackend(max_retries=0),
                owns_backend=True,
                runtime=LangGraphRuntime(NegoCat.runtime_config(model)),
                planning=planning,
            ) as agent:
                handle = await service.create(
                    "negocat", "NegoCat", policy=RecordingPolicy(mode="full")
                )
                started = monotonic()
                result = await service.execution(handle, agent, message).run()
                elapsed = monotonic() - started
                recorded = await export_session(service.repository, handle.session.id)
            after = await asyncio.to_thread(catalogue, args.base_url)
            row = {
                "case": current_case,
                "user_message": message,
                "wall_execution_seconds": elapsed,
                "loaded_models_before": before,
                "loaded_models_after": after,
                "recorded": recorded,
            }
            records.append(row)
            (args.output / f"{current_case}.json").write_text(json.dumps(row, indent=2) + "\n")
            print(
                json.dumps(
                    {
                        "case": current_case,
                        "status": result.status,
                        "planning": result.planning.model_dump(mode="json"),
                        "wall_execution_seconds": elapsed,
                        "model_calls": result.model_calls,
                        "tool_calls": result.tool_calls,
                    }
                ),
                flush=True,
            )
    finally:
        litellm.acompletion = original
        await service.aclose()
        (args.output / "requests.json").write_text(json.dumps(requests, indent=2) + "\n")
        (args.output / "manifest.json").write_text(
            json.dumps(
                {
                    "synthetic_verification": True,
                    "database": str(db),
                    "cases_completed": len(records),
                    "created_at": datetime.now(UTC).isoformat(),
                    "no_explicit_model_load_requests": True,
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--planner-model", default="qwen/qwen3.5-9b")
    parser.add_argument("--planner-thinking", choices=("off", "on"), default=None)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory; existing evidence is never overwritten",
    )
    asyncio.run(verify(parser.parse_args()))
