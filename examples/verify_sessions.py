"""Opt-in local verification. Uses a temporary database; no downloads or cloud calls."""

import argparse
import asyncio
import json
import tempfile
from pathlib import Path

from yourmeow import AgentConfig, ModelConfig
from yourmeow.backends.litellm import LiteLLMBackend
from yourmeow.runtime.graph import LangGraphRuntime
from yourmeow.sessions import RecordingPolicy, SessionService
from yourmeow.sessions.export import export_session, invocation_jsonl, replay
from yourmeow.sessions.sqlite import SQLiteRepository

from negocat import NegoCat


async def verify(args: argparse.Namespace) -> None:
    if args.provider not in ("lmstudio", "ollama", "ollama_chat"):
        raise ValueError(
            "This verification command is restricted to explicitly selected local providers"
        )
    model = ModelConfig(
        provider=args.provider,
        name=args.model,
        base_url=args.base_url,
        temperature=0,
        max_tokens=512,
        request_timeout=45,
    )
    with tempfile.TemporaryDirectory(prefix="negocat-session-verification-") as temp:
        path = Path(temp) / "sessions.sqlite3"
        for streaming in (False, True):
            service = SessionService(SQLiteRepository(path))
            handle = await service.create("negocat", "NegoCat", policy=RecordingPolicy(mode="full"))
            try:
                async with NegoCat(
                    config=AgentConfig(name="NegoCat", model=model),
                    backend=LiteLLMBackend(max_retries=0),
                    runtime=LangGraphRuntime(),
                    owns_backend=True,
                ) as agent:
                    execution = service.execution(
                        handle,
                        agent,
                        "Use calculate_savings with current_bill=90 and target_bill=65. Summarize the actual tool result.",
                    )
                    if streaming:
                        async for _ in execution.stream():
                            pass
                        result = execution.result
                    else:
                        result = await execution.run()
                data = await export_session(service.repository, handle.session.id)
                run = data["runs"][0]
                tools = run["tool_executions"]
                correct = any(
                    t["tool_name"] == "calculate_savings"
                    and t["result"]
                    and t["result"]["output"] == {"monthly_savings": 25, "annual_savings": 300}
                    for t in tools
                )
                result_in_next_input = any(
                    i["messages"]
                    and any(
                        m["role"] == "tool" and "monthly_savings" in m["content"]
                        for m in i["messages"]
                    )
                    for i in run["model_invocations"]
                )
                print(
                    json.dumps(
                        {
                            "streaming": streaming,
                            "session_id": handle.session.id,
                            "run_id": result.run_id,
                            "status": result.status,
                            "correct_tool_output": correct,
                            "tool_result_in_next_input": result_in_next_input,
                            "model_calls": result.model_calls,
                            "tool_calls": result.tool_calls,
                            "events": len(run["runtime_events"]),
                            "final": result.response.content if result.response else None,
                        },
                        indent=2,
                    )
                )
                assert result.status == "completed" and correct and result_in_next_input, (
                    "Model/tool verification failed; outputs above are preserved as observed"
                )
                assert len(invocation_jsonl(data).splitlines()) == result.model_calls
            finally:
                await service.aclose()
            # New repository/service proves independent restoration; replay has no backend/tool inputs.
            restored_service = SessionService(SQLiteRepository(path))
            try:
                restored = await restored_service.attach(handle.session.id)
                assert restored.history[-1].role == "assistant"
                events = [e async for e in replay(restored_service.repository, result.run_id)]
                assert events[-1].type == "run_completed"
                await restored_service.repository.delete(handle.session.id)
                assert await restored_service.repository.get("runs", result.run_id) is None
                print("Reopen, offline replay, and cascading logical deletion verified.")
            finally:
                await restored_service.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("lmstudio",), default="lmstudio")
    parser.add_argument("--model", choices=("qwen/qwen3.5-9b",), default="qwen/qwen3.5-9b")
    parser.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    args = parser.parse_args()
    asyncio.run(verify(args))


if __name__ == "__main__":
    main()
