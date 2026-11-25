"""Opt-in live M2 verification. Uses local LM Studio; never executes tools."""

import asyncio
import json
import socket
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Any
from unittest.mock import patch

import litellm
from yourmeow import AgentConfig, ModelConfig, ToolDefinition
from yourmeow.backends.litellm import LiteLLMBackend
from yourmeow.llm.errors import ProviderUnavailableError, RequestTimeoutError

from negocat import NegoCat

TOOL = ToolDefinition(
    name="calculate_savings",
    description="Calculate monthly savings between current_bill and target_bill. Return a tool call.",
    input_schema={
        "type": "object",
        "properties": {"current_bill": {"type": "number"}, "target_bill": {"type": "number"}},
        "required": ["current_bill", "target_bill"],
        "additionalProperties": False,
    },
)
REQUEST = "Use calculate_savings to calculate savings between a $90 monthly bill and a $65 target bill. Call the tool with current_bill=90 and target_bill=65. Do not calculate the result yourself."


class SavingsDemo(NegoCat):
    def get_tools(self) -> tuple[ToolDefinition, ...]:
        return (TOOL,)


class ObservedStream:
    """Observe real SDK stream cleanup without replacing its chunks."""

    def __init__(self, stream: Any) -> None:
        self.stream = stream
        self.closed = False

    def __aiter__(self) -> AsyncIterator[Any]:
        return self

    async def __anext__(self) -> Any:
        return await anext(self.stream)

    async def aclose(self) -> None:
        try:
            await self.stream.aclose()
        finally:
            self.closed = True


async def main() -> None:
    original = litellm.acompletion
    streams: list[ObservedStream] = []
    requests = 0

    async def observed(**kwargs: Any) -> Any:
        nonlocal requests
        requests += 1
        definition = kwargs["tools"][0]
        assert definition == {
            "type": "function",
            "function": {
                "name": TOOL.name,
                "description": TOOL.description,
                "parameters": TOOL.input_schema,
            },
        }
        result = await original(**kwargs)
        if kwargs.get("stream"):
            result = ObservedStream(result)
            streams.append(result)
        return result

    config = AgentConfig(
        name="NegoCat",
        model=ModelConfig(
            provider="lmstudio",
            name="liquid/lfm2.5-1.2b",
            base_url="http://127.0.0.1:1234/v1",
            temperature=0,
            max_tokens=128,
            request_timeout=30,
        ),
    )
    backend = LiteLLMBackend(max_retries=0)
    async with SavingsDemo(config=config, backend=backend, owns_backend=True) as agent:
        with patch.object(litellm, "acompletion", observed):
            response = await agent.run(REQUEST)
            assert len(response.tool_calls) == 1
            call = response.tool_calls[0]
            assert call.id and call.name == TOOL.name
            assert call.arguments == {"current_bill": 90, "target_bill": 65}
            print("COMPLETION", call.model_dump_json())
            events = [e async for e in agent.stream(REQUEST)]
            result = events[-1].response
            assert result is not None and len(result.tool_calls) == 1
            streamed = result.tool_calls[0]
            fragments = [e for e in events if e.type == "tool_call_delta"]
            assert fragments
            assert "".join(e.id_delta for e in fragments) == streamed.id
            assert "".join(e.name_delta for e in fragments) == streamed.name == TOOL.name
            assert (
                json.loads("".join(e.delta for e in fragments))
                == streamed.arguments
                == call.arguments
            )
            assert sum(e.type == "tool_call_completed" for e in events) == 1
            assert streams[-1].closed
            print("STREAM", streamed.model_dump_json(), "delta_events=", len(fragments))
            print("FRAGMENTS", json.dumps([e.model_dump(exclude_none=True) for e in fragments]))

            first_event = asyncio.Event()

            async def consume() -> None:
                async with aclosing(agent.stream(REQUEST)) as iterator:
                    async for event in iterator:
                        if event.type in {"text_delta", "tool_call_delta"}:
                            first_event.set()
                            # Pause with a live stream so task cancellation crosses the cleanup path.
                            await asyncio.Event().wait()

            task = asyncio.create_task(consume())
            try:
                await asyncio.wait_for(first_event.wait(), timeout=35)
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    print("CANCELLATION propagated; provider_stream_closed=", streams[-1].closed)
                else:
                    raise AssertionError("Cancellation was suppressed")
                assert streams[-1].closed
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            print(
                "REQUEST_SCHEMAS verified=",
                requests,
                "tool_execution=NONE (no callable registered)",
            )

    # Reserve a bound non-listening local port, avoiding unrelated running services.
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
        failing = LiteLLMBackend(max_retries=0)
        failed_config = config.model_copy(
            update={
                "model": ModelConfig(
                    provider="lmstudio",
                    name="liquid/lfm2.5-1.2b",
                    base_url=f"http://127.0.0.1:{port}/v1",
                    request_timeout=2,
                )
            }
        )
        async with SavingsDemo(config=failed_config, backend=failing, owns_backend=True) as agent:
            for mode in ("run", "stream"):
                try:
                    if mode == "run":
                        await agent.run(REQUEST)
                    else:
                        _ = [e async for e in agent.stream(REQUEST)]
                except (ProviderUnavailableError, RequestTimeoutError) as exc:
                    print("CONNECTION_FAILURE", mode, type(exc).__name__, str(exc))
                else:
                    raise AssertionError("Expected connection failure")
    print("PASS: all live M2 assertions")


if __name__ == "__main__":
    asyncio.run(main())
