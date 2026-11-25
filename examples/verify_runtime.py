"""Explicit local-provider runtime verification; never contacts bill providers."""

import argparse
import asyncio
import json
from contextlib import aclosing
from unittest.mock import patch

from yourmeow import AgentConfig, ModelConfig
from yourmeow.backends.litellm import LiteLLMBackend
from yourmeow.runtime import RuntimeConfig
from yourmeow.runtime.graph import LangGraphRuntime
from yourmeow.tools import ExecutableTool

from negocat import NegoCat
from negocat.tools import calculate_savings


async def verify(args: argparse.Namespace) -> None:
    executions: list[dict] = []
    inputs: list[list] = []

    def measured(current_bill: float, target_bill: float) -> dict:
        output = calculate_savings.function(current_bill=current_bill, target_bill=target_bill)
        executions.append(output)
        print("EXECUTED", json.dumps(output))
        return output

    class Demo(NegoCat):
        def get_tools(self):
            return (ExecutableTool(calculate_savings.definition, measured),)

    backend = LiteLLMBackend(max_retries=0)
    original = backend._llm.acompletion

    async def observed(**kwargs):
        inputs.append(kwargs["messages"])
        print("MODEL_REQUEST", len(inputs), "roles=", [m["role"] for m in kwargs["messages"]])
        for message in kwargs["messages"]:
            if message["role"] == "tool":
                print("TOOL_MESSAGE", message["tool_call_id"], message["content"])
        return await original(**kwargs)

    config = AgentConfig(
        name="NegoCat",
        model=ModelConfig(
            provider=args.provider,
            name=args.model,
            base_url=args.base_url,
            temperature=0,
            max_tokens=256,
            request_timeout=45,
        ),
    )
    request = "My monthly bill is $90. Use calculate_savings with current_bill=90 and target_bill=65. After receiving the tool result, explain the monthly and annual savings without calling the tool again."
    if args.multi:
        request = "Use calculate_savings twice: first current_bill=90 target_bill=65, then current_bill=90 target_bill=70. After both results, summarize both annual savings without further tool calls."
    async with Demo(
        config=config,
        backend=backend,
        owns_backend=True,
        runtime=LangGraphRuntime(RuntimeConfig(max_model_calls=4, max_execution_seconds=90)),
    ) as agent:
        with patch.object(backend._llm, "acompletion", observed):
            for streaming in (False, True):
                inputs.clear()
                executions.clear()
                print("MODE", "stream" if streaming else "run")
                if streaming:
                    result = None
                    async with aclosing(agent.stream(request)) as events:
                        async for event in events:
                            print("EVENT", event.type, event.model_calls, event.tool_calls)
                            if event.result:
                                result = event.result
                else:
                    result = await agent.run(request)
                assert result is not None
                print(
                    "RESULT",
                    result.status,
                    "model_calls=",
                    result.model_calls,
                    "tool_calls=",
                    result.tool_calls,
                    "text=",
                    result.response.content,
                )
                assert executions and executions[0] == {
                    "monthly_savings": 25,
                    "annual_savings": 300,
                }
                assert len(inputs) >= 2
                tool_message = next(m for m in inputs[1] if m["role"] == "tool")
                assert json.loads(tool_message["content"])["output"] == executions[0]
                assistant_call = next(m for m in inputs[1] if m.get("tool_calls"))["tool_calls"][0]
                assert assistant_call["id"] == tool_message["tool_call_id"]
                if args.multi:
                    assert len(executions) >= 2, "Model did not perform both requested calculations"
                assert result.status == "completed", (
                    "Model failed to terminate within runtime limits"
                )
                assert result.response.content and not result.response.tool_calls
                print(
                    "VERIFIED actual execution, correlated tool result in next request, final model response"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--multi", action="store_true")
    parser.add_argument("--provider", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url")
    asyncio.run(verify(parser.parse_args()))


if __name__ == "__main__":
    main()
