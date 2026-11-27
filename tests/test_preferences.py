"""Independent consumer: framework preference generation must not execute NegoCat tools."""

import json
from contextlib import asynccontextmanager

from yourmeow import AgentConfig, AgentResponse, Message, MockBackend, ModelConfig, ToolCallRequest
from yourmeow.preferences import MemoryPreferenceRepository, PreferenceService
from yourmeow.preferences.export import export_dataset
from yourmeow.tools import ExecutableTool

from negocat import NegoCat


async def test_negocat_preferences_use_public_interfaces_without_executing_tools():
    calls = []

    class ForbiddenRuntime:
        async def run(self, **params):
            raise AssertionError("Preference generation must not run the agent graph")

        def stream(self, **params):
            raise AssertionError("Preference generation must not stream an agent graph")

    class Agent(NegoCat):
        def get_tools(self):
            def forbidden(**kwargs):
                calls.append(kwargs)
                raise AssertionError("Tool execution is forbidden in candidate generation")

            return tuple(ExecutableTool(t.definition, forbidden) for t in super().get_tools())

    agent = Agent(
        config=AgentConfig(name="NegoCat", model=ModelConfig(provider="mock", name="fixture")),
        backend=MockBackend(),
        runtime=ForbiddenRuntime(),
    )
    service = PreferenceService(MemoryPreferenceRepository())
    dataset = await service.create_dataset("Synthetic consumer test", synthetic=True)
    example = await service.create_custom(
        dataset.id,
        agent_id="negocat",
        agent_name=agent.config.name,
        messages=[
            Message(role="system", content=agent.get_system_prompt()),
            Message(role="user", content="My internet bill is 90."),
        ],
        tools=[t.definition for t in agent.get_tools()],
    )
    comparison = await service.create_comparison(example.id, agent.config.model, agent.config.model)
    responses = iter(
        [
            AgentResponse(
                content="",
                tool_calls=(
                    ToolCallRequest(
                        id="proposal",
                        name="calculate_savings",
                        arguments={"current_bill": 90, "target_bill": 0},
                    ),
                ),
            ),
            AgentResponse(content="What monthly rate are you targeting?"),
        ]
    )

    @asynccontextmanager
    async def backend(agent_id, model):
        response = next(responses)

        class Fixture(MockBackend):
            async def run(self, **params):
                assert params["messages"] == example.messages
                assert any(t.name == "calculate_savings" for t in params["tools"])
                return response

        yield Fixture()

    await service.generate(comparison.id, backend)
    assert calls == []
    await service.label(
        comparison.id,
        outcome="preferred",
        chosen_candidate_id=comparison.candidate_ids[1],
        reason="Synthetic fixture verification",
    )
    exported = await export_dataset(service, dataset.id, include_synthetic=True)
    record = json.loads(exported["jsonl"])
    assert record["chosen"]["content"] == "What monthly rate are you targeting?"
    assert record["rejected"]["tool_calls"][0]["arguments"] == {
        "current_bill": 90,
        "target_bill": 0,
    }
    assert record["synthetic"] and record["label_source"] == "human"
    await service.aclose()
