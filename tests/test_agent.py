from yourmeow import MockBackend, YourMeow

from negocat import NegoCat


async def test_consumer():
    async with NegoCat(backend=MockBackend()) as agent:
        assert isinstance(agent, YourMeow)
        assert agent.config.name == "NegoCat"
        assert agent.config.model.provider == "ollama"
        assert agent.config.model.name == "qwen3:8b"
        from negocat.prompts import SYSTEM_PROMPT

        assert agent.get_system_prompt() == SYSTEM_PROMPT
        assert not agent.get_tools()
        response = await agent.run("Lower my bill")
        events = [e async for e in agent.stream("Lower my bill")]
        assert response.content == "NegoCat: Lower my bill"
        assert events[-1].response == response
        assert "".join(e.delta for e in events) == response.content


async def test_litellm_consumer(monkeypatch):
    import pytest

    pytest.importorskip("litellm")
    from unittest.mock import AsyncMock

    from yourmeow import AgentConfig, ModelConfig
    from yourmeow.backends.litellm import LiteLLMBackend

    backend = LiteLLMBackend()
    transport = AsyncMock(
        return_value={"choices": [{"message": {"content": "strategy"}, "finish_reason": "stop"}]}
    )
    monkeypatch.setattr(backend._llm, "acompletion", transport)
    agent = NegoCat(
        config=AgentConfig(name="NegoCat", model=ModelConfig(provider="lmstudio", name="local")),
        backend=backend,
    )
    assert (await agent.run("Help")).content == "strategy"
    from negocat.prompts import SYSTEM_PROMPT

    assert transport.call_args.kwargs["messages"][0]["content"] == SYSTEM_PROMPT


async def test_profiling_is_reusable_by_consumer_without_provider_logic():
    from yourmeow.inference import ProfilingBackend

    backend = ProfilingBackend(MockBackend())
    async with NegoCat(backend=backend) as agent:
        response = await agent.run("A reusable profiling request")
        assert response.inference_metrics.values["end_to_end_seconds"].value >= 0
        assert "NegoCat" in response.content
