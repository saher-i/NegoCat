from yourmeow import MockBackend, YourMeow

from negocat import NegoCat


async def test_consumer():
    async with NegoCat(backend=MockBackend()) as agent:
        assert isinstance(agent, YourMeow)
        assert agent.config.name == "NegoCat"
        assert agent.config.model.provider == "lmstudio"
        assert agent.config.model.name == "qwen/qwen3.5-9b"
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
        config=AgentConfig(
            name="NegoCat",
            model=ModelConfig(provider="lmstudio", name="qwen/qwen3.5-9b", inference=None),
        ),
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


def test_negocat_thinking_default_and_explicit_overrides():
    from yourmeow import AgentConfig, InferenceOptions, ModelConfig

    model = ModelConfig(provider="lmstudio", name="qwen/qwen3.5-9b")
    agent = NegoCat(backend=MockBackend(), config=AgentConfig(name="NegoCat", model=model))
    assert agent.config.model.inference.thinking == "off"
    assert model.inference is None  # Framework/caller configuration is never mutated.
    provider_default = ModelConfig(provider="lmstudio", name="qwen/qwen3.5-9b", inference=None)
    assert NegoCat.configure_model(provider_default).inference is None
    for thinking in ["on", None]:
        explicit = model.model_copy(update={"inference": InferenceOptions(thinking=thinking)})
        assert NegoCat.configure_model(explicit).inference is explicit.inference
    for provider, name in [
        ("lmstudio", "liquid/lfm2.5-1.2b"),
        ("ollama", "qwen3:8b"),
        ("mock", "echo"),
    ]:
        other = ModelConfig(provider=provider, name=name)
        assert NegoCat.configure_model(other) is other


def test_qwen_testing_limits_and_overrides():
    from yourmeow import ModelConfig

    model = ModelConfig(provider="lmstudio", name="qwen/qwen3.5-9b")
    selected = NegoCat.configure_model(model)
    assert selected.max_tokens == 4096
    assert selected.request_timeout == 180
    assert selected.temperature == 0
    assert NegoCat.runtime_config(selected).max_execution_seconds == 300
    explicit = ModelConfig(
        provider="lmstudio", name=model.name, max_tokens=128, request_timeout=12, temperature=0.5
    )
    result = NegoCat.configure_model(explicit)
    assert (result.max_tokens, result.request_timeout, result.temperature) == (128, 12, 0.5)
    assert (
        NegoCat.runtime_config(
            ModelConfig(provider="lmstudio", name="liquid/lfm2.5-1.2b")
        ).max_execution_seconds
        == 60
    )


def test_qwen_only_development_policy_has_no_fallback():
    import pytest
    from yourmeow import AgentConfig, ModelConfig

    with pytest.raises(ValueError, match="only local Qwen3.5-9B"):
        NegoCat(
            backend=MockBackend(),
            config=AgentConfig(
                name="NegoCat", model=ModelConfig(provider="lmstudio", name="liquid/lfm2.5-1.2b")
            ),
        )
    agent = NegoCat(backend=MockBackend())
    assert agent.config.model.name == "qwen/qwen3.5-9b"
    assert agent.config.model.inference.thinking == "off"


def test_planner_defaults_are_consumer_owned_and_independent():
    options = NegoCat.planning_config()
    assert not options.enabled and options.reasoning_mode == "adaptive"
    assert options.router.enabled and options.router.model.name == "arch-router-1.5b.gguf"
    assert options.router.route_format == "named_routes"
    assert options.model.name == "qwen/qwen3.5-9b"
    assert options.model.inference.thinking == "off"
    from yourmeow import ModelConfig
    from yourmeow.planning import PlanningConfig

    generic = PlanningConfig(model=ModelConfig(provider="mock", name="other-planner"))
    assert not generic.enabled
    assert generic.model.name == "other-planner"


async def test_explicit_planner_injection_and_thinking_override():
    import json

    from yourmeow import AgentResponse
    from yourmeow.planning import PlanCat
    from yourmeow.runtime.graph import LangGraphRuntime

    class Planner(MockBackend):
        calls = 0

        async def run(self, **kwargs):
            self.calls += 1
            assert not kwargs["tools"]
            return AgentResponse(
                content=json.dumps(
                    {
                        "complexity": "simple",
                        "thinking": "on",
                        "justification": "Test fixture",
                        "checklist": [],
                        "constraints": [],
                        "missing_information": [],
                    }
                )
            )

    planner = Planner()
    agent = NegoCat(
        backend=MockBackend(),
        runtime=LangGraphRuntime(),
        planner=PlanCat(planner),
        planning=NegoCat.planning_config(enabled=True, reasoning_mode="off", router_enabled=False),
    )
    result = await agent.run("Hello")
    assert planner.calls == 1 and result.planning.applied_thinking == "off"
    assert result.planning.decision.thinking == "on"
    assert result.tool_calls == 0


def test_planner_thinking_is_independent_and_liquid_stays_supported():
    from yourmeow import InferenceOptions, ModelConfig

    executor = NegoCat.configure_model(
        ModelConfig(
            provider="lmstudio", name="qwen/qwen3.5-9b", inference=InferenceOptions(thinking="on")
        )
    )
    planner = NegoCat.planning_config().model
    assert planner.inference.thinking == "off" and executor.inference.thinking == "on"
    assert planner.name == executor.name and planner.base_url is not None
    liquid = NegoCat.planning_config(
        model=ModelConfig(provider="lmstudio", name="liquid/lfm2.5-1.2b")
    )
    assert liquid.model.inference is None
    custom = planner.model_copy(update={"inference": InferenceOptions(thinking="on")})
    assert NegoCat.planning_config(model=custom).model.inference.thinking == "on"


async def test_router_only_default_is_injectable_and_never_invokes_plancat():
    from yourmeow import AgentResponse
    from yourmeow.planning import ReasoningRouter
    from yourmeow.runtime.graph import LangGraphRuntime

    class Binary(MockBackend):
        calls = 0

        async def run(self, **request):
            self.calls += 1
            assert not request["tools"]
            return AgentResponse(content='{"route":"thinking_off"}')

    backend = Binary()
    agent = NegoCat(
        backend=MockBackend(),
        runtime=LangGraphRuntime(),
        router=ReasoningRouter(backend),
        planning=NegoCat.planning_config(router_enabled=True),
    )
    result = await agent.run("hello")
    assert backend.calls == 1 and not result.planning.planner_invoked
    assert result.planning.applied_thinking == "off" and agent.runtime.planner is None


async def test_mlxserve_qwen_is_an_explicit_local_consumer_choice():
    from yourmeow import AgentConfig, InferenceOptions, ModelConfig

    model = ModelConfig(
        provider="mlxserve",
        name="lmstudio-community/Qwen3.5-9B-MLX-4bit",
        tool_calling="structured",
    )
    async with NegoCat(
        config=AgentConfig(name="NegoCat", model=model), backend=MockBackend()
    ) as agent:
        assert agent.config.model.max_tokens == 4096
        assert agent.config.model.request_timeout == 180
        assert agent.config.model.inference == InferenceOptions(thinking="off")
        assert (await agent.run("Hello")).content == "NegoCat: Hello"
    explicit = model.model_copy(update={"inference": InferenceOptions(thinking="on")})
    assert NegoCat.configure_model(explicit).inference.thinking == "on"


def test_studio_mlxserve_executor_preserves_existing_lmstudio_router_default(monkeypatch):
    import runpy
    from pathlib import Path

    from yourmeow.studio import Studio

    launched = []
    monkeypatch.setattr(Studio, "run", lambda self, **kwargs: launched.append(self))
    monkeypatch.setattr(
        "sys.argv", ["studio.py", "--provider", "mlxserve", "--tool-calling", "structured"]
    )
    runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "examples/studio.py"), run_name="__main__"
    )
    registration = launched[0].registry.agents["negocat"]
    assert registration.model.provider == "mlxserve"
    assert str(registration.model.base_url) == "http://127.0.0.1:11234/v1"
    assert registration.planning.reasoning_mode == "adaptive"
    assert not registration.planning.enabled
    assert registration.planning.router.enabled
    assert not registration.planning.router.fallback_models
    assert registration.planning.router.model.provider == "lmstudio"
    assert str(registration.planning.router.model.base_url) == "http://127.0.0.1:1234/v1"


def test_router_has_no_secondary_by_default():
    cfg = NegoCat.router_config()
    assert cfg.model.provider == "lmstudio"
    assert not cfg.fallback_models
    assert not NegoCat.router_config(fallback_models=[]).fallback_models
