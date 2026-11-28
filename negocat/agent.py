from typing import TYPE_CHECKING, Any

from yourmeow import (
    AgentConfig,
    ExecutionBackend,
    InferenceOptions,
    MockBackend,
    ModelConfig,
    YourMeow,
)

if TYPE_CHECKING:
    from yourmeow.planning import PlanCat, PlanningConfig, Router
    from yourmeow.runtime import AgentRuntime

from .prompts import SYSTEM_PROMPT


class NegoCat(YourMeow):
    @staticmethod
    def is_local_qwen(model: ModelConfig) -> bool:
        name = model.name.removeprefix("lmstudio/").removeprefix("lm_studio/")
        return model.provider in {"lmstudio", "lm_studio"} and name == "qwen/qwen3.5-9b"

    @staticmethod
    def configure_model(model: ModelConfig) -> ModelConfig:
        """Consumer defaults for the verified local Qwen model; explicit options win."""
        if not NegoCat.is_local_qwen(model):
            return model
        updates = {
            key: value
            for key, value in {"max_tokens": 4096, "request_timeout": 180, "temperature": 0}.items()
            if key not in model.model_fields_set
        }
        if model.inference is None and "inference" not in model.model_fields_set:
            updates["inference"] = InferenceOptions(thinking="off")
        return model.model_copy(update=updates) if updates else model

    @staticmethod
    def runtime_config(model: ModelConfig):
        """Application runtime preset; callers may inject a different runtime."""
        from yourmeow.runtime.models import RuntimeConfig

        return RuntimeConfig(max_execution_seconds=300 if NegoCat.is_local_qwen(model) else 60)

    @staticmethod
    def planner_model_config(model: ModelConfig | None = None) -> ModelConfig:
        """Planner-only defaults; explicit inference settings remain overridable."""
        model = model or ModelConfig(
            provider="lmstudio", name="qwen/qwen3.5-9b", base_url="http://127.0.0.1:1234/v1"
        )
        updates = {
            key: value
            for key, value in {
                "temperature": 0,
                "max_tokens": 1024,
                "request_timeout": 30,
            }.items()
            if key not in model.model_fields_set
        }
        if NegoCat.is_local_qwen(model) and "inference" not in model.model_fields_set:
            updates["inference"] = InferenceOptions(thinking="off")
        return model.model_copy(update=updates)

    @staticmethod
    def router_config(*, enabled=True, model=None, route_format=None):
        """Consumer-owned LM Studio router preset; no local classifier process."""
        from yourmeow.planning import RouterConfig

        model = model or ModelConfig(
            provider="lmstudio", name="arch-router-1.5b.gguf", base_url="http://127.0.0.1:1234/v1"
        )
        updates = {
            key: value
            for key, value in {"temperature": 0, "max_tokens": 32, "request_timeout": 15}.items()
            if key not in model.model_fields_set
        }
        model = model.model_copy(update=updates)
        if NegoCat.is_local_qwen(model) and "inference" not in model.model_fields_set:
            model = model.model_copy(update={"inference": InferenceOptions(thinking="off")})
        return RouterConfig(
            enabled=enabled,
            model=model,
            route_format=route_format
            or ("named_routes" if model.name == "arch-router-1.5b.gguf" else "boolean"),
        )

    @staticmethod
    def planning_config(
        *, enabled=False, reasoning_mode=None, model=None, router_enabled=True, router=None
    ):
        """Consumer-owned defaults, independent of the executor allowlist."""
        from yourmeow.planning import PlanningConfig

        return PlanningConfig(
            enabled=enabled,
            reasoning_mode=reasoning_mode
            or (
                "adaptive"
                if enabled or (router.enabled if router else router_enabled)
                else "configured"
            ),
            model=NegoCat.planner_model_config(model),
            router=router or NegoCat.router_config(enabled=router_enabled),
        )

    def __init__(
        self,
        *,
        backend: ExecutionBackend,
        config: AgentConfig | None = None,
        owns_backend: bool = False,
        runtime: "AgentRuntime | None" = None,
        planning: "PlanningConfig | None" = None,
        planner: "PlanCat | None" = None,
        router: "Router | None" = None,
        owns_runtime: bool = False,
    ) -> None:
        config = config or AgentConfig(
            name="NegoCat",
            model=ModelConfig(
                provider="lmstudio", name="qwen/qwen3.5-9b", base_url="http://127.0.0.1:1234/v1"
            ),
        )
        if config.model.provider != "mock" and not self.is_local_qwen(config.model):
            raise ValueError(
                "NegoCat development currently supports only LM Studio qwen/qwen3.5-9b; no model fallback is enabled"
            )
        if runtime is not None:
            from yourmeow.planning import PlanCat, ReasoningRouter
            from yourmeow.runtime.graph import LangGraphRuntime

            if isinstance(runtime, LangGraphRuntime):
                if planning is None and (
                    config.model.provider == "mock" or isinstance(backend, MockBackend)
                ):
                    planning = self.planning_config(enabled=False, reasoning_mode="off")
                elif planning is None:
                    explicit = config.model.inference
                    mode = (
                        explicit.thinking
                        if explicit and "inference" in config.model.model_fields_set
                        else None
                    )
                    planning = self.planning_config(reasoning_mode=mode)
                if planner is None and planning.enabled:
                    from yourmeow.backends.litellm import LiteLLMBackend

                    planner = PlanCat(LiteLLMBackend(max_retries=0), owns_backend=True)
                    owns_runtime = True
                if (
                    router is None
                    and planning.reasoning_mode == "adaptive"
                    and planning.router
                    and planning.router.enabled
                ):
                    from yourmeow.backends.litellm import LiteLLMBackend

                    router = ReasoningRouter(LiteLLMBackend(max_retries=0), owns_backend=True)
                    owns_runtime = True
                # Copy rather than mutate an injected/shared runtime instance.
                from copy import copy

                runtime = copy(runtime)
                runtime.planner = planner
                runtime.router = router
                runtime = runtime.with_planning(planning)
        super().__init__(
            config=config.model_copy(update={"model": self.configure_model(config.model)}),
            backend=backend,
            owns_backend=owns_backend,
            owns_runtime=owns_runtime,
            runtime=runtime,
        )

    def get_system_prompt(self) -> str:
        return SYSTEM_PROMPT

    def get_tools(self) -> tuple[Any, ...]:
        if self.runtime is None:
            return ()
        from .tools import calculate_savings, compare_offers, validate_offer

        return (calculate_savings, compare_offers, validate_offer)
