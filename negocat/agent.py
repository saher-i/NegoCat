from typing import TYPE_CHECKING, Any

from yourmeow import AgentConfig, ExecutionBackend, ModelConfig, YourMeow

if TYPE_CHECKING:
    from yourmeow.runtime import AgentRuntime

from .prompts import SYSTEM_PROMPT


class NegoCat(YourMeow):
    def __init__(
        self,
        *,
        backend: ExecutionBackend,
        config: AgentConfig | None = None,
        owns_backend: bool = False,
        runtime: "AgentRuntime | None" = None,
    ) -> None:
        super().__init__(
            config=config
            or AgentConfig(name="NegoCat", model=ModelConfig(provider="ollama", name="qwen3:8b")),
            backend=backend,
            owns_backend=owns_backend,
            runtime=runtime,
        )

    def get_system_prompt(self) -> str:
        return SYSTEM_PROMPT

    def get_tools(self) -> tuple[Any, ...]:
        if self.runtime is None:
            return ()
        from .tools import calculate_savings, compare_offers, validate_offer

        return (calculate_savings, compare_offers, validate_offer)
