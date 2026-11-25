from yourmeow import AgentConfig, ExecutionBackend, ModelConfig, YourMeow

from .prompts import SYSTEM_PROMPT


class NegoCat(YourMeow):
    def __init__(
        self,
        *,
        backend: ExecutionBackend,
        config: AgentConfig | None = None,
        owns_backend: bool = False,
    ) -> None:
        super().__init__(
            config=config
            or AgentConfig(name="NegoCat", model=ModelConfig(provider="ollama", name="qwen3:8b")),
            backend=backend,
            owns_backend=owns_backend,
        )

    def get_system_prompt(self) -> str:
        return SYSTEM_PROMPT
