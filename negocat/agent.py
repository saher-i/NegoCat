from typing import TYPE_CHECKING, Annotated, Any

from pydantic import Field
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
        return (model.provider in {"lmstudio", "lm_studio"} and name == "qwen/qwen3.5-9b") or (
            model.provider == "mlxserve" and name == "lmstudio-community/Qwen3.5-9B-MLX-4bit"
        )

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

        return RuntimeConfig(
            max_execution_seconds=300 if NegoCat.is_local_qwen(model) else 60,
            max_empty_response_retries=1,
            model_timeout_seconds=90,
            max_model_timeout_retries=1,
        )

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
    def router_config(*, enabled=True, model=None, fallback_models=None):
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
            route_format="named_routes",
            fallback_models=tuple(fallback_models or ()),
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
        mode: str = "advisor",
        negotiation=None,
        backend: ExecutionBackend,
        config: AgentConfig | None = None,
        owns_backend: bool = False,
        runtime: "AgentRuntime | None" = None,
        planning: "PlanningConfig | None" = None,
        planner: "PlanCat | None" = None,
        router: "Router | None" = None,
        owns_runtime: bool = False,
        cache=None,
        acknowledgements: bool = True,
        acknowledgement_provider=None,
    ) -> None:
        self._acknowledgement_provider = acknowledgement_provider
        self._acknowledgements = acknowledgements
        self.mode = "advisor"
        self.negotiation = None
        self._negotiator_prompt = None
        if mode != "advisor":
            from .negotiation import NegotiationState

            self.configure_interaction(
                {"mode": mode, "state": (negotiation or NegotiationState()).model_dump(mode="json")}
            )
        config = config or AgentConfig(
            name="NegoCat",
            model=ModelConfig(
                provider="lmstudio", name="qwen/qwen3.5-9b", base_url="http://127.0.0.1:1234/v1"
            ),
        )
        if config.model.provider != "mock" and not self.is_local_qwen(config.model):
            raise ValueError(
                "NegoCat development currently supports only local Qwen3.5-9B through LM Studio or MLX Serve; no model fallback is enabled"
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
        if runtime is not None:
            from yourmeow.runtime.graph import LangGraphRuntime

            if isinstance(runtime, LangGraphRuntime):
                from .cache import request_for

                if cache is not None:
                    self.runtime.cache = cache
                    self.runtime.cache_request = lambda messages: request_for(self, messages)
                self._configure_acknowledgement()

    def _configure_acknowledgement(self):
        from yourmeow.runtime.models import AcknowledgementConfig

        if getattr(self, "runtime", None) is not None and hasattr(self.runtime, "acknowledgement"):
            self.runtime.acknowledgement = (
                AcknowledgementConfig(text="One moment, please.")
                if self._acknowledgements and self.negotiation is not None
                else None
            )
            from .acknowledgements import select_acknowledgement

            self.runtime.acknowledgement_selector = (
                (lambda messages: select_acknowledgement(self, messages))
                if self.runtime.acknowledgement
                else None
            )

    def configure_interaction(self, state: dict) -> None:
        import json

        from .negotiation import NegotiationState
        from .prompts import NEGOTIATOR_PROMPT

        mode = state.get("mode", "advisor")
        if mode not in ("advisor", "negotiator"):
            raise ValueError("Unknown conversation mode")
        self.mode = mode
        self.negotiation = (
            NegotiationState.model_validate(state.get("state", {})).model_copy(deep=True)
            if mode == "negotiator"
            else None
        )
        if self.negotiation:
            if self.negotiation.brief is None:
                raise ValueError("A reviewed brief is required")
            self._negotiator_prompt = (
                NEGOTIATOR_PROMPT
                + "\nCUSTOMER-AUTHORIZED DISCLOSABLE CONTEXT:\n"
                + json.dumps(self.negotiation.brief.model_context(), ensure_ascii=False)
                + "\nPREVIOUS OFFER RECORDS:\n"
                + json.dumps(
                    [self.negotiation.model_offer_state(o) for o in self.negotiation.offers],
                    ensure_ascii=False,
                )
            )

        if hasattr(self, "runtime"):
            self._configure_acknowledgement()

    def set_session_state(self, state: dict) -> None:
        self.configure_interaction(state)

    def get_session_state(self) -> dict | None:
        return (
            {"mode": "negotiator", "state": self.negotiation.model_dump(mode="json")}
            if self.negotiation
            else None
        )

    def _messages(self, message, history=()):
        if not self.negotiation:
            return super()._messages(message, history)
        import json

        entry = self.negotiation.representative(message)
        return super()._messages(
            json.dumps(
                {
                    "speaker": "provider_representative",
                    "source_turn_id": entry.id,
                    "source_ref": f"turn:{sum(s.speaker == 'provider_representative' for s in self.negotiation.statements)}",
                    "text": message,
                }
            ),
            history,
        )

    def _remember_response(self, result):
        if self.negotiation and getattr(result, "status", None) == "completed" and result.response:
            from .negotiation import Statement

            self.negotiation.statements.append(
                Statement(speaker="negocat", text=result.response.content)
            )

    async def run(self, message, *, history=(), context=None):
        result = await super().run(message, history=history, context=context)
        self._remember_response(result)
        return result

    async def stream(self, message, *, history=(), context=None):
        from contextlib import aclosing

        async with aclosing(super().stream(message, history=history, context=context)) as events:
            async for event in events:
                if getattr(event, "type", None) == "run_completed":
                    self._remember_response(event.result)
                yield event

    def get_system_prompt(self) -> str:
        return self._negotiator_prompt if self.negotiation else SYSTEM_PROMPT

    def get_tools(self) -> tuple[Any, ...]:
        if self.runtime is None:
            return ()
        from .tools import calculate_savings, compare_offers, validate_offer

        if not self.negotiation:
            return (calculate_savings, compare_offers, validate_offer)
        from yourmeow.tools import tool

        @tool
        def record_negotiation_offer(
            label: str,
            source_ref: Annotated[
                str,
                Field(
                    description="Use current for the latest representative statement; use turn:N only for an earlier representative turn. Never generate or copy UUIDs."
                ),
            ] = "current",
            monthly_bill: float | None = None,
            upfront_fee: Annotated[
                float | None,
                Field(
                    description="Explicitly no upfront fee, waived fee, or zero fee means 0. Use null only when the representative has not established the fee. Preserve the source statement; never assume an unstated fee is zero."
                ),
            ] = None,
            contract_months: int | None = None,
            representative_confirmed: bool = False,
            supersedes: Annotated[
                str | None,
                Field(
                    description="Use the existing offer:N reference for an explicit correction/replacement; otherwise null. Do not copy UUIDs."
                ),
            ] = None,
            restrictions: list[str] | None = None,
        ) -> dict:
            """Record actual representative terms. Source attribution is resolved by the application: use source_ref=current (default) for this request or turn:N for an earlier representative turn. Unknown values MUST be null. Explicit no upfront fee or waived fee is 0, not null. If a missing-field result contradicts the source statement, correct the record with supersedes rather than asking for information already supplied. Never invent an offer. Trusted customer constraints determine eligibility without revealing private thresholds. representative_confirmed is true when the representative explicitly proposes these terms; false for hypothetical or unverified terms. It does NOT mean customer approval or acceptance. Returns recurring savings against this offer when disclosure is allowed; reuse them instead of repeating that calculation."""
            return self.negotiation.record_offer_result(
                label=label,
                source_ref=source_ref,
                monthly_bill=monthly_bill,
                upfront_fee=upfront_fee,
                contract_months=contract_months,
                confirmed=representative_confirmed,
                supersedes=supersedes,
                restrictions=restrictions or [],
            )

        @tool
        def recommend_for_customer_approval(
            offer_id: Annotated[
                str,
                Field(
                    description="The offer:N reference returned by recording the offer. Do not copy UUIDs."
                ),
            ],
        ) -> dict:
            """Refer a complete, current, eligible confirmed offer for customer review. Never accept it. This pauses the simulated call and creates a private customer summary; rejected or incomplete offers cannot proceed."""
            return self.negotiation.recommend_result(offer_id)

        from dataclasses import replace

        def approval_reply(result):
            output = result.output
            if (
                self.negotiation.status == "awaiting_customer_approval"
                and isinstance(output, dict)
                and output.get("status") == "awaiting_customer_approval"
                and output.get("offer_id") == self.negotiation.recommended_offer_id
            ):
                return output["representative_message"]
            return None

        recommend_for_customer_approval = replace(
            recommend_for_customer_approval, final_response=approval_reply
        )
        return (
            record_negotiation_offer,
            recommend_for_customer_approval,
            calculate_savings,
            compare_offers,
        )
