import pytest

pytest.importorskip("langgraph")
pytest.importorskip("jsonschema")
from yourmeow import AgentConfig, AgentResponse, MockBackend, ModelConfig, ToolCallRequest
from yourmeow.runtime.graph import LangGraphRuntime
from yourmeow.tools import ToolExecutor, ToolRegistry

from negocat import NegoCat
from negocat.tools import calculate_savings, compare_offers, validate_offer


@pytest.mark.parametrize(
    "entry,args,expected",
    [
        (
            calculate_savings,
            {"current_bill": 90, "target_bill": 65},
            {"monthly_savings": 25, "annual_savings": 300},
        ),
        (
            compare_offers,
            {
                "current_bill": 90,
                "offers": [{"name": "Offer", "monthly_bill": 65, "upfront_fee": 10}],
            },
            [
                {
                    "name": "Offer",
                    "first_year_cost": 790,
                    "first_year_savings": 290,
                    "contract_months": 0,
                }
            ],
        ),
        (
            validate_offer,
            {
                "offer": {"name": "Offer", "monthly_bill": 65, "contract_months": 24},
                "max_monthly_bill": 60,
                "max_contract_months": 12,
            },
            {"valid": False, "reasons": ["monthly_bill_exceeds_budget", "contract_exceeds_limit"]},
        ),
    ],
)
async def test_domain_tools(entry, args, expected):
    result = await ToolExecutor(ToolRegistry([entry])).execute(
        ToolCallRequest(id="domain", name=entry.definition.name, arguments=args)
    )
    assert result.success and result.output == expected


async def test_runtime_consumer():
    class Script(MockBackend):
        count = 0

        async def run(self, *, config, messages, tools):
            self.count += 1
            if self.count == 1:
                assert {t.name for t in tools} == {
                    "calculate_savings",
                    "compare_offers",
                    "validate_offer",
                }
                return AgentResponse(
                    content="",
                    tool_calls=(
                        ToolCallRequest(
                            id="saving",
                            name="calculate_savings",
                            arguments={"current_bill": 90, "target_bill": 65},
                        ),
                    ),
                )
            assert messages[-1].role == "tool" and messages[-1].tool_call_id == "saving"
            assert '"monthly_savings":25' in messages[-1].content
            return AgentResponse(content="25 per month")

    agent = NegoCat(
        config=AgentConfig(name="NegoCat", model=ModelConfig(provider="mock", name="script")),
        backend=Script(),
        runtime=LangGraphRuntime(),
    )
    result = await agent.run("Calculate savings")
    assert result.status == "completed" and result.response.content == "25 per month"
    assert result.model_calls == 2 and result.tool_calls == 1


async def test_budget_only_constraint():
    result = await ToolExecutor(ToolRegistry([validate_offer])).execute(
        ToolCallRequest(
            id="budget",
            name="validate_offer",
            arguments={"offer": {"name": "Offer", "monthly_bill": 75}, "max_monthly_bill": 70},
        )
    )
    assert result.success and result.output == {
        "valid": False,
        "reasons": ["monthly_bill_exceeds_budget"],
    }
