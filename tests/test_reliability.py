"""Prompt/schema contracts and actual tool arithmetic, not a probabilistic model test."""

import pytest

pytest.importorskip("jsonschema")
from yourmeow import ToolCallRequest
from yourmeow.tools import ToolExecutor, ToolRegistry

from negocat.prompts import SYSTEM_PROMPT
from negocat.tools import calculate_savings, compare_offers, validate_offer


def test_instructions_and_schema_descriptions_no_numeric_fallbacks():
    assert "Never invent missing values" in SYSTEM_PROMPT
    schema = calculate_savings.definition.input_schema
    assert set(schema["required"]) == {"current_bill", "target_bill"}
    for field in schema["properties"].values():
        assert field["description"] and "default" not in field
    assert "clarification" in calculate_savings.definition.description
    assert "assumed zero" in compare_offers.definition.description
    assert "no contract-length constraint" in validate_offer.definition.description


async def test_supported_zero_is_not_rejected_and_no_optional_contract_invention():
    executor = ToolExecutor(ToolRegistry([calculate_savings, validate_offer]))
    zero = await executor.execute(
        ToolCallRequest(
            id="zero", name="calculate_savings", arguments={"current_bill": 90, "target_bill": 0}
        )
    )
    assert zero.success and zero.output == {"monthly_savings": 90, "annual_savings": 1080}
    budget = await executor.execute(
        ToolCallRequest(
            id="budget",
            name="validate_offer",
            arguments={"offer": {"name": "known", "monthly_bill": 75}, "max_monthly_bill": 70},
        )
    )
    assert budget.success and budget.output == {
        "valid": False,
        "reasons": ["monthly_bill_exceeds_budget"],
    }
