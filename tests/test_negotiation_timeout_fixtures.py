"""Offline checks for the fixed long-dialogue profiling fixtures."""
import json
from pathlib import Path

from negocat.negotiation import NegotiationBrief


def test_timeout_scenarios_have_independent_ground_truth_and_hold_turns():
    path = Path(__file__).resolve().parents[1] / "examples/fixtures/negotiation-timeouts-v1.json"
    data = json.loads(path.read_text())
    assert len(data["cases"]) == 3
    for case in data["cases"]:
        brief = NegotiationBrief.model_validate(case["brief"])
        assert len(case["turns"]) == 6
        expected = case["expected"]
        assert brief.current_monthly_bill - expected["final_monthly"] == expected["monthly_savings"]
        assert 12 * expected["monthly_savings"] == expected["annual_savings"]
        assert expected["final_monthly"] <= brief.maximum_monthly_bill
        assert brief.maximum_upfront_fee == 0
        assert brief.permissions.binding_acceptance_authorized is False
