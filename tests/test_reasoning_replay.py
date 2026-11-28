"""Deterministic consumer scoring for exact frozen decisions, not trajectory execution."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("jsonschema")

spec = importlib.util.spec_from_file_location(
    "score_reasoning_replay", Path(__file__).parents[1] / "examples/score_reasoning_replay.py"
)
scorer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scorer)


def case():
    return {
        "id": "arguments",
        "context_fingerprint": "same",
        "tools": [
            {
                "name": "compare",
                "input_schema": {
                    "type": "object",
                    "properties": {"offers": {"type": "array"}},
                    "required": ["offers"],
                    "additionalProperties": False,
                },
            }
        ],
        "expectations": {
            "allowed_calls": [
                {
                    "name": "compare",
                    "arguments": {
                        "offers": [
                            {"name": "One", "monthly_bill": 86},
                            {"name": "Two", "monthly_bill": 82},
                        ]
                    },
                }
            ],
            "call_requirement": "one_or_more_allowed",
        },
    }


def result(arguments):
    return {
        "thinking": "off",
        "context_fingerprint": "same",
        "outcome": "usable",
        "sample": {
            "response": {
                "content": "",
                "tool_calls": [{"id": "call", "name": "compare", "arguments": arguments}],
            }
        },
    }


def test_order_independent_grounded_offers_and_stale_value_rejection():
    good = scorer.score(
        case(),
        result(
            {"offers": [{"name": "Two", "monthly_bill": 82}, {"name": "One", "monthly_bill": 86}]}
        ),
    )
    assert good["tool_or_final_text_precondition_pass"]
    assert good["correctness"] is None
    stale = scorer.score(
        case(),
        result(
            {"offers": [{"name": "Two", "monthly_bill": 82}, {"name": "One", "monthly_bill": 88}]}
        ),
    )
    assert not stale["tool_or_final_text_precondition_pass"]
    malformed = scorer.score(case(), result({"wrong_field": []}))
    assert not malformed["tool_checks"][0]["structurally_valid"]


def test_unusable_response_cannot_pass_final_text_precondition():
    final = {
        "id": "final",
        "context_fingerprint": "same",
        "tools": [],
        "expectations": {"allowed_calls": [], "call_requirement": "text_without_calls"},
    }
    row = {
        "thinking": "on",
        "context_fingerprint": "same",
        "outcome": "unusable",
        "sample": {"response": {"content": "partial", "tool_calls": []}},
    }
    assert not scorer.score(final, row)["tool_or_final_text_precondition_pass"]
