"""Offline structured checks for NegoCat replay fixtures; prose review stays explicit."""

import argparse
import json
from pathlib import Path

from jsonschema import Draft202012Validator


def canonical_arguments(arguments):
    copy = json.loads(json.dumps(arguments))
    # Offer ordering is presentation order, not a different numerical input.
    if isinstance(copy.get("offers"), list):
        copy["offers"] = sorted(copy["offers"], key=lambda offer: json.dumps(offer, sort_keys=True))
    return copy


def score(case, result):
    response = result["sample"].get("response") or {}
    calls = response.get("tool_calls", [])
    expected = case["expectations"]
    definitions = {t["name"]: t["input_schema"] for t in case["tools"]}
    checks = []
    for call in calls:
        schema = definitions.get(call["name"])
        structurally_valid = schema is not None and Draft202012Validator(schema).is_valid(
            call["arguments"]
        )
        allowed = any(
            call["name"] == candidate["name"]
            and canonical_arguments(call["arguments"])
            == canonical_arguments(candidate["arguments"])
            for candidate in expected["allowed_calls"]
        )
        checks.append(
            {
                "id": call["id"],
                "name": call["name"],
                "structurally_valid": structurally_valid,
                "grounded_allowed_arguments": allowed,
            }
        )
    requirement = expected["call_requirement"]
    if requirement == "text_without_calls":
        decision = bool(response.get("content", "").strip()) and not calls
        missing = [] if decision else ["complete_final_text_without_new_tools"]
    else:
        missing = [] if calls else ["grounded_tool_request"]
        if requirement == "must_include_tool" and not any(
            c["name"] == expected["required_tool"] for c in calls
        ):
            missing.append(expected["required_tool"])
        decision = (
            bool(calls)
            and not missing
            and all(c["structurally_valid"] and c["grounded_allowed_arguments"] for c in checks)
        )
    signatures = [
        json.dumps(
            {"name": c["name"], "arguments": canonical_arguments(c["arguments"])}, sort_keys=True
        )
        for c in calls
    ]
    duplicates = len(signatures) - len(set(signatures))
    return {
        "case_id": case["id"],
        "thinking": result["thinking"],
        "outcome": result["outcome"],
        "input_fingerprint_matches": result["context_fingerprint"] == case["context_fingerprint"],
        "tool_or_final_text_precondition_pass": result["outcome"] == "usable"
        and decision
        and duplicates == 0,
        "tool_checks": checks,
        "missing_required_decisions": missing,
        "duplicate_requests": duplicates,
        "correctness": None,
        "inspection": "Pending attributed visible-output inspection; text precondition is not a numerical-quality judgment",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    cases = {c["id"]: c for c in json.loads((args.directory / "cases.json").read_text())}
    rows = [json.loads(s) for s in (args.directory / "results.jsonl").read_text().splitlines()]
    output = [score(cases[row["case_id"]], row) for row in rows]
    (args.directory / "automated-checks.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))
