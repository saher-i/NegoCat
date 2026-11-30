"""Read-only summary of recorded contextual-filler simulations; no model calls."""

import argparse
import json
import statistics
from pathlib import Path

from summarize_negotiation_timeouts import summarize


def distribution(values):
    return (
        {
            "count": len(values),
            "minimum": min(values),
            "median": statistics.median(values),
            "mean": statistics.mean(values),
            "maximum": max(values),
        }
        if values
        else {"count": 0}
    )


def analyze(directory):
    rows = json.loads((directory / "observations.json").read_text())
    fixture = json.loads((directory / "fixtures.json").read_text())
    compatible = [
        {
            "case": r["case"],
            "run_id": r["result"]["run_id"],
            "runtime_status": r["result"]["status"],
            "duration_seconds": r["elapsed_seconds"],
            "model_calls": r["result"]["model_calls"],
            "tool_calls": r["result"]["tool_calls"],
            "events": r["events"],
        }
        for r in rows
    ]
    (directory / "results.json").write_text(json.dumps(compatible, indent=2))
    profile = summarize(directory)
    cases = []
    all_tools = []
    calls = []
    for case in fixture["cases"]:
        session = json.loads((directory / f"{case['id']}-session.json").read_text())
        state = session["session"]["metadata"]["interaction"]["state"]
        turns = [r for r in rows if r["case"] == case["id"]]
        tools = [tool for run in session["runs"] for tool in run["tool_executions"]]
        invocations = [i for run in session["runs"] for i in run["model_invocations"]]
        all_tools.extend(tools)
        calls.extend(invocations)
        summary = state.get("summary") or {}
        savings = summary.get("recurring_savings") or {}
        expected = case["expected"]
        completed = state["status"] == "completed" and state["customer_approval"]
        cases.append(
            {
                "case": case["id"],
                "planned_turns": len(case["turns"]),
                "actual_turns": len(turns),
                "runtime_turns_completed": sum(r["result"]["status"] == "completed" for r in turns),
                "total_turn_latency_seconds": sum(r["elapsed_seconds"] for r in turns),
                "turn_latencies_seconds": [r["elapsed_seconds"] for r in turns],
                "model_calls": len(invocations),
                "tool_calls": len(tools),
                "final_status": state["status"],
                "offer_workflow_completed": completed,
                "correct_approved_terms": completed
                and summary.get("monthly_bill") == expected["final_monthly"]
                and summary.get("upfront_fee") == 0
                and summary.get("contract_months") == 12,
                "correct_approval_savings": completed
                and savings.get("monthly_savings") == expected["monthly_savings"]
                and savings.get("annual_savings") == expected["annual_savings"],
                "actual_summary": summary,
                "latest_offer": state["offers"][-1] if state["offers"] else None,
            }
        )
    acks = [e for r in rows for e in r["events"] if e["type"] == "acknowledgement"]
    prepared = [e for r in rows for e in r["events"] if e["type"] == "acknowledgement_prepared"]
    thinking = [
        r["result"]["planning"]["applied_thinking"] for r in rows if r["result"].get("planning")
    ]

    def metric(name):
        return [
            i["inference_metrics"]["values"][name]["value"]
            for i in calls
            if i.get("inference_metrics") and name in i["inference_metrics"]["values"]
        ]

    result = {
        "cases": cases,
        "turn_count": len(rows),
        "turn_status_completed": sum(r["result"]["status"] == "completed" for r in rows),
        "offer_workflows_completed": sum(c["offer_workflow_completed"] for c in cases),
        "executor_invocations": len(calls),
        "tool_executions": len(all_tools),
        "tool_execution_failures": sum(
            not (t.get("result") or {}).get("success", False) for t in all_tools
        ),
        "invalid_arguments": sum(
            (t.get("result") or {}).get("error") == "invalid_arguments" for t in all_tools
        ),
        "model_retries": sum(e["type"] == "model_retry" for r in rows for e in r["events"]),
        "thinking": {"on": thinking.count("on"), "off": thinking.count("off")},
        "turn_latency_seconds": distribution([r["elapsed_seconds"] for r in rows]),
        "invocation_latency_seconds": distribution(
            [i["duration_seconds"] for i in calls if i.get("duration_seconds") is not None]
        ),
        "acknowledgment_events": len(acks),
        "acknowledgment_delivery_seconds": distribution([e["elapsed_seconds"] for e in acks]),
        "acknowledgment_selection_seconds": distribution([e["duration_seconds"] for e in prepared]),
        "acknowledgment_choices": [e["acknowledgement_details"] for e in prepared],
        "input_tokens": sum((i.get("usage") or {}).get("prompt_tokens") or 0 for i in calls),
        "output_tokens": sum((i.get("usage") or {}).get("completion_tokens") or 0 for i in calls),
        "usage_available_invocations": sum(i.get("usage") is not None for i in calls),
        "reasoning_tokens": sum(metric("reasoning_tokens")) if metric("reasoning_tokens") else None,
        "reasoning_metric_count": len(metric("reasoning_tokens")),
        "first_token_seconds": distribution(metric("first_token_seconds")),
        "first_visible_provisional_text_seconds": distribution(
            metric("first_visible_text_seconds")
        ),
        "minimum_available_system_bytes": min(metric("minimum_system_available_bytes"))
        if metric("minimum_system_available_bytes")
        else None,
        "maximum_swap_used_bytes": max(metric("system_swap_used_bytes"))
        if metric("system_swap_used_bytes")
        else None,
        "cache_hits": sum(
            e["cache"]["status"] == "hit" for r in rows for e in r["events"] if e.get("cache")
        ),
        "timeout_counterfactuals": profile["timeout_counterfactuals"],
        "note": "No LLM judge. Workflow checks are deterministic; text quality and full argument grounding require separate manual review. None means unavailable, not zero. No P95/P99 or significance claim.",
    }
    (directory / "metrics.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    result = analyze(parser.parse_args().directory)
    print(json.dumps(result, indent=2))
