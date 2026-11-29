"""Read-only analysis of synthetic negotiation recordings; never calls models or tools."""

import argparse
import json
from pathlib import Path


def summarize(directory):
    turns = json.loads((directory / "results.json").read_text())
    invocations, tools = [], []
    for path in sorted(directory.glob("*-session.json")):
        session = json.loads(path.read_text())
        for run in session["runs"]:
            for item in run["model_invocations"]:
                metrics = (item.get("inference_metrics") or {}).get("values", {})
                invocations.append(
                    {
                        "case": path.stem.removesuffix("-session"),
                        "run_id": run["run"]["id"],
                        "id": item["id"],
                        "sequence": item["sequence"],
                        "status": item["status"],
                        "error": item.get("error"),
                        "duration_seconds": item.get("duration_seconds"),
                        "finish_reason": item.get("finish_reason"),
                        "usage": item.get("usage"),
                        "metrics": metrics,
                    }
                )
            for tool in run["tool_executions"]:
                result = tool.get("result") or {}
                output = result.get("output") or {}
                tools.append(
                    {
                        "case": path.stem.removesuffix("-session"),
                        "run_id": run["run"]["id"],
                        "name": tool["tool_name"],
                        "duration_seconds": tool.get("duration_seconds"),
                        "execution_success": result.get("success"),
                        "domain_error": output.get("code")
                        if isinstance(output, dict) and output.get("success") is False
                        else None,
                    }
                )
    thresholds = []
    completed = [
        i for i in invocations if i["status"] == "completed" and i["duration_seconds"] is not None
    ]
    for seconds in (30, 45, 60, 90, 120, 180):
        thresholds.append(
            {
                "timeout_seconds": seconds,
                "completed_calls_exceeding_threshold": sum(
                    i["duration_seconds"] > seconds for i in completed
                ),
                "completed_call_count": len(completed),
                "all_calls_exceeding_threshold": sum(
                    i["duration_seconds"] is not None and i["duration_seconds"] > seconds
                    for i in invocations
                ),
            }
        )
    result = {
        "schema_version": "1.0",
        "turn_count": len(turns),
        "invocation_count": len(invocations),
        "turns": [
            {
                "case": turn["case"],
                "run_id": turn["run_id"],
                "status": turn["runtime_status"],
                "duration_seconds": turn["duration_seconds"],
                "model_calls": turn["model_calls"],
                "tool_calls": turn["tool_calls"],
                "retry_events": sum(e["type"] == "model_retry" for e in turn.get("events", [])),
                "first_final_response_seconds": next(
                    (
                        e["elapsed_seconds"]
                        for e in turn.get("events", [])
                        if e["type"] == "final_response"
                    ),
                    None,
                ),
            }
            for turn in turns
        ],
        "invocations": invocations,
        "tools": tools,
        "timeout_counterfactuals": thresholds,
        "warning": "Observed-time comparisons only; no timeout/retry strategy was experimentally applied. Failed calls with missing metrics remain unavailable.",
    }
    (directory / "profile-summary.json").write_text(json.dumps(result, indent=2))
    for name in ("invocations", "turns"):
        (directory / f"{name}.jsonl").write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in result[name])
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    result = summarize(parser.parse_args().directory)
    print(
        json.dumps(
            {k: result[k] for k in ("turn_count", "invocation_count", "timeout_counterfactuals")},
            indent=2,
        )
    )
