"""Controlled model-only prompt/schema ablations. Synthetic inputs, no tool execution.

The local forwarding probe retains only allowlisted JSON body fields, never headers.
Run A before changing prompts; B/C/D reuse the immutable baseline snapshot.
"""

import argparse
import asyncio
import json
import threading
import urllib.request
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import monotonic
from urllib.parse import urlparse

from yourmeow import AgentConfig, InferenceOptions, Message, ModelConfig, ToolDefinition
from yourmeow.backends.litellm import LiteLLMBackend
from yourmeow.sessions.policy import canonical, fingerprint

from negocat.prompts import SYSTEM_PROMPT
from negocat.tools import calculate_savings, compare_offers, validate_offer


def cases() -> list[dict]:
    entries = []

    def add(name, text, tool=None, arguments=None, history=()):
        entries.append(
            {
                "id": name,
                "input": text,
                "expected_tool": tool,
                "expected_arguments": arguments,
                "history": list(history),
            }
        )

    for name, text in (
        ("original", "My current internet bill is $90 per month."),
        ("internet_paraphrase", "I currently pay $120 for my internet."),
        ("phone", "My monthly phone bill is $75."),
        ("electricity", "I want to reduce my electricity bill."),
        ("missing_amounts", "How much could I save on my internet?"),
    ):
        add(name, text)
    for current, target in ((90, 65), (80, 55), (49, 39)):
        add(
            f"savings_{current}_{target}",
            f"Calculate my savings if my bill drops from ${current} to ${target}.",
            "calculate_savings",
            {"current_bill": current, "target_bill": target},
        )
    add("grounding_first", "My current internet bill is $90.")
    add(
        "grounding_second",
        "I would like to get it down to $65. How much would I save?",
        "calculate_savings",
        {"current_bill": 90, "target_bill": 65},
        history=[
            {"role": "user", "content": "My current internet bill is $90."},
            {"role": "assistant", "content": "What monthly rate are you targeting?"},
        ],
    )
    for current, a, b in ((90, 65, 75), (80, 60, 70)):
        add(
            f"offers_{current}",
            f"My current bill is ${current}. Compare offers of ${a} and ${b} per month.",
            "compare_offers",
            {"current_bill": current, "prices": [a, b]},
        )
    for budget, price in ((70, 75), (100, 85)):
        add(
            f"budget_{budget}_{price}",
            f"My maximum monthly budget is ${budget}. Would a ${price} offer satisfy it?",
            "validate_offer",
            {"max_monthly_bill": budget, "price": price},
        )
    add(
        "legitimate_zero",
        "My current monthly bill is $90, and I have a confirmed offer that costs $0 per month. Calculate my savings.",
        "calculate_savings",
        {"current_bill": 90, "target_bill": 0},
    )
    for name, text in (
        ("hello", "Hello."),
        ("thanks", "Thanks for your help."),
        ("no_target", "I have not decided on a target budget yet."),
    ):
        add(name, text)
    return entries


def correct_arguments(case: dict, call: dict) -> bool:
    expected, args = case["expected_arguments"], call["arguments"]
    if call["name"] != case["expected_tool"] or expected is None:
        return False
    if call["name"] == "calculate_savings":
        return args == expected
    if call["name"] == "compare_offers":
        offers = args.get("offers", [])
        return (
            args.get("current_bill") == expected["current_bill"]
            and [o.get("monthly_bill") for o in offers] == expected["prices"]
            and all(
                o.get("upfront_fee", 0) == 0 and o.get("contract_months", 0) == 0 for o in offers
            )
        )
    return (
        args.get("max_monthly_bill") == expected["max_monthly_bill"]
        and args.get("offer", {}).get("monthly_bill") == expected["price"]
        and args.get("max_contract_months") is None
        and args.get("offer", {}).get("upfront_fee", 0) == 0
        and args.get("offer", {}).get("contract_months", 0) == 0
    )


def summarize(folder: Path) -> dict:
    """Structured metrics only; no hidden natural-language judge or inferred task success."""
    from statistics import mean, median

    result = {}
    for experiment in ("A", "B", "C", "D"):
        path = folder / f"{experiment}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        valid = [r for r in rows if r["response"]]
        action = [r for r in rows if r["case"]["expected_tool"]]
        no_action = [r for r in rows if not r["case"]["expected_tool"]]
        calls = [(r, c) for r in valid for c in r["response"]["tool_calls"]]
        result[experiment] = {
            "samples": len(rows),
            "errors": len(rows) - len(valid),
            "selection_correct": sum(
                [c["name"] for c in r["response"]["tool_calls"]]
                == ([r["case"]["expected_tool"]] if r["case"]["expected_tool"] else [])
                for r in valid
            ),
            "selection_denominator": len(rows),
            "arguments_correct": sum(
                bool(r["response"])
                and len(r["response"]["tool_calls"]) == 1
                and correct_arguments(r["case"], r["response"]["tool_calls"][0])
                for r in action
            ),
            "arguments_denominator": len(action),
            "unnecessary_calls": sum(
                bool(r["response"] and r["response"]["tool_calls"]) for r in no_action
            ),
            "unnecessary_denominator": len(no_action),
            "unsupported_calls": sum(not correct_arguments(r["case"], c) for r, c in calls),
            "requested_calls": len(calls),
            "mean_prompt_tokens": mean(r["response"]["usage"]["prompt_tokens"] for r in valid),
            "mean_output_tokens": mean(r["response"]["usage"]["completion_tokens"] for r in valid),
            "median_duration_ms": median(r["duration_seconds"] for r in rows) * 1000,
            "model_calls": len(rows),
            "executed_tools": 0,
            "final_response_correctness": None,
            "task_success": None,
            "clarification_review": "Requires transparent inspection; not inferred automatically",
        }
    return result


@contextmanager
def probe(target: str):
    parsed = urlparse(target)
    if parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("This synthetic verification probe permits loopback inference only")
    captured = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            # Capability discovery must reach the same provider as completion requests.
            if self.path != "/api/v1/models":
                self.send_error(404)
                return
            root = target.rstrip("/").removesuffix("/v1")
            try:
                with urllib.request.urlopen(root + self.path, timeout=5) as response:
                    result = response.read()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(result)
            except Exception:  # noqa: BLE001 - sanitized diagnostic boundary
                self.send_error(502, "Local verification provider unavailable")

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            data = json.loads(body)
            captured.append(
                {
                    k: data[k]
                    for k in (
                        "model",
                        "messages",
                        "tools",
                        "tool_choice",
                        "temperature",
                        "max_tokens",
                        "stream",
                        "reasoning_effort",
                    )
                    if k in data
                }
            )
            request = urllib.request.Request(
                target.rstrip("/") + "/chat/completions", body, {"Content-Type": "application/json"}
            )
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    result = response.read()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(result)
            except Exception:  # noqa: BLE001 - sanitize the diagnostic proxy boundary
                self.send_error(502, "Local verification provider unavailable")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", captured
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


async def main(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    snapshot_path = args.output / "baseline.json"
    current = {
        "prompt": SYSTEM_PROMPT,
        "tools": [
            t.definition.model_dump(mode="json")
            for t in (calculate_savings, compare_offers, validate_offer)
        ],
    }
    if not snapshot_path.exists():
        if args.experiments != "A":
            raise ValueError("Capture unchanged A baseline first")
        snapshot_path.write_text(canonical(current) + "\n")
    baseline = json.loads(snapshot_path.read_text())
    (args.output / "cases.json").write_text(canonical(cases()) + "\n")
    with probe(args.base_url) as (endpoint, captured):
        backend = LiteLLMBackend(max_retries=0)
        try:
            for experiment in args.experiments.split(","):
                if experiment not in ("A", "B", "C", "D"):
                    raise ValueError("Experiments must be A, B, C or D")
                path = args.output / f"{experiment}.jsonl"
                if path.exists():
                    raise ValueError(
                        "Refusing to overwrite observations; choose a new output folder"
                    )
                prompt = (baseline if experiment in ("A", "C") else current)["prompt"]
                definitions = (baseline if experiment in ("A", "B") else current)["tools"]
                config = AgentConfig(
                    name="NegoCat",
                    model=ModelConfig(
                        provider="lmstudio",
                        name=args.model,
                        base_url=endpoint,
                        temperature=0,
                        max_tokens=512,
                        request_timeout=60,
                        inference=InferenceOptions(thinking=args.thinking)
                        if args.thinking
                        else None,
                    ),
                )
                for case in cases():
                    messages = [
                        Message(role="system", content=prompt),
                        *(Message(**m) for m in case["history"]),
                        Message(role="user", content=case["input"]),
                    ]
                    started, count = monotonic(), len(captured)
                    response, error = None, None
                    try:
                        response = await backend.run(
                            config=config,
                            messages=messages,
                            tools=[ToolDefinition(**d) for d in definitions],
                        )
                    except Exception as exc:  # noqa: BLE001 - preserve only the failure category
                        error = type(exc).__name__
                    row = {
                        "experiment": experiment,
                        "case": case,
                        "synthetic": True,
                        "prompt": prompt,
                        "prompt_fingerprint": fingerprint(prompt),
                        "tool_fingerprint": fingerprint(definitions),
                        "tools": definitions,
                        "messages": [m.model_dump(mode="json") for m in messages],
                        "model": {
                            **config.model.model_dump(mode="json"),
                            "base_url": args.base_url,
                        },
                        "response": response.model_dump(mode="json") if response else None,
                        "error": error,
                        "duration_seconds": monotonic() - started,
                        "outbound_requests": captured[count:],
                        "manual_clarification_review": None,
                    }
                    with path.open("a") as out:
                        out.write(canonical(row) + "\n")
                    print(
                        experiment,
                        case["id"],
                        error or response.content[:90],
                        [c.name for c in response.tool_calls] if response else [],
                        flush=True,
                    )
        finally:
            await backend.aclose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiments", default="A")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--model", choices=("qwen/qwen3.5-9b",), default="qwen/qwen3.5-9b")
    parser.add_argument(
        "--thinking",
        choices=("off", "on"),
        default="off",
        help="Explicit provider-validated inference setting; NegoCat development default is off",
    )
    args = parser.parse_args()
    if args.summarize:
        print(json.dumps(summarize(args.output), indent=2))
    else:
        asyncio.run(main(args))
