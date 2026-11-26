"""NegoCat consumes recording only through YourMeow's public session APIs."""

import json

from yourmeow import AgentResponse, MockBackend, ToolCallRequest
from yourmeow.runtime.graph import LangGraphRuntime
from yourmeow.sessions import RecordingPolicy, SessionService
from yourmeow.sessions.export import export_session, replay
from yourmeow.sessions.sqlite import SQLiteRepository

from negocat import NegoCat


async def test_external_recorded_tool_run_and_reopen(tmp_path):
    class Scripted(MockBackend):
        async def run(self, *, config, messages, tools):
            if messages[-1].role == "tool":
                output = json.loads(messages[-1].content)["output"]
                return AgentResponse(content=f"Savings: {output['monthly_savings']} per month")
            assert any(t.name == "calculate_savings" for t in tools)
            return AgentResponse(
                content="",
                tool_calls=(
                    ToolCallRequest(
                        id="call",
                        name="calculate_savings",
                        arguments={"current_bill": 90, "target_bill": 65},
                    ),
                ),
            )

    path = tmp_path / "consumer.sqlite3"
    service = SessionService(SQLiteRepository(path))
    handle = await service.create("negocat", "NegoCat", policy=RecordingPolicy(mode="full"))
    async with NegoCat(backend=Scripted(), runtime=LangGraphRuntime(), owns_backend=True) as agent:
        result = await service.execution(handle, agent, "Calculate savings").run()
    exported = await export_session(service.repository, handle.session.id)
    assert exported["runs"][0]["tool_executions"][0]["result"]["output"] == {
        "monthly_savings": 25,
        "annual_savings": 300,
    }
    assert exported["runs"][0]["model_invocations"][1]["messages"][-1]["role"] == "tool"
    await service.aclose()
    reopened = SessionService(SQLiteRepository(path))
    restored = await reopened.attach(handle.session.id)
    assert restored.history[-1].content == "Savings: 25 per month"
    trace = [event async for event in replay(reopened.repository, result.run_id)]
    assert trace[-1].type == "run_completed"
    await reopened.aclose()


def test_cli_record_continue_inspect_export_and_offline_replay(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    database = str(tmp_path / "cli.sqlite3")
    prefix = [sys.executable, str(root / "examples/sessions.py"), "--session-db", database]
    first = subprocess.run(
        [*prefix, "chat", "--recording", "full", "--mock"],
        input="hello\nquit\n",
        text=True,
        capture_output=True,
        check=True,
    )
    session_id = first.stdout.split("Session: ")[1].split()[0]
    assert "recording: complete" in first.stdout
    subprocess.run(
        [*prefix, "chat", "--session", session_id, "--mock"],
        input="again\nquit\n",
        text=True,
        capture_output=True,
        check=True,
    )
    exported = subprocess.run(
        [*prefix, "export", session_id], text=True, capture_output=True, check=True
    )
    data = json.loads(exported.stdout)
    assert len(data["turns"]) == 2 and len(data["messages"]) == 4
    run_id = data["runs"][0]["run"]["id"]
    replayed = subprocess.run(
        [*prefix, "replay", run_id], text=True, capture_output=True, check=True
    )
    assert "RECORDED HISTORICAL DATA" in replayed.stdout and "run_completed" in replayed.stdout
