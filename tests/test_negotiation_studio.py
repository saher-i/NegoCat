"""Actual consumer registration + WebSocket transport with an explicit scripted model fixture."""

import json

from fastapi.testclient import TestClient
from test_negotiation import BRIEF, TURNS, SimulationBackend
from yourmeow import AgentConfig, ModelConfig
from yourmeow.runtime.graph import LangGraphRuntime
from yourmeow.sessions import SessionService
from yourmeow.sessions.sqlite import SQLiteRepository
from yourmeow.studio import Studio

from negocat import NegoCat
from negocat.interaction import NegotiationInteraction


def test_actual_negotiation_studio_lifecycle_and_restore(tmp_path):
    def factory(model):
        backend = SimulationBackend()
        agent = NegoCat(
            config=AgentConfig(name="NegoCat", model=model),
            backend=backend,
            runtime=LangGraphRuntime(),
        )
        backend.agent = agent
        return agent

    studio = Studio(sessions=SessionService(SQLiteRepository(tmp_path / "call.sqlite3")))
    studio.register_agent(
        agent_id="negocat",
        name="NegoCat",
        factory=factory,
        model=ModelConfig(provider="mock", name="simulation"),
        interaction=NegotiationInteraction(),
    )
    with TestClient(studio.app) as client:
        with client.websocket_connect(
            "/ws/chat", headers={"origin": "http://127.0.0.1:8000"}
        ) as ws:
            ws.send_json(
                {
                    "type": "start_conversation",
                    "request_id": "start",
                    "agent_id": "negocat",
                    "recording_mode": "full",
                    "mode": "negotiator",
                }
            )
            created = ws.receive_json()
            cid = created["conversation_id"]
            assert created["interaction"]["status"] == "setup"
            for action, payload in [("set_brief", BRIEF), ("start", {})]:
                ws.send_json(
                    {
                        "type": "interaction_action",
                        "conversation_id": cid,
                        "request_id": action,
                        "action": action,
                        "payload": payload,
                    }
                )
                assert ws.receive_json()["type"] == "interaction_state"
            for i, text in enumerate(TURNS):
                ws.send_json(
                    {
                        "type": "send_message",
                        "request_id": str(i),
                        "conversation_id": cid,
                        "message": text,
                    }
                )
                while True:
                    frame = ws.receive_json()
                    assert frame["type"] not in ("error", "run_failed")
                    if frame.get("event", {}).get("type") == "run_completed":
                        break
            assert frame["interaction"]["status"] == "awaiting_customer_approval"
            assert frame["interaction"]["summary"]["recurring_savings"]["monthly_savings"] == 28
            assert len(frame["interaction"]["records"]) == 4
            saved = client.get(f"/api/sessions/{cid}").json()
            assert (
                len(saved["runs"]) == 5
                and saved["interaction"]["status"] == "awaiting_customer_approval"
            )
            for run in saved["runs"]:
                detail = client.get(f"/api/runs/{run['run']['id']}").json()
                # Private price is retained in the brief, never injected as executor input.
                assert "maximum_monthly_bill" not in json.dumps(detail.get("model_invocations", []))
            ws.send_json(
                {
                    "type": "interaction_action",
                    "conversation_id": cid,
                    "action": "approve",
                    "request_id": "approve",
                }
            )
            approved = ws.receive_json()["interaction"]
            assert approved["status"] == "completed"
            assert "$62 per month" in approved["public_messages"][0]["text"]
        with client.websocket_connect(
            "/ws/chat", headers={"origin": "http://127.0.0.1:8000"}
        ) as ws:
            ws.send_json({"type": "attach_session", "conversation_id": cid, "request_id": "attach"})
            restored = ws.receive_json()["interaction"]
            assert restored["status"] == "completed"
            assert restored["public_messages"] == approved["public_messages"]


def test_json_setup_template_has_unknown_amounts_and_no_implied_permissions():
    extension = NegotiationInteraction()
    view = extension.view(extension.initialize("negotiator"))
    assert view["setup_format"] == "json"
    template = view["setup_example"]
    assert template["current_monthly_bill"] is None
    assert template["maximum_upfront_fee"] is None
    assert template["permissions"]["authorized_to_negotiate"] is False
    assert not any(template["permissions"].values())
    assert "permissions" in view["setup_schema"]["properties"]
    assert "brief" not in template
