"""NegoCat-owned Studio adapter; the framework only transports generic views/actions."""

from pydantic import ValidationError

from .negotiation import NegotiationBrief, NegotiationState


class NegotiationInteraction:
    def modes(self):
        return [{"id": "advisor", "label": "Advisor"}, {"id": "negotiator", "label": "Negotiator"}]

    def initialize(self, mode=None, setup=None):
        mode = mode or "advisor"
        if mode not in ("advisor", "negotiator"):
            raise ValueError("Unknown conversation mode")
        state = NegotiationState()
        if mode == "negotiator" and setup is not None:
            state.set_brief(setup)
        return {
            "mode": mode,
            "state": state.model_dump(mode="json") if mode == "negotiator" else {},
        }

    def apply(self, state, action, payload):
        if state.get("mode") != "negotiator":
            raise ValueError("Controls require Negotiator mode")
        current = NegotiationState.model_validate(state["state"])
        current.control(action, payload)
        return {"mode": "negotiator", "state": current.model_dump(mode="json")}

    def bind(self, agent, state):
        agent.configure_interaction(state)

    def view(self, state):
        mode = state.get("mode", "advisor")
        if mode == "advisor":
            return {"mode": "advisor", "can_send": True, "user_label": "You", "plain_text": False}
        if state.get("content_retained") is False:
            return {
                "mode": mode,
                "status": "unavailable",
                "can_send": False,
                "plain_text": True,
                "user_label": "Provider Representative",
                "notice": "The brief and call state were not retained. Start a new simulation or use full recording for restoration.",
            }
        try:
            current = NegotiationState.model_validate(state.get("state", {}))
        except ValidationError:
            return {
                "mode": mode,
                "status": "unavailable",
                "can_send": False,
                "plain_text": True,
                "user_label": "Provider Representative",
                "notice": "The saved state is incomplete or redacted; start a new simulation.",
            }
        complete = [
            o
            for o in current.offers
            if o.eligibility == "eligible"
            and o.confirmed
            and o.status not in ("superseded", "rejected")
        ]
        best = (
            min(complete, key=lambda o: o.monthly_bill * 12 + o.upfront_fee) if complete else None
        )
        actions = []
        for action, label, statuses in [
            ("start", "Begin simulated call", ("ready",)),
            ("approve", "Approve simulation only", ("awaiting_customer_approval",)),
            ("continue", "Continue negotiating", ("awaiting_customer_approval",)),
            ("unsuccessful", "End without agreement", ("active", "awaiting_customer_approval")),
            (
                "cancel",
                "Cancel simulation",
                ("setup", "ready", "active", "awaiting_customer_approval"),
            ),
        ]:
            if current.status in statuses:
                actions.append(
                    {
                        "id": action,
                        **(
                            {"payload": {"offer_id": current.recommended_offer_id}}
                            if action == "approve"
                            else {}
                        ),
                        "label": label,
                        **(
                            {
                                "confirm": "Record simulated customer approval? No binding agreement or account action will occur."
                            }
                            if action == "approve"
                            else {}
                        ),
                    }
                )
        return {
            "mode": "negotiator",
            "title": "Manual call simulation",
            "expanded": current.status in ("setup", "ready", "awaiting_customer_approval"),
            "private_label": "Customer only · private",
            "placeholder": "Enter the provider representative’s next statement…",
            "setup_action": "set_brief",
            "setup_submit_label": "Review and save brief",
            "setup_format": "json",
            "setup_example": NegotiationBrief(
                provider="Your provider", service_type="Your service"
            ).model_dump(mode="json"),
            "summary_title": "Customer approval summary",
            "status": current.status,
            "can_send": current.status == "active",
            "user_label": "Provider Representative",
            "plain_text": True,
            "notice": "Customer-only controls and state. Simulated approval never makes a binding agreement or changes an account.",
            "setup_schema": NegotiationBrief.model_json_schema()
            if current.status in ("setup", "ready")
            else None,
            "setup_value": current.brief.model_dump(mode="json") if current.brief else {},
            "fields": {
                "Customer brief": current.brief.model_dump(mode="json") if current.brief else None,
                "Latest proposed offer": current.offers[-1].model_dump(mode="json")
                if current.offers
                else None,
                "Best eligible confirmed offer": best.model_dump(mode="json") if best else None,
                "Outstanding information": current.offers[-1].reasons
                if current.offers and current.offers[-1].eligibility == "unknown"
                else [],
                "Customer approval required": current.status == "awaiting_customer_approval",
            },
            "records_title": "Offers discussed",
            "records": [o.model_dump(mode="json") for o in current.offers],
            "summary": current.summary,
            "public_messages": (
                [current.approval_confirmation.model_dump(mode="json")]
                if current.approval_confirmation
                else []
            ),
            "actions": actions,
        }
