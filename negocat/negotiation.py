"""Customer-owned text simulation state. No external actions or inference loop."""

from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .tools import Offer, calculate_savings, validate_offer


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Permissions(Record):
    authorized_to_negotiate: bool = Field(default=False, strict=True)
    disclose_current_bill: bool = Field(default=False, strict=True)
    disclose_target: bool = Field(default=False, strict=True)
    disclose_competing_offers: bool = Field(default=False, strict=True)
    disclose_maximum_price: bool = Field(default=False, strict=True)
    cancellation_threat_authorized: bool = Field(default=False, strict=True)
    binding_acceptance_authorized: Literal[False] = False


class ConfirmedCompetitor(Record):
    provider: str = Field(min_length=1, max_length=200)
    monthly_bill: float = Field(ge=0, allow_inf_nan=False)
    upfront_fee: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    contract_months: int | None = Field(default=None, ge=0, strict=True)


class NegotiationBrief(Record):
    provider: str = Field(min_length=1, max_length=200)
    service_type: str = Field(min_length=1, max_length=200)
    current_monthly_bill: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    target_monthly_bill: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    maximum_monthly_bill: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    maximum_contract_months: int | None = Field(default=None, ge=0, strict=True)
    maximum_upfront_fee: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    confirmed_competing_offers: list[ConfirmedCompetitor] = Field(
        default_factory=list, max_length=20
    )
    preferences: list[str] = Field(default_factory=list, max_length=20)
    restrictions: list[str] = Field(default_factory=list, max_length=20)
    additional_context: str = Field(default="", max_length=4000)
    permissions: Permissions = Field(default_factory=Permissions)

    @model_validator(mode="after")
    def coherent_goal(self):
        if (
            self.target_monthly_bill is not None
            and self.maximum_monthly_bill is not None
            and self.target_monthly_bill > self.maximum_monthly_bill
        ):
            raise ValueError("Target must not exceed the maximum acceptable monthly bill")
        return self

    def model_context(self):
        # Reservation values are enforced by tools, not supplied to the speaking model by default.
        p = self.permissions
        context = {
            "provider": self.provider,
            "service_type": self.service_type,
            "preferences": self.preferences,
            "restrictions": self.restrictions,
            "additional_context": self.additional_context,
            "permission_to_negotiate": p.authorized_to_negotiate,
            "cancellation_threat_authorized": p.cancellation_threat_authorized,
            "binding_acceptance_authorized": False,
        }
        for field, allowed in [
            ("current_monthly_bill", p.disclose_current_bill),
            ("target_monthly_bill", p.disclose_target),
            ("maximum_monthly_bill", p.disclose_maximum_price),
        ]:
            if allowed and getattr(self, field) is not None:
                context[field] = getattr(self, field)
        if p.disclose_competing_offers:
            context["confirmed_competing_offers"] = [
                o.model_dump(mode="json") for o in self.confirmed_competing_offers
            ]
        return context


class Statement(Record):
    id: str = Field(default_factory=lambda: str(uuid4()))
    speaker: Literal["customer", "provider_representative", "negocat"]
    text: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class TrackedOffer(Record):
    id: str = Field(default_factory=lambda: str(uuid4()))
    label: str = Field(min_length=1, max_length=200)
    monthly_bill: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    upfront_fee: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    contract_months: int | None = Field(default=None, ge=0, strict=True)
    restrictions: list[str] = Field(default_factory=list, max_length=20)
    source_turn_id: str
    confirmed: bool = False
    status: Literal[
        "proposed",
        "incomplete",
        "confirmed",
        "superseded",
        "rejected",
        "recommended_for_customer_approval",
    ] = "proposed"
    supersedes: str | None = None
    eligibility: Literal["eligible", "ineligible", "unknown"] = "unknown"
    reasons: list[str] = Field(default_factory=list)


class NegotiationState(Record):
    schema_version: str = "1.0"
    status: Literal[
        "setup",
        "ready",
        "active",
        "awaiting_customer_approval",
        "completed",
        "unsuccessful",
        "cancelled",
    ] = "setup"
    brief: NegotiationBrief | None = None
    offers: list[TrackedOffer] = Field(default_factory=list)
    statements: list[Statement] = Field(default_factory=list)
    recommended_offer_id: str | None = None
    customer_approval: bool = False
    summary: dict | None = None

    def set_brief(self, data):
        if self.status not in ("setup", "ready"):
            raise ValueError("Brief is locked after beginning the call")
        brief = NegotiationBrief.model_validate(data)
        if not brief.permissions.authorized_to_negotiate:
            raise ValueError("Explicit negotiation authorization is required")
        self.brief = brief
        self.status = "ready"
        self.statements.append(
            Statement(
                speaker="customer", text="Customer supplied and reviewed a negotiation brief."
            )
        )

    def control(self, action, payload):
        if action == "set_brief":
            self.set_brief(payload)
            return
        allowed = {
            "start": ("ready",),
            "approve": ("awaiting_customer_approval",),
            "continue": ("awaiting_customer_approval",),
            "unsuccessful": ("active", "awaiting_customer_approval"),
            "cancel": ("setup", "ready", "active", "awaiting_customer_approval"),
        }
        if action not in allowed or self.status not in allowed[action]:
            raise ValueError("Invalid lifecycle transition")
        if action == "start":
            self.status = "active"
        elif action == "approve":
            self.customer_approval = True
            self.status = "completed"
        elif action == "continue":
            self.recommended_offer_id = None
            self.summary = None
            for offer in self.offers:
                if offer.status == "recommended_for_customer_approval":
                    offer.status = "confirmed"
            self.status = "active"
        else:
            self.status = action if action == "unsuccessful" else "cancelled"
        self.statements.append(
            Statement(
                speaker="customer",
                text=f"Customer control: {action}. Simulation only; no external action.",
            )
        )

    def representative(self, text):
        if self.status != "active":
            raise ValueError("The simulated call is not active")
        entry = Statement(speaker="provider_representative", text=text)
        self.statements.append(entry)
        return entry

    def assess(self, offer):
        missing = [
            k
            for k in ("monthly_bill", "upfront_fee", "contract_months")
            if getattr(offer, k) is None
        ]
        reasons = []
        b = self.brief
        # Reuse existing domain validation without exposing its budget arguments to the LLM.
        if (
            b.maximum_monthly_bill is not None
            and offer.monthly_bill is not None
            and offer.contract_months is not None
            and offer.upfront_fee is not None
        ):
            reasons.extend(
                validate_offer.function(
                    offer=Offer(
                        name=offer.label,
                        monthly_bill=offer.monthly_bill,
                        upfront_fee=offer.upfront_fee,
                        contract_months=offer.contract_months,
                    ),
                    max_monthly_bill=b.maximum_monthly_bill,
                    max_contract_months=b.maximum_contract_months,
                )["reasons"]
            )
        elif (
            b.maximum_contract_months is not None
            and offer.contract_months is not None
            and offer.contract_months > b.maximum_contract_months
        ):
            reasons.append("contract_exceeds_limit")
        if (
            b.maximum_monthly_bill is not None
            and offer.monthly_bill is not None
            and offer.monthly_bill > b.maximum_monthly_bill
            and "monthly_bill_exceeds_budget" not in reasons
        ):
            reasons.append("monthly_bill_exceeds_budget")
        if (
            b.maximum_upfront_fee is not None
            and offer.upfront_fee is not None
            and offer.upfront_fee > b.maximum_upfront_fee
        ):
            reasons.append("upfront_fee_exceeds_limit")
        return ("ineligible" if reasons else "unknown" if missing else "eligible"), reasons + [
            "missing_" + k for k in missing
        ]

    def record_offer(self, **data):
        if self.status != "active":
            raise ValueError("Offers may only be recorded in an active simulation")
        if not any(
            s.id == data["source_turn_id"] and s.speaker == "provider_representative"
            for s in self.statements
        ):
            raise ValueError("Offer requires a real representative source turn")
        offer = TrackedOffer(**data)
        previous = next((o for o in self.offers if o.id == offer.supersedes), None)
        if offer.supersedes and previous is None:
            raise ValueError("Unknown superseded offer")
        offer.eligibility, offer.reasons = self.assess(offer)
        offer.status = (
            "incomplete"
            if offer.eligibility == "unknown"
            else "rejected"
            if offer.eligibility == "ineligible"
            else "confirmed"
            if offer.confirmed
            else "proposed"
        )
        if previous:
            previous.status = "superseded"
        self.offers.append(offer)
        return offer.model_dump(mode="json")

    def recommend(self, offer_id):
        offer = next((o for o in self.offers if o.id == offer_id), None)
        if (
            self.status != "active"
            or offer is None
            or offer.status in ("superseded", "rejected")
            or not offer.confirmed
        ):
            raise ValueError("A current confirmed offer is required")
        eligibility, _reasons = self.assess(offer)
        if eligibility != "eligible":
            raise ValueError("Offer is incomplete or violates hard constraints")
        offer.status = "recommended_for_customer_approval"
        self.recommended_offer_id = offer.id
        savings = (
            calculate_savings.function(
                current_bill=self.brief.current_monthly_bill, target_bill=offer.monthly_bill
            )
            if self.brief.current_monthly_bill is not None
            else None
        )
        self.summary = {
            "offer_id": offer.id,
            "provider": self.brief.provider,
            "monthly_bill": offer.monthly_bill,
            "upfront_fee": offer.upfront_fee,
            "contract_months": offer.contract_months,
            "recurring_savings": savings,
            "first_year_savings": savings["annual_savings"] - offer.upfront_fee
            if savings
            else None,
            "known_restrictions": offer.restrictions,
            "unresolved_information": [],
            "binding_acceptance": False,
        }
        self.status = "awaiting_customer_approval"
        # Do not return the private summary to the speaking model: customer panel owns it.
        return {
            "status": self.status,
            "offer_id": offer.id,
            "instruction": "Do not accept. Tell the representative this requires customer review; then wait.",
        }
