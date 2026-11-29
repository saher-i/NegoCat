"""Customer-owned text simulation state. No external actions or inference loop."""

import hashlib
import json
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .tools import Offer, calculate_savings, compare_offers, validate_offer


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


class RecommendationRejected(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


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
    approval_confirmation: Statement | None = None
    approved_offer: dict | None = None
    rejected_recommendations: dict[str, str] = Field(default_factory=dict)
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
            offer = next((o for o in self.offers if o.id == self.recommended_offer_id), None)
            if (
                offer is None
                or payload.get("offer_id", self.recommended_offer_id) != self.recommended_offer_id
                or offer.status != "recommended_for_customer_approval"
                or self.assess(offer)[0] != "eligible"
                or self.summary is None
                or any(
                    self.summary.get(k) != getattr(offer, k)
                    for k in ("monthly_bill", "upfront_fee", "contract_months")
                )
                or self.summary.get("known_restrictions") != offer.restrictions
            ):
                raise ValueError("The reviewed offer changed; fresh customer review is required")
            self.approved_offer = offer.model_dump(mode="json")
            text = (
                f"I have reviewed and approved ${offer.monthly_bill:g} per month, "
                f"${offer.upfront_fee:g} in upfront fees, and a {offer.contract_months}-month contract. "
            )
            if offer.restrictions:
                text += "The approved restrictions are: " + "; ".join(offer.restrictions) + ". "
            text += "I accept those terms in this simulation only; no real agreement or account change is authorized."
            self.customer_approval = True
            self.statements.append(
                Statement(
                    speaker="customer", text=f"Customer approved offer {offer.id}. Simulation only."
                )
            )
            self.approval_confirmation = Statement(speaker="negocat", text=text)
            self.statements.append(self.approval_confirmation)
            self.status = "completed"
            return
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

    def resolve_source(self, source_ref="current"):
        statements = [s for s in self.statements if s.speaker == "provider_representative"]
        if source_ref == "current" and statements:
            return statements[-1].id
        if source_ref.startswith("turn:"):
            number = source_ref[5:]
            if number.isdecimal() and 1 <= int(number) <= len(statements):
                return statements[int(number) - 1].id
        raise ValueError("Unknown representative source reference")

    def resolve_offer(self, reference):
        if reference.startswith("offer:"):
            number = reference[6:]
            if number.isdecimal() and 1 <= int(number) <= len(self.offers):
                return self.offers[int(number) - 1].id
        # Preserve compatibility for historical exact IDs; never fuzzy-match or repair them.
        if any(o.id == reference for o in self.offers):
            return reference
        raise ValueError("Unknown offer reference")

    def record_offer_result(self, *, source_ref="current", **data):
        try:
            source_id = self.resolve_source(source_ref)
        except ValueError:
            return {
                "success": False,
                "code": "invalid_source_reference",
                "retryable": False,
                "message": "Use current for this request's representative statement, or turn:N for a prior representative turn. Do not copy UUIDs or invent a source.",
            }
        try:
            if data.get("supersedes"):
                data["supersedes"] = self.resolve_offer(data["supersedes"])
            self.record_offer(source_turn_id=source_id, **data)
            return {"recording_status": "recorded", **self.model_offer_view(self.offers[-1])}
        except ValueError:
            return {
                "success": False,
                "code": "offer_record_rejected",
                "retryable": False,
                "message": "Record only during an active call; supersedes must identify an existing offer. Check the supplied offer reference and terms.",
            }

    def model_offer_view(self, offer):
        """Compact speaking-model projection; full UUID-bearing records remain in session state."""
        index = next(i for i, item in enumerate(self.offers) if item.id == offer.id)
        eligibility, reasons = self.assess(offer)
        actions = []
        if "monthly_bill_exceeds_budget" in reasons:
            actions.append("negotiate_lower_monthly_price")
        if "contract_exceeds_limit" in reasons:
            actions.append("negotiate_shorter_contract")
        if "upfront_fee_exceeds_limit" in reasons:
            actions.append("negotiate_fee_waiver")
        if any(reason.startswith("missing_") for reason in reasons):
            actions.append("clarify_missing_terms")
        can_recommend = (
            eligibility == "eligible"
            and offer.confirmed
            and offer.status not in ("superseded", "rejected")
        )
        if can_recommend:
            actions.append("request_customer_review_if_satisfactory")
        elif not offer.confirmed:
            actions.append("confirm_representative_terms")
        result = {
            "offer_ref": f"offer:{index + 1}",
            "label": offer.label,
            "monthly_bill": offer.monthly_bill,
            "upfront_fee": offer.upfront_fee,
            "contract_months": offer.contract_months,
            "restrictions": offer.restrictions,
            "representative_confirmed": offer.confirmed,
            "offer_status": offer.status,
            "assessment": {
                "eligibility": eligibility,
                "violations": reasons,
                "can_recommend": can_recommend,
                "next_actions": actions,
            },
        }
        costs = {"comparison_horizon_months": 12}
        if offer.monthly_bill is not None and offer.upfront_fee is not None:
            costs["first_year_cost"] = offer.monthly_bill * 12 + offer.upfront_fee
            if (
                self.brief.permissions.disclose_current_bill
                and self.brief.current_monthly_bill is not None
            ):
                calculated = compare_offers.function(
                    current_bill=self.brief.current_monthly_bill,
                    offers=[
                        Offer(
                            name=offer.label,
                            monthly_bill=offer.monthly_bill,
                            upfront_fee=offer.upfront_fee,
                            contract_months=offer.contract_months or 0,
                        )
                    ],
                )[0]
                costs.update(
                    current_monthly_bill=self.brief.current_monthly_bill,
                    first_year_savings=calculated["first_year_savings"],
                )
        if (
            self.brief.permissions.disclose_current_bill
            and self.brief.current_monthly_bill is not None
            and offer.monthly_bill is not None
        ):
            costs["recurring_savings"] = calculate_savings.function(
                current_bill=self.brief.current_monthly_bill, target_bill=offer.monthly_bill
            )
            costs["current_monthly_bill"] = self.brief.current_monthly_bill
        result["costs"] = costs
        if index > 0:
            previous = self.offers[index - 1]
            if all(
                v is not None
                for v in (
                    offer.monthly_bill,
                    offer.upfront_fee,
                    previous.monthly_bill,
                    previous.upfront_fee,
                )
            ):
                result["comparison_to_previous"] = {
                    "offer_ref": f"offer:{index}",
                    "comparison_horizon_months": 12,
                    "monthly_price_change": offer.monthly_bill - previous.monthly_bill,
                    "upfront_fee_change": offer.upfront_fee - previous.upfront_fee,
                    "first_year_cost_change": costs["first_year_cost"]
                    - (previous.monthly_bill * 12 + previous.upfront_fee),
                    "note": "Positive cost change means higher cost, not a better offer. Eligibility and different cost dimensions must be considered separately. This is a 12-month comparison, not the full cost of a longer contract.",
                }
        return result

    def model_offer_state(self, offer):
        view = self.model_offer_view(offer)
        return {
            **{
                key: view[key]
                for key in (
                    "offer_ref",
                    "monthly_bill",
                    "upfront_fee",
                    "contract_months",
                    "representative_confirmed",
                    "offer_status",
                    "restrictions",
                )
            },
            "eligibility": view["assessment"]["eligibility"],
            "violations": view["assessment"]["violations"],
        }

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
        result = offer.model_dump(mode="json")
        if (
            self.brief.permissions.disclose_current_bill
            and self.brief.current_monthly_bill is not None
            and offer.monthly_bill is not None
        ):
            result["recurring_savings"] = calculate_savings.function(
                current_bill=self.brief.current_monthly_bill, target_bill=offer.monthly_bill
            )
            result["savings_basis"] = "recorded_offer" if offer.confirmed else "proposed_offer"
        return result

    def recommend_result(self, offer_id):
        """Model-facing domain result; unchanged rejected offers cannot be resubmitted."""
        try:
            offer_id = self.resolve_offer(offer_id)
        except ValueError:
            return {
                "success": False,
                "code": "invalid_offer_reference",
                "retryable": False,
                "message": "Use the offer:N reference returned by record_negotiation_offer; do not copy UUIDs.",
            }
        offer = next((o for o in self.offers if o.id == offer_id), None)
        fingerprint = hashlib.sha256(
            json.dumps(
                {
                    "status": self.status,
                    "offer": offer.model_dump(mode="json") if offer else None,
                    "brief": self.brief.model_dump(mode="json") if self.brief else None,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        if self.rejected_recommendations.get(offer_id) == fingerprint:
            return {
                "success": False,
                "code": "unchanged_recommendation_blocked",
                "offer_id": offer_id,
                "retryable": False,
                "message": "This unchanged offer was already rejected for customer review. Correct the recorded offer or ask for clarification; do not repeat this request.",
            }
        try:
            return self.recommend(offer_id)
        except RecommendationRejected as error:
            self.rejected_recommendations[offer_id] = fingerprint
            return {
                "success": False,
                "code": error.code,
                "offer_id": offer_id,
                "retryable": False,
                "message": str(error),
            }

    def recommend(self, offer_id):
        offer = next((o for o in self.offers if o.id == offer_id), None)
        if self.status != "active":
            raise RecommendationRejected(
                "negotiation_not_active", "Customer review requires an active negotiation."
            )
        if offer is None:
            raise RecommendationRejected(
                "offer_not_found", "Use the ID returned by recording the offer."
            )
        if offer.status in ("superseded", "rejected"):
            raise RecommendationRejected(
                "offer_not_current",
                "Use a current eligible offer, not a rejected or superseded one.",
            )
        if not offer.confirmed:
            raise RecommendationRejected(
                "offer_not_confirmed",
                "Representative confirmation is required before customer review. Record the explicitly proposed terms with representative_confirmed=true, superseding this record; otherwise ask for clarification. Do not invent confirmation.",
            )
        eligibility, _reasons = self.assess(offer)
        if eligibility != "eligible":
            raise RecommendationRejected(
                "offer_not_eligible",
                "Offer is incomplete or violates hard constraints. Clarify missing terms or negotiate an eligible offer.",
            )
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
            "representative_message": "Please give me a moment to review these terms.",
            "instruction": "Private customer approval is required. Do not accept yet. Return only representative_message as the next spoken turn; do not speak these control instructions.",
        }
