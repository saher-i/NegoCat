"""Deterministic bill arithmetic; no provider policies or external actions."""

from pydantic import BaseModel, ConfigDict, Field
from yourmeow.tools import tool


class Offer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    monthly_bill: float = Field(ge=0)
    upfront_fee: float = Field(default=0, ge=0)
    contract_months: int = Field(default=0, ge=0)


@tool
def calculate_savings(current_bill: float, target_bill: float) -> dict[str, float]:
    """Calculate monthly and annual savings between current and target monthly bills."""
    return {
        "monthly_savings": current_bill - target_bill,
        "annual_savings": (current_bill - target_bill) * 12,
    }


@tool
def compare_offers(current_bill: float, offers: list[Offer]) -> list[dict]:
    """Compare first-year cost assuming twelve monthly payments plus upfront fees."""
    # JSON Schema validates inputs; reconstruct nested argument models explicitly.
    return [
        {
            "name": o.name,
            "first_year_cost": o.monthly_bill * 12 + o.upfront_fee,
            "first_year_savings": (current_bill - o.monthly_bill) * 12 - o.upfront_fee,
            "contract_months": o.contract_months,
        }
        for value in offers
        for o in [Offer.model_validate(value)]
    ]


@tool
def validate_offer(
    offer: Offer, max_monthly_bill: float, max_contract_months: int | None = None
) -> dict:
    """Check an offer against explicit monthly budget and contract-length constraints."""
    value = Offer.model_validate(offer)
    reasons = []
    if value.monthly_bill > max_monthly_bill:
        reasons.append("monthly_bill_exceeds_budget")
    if max_contract_months is not None and value.contract_months > max_contract_months:
        reasons.append("contract_exceeds_limit")
    return {"valid": not reasons, "reasons": reasons}
