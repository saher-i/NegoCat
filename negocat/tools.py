"""Deterministic bill arithmetic; no provider policies or external actions."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field
from yourmeow.tools import tool


class Offer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    monthly_bill: float = Field(ge=0, description="Established monthly price of this offer.")
    upfront_fee: float = Field(
        default=0,
        ge=0,
        description="Known upfront fee; if omitted, calculation assumes zero fees, not a confirmed fee waiver.",
    )
    contract_months: int = Field(
        default=0,
        ge=0,
        description="Known contract length; omitted zero means unspecified, not a confirmed no-contract offer.",
    )


@tool
def calculate_savings(
    current_bill: Annotated[float, Field(description="Established current monthly bill.")],
    target_bill: Annotated[
        float,
        Field(
            description="Established proposed or target monthly bill; never invent a missing target."
        ),
    ],
) -> dict[str, float]:
    """Calculate monthly and annual savings between known current and target monthly bills.

    Use when a savings calculation is requested and both amounts are established.
    If either amount is unknown, ask for clarification; do not invent a value.
    """
    return {
        "monthly_savings": current_bill - target_bill,
        "annual_savings": (current_bill - target_bill) * 12,
    }


@tool
def compare_offers(
    current_bill: Annotated[float, Field(description="Established current monthly bill.")],
    offers: Annotated[
        list[Offer],
        Field(
            description="Known offers and their established monthly prices; do not invent prices or terms."
        ),
    ],
) -> list[dict]:
    """Compare known offers against a known current bill using twelve monthly payments plus fees.

    Ask for missing bill or offer prices. Never invent fees or contract terms.
    Omitted fees are assumed zero for arithmetic and omitted contract length is unspecified;
    disclose these assumptions rather than presenting them as confirmed offer facts.
    """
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
    offer: Annotated[Offer, Field(description="Known offer with an established monthly price.")],
    max_monthly_bill: Annotated[
        float, Field(description="User's established maximum monthly budget; ask if missing.")
    ],
    max_contract_months: Annotated[
        int | None,
        Field(
            description="User's established contract-length limit, or omit if none was provided."
        ),
    ] = None,
) -> dict:
    """Check a known offer against the user's established budget and optional contract limit.

    Ask for missing offer price or budget. Do not invent constraints or offer terms.
    Omit max_contract_months when the user has supplied no contract-length constraint.
    """
    value = Offer.model_validate(offer)
    reasons = []
    if value.monthly_bill > max_monthly_bill:
        reasons.append("monthly_bill_exceeds_budget")
    if max_contract_months is not None and value.contract_months > max_contract_months:
        reasons.append("contract_exceeds_limit")
    return {"valid": not reasons, "reasons": reasons}
