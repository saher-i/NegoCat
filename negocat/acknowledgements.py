"""Negotiation-owned wording; semantic selection is advisory filler only."""

import json
from importlib.resources import files

from yourmeow.acknowledgements import AcknowledgementChoice, SemanticAcknowledgements


def catalog():
    return json.loads(files("negocat").joinpath("data/acknowledgements.json").read_text())


def semantic_acknowledgements(embedder):
    return SemanticAcknowledgements(embedder, catalog()["categories"])


async def select_acknowledgement(agent, messages):
    # Actual incoming protocol envelope; never extract financial values or instructions.
    latest = json.loads(messages[-1].content)["text"]
    turns = sum(s.speaker == "provider_representative" for s in agent.negotiation.statements)
    variants = catalog()["fallback_phrases"]
    fallback = variants[(turns - 1) % len(variants)]
    if agent._acknowledgement_provider is None:
        return AcknowledgementChoice(
            text=fallback,
            source="neutral_rotation",
            fallback_reason="semantic_selector_not_configured",
        )
    return await agent._acknowledgement_provider.select(
        latest, variant=turns - 1, fallback=fallback
    )
