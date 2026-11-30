from test_negotiation import active
from yourmeow import MockBackend
from yourmeow.acknowledgements import AcknowledgementChoice
from yourmeow.runtime.graph import LangGraphRuntime

from negocat import NegoCat
from negocat.acknowledgements import catalog, select_acknowledgement


async def test_latest_statement_only_and_rotating_neutral_fallback():
    agent = NegoCat(
        mode="negotiator", negotiation=active(), backend=MockBackend(), runtime=LangGraphRuntime()
    )
    first = await select_acknowledgement(agent, agent._messages("First statement"))
    second = await select_acknowledgement(agent, agent._messages("Second statement"))
    assert first.text != second.text
    assert first.source == "neutral_rotation"

    class Provider:
        async def select(self, text, *, variant, fallback):
            assert text == "Correction: twelve months" and variant == 2
            assert "maximum" not in text
            return AcknowledgementChoice(text="Thanks for clarifying.", source="fixture")

    agent._acknowledgement_provider = Provider()
    choice = await select_acknowledgement(agent, agent._messages("Correction: twelve months"))
    assert choice.text == "Thanks for clarifying."
    assert agent.runtime.acknowledgement_selector is not None


def test_catalog_contains_only_short_authored_utterances():
    data = catalog()
    assert len({c["id"] for c in data["categories"]}) == len(data["categories"])
    for category in data["categories"]:
        assert category["examples"]
        assert all(len(text) < 200 for text in category["phrases"])
    assert next(c for c in data["categories"] if c["id"] == "hold")["phrases"] == []
    assert next(c for c in data["categories"] if c["id"] == "courtesy")["phrases"] == []


async def test_exact_cache_skips_contextual_selector(tmp_path):
    from yourmeow.cache import CacheCat, CacheStore

    from negocat.cache import seed_entries

    class Never:
        async def select(self, *args, **kwargs):
            raise AssertionError("Exact cache hit must not select filler")

    cache = CacheCat(CacheStore(tmp_path / "cache.sqlite3"))
    await cache.seed(seed_entries())
    agent = NegoCat(
        mode="negotiator",
        negotiation=active(),
        backend=MockBackend(),
        runtime=LangGraphRuntime(),
        cache=cache,
        acknowledgement_provider=Never(),
    )
    events = [event async for event in agent.stream("hmm i can check, just a min")]
    assert events[-1].result.model_calls == 0
    assert not any(e.type.startswith("acknowledgement") for e in events)
