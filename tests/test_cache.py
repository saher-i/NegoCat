from test_negotiation import active
from yourmeow import MockBackend
from yourmeow.cache import CacheCat, CacheRequest, CacheStore
from yourmeow.runtime.graph import LangGraphRuntime

from negocat import NegoCat
from negocat.cache import cache_scope, request_for, seed_entries


async def test_seed_data_scope_and_defaults(tmp_path):
    cache = CacheCat(CacheStore(tmp_path / "cache.sqlite3"))
    await cache.seed(seed_entries())
    agent = NegoCat(backend=MockBackend(), runtime=LangGraphRuntime(), cache=cache)
    result = await agent.run("Hello.")
    assert result.model_calls == 0 and result.response.content == "Hello! How can I help you today?"
    assert result.cache.source == "exact"
    assert agent.runtime.acknowledgement is None
    # History blocks generic greeting replies that could ignore current context.
    assert (
        await cache.lookup(
            CacheRequest(scope=cache_scope("advisor"), text="Hello.", history_messages=1)
        )
    ).response is None


async def test_hold_records_representative_and_response_without_model(tmp_path):
    cache = CacheCat(CacheStore(tmp_path / "cache.sqlite3"))
    await cache.seed(seed_entries())
    agent = NegoCat(
        mode="negotiator",
        negotiation=active(),
        backend=MockBackend(),
        runtime=LangGraphRuntime(),
        cache=cache,
    )
    assert agent.runtime.acknowledgement.text == "One moment, please."
    before = len(agent.negotiation.statements)
    events = [event async for event in agent.stream("hmm i can check, just a min")]
    assert events[-1].result.model_calls == 0
    assert [s.speaker for s in agent.negotiation.statements[before:]] == [
        "provider_representative",
        "negocat",
    ]
    assert agent.negotiation.statements[-1].text == "Sure, take your time."
    assert not any(e.type == "acknowledgement" for e in events)
    messages = agent._messages("Hold")
    agent.negotiation.status = "completed"
    assert request_for(agent, messages) is None


async def test_offers_never_hit_bundled_cache(tmp_path):
    cache = CacheCat(CacheStore(tmp_path / "cache.sqlite3"))
    await cache.seed(seed_entries())
    agent = NegoCat(
        mode="negotiator",
        negotiation=active(),
        backend=MockBackend(),
        runtime=LangGraphRuntime(),
        cache=cache,
        acknowledgements=False,
    )
    for text in ("$62 for 12 months, no fees", "Actually make that 24 months", "I accept"):
        request = request_for(agent, agent._messages(text))
        assert not request.allow_verification
        assert (await cache.lookup(request)).response is None
    assert agent.runtime.acknowledgement is None


def test_injected_runtime_not_mutated():
    runtime = LangGraphRuntime()
    agent = NegoCat(mode="negotiator", negotiation=active(), backend=MockBackend(), runtime=runtime)
    assert runtime.acknowledgement is None and runtime.cache_request is None
    assert agent.runtime.acknowledgement is not None
