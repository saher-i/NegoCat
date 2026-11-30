"""Consumer-owned neutral replies and conservative cache eligibility."""

import json
import unicodedata
from hashlib import sha256
from importlib.resources import files

from yourmeow.cache import CacheEntry, CacheRequest

from .prompts import NEGOTIATOR_PROMPT, SYSTEM_PROMPT


def cache_scope(mode: str) -> str:
    prompt = NEGOTIATOR_PROMPT if mode == "negotiator" else SYSTEM_PROMPT
    return f"negocat:neutral-v1:{mode}:{sha256(prompt.encode()).hexdigest()}"


def _entries(filename: str) -> list[CacheEntry]:
    return [
        CacheEntry.model_validate(item)
        for item in json.loads(files("negocat").joinpath("data", filename).read_text())
    ]


def seed_entries() -> list[CacheEntry]:
    return [*_entries("cache_seed.json"), *_entries("reviewed_holds.json")]


def reviewed_hold_text(text: str) -> str:
    """Match the WHOLE reviewed phrase, never a substring or semantic score.

    Only case, whitespace and Unicode composition vary. Punctuation, numbers,
    added clauses and questions are preserved. The original message/history
    remains untouched; only the cache lookup uses the approved spelling.
    """

    def normalize(value):
        return " ".join(unicodedata.normalize("NFC", value).split()).casefold()

    key = normalize(text)
    for entry in _entries("reviewed_holds.json"):
        if (
            entry.review_status == "approved"
            and entry.reviewed_by
            and entry.scope == cache_scope("negotiator")
            and normalize(entry.request) == key
        ):
            return entry.request
    return text


def request_for(agent, messages) -> CacheRequest | None:
    # Caller supplies actual structured messages after representative registration.
    # Never match tools, offers, approval actions or private state using regexes.
    if not messages or messages[-1].role != "user":
        return None
    text = messages[-1].content
    if agent.negotiation is not None:
        if agent.negotiation.status != "active":
            return None
        envelope = json.loads(text)
        text = reviewed_hold_text(envelope["text"])
    if len(text) > 16000:
        return None
    return CacheRequest(
        text=text,
        scope=cache_scope(agent.mode),
        history_messages=sum(m.role not in ("system", "developer") for m in messages[:-1]),
        allow_verification=False,
    )
