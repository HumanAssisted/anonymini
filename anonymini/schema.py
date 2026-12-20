"""Closed input schema and span algebra shared by the renderer and the corpus."""

import json
import re
import unicodedata
from dataclasses import dataclass

KINDS = (
    "PERSON",
    "PLACE",
    "ORG",
    "JOB",
    "EVENT",
    "DETAIL",
    "ETHNICITY",
    "AGE",
    "DATE",
    "DURATION",
    "MONEY",
    "CONTACT",
    "ADDRESS",
    "ACCOUNT",
    "ID",
)
LANGUAGES = ("en", "sv", "es")
MAX_BYTES = 32768
MAX_TURNS = 32
MAX_CHARS = 1600
MAX_TOKENS = 256


class Reject(ValueError):
    """Content-free reason code. Never include source text in a failure."""


def strict_json(raw: str | bytes) -> object:
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise Reject("schema")
        return result

    def invalid(_):
        raise Reject("schema")

    try:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)
    except (ValueError, UnicodeError, RecursionError):
        raise Reject("schema") from None


def clean(text: str) -> str:
    """Comparison only. Original code point offsets are never normalized."""
    return unicodedata.normalize("NFC", text).casefold().replace("’", "'")


@dataclass(frozen=True, order=True)
class Span:
    start: int
    end: int
    kind: str

    def source(self, text: str) -> str:
        return text[self.start : self.end]

    def overlaps(self, other: "Span") -> bool:
        return self.start < other.end and other.start < self.end


def checked(text: str, spans: list[Span]) -> list[Span]:
    previous = 0
    for s in spans:
        if (
            not isinstance(s, Span)
            or type(s.start) is not int
            or type(s.end) is not int
            or s.kind not in KINDS
            or not previous <= s.start < s.end <= len(text)
            or s.source(text) != s.source(text).strip()
        ):
            raise Reject("invalid_spans")
        previous = s.end
    return spans


@dataclass(frozen=True)
class Turn:
    speaker: str
    text: str


@dataclass(frozen=True)
class View:
    language: str
    view: str
    turns: tuple[Turn, ...]


def parse(value: object) -> View:
    if not isinstance(value, dict) or set(value) != {"language", "view", "turns"}:
        raise Reject("schema")
    if value["language"] not in LANGUAGES:
        raise Reject("language")
    items = value["turns"]
    if (
        value["view"] not in ("private", "shared")
        or not isinstance(items, list)
        or not 1 <= len(items) <= MAX_TURNS
    ):
        raise Reject("schema")
    turns = []
    total = 0
    for item in items:
        if not isinstance(item, dict) or set(item) != {"speaker", "text"}:
            raise Reject("schema")
        speaker, text = item["speaker"], item["text"]
        if speaker not in ("A", "B") or not isinstance(text, str) or not text.strip():
            raise Reject("schema")
        if len(text) > MAX_CHARS:
            raise Reject("size")
        # One paragraph per turn. Invisible controls and mixed-script confusables
        # are grounds to abstain, never silently stripped to change offsets.
        if any(
            unicodedata.category(c)[0] == "C"
            or c in "\u2028\u2029"
            or len(c.casefold()) != 1
            or (c.isalpha() and "LATIN" not in unicodedata.name(c, ""))
            for c in text
        ):
            raise Reject("unsafe_unicode")
        if re.search(r"[\[\]{}<>]", text) or unicodedata.normalize("NFKC", text) != text:
            raise Reject("unsafe_markup")
        total += len(text.encode())
        turns.append(Turn(speaker, text))
    if total > MAX_BYTES:
        raise Reject("size")
    if value["view"] == "private" and len({t.speaker for t in turns}) != 1:
        raise Reject("mixed_views")
    return View(value["language"], value["view"], tuple(turns))
