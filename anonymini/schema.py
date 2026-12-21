"""Closed input schema and span algebra shared by the renderer and the corpus."""

import json
import re
import unicodedata
from bisect import bisect_right
from dataclasses import dataclass

from .characters import BOUNDARIES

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


def safe_char(c: str) -> bool:
    """Use the same Unicode 14.0 admission table as the native runner."""
    if c.isascii():
        return " " <= c <= "~"
    return bisect_right(BOUNDARIES, ord(c)) % 2 == 1


def validate_view(view: View) -> None:
    """Enforce the same admission contract on direct calls as on JSON input."""
    if not isinstance(view, View):
        raise Reject("schema")
    if view.language not in LANGUAGES:
        raise Reject("language")
    if (
        view.view not in ("private", "shared")
        or not isinstance(view.turns, tuple)
        or not 1 <= len(view.turns) <= MAX_TURNS
    ):
        raise Reject("schema")
    total = 0
    for turn in view.turns:
        if not isinstance(turn, Turn):
            raise Reject("schema")
        speaker, text = turn.speaker, turn.text
        if speaker not in ("A", "B") or not isinstance(text, str):
            raise Reject("schema")
        if len(text) > MAX_BYTES:
            raise Reject("size")
        if not text.strip():
            raise Reject("schema")
        if len(text) > MAX_CHARS:
            raise Reject("size")
        # One paragraph per turn. Invisible controls and mixed-script confusables
        # are grounds to abstain, never silently stripped to change offsets.
        if not all(map(safe_char, text)):
            raise Reject("unsafe_unicode")
        if re.search(r"[\[\]{}<>]", text) or unicodedata.normalize("NFKC", text) != text:
            raise Reject("unsafe_markup")
        total += len(text.encode())
    if total > MAX_BYTES:
        raise Reject("size")
    if view.view == "private" and len({t.speaker for t in view.turns}) != 1:
        raise Reject("mixed_views")


def parse(value: object) -> View:
    if not isinstance(value, dict) or set(value) != {"language", "view", "turns"}:
        raise Reject("schema")
    if value["language"] not in LANGUAGES:
        raise Reject("language")
    items = value["turns"]
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_TURNS:
        raise Reject("schema")
    turns = []
    for item in items:
        if not isinstance(item, dict) or set(item) != {"speaker", "text"}:
            raise Reject("schema")
        turns.append(Turn(item["speaker"], item["text"]))
    view = View(value["language"], value["view"], tuple(turns))
    validate_view(view)
    return view
