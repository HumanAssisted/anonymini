"""Reversible inline annotations for local inspection of fictional originals."""

import re

from .audit import LABEL
from .schema import Reject

# Input screening already forbids square brackets. Unmarked text, including
# backslashes and pipes, can therefore stay byte-for-byte unchanged.
_BRACKET = re.compile(r"[\[\]]")
_FIELD = r"(?:[^\\\[\]|]|\\[\\\[\]|])+"
_PAIR = re.compile(rf"\[({_FIELD})\| ({_FIELD})\]")


def _escape(value):
    return re.sub(r"([\\\[\]|])", r"\\\1", value)


def _decode_field(value):
    if not value or value != value.strip():
        raise Reject("annotation")
    return re.sub(r"\\(.)", r"\1", value)


def decode_annotated_text(text: str) -> tuple[str, str]:
    """Recover (original, review draft) from a local annotation, never authorize export."""
    if not isinstance(text, str) or not text.strip():
        raise Reject("annotation")
    source = []
    draft = []
    offset = 0
    while bracket := _BRACKET.search(text, offset):
        start = bracket.start()
        match = _PAIR.match(text, start)
        if match is None:
            raise Reject("annotation")
        label, value = match.groups()
        if label.startswith("="):
            replacement = _decode_field(label[1:])
        else:
            replacement = f"[{label}]"
            if not LABEL.fullmatch(replacement):
                raise Reject("annotation")
        copied = text[offset:start]
        source.extend((copied, _decode_field(value)))
        draft.extend((copied, replacement))
        offset = match.end()
    tail = text[offset:]
    return "".join(source) + tail, "".join(draft) + tail


def _annotate(source, draft, spans, replacements):
    """Use final half-open Unicode code point spans on the untouched source."""
    parts = []
    offset = 0
    for span, replacement in zip(spans, replacements, strict=True):
        # A broad location, signed amount or duration range may replace a
        # single span with prose or multiple tokens. Preserve that exact edit.
        label = replacement[1:-1] if LABEL.fullmatch(replacement) else "=" + _escape(replacement)
        parts.extend((source[offset : span.start], f"[{label}| {_escape(span.source(source))}]"))
        offset = span.end
    parts.append(source[offset:])
    text = "".join(parts)
    if decode_annotated_text(text) != (source, draft):
        raise Reject("annotation")
    return text
