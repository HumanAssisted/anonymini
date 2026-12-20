"""Score the actual draft path without writing any text, entities, or identifiers."""

import re
import time
from collections import Counter

from anonymini.audit import probe_hits
from anonymini.pipeline import _trace_draft
from anonymini.schema import KINDS, Reject, parse

from .sources import Mark

# Newlines in documents are layout, unlike newlines in a submitted turn.
# Pack complete lines/sentences without inspecting labels, never cut a clause
# to fit the wordpiece budget. One document is always a single private view.
BREAK = re.compile(r"[\r\n]+|(?<=[.!?]) +")
LIMIT = 512
REASONS = frozenset(
    "age alignment ambiguous amount conflict date ineligible instruction invalid_spans "
    "meaning metadata obfuscated recognition residual schema size unsafe_markup "
    "unsafe_unicode unsupported_detail".split()
)


def paragraphs(text):
    start = 0
    last = 0
    for boundary in BREAK.finditer(text):
        end = boundary.end()
        if end - start > LIMIT and last > start:
            yield start, last
            start = last
        last = end
    if len(text) - start > LIMIT and start < last < len(text):
        yield start, last
        start = last
    if start < len(text):
        yield start, len(text)


def prepare_view(doc):
    folded = doc.text.replace("\r", " ").replace("\n", " ")
    starts = []
    turns = []
    for a, b in paragraphs(doc.text):
        part = folded[a:b]
        if part.strip(" "):
            starts.append(a + len(part) - len(part.lstrip(" ")))
            turns.append({"speaker": "A", "text": part.strip(" ")})
    view = parse({"language": doc.language, "view": "private", "turns": turns})
    return starts, view


class Capture:
    """Record only actual detector calls, including on subsequently withheld views."""

    def __init__(self, model):
        self.model = model
        self.groups = []

    def detect(self, text):
        spans = self.model.detect(text)
        self.groups.append(tuple(spans))
        return spans


def absolute(starts, groups):
    return {
        Mark(a + s.start, a + s.end, s.kind)
        for a, group in zip(starts, groups, strict=True)
        for s in group
    }


def positions(text, marks):
    return {i for m in marks for i in range(m.start, m.end) if not text[i].isspace()}


def covered(text, target, edits):
    return all(text[i].isspace() or i in edits for i in range(target.start, target.end))


def raw_counts(doc, predicted, kinds=None):
    boundaries = {(s.start, s.end) for s in doc.marks}
    guesses = {(s.start, s.end) for s in predicted}
    typed = {m for m in doc.marks if m.kind in KINDS}
    edits = positions(doc.text, predicted)
    n = 0
    for s in doc.marks:
        hit = int(covered(doc.text, s, edits))
        n += hit
        if kinds is not None:
            kinds[s.kind].update(
                raw_targets=1,
                raw_covered=hit,
                raw_typed=int(s.kind in KINDS),
                raw_typed_matches=int(s in predicted and s.kind in KINDS),
            )
    return {
        "raw_complete": 1,
        "raw_boundaries": len(boundaries),
        "raw_predictions": len(guesses),
        "raw_matches": len(boundaries & guesses),
        "raw_typed": len(typed),
        "raw_typed_matches": len(typed & predicted),
        "raw_targets": len(doc.marks),
        "raw_covered": n,
    }


def returned_counts(doc, intervals, texts, kinds):
    edits = positions(doc.text, intervals)
    labels = positions(doc.text, doc.marks + doc.ignore + doc.keep)
    unchanged = not edits
    keep_hits = sum(bool(positions(doc.text, [s]) & edits) for s in doc.keep)
    protected = 0
    partial = 0
    for s in doc.marks:
        kinds[s.kind]["returned"] += 1
        if covered(doc.text, s, edits):
            protected += 1
            kinds[s.kind]["covered"] += 1
        elif not edits.isdisjoint(positions(doc.text, [s])):
            partial += 1
    positive = bool(doc.marks)
    full = positive and protected == len(doc.marks)
    # Independent residual check catches e.g. an unlabelled second occurrence.
    # Common words can trigger a probe. Keep these hits separate from offsets.
    hits = probe_hits(texts, [doc.text[m.start : m.end] for m in doc.marks])
    return {
        "returned": 1,
        "positive_returned": int(positive),
        "full": int(full),
        "full_no_probe": int(full and hits == 0),
        "with_probe": int(hits > 0),
        "negative_untouched": int(not positive and unchanged),
        "returned_targets": len(doc.marks),
        "covered": protected,
        "partial": partial,
        "returned_keep": len(doc.keep),
        "keep_changed": keep_hits,
        "unlabelled_characters": sum(not c.isspace() for c in doc.text) - len(labels),
        "extra_characters": len(edits - labels),
    }


def measure(doc, model):
    kinds = {s.kind: Counter() for s in doc.marks}
    for s in doc.marks:
        kinds[s.kind]["targets"] += 1
    counts = Counter(
        documents=1,
        positive=int(bool(doc.marks)),
        targets=len(doc.marks),
        keep=len(doc.keep),
        unmapped=sum(m.kind not in KINDS for m in doc.marks),
    )
    recorder = Capture(model) if model is not None else None
    reason = ""
    starts = []
    started = time.perf_counter_ns()
    try:
        starts, view = prepare_view(doc)
        result, groups = _trace_draft(view, recorder)
    except Reject as exc:
        reason = str(exc)
        if reason not in REASONS:
            raise
    elapsed_us = (time.perf_counter_ns() - started) // 1000
    if starts:
        counts["parsed"] = 1
        counts["paragraphs"] = len(starts)
    if recorder is not None:
        counts["detector_calls"] = len(recorder.groups)
        if starts and len(recorder.groups) == len(starts):
            counts.update(raw_counts(doc, absolute(starts, recorder.groups), kinds))
    if not reason:
        texts = [t["text"] for t in result["turns"]]
        counts.update(returned_counts(doc, absolute(starts, groups), texts, kinds))
    return counts, kinds, reason, elapsed_us
