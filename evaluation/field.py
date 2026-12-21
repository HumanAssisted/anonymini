"""Score the actual draft path without writing any text, entities, or identifiers."""

import re
import time
from collections import Counter

from anonymini.audit import LABEL, probe_hits
from anonymini.pipeline import _trace_draft
from anonymini.rules import screen_view
from anonymini.schema import KINDS, Reject, Span, checked, parse

from .sources import Mark

# Newlines in documents are layout, unlike newlines in a submitted turn.
# Pack complete lines/sentences without inspecting labels, never cut a clause
# to fit the wordpiece budget. One document is always a single private view.
BREAK = re.compile(r"[\r\n]+|(?<=[.!?]) +")
LIMIT = 512
REASONS = frozenset(
    "age alignment ambiguous amount conflict date ineligible instruction "
    "meaning obfuscated recognition residual schema size unsafe_markup "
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
        self.stopped = False

    def detect(self, text):
        try:
            spans = checked(text, self.model.detect(text))
        except Reject:
            self.stopped = True
            raise
        self.groups.append(tuple(spans))
        return spans

    def complete(self, view):
        """Finish the raw measurement outside pipeline timing, even after a merge veto."""
        if not self.stopped:
            for turn in view.turns[len(self.groups) :]:
                try:
                    self.detect(turn.text)
                except Reject as exc:
                    if str(exc) not in {"size", "alignment"}:
                        raise
                    break
        return len(self.groups) == len(view.turns)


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
    # A keep span is an explicit negative. IGNORE is not supervision in
    # either direction. Only wholly ignored guesses leave the denominator.
    ignored = positions(doc.text, doc.ignore) - positions(doc.text, doc.marks + doc.keep)
    guesses = {
        (s.start, s.end) for s in predicted if not ignored or not covered(doc.text, s, ignored)
    }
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
    unchanged = not (edits - (positions(doc.text, doc.ignore) - positions(doc.text, doc.keep)))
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


def signed_label(prefix, label):
    """Exclude range and compound-word punctuation from financial signs."""
    if (
        label.startswith(("[MONEY_", "[PERCENT_"))
        and prefix.endswith(("+", "-"))
        and not prefix.endswith("]-")
        and not (len(prefix) > 1 and (prefix[-2].isalnum() or prefix[-2] == "_"))
    ):
        return prefix[-1] + label
    return label


def effective_edits(view, groups, values):
    """Pair each actual edit with its own tag, if any.

    A rendered possessive can copy a word or suffix from inside the detected
    interval. Keep that text outside the scored edit. An explicit sign is part of
    a financial band. Geographic phrases have an edit without a numbered tag.
    """
    result = []
    for turn, spans, replacements in zip(view.turns, groups, values, strict=True):
        edits = []
        for span, value in zip(spans, replacements, strict=True):
            matches = list(LABEL.finditer(value))
            if len(matches) > 1:
                raise ValueError("multiple tags in one edit")
            tag = None
            if matches:
                match = matches[0]
                before, after = value[: match.start()], value[match.end() :]
                # A plus between adjacent amounts can be outside the second
                # source span (e.g. $10+$20). Score its sign consistently
                # with the rendered labels, without extending the edit.
                if (
                    not before
                    and edits
                    and edits[-1][0].kind == span.kind == "MONEY"
                    and turn.text[edits[-1][0].end : span.start] == "+"
                ):
                    before = "]+"
                tag = signed_label(before, match[0])
                raw = span.source(turn.text)
                if span.kind == "DETAIL" and before and raw.startswith(before):
                    span = Span(span.start + len(before), span.end, span.kind)
                if span.kind == "PERSON" and after and raw.endswith(after):
                    retained = raw[: -len(after)].rstrip()
                    if not retained:
                        raise ValueError("empty person edit")
                    span = Span(span.start, span.start + len(retained), span.kind)
            edits.append((span, tag))
        checked(turn.text, [s for s, _ in edits])
        result.append(edits)
    return result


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
        risk_label=int(doc.risk_label),
        ignored=len(doc.ignore),
    )
    recorder = Capture(model) if model is not None else None
    reason = ""
    starts = []
    started = time.perf_counter_ns()
    try:
        starts, view = prepare_view(doc)
        result, groups, values = _trace_draft(view, recorder, include_replacements=True)
    except Reject as exc:
        reason = str(exc)
        if reason not in REASONS:
            raise
    elapsed_us = (time.perf_counter_ns() - started) // 1000
    if starts:
        counts["parsed"] = 1
        counts["paragraphs"] = len(starts)
        counts["split_targets"] = sum(
            any(s.start < offset < s.end for offset in starts[1:]) for s in doc.marks
        )
        # The production path above remains unmodified. Determine eligibility
        # independently of its reason (e.g. "recognition" has several stages).
        try:
            screen_view(view)
        except Reject as exc:
            if str(exc) != reason:
                raise ValueError("inconsistent screening") from None
        else:
            counts["screen_passed"] = 1
    if recorder is not None:
        calls = counts["detector_calls"] = len(recorder.groups)
        counts["detector_failed"] = int(recorder.stopped)
        if counts["screen_passed"]:
            if recorder.complete(view):
                counts.update(raw_counts(doc, absolute(starts, recorder.groups), kinds))
            counts["supplementary_calls"] = len(recorder.groups) - calls
            counts["supplementary_failed"] = int(recorder.stopped) - counts["detector_failed"]
    if not reason:
        texts = [t["text"] for t in result["turns"]]
        edits = effective_edits(view, groups, values)
        intervals = [[s for s, _ in turn] for turn in edits]
        counts.update(returned_counts(doc, absolute(starts, intervals), texts, kinds))
    return counts, kinds, reason, elapsed_us
