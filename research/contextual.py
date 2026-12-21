"""Experimental, view-local word decoding. No edits to the production tagger or linker.

Evaluate on authored fiction only. The model processes each paragraph once. A second
pass over its scores can support a near-tied mention of a distinctive name elsewhere
in the same view. No text, features, identity map or model state are retained there.
"""

from collections import defaultdict

from anonymini.model import LABELS, decode_labels, words
from anonymini.pipeline import DIRECT, PREFIXES, PROTECTED, grammatical_use, protected, refine
from anonymini.rules import deterministic, screen_view
from anonymini.schema import KINDS, Reject, clean
from evaluation.decoding import labels

# Development choices. Freeze these before comparing the candidate with other systems.
CONFIG = {"description_bonus": 0.5, "min_anchor_margin": 2.0, "mention_bonus": 1.0}
DESCRIPTIONS = {"JOB", "DETAIL", "EVENT"}
NAMES = {"PERSON", "ORG", "PLACE", "EVENT"}
SUFFIXES = {"AB", "Oy", "Ltd", "LLC", "SL", "SA"}
ENDS = frozenset(".!?;¿¡")


def prepared(text, scores, seeds, *, extend=True):
    offsets = words(text)
    expected = ["O"] + [p + "-" + k for k in KINDS for p in ("B", "I")]
    if LABELS != expected or len(offsets) != len(scores):
        raise Reject("model")
    # labels checks the dimensions, numeric types, finiteness and sequence bound.
    greedy = labels(scores, None)
    # Deliberately tighter than the greedy decoder. This keeps the forbidden
    # transition penalty below the least possible legal path score.
    if any(abs(x) > 1000 for row in scores for x in row):
        raise Reject("model")
    fixed = [s for s in seeds if s.kind not in DESCRIPTIONS]
    # Normalize only apostrophes. NFC or case folding could shift offsets.
    terms = [m.span() for m in PROTECTED.finditer(text.replace("’", "'"))]
    adjusted = []
    for i, ((start, end), original) in enumerate(zip(offsets, scores, strict=True)):
        row = list(original)
        token = text[start:end]
        previous = offsets[i - 1] if i else (0, 0)
        before = text[slice(*previous)]
        # Never bridge a deterministic fact's endpoints with a different kind.
        borders = {
            s.kind for s in fixed if (previous[0] < s.start <= start or previous[1] <= s.end < end)
        }
        sensitive = any(a < end and b > start for a, b in terms)
        # A decimal separator or the dot inside an initialism is not a stop.
        boundary = (
            token in ENDS
            and (token != "." or end == len(text) or text[end].isspace())
            or before in ENDS
            and (before != "." or previous[1] < start)
        )
        for j, kind in enumerate(KINDS):
            inside = 2 * j + 2
            if extend and kind in DESCRIPTIONS:
                row[inside] += CONFIG["description_bonus"]
            if (
                borders - {kind}
                or kind not in DIRECT
                and (
                    kind in DESCRIPTIONS
                    and boundary
                    or (sensitive and not (kind == "DATE" and clean(token) == "may"))
                )
            ):
                # At most 256 scores with magnitude <=1002. A path paying
                # this penalty cannot win against the all-outside path.
                row[inside] = -1e6
        adjusted.append(row)
    return greedy, adjusted


def proper(surface):
    return (
        len(surface) >= 4
        and surface.istitle()
        and surface.isalpha()
        and clean(surface) not in PREFIXES
        and not protected(surface, "PERSON")
    )


def anchors(view, scores, groups, seeds):
    """Full mention support only. Competing names or roles disable a short form."""
    owners, evidence = defaultdict(set), defaultdict(list)
    for i, (turn, emissions, spans, fixed) in enumerate(
        zip(view.turns, scores, groups, seeds, strict=True)
    ):
        text = turn.text
        offsets = words(text)
        for span in set(spans) | set(fixed):
            form = span.source(text)
            # Every role and every distinctive token can veto an ambiguous
            # short form. Only simple, aligned forms can promote one.
            parts = [form[a:b] for a, b in words(form)]
            for part in parts:
                if proper(part):
                    if len(parts) > 1:
                        owners[part].add((span.kind, form))
                    evidence[part].append((i, span.kind, False))
            if span.kind not in NAMES or grammatical_use(text, span, view.language):
                continue
            try:
                if refine(text, span) != span:
                    continue
            except Reject:
                continue
            pieces = form.split()
            if not pieces or not proper(pieces[0]):
                continue
            if len(pieces) == 1:
                variants = pieces
            elif span.kind == "PERSON" and all(p.istitle() and p.isalpha() for p in pieces):
                variants = [p for p in pieces if proper(p)]
            elif span.kind == "ORG" and len(pieces) == 2 and pieces[-1] in SUFFIXES:
                variants = pieces[:1]
            else:
                continue
            indices = [n for n, (a, b) in enumerate(offsets) if a >= span.start and b <= span.end]
            if (
                not indices
                or offsets[indices[0]][0] != span.start
                or offsets[indices[-1]][1] != span.end
            ):
                continue
            for n, idx in enumerate(indices):
                label = LABELS.index(("B-" if n == 0 else "I-") + span.kind)
                row = emissions[idx]
                if row[label] - max(row[:label] + row[label + 1 :]) < CONFIG["min_anchor_margin"]:
                    break
            else:
                for alias in variants:
                    evidence[alias].append((i, span.kind, True))
    result = {}
    for alias, hits in evidence.items():
        roles = {kind for _, kind, _ in hits}
        turns = {i for i, _, strong in hits if strong}
        if len(owners[alias]) <= 1 and len(roles) == 1 and turns:
            result[alias] = (next(iter(roles)), turns)
    return result


def support(text, index, rows, known, seeds, provisional=()):
    """Adjust only an isolated proper word with local evidence for that role."""
    offsets = words(text)
    for j, (a, b) in enumerate(offsets):
        alias = text[a:b]
        if alias not in known:
            continue
        kind, elsewhere = known[alias]
        if not elsewhere - {index} or any(
            s.start < b and s.end > a for s in (*seeds, *provisional)
        ):
            continue
        neighbors = (text[slice(*offsets[n])] for n in (j - 1, j + 1) if 0 <= n < len(offsets))
        if any(c.isupper() for word in neighbors for c in word):
            # Don't split a longer proper name.
            continue
        joins = "-'’‐‑"
        if (
            a >= 2
            and text[a - 1] in joins
            and text[a - 2].isalpha()
            or b + 1 < len(text)
            and text[b] in joins
            and text[b + 1].isalpha()
        ):
            # A substring of a compound or possessive is not an isolated alias.
            continue
        row = rows[j]
        label = LABELS.index("B-" + kind)
        if (
            row[label] <= max(row[1:label] + row[label + 1 :])
            or not 0 < row[0] - row[label] < CONFIG["mention_bonus"]
        ):
            continue
        prior = text[:a].rstrip(" \t'\"‘’“”«»([{")
        if not prior or prior[-1] in ENDS:
            continue
        row[label] += CONFIG["mention_bonus"]
        # The evidence supports exactly one word, never an adjacent phrase.
        if j + 1 < len(rows):
            rows[j + 1][label + 1] = -1e6


def _context(view, scores, seeds, edits, provisional):
    # Support mutates its score table, so never share it across variants.
    linked = anchors(view, scores, provisional, seeds)
    result = []
    for i, turn in enumerate(view.turns):
        support(turn.text, i, edits[i], linked, seeds[i], provisional[i])
        result.append(decode_labels(turn.text, labels(edits[i], 0.0)))
    return result


def strategies(view, model, check, *, ablate=False):
    """Score one complete screened view. Do not evaluate any withheld view as a batch."""
    import torch

    screen_view(view)
    if model.training:
        raise Reject("model")
    scores, seeds, greedy, edits, provisional = [], [], [], [], []
    legal, masked, bounded = [], [], []
    variants = {"greedy": greedy, "contextual": provisional}
    if ablate:
        variants.update(
            legal=legal,
            bounded=bounded,
            extended=provisional,
            bounded_context=bounded,
        )
    for turn in view.turns:
        check()
        text = turn.text
        try:
            fixed = deterministic(text, view.language)
            with torch.inference_mode():
                emissions = model([text])[0].tolist()
        except Reject as exc:
            # Replay the first failing detector call in turn order. Earlier
            # policy errors take precedence. No later turns need scoring.
            if str(exc) not in {"age", "alignment", "ambiguous", "amount", "date", "size"}:
                raise
            failure = Reject(str(exc))
            tail = [failure] * (len(view.turns) - len(greedy))
            return {key: groups + tail for key, groups in variants.items()}
        ids, rows = prepared(text, emissions, fixed)
        scores.append(emissions)
        seeds.append(fixed)
        greedy.append(decode_labels(text, ids))
        edits.append(rows)
        provisional.append(decode_labels(text, labels(rows, 0.0)))
        if ablate:
            legal.append(decode_labels(text, labels(emissions, 0.0)))
            _, guarded = prepared(text, emissions, fixed, extend=False)
            masked.append(guarded)
            bounded.append(decode_labels(text, labels(guarded, 0.0)))
    if ablate:
        variants["bounded_context"] = _context(view, scores, seeds, masked, bounded)
    variants["contextual"] = _context(view, scores, seeds, edits, provisional)
    check()
    return variants


class Reader:
    def __init__(self, view, groups):
        self.items = iter(zip(view.turns, groups, strict=True))

    def detect(self, text):
        turn, spans = next(self.items)
        if turn.text != text:
            raise ValueError("wrong view")
        if isinstance(spans, Reject):
            raise Reject(str(spans))
        return list(spans)
