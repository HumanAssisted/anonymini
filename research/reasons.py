"""Factorial development experiment on disclosure cues. No model inputs beyond text."""

import random
import re
from collections import Counter, defaultdict
from functools import lru_cache

from anonymini.schema import LANGUAGES, clean

from . import privacy
from .corpus import SEED, annotations, digest

ARMS = ("replay", "replay_reason", "pairs", "pairs_reason")
AUXILIARY_WEIGHT = 0.2
WARMUP = 48
SLOTS = 2


def project(row):
    """Approximate reason codes for legacy controls without reading test outcomes.

    For legacy DETAIL annotations, use the reviewed renderer to recover
    links such as a marked suitcase followed by 'the bag'.
    """
    from anonymini.pipeline import DESCRIPTIONS, genitive_place, place_key

    spans = annotations(row)
    risks = {s.kind for s in spans} & (DESCRIPTIONS | {"ETHNICITY", "AGE", "ORG", "ADDRESS"})
    places = {
        place_key(genitive_place(value, row["language"]) or value)
        for s in spans
        if s.kind == "PLACE"
        for value in (clean(s.source(row["text"])),)
    }
    repeated = set()
    if sum(s.kind == "DETAIL" for s in spans) > 1:
        from .review import render_with_replacements

        _, labels = render_with_replacements(row)
        seen = set()
        for s, label in zip(spans, labels, strict=True):
            if s.kind != "DETAIL":
                continue
            ref = re.search(r"\[[A-Z_]+_[1-9][0-9]*\]", label)
            if not ref:
                raise ValueError("missing object identity")
            if ref[0] in seen:
                repeated.add(s)
            seen.add(ref[0])
    result = []
    for s in spans:
        if s in repeated:
            reason = "REPEATED_CLUE"
        elif (s.kind == "PLACE" and (risks or len(places) > 1)) or (
            s.kind == "AGE" and len(risks) > 1
        ):
            reason = "COMBINATION_CLUE"
        elif s.kind in {"PERSON", "CONTACT", "ID", "ADDRESS", "ACCOUNT"}:
            reason = "DIRECT_LOOKUP"
        elif s.kind in {"ETHNICITY", "AGE", "MONEY", "DURATION", "DATE"}:
            reason = "PERSONAL_TRAIT"
        elif s.kind in DESCRIPTIONS | {"PLACE", "ORG"}:
            reason = "DISTINCTIVE_CLUE"
        else:
            raise ValueError("unmapped kind")
        result.append(reason)
    return result


def align(row, *, authored):
    """Validate the span boundaries and expand each reviewed reason to all its words."""
    from anonymini.model import decode_labels, encode_labels, words

    text = row["text"]
    spans = annotations(row)
    labels = encode_labels(text, spans)
    if ("labels" in row and row["labels"] != labels) or decode_labels(text, labels) != spans:
        raise ValueError("invalid word alignment")
    reasons = row["reasons"] if authored else project(row)
    tagged = list(zip(spans, reasons, strict=True))
    if any(r not in privacy.REASONS[1:] for _, r in tagged):
        raise ValueError("invalid span reason")
    why = [
        next((privacy.REASONS.index(r) for s, r in tagged if s.start <= a < s.end), 0)
        for a, _ in words(text)
    ]
    if any(bool(y) != bool(z) for y, z in zip(labels, why, strict=True)):
        raise ValueError("reason alignment")
    return dict(row, labels=labels, why=why)


def profile(row):
    kinds = tuple(sorted(s["kind"] for s in row["spans"]))
    return len(row["labels"]), len(row["spans"]), sum(bool(y) for y in row["labels"]), kinds


def schedule(base, extra, arm, *, seed=SEED):
    """Reserve controls first, then form identical replay positions in all variants.

    Match language and presence of spans. Reserve every available exact
    multiset of kinds before using the closest alternative. Within each
    category, minimize differences in total and tagged word counts.
    """
    if arm not in ARMS or not extra or len(extra) % SLOTS:
        raise ValueError("invalid contrast schedule")
    if len({r["id"] for r in [*base, *extra]}) != len(base) + len(extra):
        raise ValueError("repeated id")
    rng = random.Random(seed)
    pool = list(base)
    rng.shuffle(pool)
    groups = defaultdict(lambda: defaultdict(list))

    def key(row):
        return row["language"], bool(row["spans"])

    for r in pool:
        groups[key(r)][profile(r)].append(r)
    pairs = list(zip(extra[::2], extra[1::2], strict=True))
    for a, b in pairs:
        privacy.require_pair(a, b)
        if a["split"] != "train":
            raise ValueError("non-training contrast")
    if Counter(a["language"] for a, b in pairs) != dict.fromkeys(
        LANGUAGES, len(pairs) // len(LANGUAGES)
    ):
        raise ValueError("uneven contrast languages")
    rng.shuffle(pairs)

    flat = [item for pair in pairs for item in pair]
    supply = Counter((key(row), profile(row)[3]) for row in pool)
    demand = Counter((key(row), profile(row)[3]) for row in flat)
    maximum = sum((supply & demand).values())

    @lru_cache(maxsize=8192)
    def distance(a, b):
        first, second = Counter(a), Counter(b)
        return (first - second).total() + (second - first).total()

    def reserve(item, exact):
        available = groups[key(item)]
        if not available:
            raise ValueError("insufficient controls")
        n, s, k, kinds = profile(item)

        def discrepancy(t):
            return distance(kinds, t[3]), abs(t[1] - s), abs(n - t[0]) + abs(k - t[2])

        options = (t for t in available if not exact or t[3] == kinds)
        bucket = min(options, key=discrepancy, default=None)
        if bucket is None:
            return None
        r = available[bucket].pop()
        if not available[bucket]:
            del available[bucket]
        return r

    # Work in rarity order, then restore the paired position for training.
    # Reserve exact matches first so unmatched profiles cannot consume
    # the only example of an otherwise matchable category.
    priority = sorted(
        range(len(flat)),
        key=lambda i: (supply[key(flat[i]), profile(flat[i])[3]], -len(flat[i]["spans"])),
    )
    matched = {i: reserve(flat[i], True) for i in priority}
    if sum(x is not None for x in matched.values()) != maximum:
        raise ValueError("incomplete control matching")
    for i in priority:
        if matched[i] is None:
            matched[i] = reserve(flat[i], False)
    controls = [(matched[i], matched[i + 1]) for i in range(0, len(flat), SLOTS)]
    used = {r["id"] for pair in controls for r in pair}
    replay = {
        lang: [r for r in pool if r["language"] == lang and r["id"] not in used]
        for lang in LANGUAGES
    }
    if any(len(rows) < 2 * len(pairs) for rows in replay.values()):
        raise ValueError("insufficient replay")
    chosen = pairs if arm.startswith("pairs") else controls
    # Keep the random replay sample and update order fixed. Pair comparable
    # lengths across all four arms to reduce padding on the CPU.
    indices = sorted(
        range(len(pairs)), key=lambda i: max(len(r["labels"]) for r in (*pairs[i], *controls[i]))
    )
    batches = [list(pair) for pair in chosen]
    for lang in LANGUAGES:
        selected = replay[lang][-2 * len(pairs) :]
        selected.sort(key=lambda r: len(r["labels"]), reverse=True)
        for idx in indices:
            batches[idx].extend([selected.pop(), selected.pop()])
    order = [[r["id"] for r in batch] for batch in batches]
    weights = {i: 1.0 for b in order for i in b}

    def totals(swap):
        return {
            name: sum(vals)
            for name, vals in zip(
                ("words", "spans", "tagged_words"),
                zip(*(profile(r)[:3] for pair in swap for r in pair), strict=True),
                strict=True,
            )
        }

    design = {
        "arm": arm,
        "updates": len(batches),
        "batch_size": len(batches[0]),
        "swap_per_batch": SLOTS,
        "new_paragraphs": len(extra) if chosen is pairs else 0,
        "auxiliary_weight": AUXILIARY_WEIGHT if arm.endswith("_reason") else 0.0,
        "matching": ["language", "any_span"],
        "available_exact_kind_matches": maximum,
        "padded_words": sum(len(b) * max(len(r["labels"]) for r in b) for b in batches),
        "matched_kinds": sum(
            profile(a)[3] == profile(b)[3]
            for x, y in zip(pairs, controls, strict=True)
            for a, b in zip(x, y, strict=True)
        ),
        "warmup_batches": min(WARMUP, len(batches) // 10) if arm.endswith("_reason") else 0,
        "pairs": totals(pairs),
        "controls": totals(controls),
        "replay_sha256": digest([b[SLOTS:] for b in order]),
        "order_sha256": digest(order),
    }
    return batches, weights, design


def paragraph_targets(labels):
    """A clean paragraph has no positive disclosure reason."""
    return [not any(labels), *(k in labels for k in range(1, len(privacy.REASONS)))]


def supervision(rows):
    """Record exact counts of both classifiers' targets in a schedule slice."""
    kinds, words, paragraphs = Counter(), Counter(), Counter()
    count = 0
    for row in rows:
        count += 1
        y = row["why"]
        kinds.update(s["kind"] for s in row["spans"])
        words.update(privacy.REASONS[n] for n in y)
        paragraphs.update(
            name for name, hit in zip(privacy.REASONS, paragraph_targets(y), strict=True) if hit
        )
    return {
        "rows": count,
        "spans_by_kind": dict(kinds),
        "reason_words": {key: words[key] for key in privacy.REASONS},
        "reason_paragraphs": {key: paragraphs[key] for key in privacy.REASONS},
    }


def inputs(base, validation, arm, check):
    from evaluation.overlap import evidence

    from .train import BATCH

    split = privacy.reviewed()
    extra = split["train"]
    if (
        len(base) != 12906
        or len(validation) != 207
        or len(extra) != 2880
        or len(split["validation"]) != 240
    ):
        raise ValueError("incomplete context edition")
    privacy.separate(extra, split["validation"], base=base, original_validation=validation)
    check()
    audit = evidence(split)
    check()
    authored = [align(row, authored=True) for row in extra]
    batches, weights, design = schedule(base, authored, arm)
    if design["batch_size"] != BATCH or len(weights) != 11520 or len(batches) != 1440:
        raise ValueError("inconsistent training schedule")
    # All eight paragraphs get the auxiliary label, including shared replay.
    # Construct them in all four arms so the only changes are data and loss.
    for i, batch in enumerate(batches):
        if i % 128 == 0:
            check()
        start = SLOTS if arm.startswith("pairs") else 0
        batch[start:] = [align(r, authored=False) for r in batch[start:]]
    all_rows = supervision(r for b in batches for r in b)
    if not all(all_rows["reason_words"].values()) or not all(
        all_rows["reason_paragraphs"].values()
    ):
        raise ValueError("missing reason class")
    labels = [[r["why"] for r in b] for b in batches]
    design.update(
        reasons_sha256=digest(labels),
        train_pairs_sha256=digest(extra),
        overlap=audit,
        swap=supervision(r for b in batches for r in b[:SLOTS]),
        replay=supervision(r for b in batches for r in b[SLOTS:]),
        **all_rows,
    )
    check()
    return batches, weights, validation, design


class ReasonLoss:
    """Temporary classifier on the same bidirectional representation as the BIO head.

    The auxiliary parameters live outside the model. They enter optimizer snapshots
    for exact recovery, but are never saved in the inference adapter.
    """

    def __init__(self, seed):
        import torch

        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.head = torch.nn.Linear(192, len(privacy.REASONS))
            self.paragraph = torch.nn.Linear(192, len(privacy.REASONS))

    def parameters(self):
        return {
            "reason." + level + "." + k: p
            for level, module in (("word", self.head), ("paragraph", self.paragraph))
            for k, p in module.named_parameters()
        }

    def forward(self, model, texts, batch, ordinary, loss, *, warmup=False):
        import torch

        values = []

        def capture(_module, args):
            values.append(args[0])

        handle = model.head.register_forward_pre_hook(capture)
        try:
            logits = model(texts)
        finally:
            handle.remove()
        if len(values) != 1 or values[0].shape != (*logits.shape[:2], self.head.in_features):
            raise ValueError("unexpected shared representation")
        labels = [r["why"] for r in batch]
        if not labels or any(
            len(r["labels"]) != len(y) or not y for r, y in zip(batch, labels, strict=True)
        ):
            raise ValueError("missing reason targets")
        hidden = values[0].detach() if warmup else values[0]
        token_loss = loss(self.head(hidden), labels, [1.0] * len(labels), ordinary, by_row=True)
        # Predict the set of disclosure reasons for each *whole* paragraph.
        # A row with no private information is the only positive KEEP example
        # here. Pool all real words so context away from an edit gets a signal.
        pooled = torch.stack([h[: len(y)].mean(dim=0) for h, y in zip(hidden, labels, strict=True)])
        output = self.paragraph(pooled)
        target = output.new_tensor([paragraph_targets(y) for y in labels])
        context_loss = torch.nn.functional.binary_cross_entropy_with_logits(output, target)
        return logits, (token_loss + context_loss) * 0.5
