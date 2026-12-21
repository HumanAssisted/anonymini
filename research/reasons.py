"""Factorial development experiment on disclosure cues. No model inputs beyond text."""

import random
from collections import Counter, defaultdict

from anonymini.schema import LANGUAGES, clean

from . import privacy
from .corpus import SEED, annotations, digest

ARMS = ("replay", "replay_reason", "pairs", "pairs_reason")
AUXILIARY_WEIGHT = 0.2
SLOTS = 2


def project(row):
    """Approximate reason codes for legacy controls without reading test outcomes.

    Use literal repeated object mentions only. This does not infer alias links.
    """
    from anonymini.pipeline import DESCRIPTIONS, place_key

    spans = annotations(row)
    risks = {s.kind for s in spans} & (DESCRIPTIONS | {"ETHNICITY", "AGE", "ORG", "ADDRESS"})
    places = {place_key(clean(s.source(row["text"]))) for s in spans if s.kind == "PLACE"}
    seen = set()
    result = []
    for s in spans:
        value = clean(s.source(row["text"]))
        if s.kind == "DETAIL" and value in seen:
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
        if s.kind == "DETAIL":
            seen.add(value)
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
    return len(row["labels"]), len(row["spans"]), sum(bool(y) for y in row["labels"])


def schedule(base, extra, arm, *, seed=SEED):
    """Reserve controls first, then form identical replay positions in all variants.

    Exact matches on language and positive/negative status. Greedily prefer a
    similar number of words, spans and entity words. Disclose remaining differences.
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

    def reserve(item):
        available = groups[key(item)]
        if not available:
            raise ValueError("insufficient controls")
        n, s, k = profile(item)

        def discrepancy(t):
            return abs(n - t[0]) + 2 * abs(s - t[1]) + abs(k - t[2])

        bucket = min(available, key=discrepancy)
        r = available[bucket].pop()
        if not available[bucket]:
            del available[bucket]
        return r

    controls = [(reserve(a), reserve(b)) for a, b in pairs]
    used = {r["id"] for pair in controls for r in pair}
    replay = {
        lang: [r for r in pool if r["language"] == lang and r["id"] not in used]
        for lang in LANGUAGES
    }
    if any(len(rows) < 2 * len(pairs) for rows in replay.values()):
        raise ValueError("insufficient replay")
    chosen = pairs if arm.startswith("pairs") else controls
    batches = []
    for pair in chosen:
        batch = [*pair, *(replay[lang].pop() for lang in LANGUAGES for _ in range(2))]
        batches.append(batch)
    order = [[r["id"] for r in batch] for batch in batches]
    weights = {i: 1.0 for b in order for i in b}

    def totals(swap):
        return {
            name: sum(vals)
            for name, vals in zip(
                ("words", "spans", "tagged_words"),
                zip(*(profile(r) for pair in swap for r in pair), strict=True),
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
        "pairs": totals(pairs),
        "controls": totals(controls),
        "replay_sha256": digest([b[SLOTS:] for b in order]),
        "order_sha256": digest(order),
    }
    return batches, weights, design


def inputs(base, validation, arm, check):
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
    authored = [align(row, authored=True) for row in extra]
    batches, weights, design = schedule(base, authored, arm)
    if design["batch_size"] != BATCH or len(weights) != 11520 or len(batches) != 1440:
        raise ValueError("inconsistent training schedule")
    if arm.startswith("replay"):
        for b in batches:
            b[:SLOTS] = [align(r, authored=False) for r in b[:SLOTS]]
    labels = [[r["why"] for r in b[:SLOTS]] for b in batches]
    design.update(reasons_sha256=digest(labels), train_pairs_sha256=digest(extra))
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

    def parameters(self):
        return {"reason." + k: p for k, p in self.head.named_parameters()}

    def forward(self, model, texts, batch, ordinary, loss):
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
        labels = [r["why"] for r in batch[:SLOTS]]
        if len(labels) != SLOTS or any(
            len(r["labels"]) != len(y) for r, y in zip(batch[:SLOTS], labels, strict=True)
        ):
            raise ValueError("missing reason targets")
        # Slice both rows and padding. In particular the longest row may be a replay.
        hidden = values[0][:SLOTS, : max(map(len, labels))]
        aux = loss(self.head(hidden), labels, [1.0] * SLOTS, ordinary, by_row=True)
        return logits, AUXILIARY_WEIGHT * aux
