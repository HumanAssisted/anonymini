"""Replace two replay slots in matched batches with a two-value role reversal.

No cue labels, entity type, reason or offsets are passed to the transformer.
They describe targets and an optional training-only contrast. The token arm
and contrast arm have identical training order, labels and initial weights.
"""

import random
from collections import Counter, defaultdict

from anonymini.schema import LANGUAGES, clean

from . import bindings, edge, privacy, roles
from . import role_training as control
from .corpus import SEED, digest

ARMS = ("bindings_token", "bindings_context")
PER_LANGUAGE = 384


def objective(arm):
    if arm not in ARMS:
        raise ValueError("unknown binding objective")
    return {
        "normalization": "token",
        "context_weight": control.CONTEXT_WEIGHT if arm == "bindings_context" else 0.0,
        "context_reduction": "mean_both_reversed_focuses" if arm == "bindings_context" else None,
    }


def pairs(rows):
    """The two sentences share every word and identical values in the same order."""
    from anonymini.model import words

    for quartet in bindings.siblings(rows):
        grouped = defaultdict(list)
        for r in quartet:
            tagged = control.tag(r)
            offsets = list(words(r["text"]))
            starts = [a for a, _ in offsets]
            ends = [b for _, b in offsets]
            tagged["binding_words"] = [
                [starts.index(f["start"]), ends.index(f["end"]) + 1] for f in r["focuses"]
            ]
            grouped[r["pair"]].append(tagged)
        yield from grouped.values()


def schedule(base, contrasts, items, earlier, added, *, seed=SEED):
    if len(added) != 2304 or any(r.get("split") != "train" for r in added):
        raise ValueError("binding training split")
    batches, _, design = control.schedule(base, contrasts, items, earlier, seed=seed)
    base_ids = {r["id"] for r in base}
    # Select only replay rows, leaving every previous contrast at its original
    # position. The next language in the cycle always has two replay slots,
    # including on batches with a three-way contrast in the first language.
    eligible = defaultdict(list)
    pool = defaultdict(list)
    for i, b in enumerate(batches):
        lang = LANGUAGES[(LANGUAGES.index(b[0]["language"]) + 1) % len(LANGUAGES)]
        slots = [j for j, r in enumerate(b) if r["language"] == lang and r["id"] in base_ids]
        if len(slots) != 2:
            raise ValueError("binding replay slots")
        eligible[lang].append((i, slots))
    for pair in pairs(added):
        pool[pair[0]["language"]].append(pair)

    rng = random.Random(seed)
    replaced = []
    for lang in LANGUAGES:
        if len(pool[lang]) != PER_LANGUAGE or len(eligible[lang]) != 480:
            raise ValueError("binding balance")
        locations = rng.sample(eligible[lang], PER_LANGUAGE)
        locations.sort(key=lambda loc: max(len(batches[loc[0]][j]["labels"]) for j in loc[1]))
        choices = pool[lang]
        rng.shuffle(choices)
        choices.sort(key=lambda p: max(len(r["labels"]) for r in p))
        for (i, slots), group in zip(locations, choices, strict=True):
            rng.shuffle(group)
            for j, r in zip(slots, group, strict=True):
                replaced.append([i, j, batches[i][j]["id"], r["id"]])
                batches[i][j] = r

    rows = [r for b in batches for r in b]
    weights = {r["id"]: 1.0 for r in rows}
    replay = [[r["id"] for r in b if r["id"] in base_ids] for b in batches]
    if (
        len(rows) != 11520
        or len(weights) != len(rows)
        or len(replaced) != 2304
        or len({clean(r["text"]) for r in rows}) != len(rows)
        or len({i for i, *_ in replaced}) != 1152
        or any(len(b) != 8 for b in batches)
        or sum(map(len, replay)) != 6048
        or Counter(r["language"] for r in rows) != dict.fromkeys(LANGUAGES, 3840)
    ):
        raise ValueError("binding schedule")
    return (
        batches,
        weights,
        {
            **design,
            "control_sha256": digest(design),
            "replaced_sha256": digest(replaced),
            "bindings": len(added),
            "binding_pairs": len(replaced) // 2,
            "replay": sum(map(len, replay)),
            "replay_sha256": digest(replay),
            "order_sha256": digest([[r["id"] for r in b] for b in batches]),
            "labels_sha256": digest([[r["labels"], r.get("binding_words")] for r in rows]),
            "words": sum(len(r["labels"]) for r in rows),
            "padded_words": sum(8 * max(len(r["labels"]) for r in b) for b in batches),
            "spans": dict(Counter(s["kind"] for r in rows for s in r["spans"])),
        },
    )


def inputs(base, validation, arm, check):
    from evaluation import binding_overlap, role_overlap

    from .train import BATCH

    settings = objective(arm)
    items = edge.reviewed_rows()
    prior = privacy.reviewed()
    check()
    contrasts = roles.reviewed()
    check()
    added = bindings.reviewed()
    check()
    screen = role_overlap.complete(contrasts, base, validation, items, prior)
    check()
    previous = {
        "train": [*base, *items, *prior["train"]],
        "validation": [*validation, *prior["validation"]],
    }
    audit = binding_overlap.audit(added, previous, contrasts)
    check()
    batches, weights, design = schedule(
        base, contrasts["train"], items, prior["train"], added["train"]
    )
    if BATCH != design["batch_size"] or SEED != 1729:
        raise ValueError("unexpected schedule")
    design.update(
        arm=arm,
        objective=settings,
        overlap=screen,
        edition=roles.lineage(),
        binding_overlap=audit,
        binding_edition=bindings.lineage(),
    )
    check()
    return batches, weights, validation, design


def context_loss(logits, batch):
    """Condition on each value separately, then weight the two values equally."""
    indices = [i for i, r in enumerate(batch) if "focuses" in r]
    if logits.ndim != 3 or logits.shape[0] != len(batch) or not batch:
        raise ValueError("binding shape")
    if not indices:
        return logits.new_zeros(())
    if len(indices) != 2 or len({batch[i]["pair"] for i in indices}) != 1:
        raise ValueError("binding pair")
    scores = logits[indices]
    losses = []
    for slot in (0, 1):
        projected = []
        values = set()
        for i in indices:
            r = batch[i]
            start, stop = r["binding_words"][slot]
            focus = r["focuses"][slot]
            values.add(bindings.value(r, focus))
            projected.append(
                {
                    "role": focus["kind"],
                    "labels": r["labels"],
                    "group": r["pair"],
                    "focus_word": start,
                    "focus_stop": stop,
                }
            )
        if len(values) != 1:
            raise ValueError("binding value")
        losses.append(control.context_loss(scores, projected))
    return (losses[0] + losses[1]) / 2
