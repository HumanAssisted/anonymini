"""Replace two replay slots in matched batches with a two-value role reversal.

No cue labels, entity type, reason or offsets are passed to the transformer.
They describe targets and optional training-only losses. The binding pilots
share order, labels and initial weights. The dispute pilot changes only the
contents of the same two positions in each selected batch. Rate and focus supervision
are separate pilots. The latter keeps the original token discount in the
main loss and gives each marked value equal weight in the auxiliary loss.
"""

import math
import random
from collections import Counter, defaultdict

from anonymini.schema import LANGUAGES, clean

from . import bindings, disputes, edge, privacy, roles
from . import role_training as control
from .corpus import SEED, digest

ARMS = ("bindings_token", "bindings_context", "bindings_rate", "bindings_focus")
DISPUTE_ARMS = ("disputes_token",)
ALL_ARMS = (*ARMS, *DISPUTE_ARMS)
# Separate pilots. One changes the adapter learning rate and warms up
# both parameter groups. The other keeps the original optimizer intact.
PEAK_RATE = 1.5e-4
WARMUP_DENOMINATOR = 20
WARMUP_FRACTION = 1 / WARMUP_DENOMINATOR
FOCUS_WEIGHT = 0.10
PER_LANGUAGE = 384


def objective(arm):
    if arm not in ALL_ARMS:
        raise ValueError("unknown binding objective")
    pilot = {}
    if arm == "bindings_rate":
        pilot = {"adapter_lr": PEAK_RATE, "warmup_fraction": WARMUP_FRACTION}
    if arm == "bindings_focus":
        pilot = {"focus_weight": FOCUS_WEIGHT, "focus_reduction": "mean_per_value_all_tags"}
    return {
        **pilot,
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


def dispute_pairs(rows):
    # Use BIO labels only. A dispute pair can contain a new value or a
    # correction where *both* versions name people and require protection.
    for pair in disputes.siblings(rows):
        yield [control.tag(r) for r in pair]


def schedule(base, contrasts, items, earlier, added, *, seed=SEED, natural=False):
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
    pair_source = dispute_pairs if natural else pairs
    for pair in pair_source(added):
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
        {x[3] for x in replaced} != {r["id"] for r in added}
        or len(rows) != 11520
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
            ("disputes" if natural else "bindings"): len(added),
            ("dispute_pairs" if natural else "binding_pairs"): len(replaced) // 2,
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
    natural = arm in DISPUTE_ARMS
    extra = {}
    if natural:
        from evaluation import dispute_overlap

        current = disputes.reviewed()
        check()
        extra["dispute_overlap"] = dispute_overlap.audit(current, previous, contrasts, added)
        extra["dispute_edition"] = disputes.lineage()
        check()
        added = current
    batches, weights, design = schedule(
        base, contrasts["train"], items, prior["train"], added["train"], natural=natural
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
        **extra,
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


def rate_schedule(optimizer, steps):
    """Linear warmup to the specified rates then cosine decay to zero.

    Index zero sets the first update. The final scheduler step after the
    final update reaches zero. A pressure checkpoint saves this index and
    the two current rates. The plan fixes the callable and its parameters.
    """
    from torch.optim.lr_scheduler import LambdaLR

    if type(steps) is not int or steps <= WARMUP_DENOMINATOR:
        raise ValueError("warmup schedule")
    ramp = (steps + WARMUP_DENOMINATOR - 1) // WARMUP_DENOMINATOR

    def multiplier(index):
        if index >= steps:
            return 0.0
        if index < ramp:
            return (index + 1) / ramp
        angle = math.pi * (index + 1 - ramp) / (steps + 1 - ramp)
        return 0.5 * (1 + math.cos(angle))

    schedule = LambdaLR(optimizer, multiplier)
    # recovery.restore checks the full training horizon as well as last_epoch.
    schedule.T_max = steps
    return schedule


def focus_loss(logits, batch):
    """Full tag cross-entropy on the four values in a role reversal.

    Each value gets one vote, regardless of whether it should be retained,
    whether the other value also needs protection or how many words it spans.
    The ordinary-token discount is only applied to the original BIO loss.
    """
    import torch
    from torch.nn import functional as F

    from anonymini.model import LABELS

    if not batch or logits.ndim != 3 or logits.shape[0] != len(batch):
        raise ValueError("binding shape")
    selected = [(i, r) for i, r in enumerate(batch) if "focuses" in r]
    if not selected:
        return logits.new_zeros(())
    if len(selected) != 2 or len({r["pair"] for _, r in selected}) != 1:
        raise ValueError("binding pair")
    losses = []
    paired = {}
    for i, row in selected:
        ranges = row["binding_words"]
        focuses = row["focuses"]
        if len(ranges) != 2 or len(focuses) != 2:
            raise ValueError("binding focuses")
        prior = 0
        for j, ((start, stop), focus) in enumerate(zip(ranges, focuses, strict=True)):
            if not prior <= start < stop <= len(row["labels"]) <= logits.shape[1]:
                raise ValueError("binding word")
            prior = stop
            surface = bindings.value(row, focus)
            label = focus["kind"]
            if j in paired:
                text, role, width = paired[j]
                if surface != text or role == label or stop - start != width:
                    raise ValueError("binding value")
            paired[j] = (surface, label, stop - start)
            keys = row["labels"][start:stop]
            for offset, key in enumerate(keys):
                expected = "O" if label == "KEEP" else ("I-" if offset else "B-") + label
                if (
                    type(key) is not int
                    or not 0 <= key < min(logits.shape[2], len(LABELS))
                    or LABELS[key] != expected
                ):
                    raise ValueError("binding labels")
            target = torch.tensor(keys, device=logits.device, dtype=torch.long)
            losses.append(F.cross_entropy(logits[i, start:stop], target))
    return torch.stack(losses).mean()
