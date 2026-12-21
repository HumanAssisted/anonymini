"""Controlled continuation on context-dependent roles and balanced replay.

Every arm sees the same paragraphs, labels, batches and positions. In the
contrast arm only, ask which *context* supports each of the possible labels
for the identical surface. Inference still consumes one paragraph at a time.
"""

import random
from collections import Counter, defaultdict

from anonymini.schema import LANGUAGES, clean

from . import edge, privacy, roles
from .corpus import SEED, annotations, digest

ARMS = ("roles_row", "roles_token", "roles_context")
PRIOR_TOPICS = ("joint", "repeat", "item", "event", "origin", "job")
CONTEXT_WEIGHT = 0.08
BATCHES = 1440
REPLAY = 2784


def objective(arm):
    if arm not in ARMS:
        raise ValueError("unknown role objective")
    return {
        "normalization": "row" if arm == "roles_row" else "token",
        "context_weight": CONTEXT_WEIGHT if arm == "roles_context" else 0.0,
        "context_reduction": "mean_over_focus_words" if arm == "roles_context" else None,
    }


def prior_groups(rows, rng):
    """Two of the six lexical variants from every retained training frame."""
    families = defaultdict(list)
    for left, right in zip(rows[::2], rows[1::2], strict=True):
        privacy.require_pair(left, right)
        if left["split"] != "train":
            raise ValueError("role split")
        if left["topic"] in PRIOR_TOPICS:
            families[left["language"], left["topic"], left["family"]].append([left, right])
    if len(families) != 144 or any(len(v) != 6 for v in families.values()):
        raise ValueError("missing prior families")
    return [group for k in sorted(families) for group in rng.sample(families[k], 2)]


def tag(row):
    from anonymini.model import decode_labels, encode_labels, words

    text = row["text"]
    spans = annotations(row)
    labels = encode_labels(text, spans)
    if ("labels" in row and row["labels"] != labels) or decode_labels(text, labels) != spans:
        raise ValueError("invalid role alignment")
    r = dict(row, labels=labels)
    if "role" in row:
        offsets = list(words(text))
        first = [start for start, _ in offsets].index(row["focus"]["start"])
        stop = [end for _, end in offsets].index(row["focus"]["end"]) + 1
        if first >= stop:
            raise ValueError("invalid role focus")
        r.update(focus_word=first, focus_stop=stop)
    return r


def schedule(base, contrasts, items, earlier, *, seed=SEED):
    """Keep triplets intact. One replay slot in their language pays for the third role."""
    if len(base) != 12906 or len(items) != 192 or len(contrasts) != 2400 or len(earlier) != 2880:
        raise ValueError("incomplete training split")
    if any(r.get("split", "train") != "train" for r in [*base, *contrasts, *items, *earlier]):
        raise ValueError("role split")
    rng = random.Random(seed)
    groups = list(roles.siblings(contrasts))
    for a, b in zip(items[::2], items[1::2], strict=True):
        if not a["spans"] or b["spans"] or a["family"] != b["family"]:
            raise ValueError("broken item group")
        groups.append([a, b])
    groups.extend(prior_groups(earlier, rng))
    rng.shuffle(groups)
    if len(groups) != BATCHES or any(len({r["language"] for r in g}) != 1 for g in groups):
        raise ValueError("incomplete context groups")
    batches = [[tag(r) for r in group] for group in groups]
    indices = sorted(range(len(groups)), key=lambda i: max(len(r["labels"]) for r in batches[i]))
    replay = defaultdict(list)
    for r in base:
        replay[r["language"]].append(r)
    for lang in LANGUAGES:
        pool = rng.sample(replay[lang], REPLAY)
        pool.sort(key=lambda r: len(r["labels"]), reverse=True)
        for i in indices:
            slots = 1 if len(groups[i]) == 3 and groups[i][0]["language"] == lang else 2
            batches[i].extend(pool.pop() for _ in range(slots))
        if pool:
            raise ValueError("replay balance")
    rows = [r for b in batches for r in b]
    positions = [[r["id"] for r in batch] for batch in batches]
    weights = {r["id"]: 1.0 for r in rows}
    if (
        len(weights) != 11520
        or any(len(b) != 8 for b in batches)
        or len({clean(r["text"]) for r in rows}) != len(rows)
        or Counter(r["language"] for r in rows) != dict.fromkeys(LANGUAGES, 3840)
    ):
        raise ValueError("repeated or unbalanced continuation")
    replay_ids = [b[len(g) :] for b, g in zip(positions, groups, strict=True)]
    return (
        batches,
        weights,
        {
            "updates": len(groups),
            "batch_size": 8,
            "roles": len(contrasts),
            "objects": len(items),
            "previous_contrasts": 576,
            "replay": sum(map(len, replay_ids)),
            "order_sha256": digest(positions),
            "replay_sha256": digest(replay_ids),
            "labels_sha256": digest(
                [[r["labels"], r.get("focus_word"), r.get("focus_stop")] for r in rows]
            ),
            "role_batches": sum("role" in group[0] for group in groups),
            "words": sum(len(r["labels"]) for r in rows),
            "spans": dict(Counter(s["kind"] for r in rows for s in r["spans"])),
            "padded_words": sum(8 * max(len(r["labels"]) for r in b) for b in batches),
        },
    )


def inputs(base, validation, arm, check):
    from evaluation.role_overlap import complete

    from .train import BATCH

    settings = objective(arm)
    items = edge.reviewed_rows()
    prior = privacy.reviewed()
    check()
    split = roles.reviewed()
    check()
    screening = complete(split, base, validation, items, prior)
    check()
    batches, weights, design = schedule(base, split["train"], items, prior["train"])
    if BATCH != design["batch_size"] or SEED != 1729:
        raise ValueError("unexpected schedule")
    design.update(arm=arm, objective=settings, overlap=screening, edition=roles.lineage())
    check()
    return batches, weights, validation, design


def context_loss(logits, batch):
    """Contrast sibling contexts at every position of their common phrase.

    The B-ID tag must prefer the lookup sentence over the two other
    sentences containing the same capitalized word. For a written age
    compare I-AGE with O too. Average across words so that a hyphenated
    age carries the same total auxiliary weight as a one-word number.
    """
    import torch
    from torch.nn import functional as F

    if not batch or logits.ndim != 3 or logits.shape[0] != len(batch):
        raise ValueError("role batch")
    group = [(i, row) for i, row in enumerate(batch) if "role" in row]
    if not group:
        return logits.new_zeros(())
    counts = len(group)
    if counts not in (2, 3) or len({row["group"] for _, row in group}) != 1:
        raise ValueError("mixed role group")
    lengths = {r["focus_stop"] - r["focus_word"] for _, r in group}
    if len(lengths) != 1 or min(lengths) <= 0:
        raise ValueError("role word count")
    width = next(iter(lengths))
    scores = []
    keys = []
    for i, r in group:
        first, end = r["focus_word"], r["focus_stop"]
        if not 0 <= first < end <= len(r["labels"]) <= logits.shape[1]:
            raise ValueError("role word")
        keys.append(r["labels"][first:end])
        scores.append(logits[i, first:end])
    columns = list(zip(*keys, strict=True))
    if any(
        len(set(tags)) != counts or min(tags) < 0 or max(tags) >= logits.shape[2]
        for tags in columns
    ):
        raise ValueError("non-contrasting labels")
    # [word, sentence, tag] -> [word, target sentence, candidate sentence].
    log_probs = F.log_softmax(torch.stack(scores, dim=1), dim=2)
    indices = torch.tensor(columns, device=logits.device).unsqueeze(1).expand(width, counts, counts)
    matrix = log_probs.gather(2, indices).transpose(1, 2)
    correct = torch.arange(counts, device=matrix.device).repeat(width)
    return F.cross_entropy(matrix.reshape(-1, counts), correct)
