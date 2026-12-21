"""Audit fictional contrasts against the previous public synthetic evaluations.

Only aggregate counts and a digest enter the schedule. No evaluation turn,
model output, target, reference, or probe enters the training batches.
"""

import re
from pathlib import Path

from anonymini.schema import clean
from research.corpus import digest

ROOT = Path(__file__).resolve().parent
FIXTURES = (
    "blind",
    "cases",
    "challenge",
    "confirmation",
    "dialogue-pairs",
    "frontier-v1",
    "generalization",
    "narratives",
    "objects",
    "ownership",
    "replication",
    "transfer",
    "utility",
)


def words(text):
    return tuple(re.findall(r"[^\W_]+", clean(text)))


def grams(texts, n):
    return {
        tokens[i : i + n]
        for text in texts
        for tokens in (words(text),)
        for i in range(len(tokens) - n + 1)
    }


def screen(rows, reserved, clues, vocabulary):
    """Reject probes and copied contexts, retaining generic noun phrases."""
    texts = [r["text"] for r in rows]
    lexical = {
        words(r["text"][r["focus"]["start"] : r["focus"]["end"]])
        for r in rows
        if r["topic"] in {"name", "collection", "origin"}
    }
    if any(len(label) != 1 or label[0] in vocabulary for label in lexical):
        raise ValueError("reused contrast keyword")
    content = "\n".join(" " + " ".join(words(t)) + " " for t in texts)
    if any(" " + " ".join(words(clue)) + " " in content for clue in clues if words(clue)):
        raise ValueError("reused contrast clue")
    if grams(texts, 5) & grams(reserved, 5) or set(map(clean, texts)) & set(map(clean, reserved)):
        raise ValueError("reused contrast wording")
    return {
        "four_word_fragments_shared": len(grams(texts, 4) & grams(reserved, 4)),
        "distinct_keywords": len(lexical),
    }


def evidence(splits):
    from research.dialogues import reviewed

    from . import attribution, frontier, objects, ownership

    held = [t["text"] for data in reviewed().values() for row in data for t in row["turns"]]
    clues = {c for _, p in attribution.examples(validation_only=True) for c in p.clues}
    for _, _, pair in ownership.cases():
        held.extend(t.text for t in pair[0].source.turns)
        clues.update(c for p in pair for c in p.clues)
    for row, anchors in objects.cases():
        held.extend(row["turns"])
        clues.update(row["initial_probes"])
        for t, spans in zip(row["turns"], anchors, strict=True):
            clues.update(s.source(t) for s in spans)
    fixtures = {name: (ROOT / (name + ".jsonl")).read_text(encoding="utf-8") for name in FIXTURES}
    terms = set(words(" ".join([*fixtures.values(), *held])))
    # The original comparison was disclosed before these examples were
    # written. It remains development material. Report its overlap separately.
    retired = [t for c in frontier.cases() for t in c.turns]
    return {
        "evidence_sha256": digest([fixtures, sorted(held), sorted(clues)]),
        "probes": len(clues),
        **{
            k: {
                **screen(rows, held, clues, terms),
                "retired_shared_five_word_fragments": len(
                    grams((r["text"] for r in rows), 5) & grams(retired, 5)
                ),
            }
            for k, rows in splits.items()
        },
    }
