"""Audit fictional contrasts against the previous public synthetic evaluations.

Only aggregate counts and a digest enter the schedule. No evaluation turn,
model output, target, reference, or probe enters the training batches.
"""

import hashlib
import re
from pathlib import Path

from anonymini.schema import clean, strict_json
from research.corpus import annotations, digest, paragraphs
from research.privacy import plain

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


# One manifest covers all thirteen byte streams, including suites with no
# individual pin. Verify those same bytes before parsing them. The generated
# stress cases have a separate canonical record digest.
MANIFEST = "0e178353f00c726e4de74c98e32c6b0ecac7ce97901b6dc24012a0583513027d"
STRESS = "0c4e54b6ba99230d5c413d883a5a27dae7e5adc5c536c894a208ce7248086fb2"

# Some older evaluations treat even ordinary nouns, colors, role names,
# cities and initials as literal probes. Report those single-term overlaps
# separately. Never exempt a full phrase, a private focus keyword or a
# follow-up clue in the object, ownership or coreference references.
COMMON_PUBLIC_WORDS = frozenset(
    "a stockholm madrid valencia cash tarifa antika conservator konservator turquesa "
    "koppar cedar orange violeta rueda bronce green".split()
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
    rows = list(rows)
    reserved = list(reserved)
    clues = list(clues)
    vocabulary = {plain(w) for w in vocabulary}
    texts = [r["text"] for r in rows]
    lexical = {
        words(r["text"][r["focus"]["start"] : r["focus"]["end"]])
        for r in rows
        if r.get("topic") in {"name", "collection", "origin"}
    }
    if any(len(label) != 1 or plain(label[0]) in vocabulary for label in lexical):
        raise ValueError("reused contrast keyword")
    content = "\n".join(" " + " ".join(words(t)) + " " for t in texts)
    if any(" " + " ".join(words(clue)) + " " in content for clue in clues if words(clue)):
        raise ValueError("reused contrast clue")
    if grams(texts, 5) & grams(reserved, 5) or set(map(words, texts)) & set(map(words, reserved)):
        raise ValueError("reused contrast wording")
    return {
        "four_word_fragments_shared": len(grams(texts, 4) & grams(reserved, 4)),
        "distinct_keywords": len(lexical),
    }


def fixtures():
    files = {name: (ROOT / (name + ".jsonl")).read_bytes() for name in FIXTURES}
    if digest({k: hashlib.sha256(data).hexdigest() for k, data in files.items()}) != MANIFEST:
        raise ValueError("unrecognized evaluation fixtures")
    return {name: data.decode("utf-8") for name, data in files.items()}


def evidence(splits):
    from research.dialogues import reviewed

    from . import attribution, frontier, objects, ownership, stress

    files = fixtures()
    splits = {k: list(rows) for k, rows in splits.items()}
    if not splits or any(not rows for rows in splits.values()):
        raise ValueError("empty contrast split")
    generated = list(stress.cases())
    if digest(generated) != STRESS:
        raise ValueError("unrecognized stress cases")
    held = [t["text"] for data in reviewed().values() for row in data for t in row["turns"]]
    clues = {c for _, p in attribution.examples(validation_only=True) for c in p.clues}
    for row in paragraphs("validation"):
        held.append(row["text"])
        clues.update(s.source(row["text"]) for s in annotations(row))
    for _, _, pair in ownership.cases():
        held.extend(t.text for t in pair[0].source.turns)
        clues.update(c for p in pair for c in p.clues)
    for row, anchors in objects.cases():
        held.extend(row["turns"])
        clues.update(row["probes"])
        for t, spans in zip(row["turns"], anchors, strict=True):
            clues.update(s.source(t) for s in spans)
    public = set()
    for name, source in files.items():
        if name in {"ownership", "objects", "frontier-v1"}:
            continue
        for line in source.splitlines():
            row = strict_json(line)
            if name == "narratives":
                parts = [row[k] for k in ("intro", "core", "outro")]
                held.extend([*parts, " ".join(parts)])
                public.update(row["core"][a:b] for a, b, _ in row["mentions"])
            else:
                held.extend(row["turns"])
                public.update(row.get("people", ()))
                public.update(row.get("probes", ()))
    common = {s for s in public if len(words(s)) == 1 and words(s)[0] in COMMON_PUBLIC_WORDS}
    clues.update(public - common)
    held.extend(t for r in generated for t in r["turns"])
    # The original frontier comparison is retired. Its passages remain
    # excluded from training and cannot supply teacher labels.
    retired = [t for c in frontier.cases() for t in c.turns]
    held.extend(retired)
    terms = set(words(" ".join([*files.values(), *held])))
    shared = {words(s)[0] for s in common}

    def check(rows):
        texts = [r["text"] for r in rows]
        return {
            **screen(rows, held, clues, terms),
            "common_public_terms_shared": len(shared.intersection(words(" ".join(texts)))),
            "retired_shared_five_word_fragments": len(grams(texts, 5) & grams(retired, 5)),
        }

    return {
        "evidence_sha256": digest([MANIFEST, STRESS, sorted(held), sorted(clues), sorted(common)]),
        "probes": len(clues),
        "public_files": len(files),
        "stress_cases": len(generated),
        "reference_turns": len(held),
        **{k: check(rows) for k, rows in splits.items()},
    }
