"""Check the new roles against earlier synthetic material. Emit counts and hashes only."""

from anonymini.schema import clean
from research import privacy, roles
from research.corpus import digest

from . import overlap

# Bind the exact membership of each earlier split, including the records
# without an explicit split field (default, supplemental and objects).
PRIOR = {
    "train": "afdf84aef6c20d3d917ff415b40b2d061861b7e116df1f31f95c12ef974d8833",
    "validation": "c71bfb142a379e534a9d415cca543e6a8899911442d818fecb4e80a64235983f",
}


def key(text):
    return overlap.words(privacy.plain(text))


def separate(rows, other):
    """Catch accent, punctuation and case variants, including written ages."""
    rows = list(rows)
    other = [privacy.plain(t) for t in other]
    texts = [privacy.plain(r["text"]) for r in rows]
    keys = {key(t) for t in texts}
    if (
        len(keys) != len(texts)
        or not texts
        or not other
        or keys.intersection(map(key, other))
        or overlap.grams(texts, 4) & overlap.grams(other, 4)
    ):
        raise ValueError("reused role context")
    values = {key(roles.focus(r)) for r in rows}
    for width in {len(v) for v in values}:
        if not 1 <= width <= 4 or values & overlap.grams(other, width):
            raise ValueError("reused role focus")
    return {"paragraphs": len(keys), "distinct_focus_phrases": len(values)}


def audit(split, train, validation):
    """Never return reference text or labels to the trainer."""
    from . import fresh

    if set(split) != set(roles.SPLITS):
        raise ValueError("invalid role split")
    split = {k: list(v) for k, v in split.items()}
    train, validation = list(train), list(validation)
    a, b = split["train"], split["validation"]
    for name, rows in split.items():
        if len(rows) != roles.SPLITS[name] or any(r["split"] != name for r in rows):
            raise ValueError("invalid role split")
    if (len(train), len(validation)) != (15978, 447):
        raise ValueError("incomplete prior data")
    ids = set()
    texts = set()
    membership = {}
    for s, prior in (("train", train), ("validation", validation)):
        for row in prior:
            if row.get("split", s) != s or row["id"] in ids or clean(row["text"]) in texts:
                raise ValueError("invalid prior split")
            ids.add(row["id"])
            texts.add(clean(row["text"]))
        membership[s] = digest(sorted((r["id"], clean(r["text"])) for r in prior))
        if membership[s] != PRIOR[s]:
            raise ValueError("invalid prior split")
    privacy.separate(a, b, base=train, original_validation=validation)
    evidence = overlap.evidence(split)
    if any(evidence[k]["four_word_fragments_shared"] for k in split):
        raise ValueError("reused evaluation wording")
    earlier = [r["text"] for r in (*train, *validation)]
    # Input-only exclusion test. The new first-pass examples and their
    # answers are never sources of examples, labels or model inputs here.
    reserved = [t for case in fresh.cases() for t in case.turns]
    return {
        "public": evidence,
        "prior": len(earlier),
        "reserved_turns": len(reserved),
        "prior_splits_sha256": membership,
        "inputs_sha256": digest([membership, sorted(reserved)]),
        **{
            name: separate(rows, [*earlier, *reserved, *(r["text"] for r in other)])
            for name, rows, other in (("train", a, b), ("validation", b, a))
        },
    }


def complete(split, base, validation, items, prior):
    """Check identities, older contrasts, objects, and newly paired alternatives."""
    from . import fresh

    train, held = prior["train"], prior["validation"]
    if (len(base), len(validation), len(items), len(train), len(held)) != (
        12906,
        207,
        192,
        2880,
        240,
    ):
        raise ValueError("incomplete source split")
    report = audit(split, [*base, *items, *train], [*validation, *held])
    original = [*validation, *split["validation"]]
    privacy.separate(train, held, base=[*base, *items], original_validation=original)
    privacy.separate(items, held, base=base, original_validation=original)
    sources = {"objects": items, "prior": train, "prior_validation": held}
    # Check original data against reserved input wording, never the answers.
    turns = [t for case in fresh.cases() for t in case.turns]
    return {
        **report,
        "source_sha256": {name: digest(rows) for name, rows in sources.items()},
        "earlier_public": overlap.evidence(sources),
        "earlier_reserved": {
            name: overlap.screen(rows, turns, (), ()) for name, rows in sources.items()
        },
    }
