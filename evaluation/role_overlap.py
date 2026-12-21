"""Check the new roles against earlier synthetic material. Emit counts and hashes only."""

from research import privacy, roles
from research.corpus import digest

from . import overlap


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

    a, b = split["train"], split["validation"]
    if (len(train), len(validation)) != (15978, 447):
        raise ValueError("incomplete prior data")
    ids = set()
    texts = set()
    for s, prior in (("train", train), ("validation", validation)):
        for row in prior:
            if row.get("split", s) != s or row["id"] in ids or row["text"].casefold() in texts:
                raise ValueError("invalid prior split")
            ids.add(row["id"])
            texts.add(row["text"].casefold())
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
        "inputs_sha256": digest([sorted(earlier), sorted(reserved)]),
        **{
            name: separate(rows, [*earlier, *reserved, *(r["text"] for r in other)])
            for name, rows, other in (("train", a, b), ("validation", b, a))
        },
    }
