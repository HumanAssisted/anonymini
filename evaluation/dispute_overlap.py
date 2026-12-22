"""Check every use of a focused term, including ordinary words and corrected values."""

from research import bindings, disputes, privacy
from research.corpus import digest

from . import binding_overlap, overlap, role_overlap

DISPUTES = {
    "train": "868e1cc64e96fee0630b231ef3199f8287a50990ed8e95ce033d725d56f0f6de",
    "validation": "0d5469cc114d67dceabf6ef56e390eb62b734393a2bf23de972b9b910d8a3155",
}
SHARED = "250cda079df2f4823b9f4c3c5142bd857a915053808a83e681ae7072bdab01bd"


def separate(rows, other):
    rows = list(rows)
    texts = [privacy.plain(r["text"]) for r in rows]
    other = [privacy.plain(t) for t in other]
    keys = set(map(overlap.words, texts))
    if (
        not texts
        or not other
        or len(keys) != len(texts)
        or not all(keys)
        or not all(map(overlap.words, other))
        or keys.intersection(map(overlap.words, other))
        or overlap.grams(texts, 4) & overlap.grams(other, 4)
    ):
        raise ValueError("reused dispute context")
    terms = {role_overlap.key(bindings.value(r, f)) for r in rows for f in r["focuses"]}
    if not all(terms) or any(not r["focuses"] for r in rows):
        raise ValueError("empty dispute term")
    # For a term of four or more words the paragraph test above already
    # excludes a match of any four consecutive words inside that term.
    for n in (1, 2, 3):
        if terms & overlap.grams(other, n):
            raise ValueError("reused dispute value")
    return len(terms)


def check_separation(split):
    if set(split) != set(DISPUTES):
        raise ValueError("missing dispute split")
    a, b = (list(split[s]) for s in ("train", "validation"))
    privacy.separate(a, b)
    for rows, other in ((a, b), (b, a)):
        separate(rows, [r["text"] for r in other])
        if len(list(disputes.siblings(rows))) * 2 != len(rows):
            raise ValueError("incomplete dispute pairs")


def exclude(rows, held, clues):
    return {
        "distinct_focus_phrases": separate(rows, [*held, *clues]),
        "reviewed_ordinary_nouns": overlap.role_clues(rows, clues, whole_text=True),
    }


def audit(split, earlier, roles, previous):
    """Only counts and fingerprints leave the audit. Reference answers never enter any training batch."""
    from . import fresh

    split, earlier, roles, previous = (
        {s: list(v) for s, v in d.items()} for d in (split, earlier, roles, previous)
    )
    all_ids = set()
    for data, pins in (
        (split, DISPUTES),
        (earlier, role_overlap.PRIOR),
        (roles, binding_overlap.ROLES),
        (previous, binding_overlap.BINDINGS),
    ):
        if set(data) != set(pins):
            raise ValueError("missing data before dispute audit")
        for name, rows in data.items():
            if role_overlap.records(rows) != pins[name]:
                raise ValueError("changed data before dispute audit")
            for row in rows:
                if row["id"] in all_ids or row.get("split", name) != name:
                    raise ValueError("duplicate dispute input")
                all_ids.add(row["id"])
    check_separation(split)
    train, dev = split["train"], split["validation"]
    base = [r for d in (earlier, roles, previous) for r in d["train"]]
    prior = [r for d in (earlier, roles, previous) for r in d["validation"]]
    privacy.separate(train, dev, base=base, original_validation=prior)
    texts = [r["text"] for r in (*train, *dev)]
    role_overlap.separate(roles["validation"], texts)
    binding_overlap.separation(previous["validation"], texts)
    reserved = [t for case in fresh.cases() for t in case.turns]
    if len(reserved) != 255 or not all(map(role_overlap.key, reserved)):
        raise ValueError("incomplete reserved turns")
    held = [*reserved, *(r["text"] for r in prior)]
    separate(train, held)
    separate(dev, [*held, *(r["text"] for r in base)])
    shared = binding_overlap.reused(base, train)
    if shared["sha256"] != SHARED:
        raise ValueError("unexpected dispute training overlap")
    return {
        "disputes": DISPUTES,
        "bindings": binding_overlap.BINDINGS,
        "roles": binding_overlap.ROLES,
        "earlier": role_overlap.PRIOR,
        "shared_training": shared,
        "public": overlap.evidence(split, extra_check=exclude),
        "reserved_turns": len(reserved),
        "reserved_sha256": digest(sorted(reserved)),
    }
