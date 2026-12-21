"""Exclude reserved wording and values before a binding study. No answers enter training."""

from research import bindings, privacy
from research.corpus import digest

from . import overlap, role_overlap

# Match the complete earlier inputs as well as both newly reviewed splits.
ROLES = {
    "train": "6d9a573b20010600ec3d87cd47a8ee3d2a68db74bb59d0329a298042186f4aec",
    "validation": "72d94b6d27a420d71b2b997cf236f2801a304f0ab6db3bbdd430b6fb13cd675d",
}
BINDINGS = {
    "train": "ba119850ad73c9f0bd79dd3c9acbf5b08f611f0bcca39774a2bf4f3a843b186b",
    "validation": "cd66bd338c0f4b9a7034343e70ee60da0f9a4834118c5a5fd4516cb72a1bf059",
}
# Some ordinary words and names deliberately recur in different TRAINING
# contexts. Bind their identities as well as all shared four-word fragments.
SHARED = "68b71c445c95ce6348e9cde2de687e99453f5fec969e064e6943c84f9ea4d57c"


def reused(earlier, new):
    prior = [privacy.plain(r["text"]) for r in earlier]
    terms = {role_overlap.key(bindings.value(r, f)) for r in new for f in r["focuses"]}
    shared = set()
    for n in {len(t) for t in terms}:
        shared.update(terms & overlap.grams(prior, n))
    texts = [privacy.plain(r["text"]) for r in new]
    four = overlap.grams(prior, 4) & overlap.grams(texts, 4)
    if overlap.grams(texts, 5) & overlap.grams(prior, 5):
        raise ValueError("prior five-word overlap")
    return {
        "terms": len(terms),
        "shared": len(shared),
        "four": len(four),
        "sha256": digest([sorted(shared), sorted(four)]),
    }


def projected(rows, slot):
    """Reuse the single-focus exclusion tests for each of the two positions."""
    return [dict(r, focus=r["focuses"][slot], role=r["focuses"][slot]["kind"]) for r in rows]


def separation(rows, other):
    for slot in (0, 1):
        role_overlap.separate(projected(rows, slot), other)


def audit(split, earlier, roles):
    from . import fresh

    ids = set()
    for data, fingerprints in ((split, BINDINGS), (earlier, role_overlap.PRIOR), (roles, ROLES)):
        if set(data) != set(fingerprints):
            raise ValueError("missing binding split")
        for name, rows in data.items():
            if role_overlap.records(rows) != fingerprints[name]:
                raise ValueError("changed binding split")
            for r in rows:
                if r.get("split", name) != name or r["id"] in ids:
                    raise ValueError("repeated binding row")
                ids.add(r["id"])
    a, b = split["train"], split["validation"]
    base = [*earlier["train"], *roles["train"]]
    held = [*earlier["validation"], *roles["validation"]]
    privacy.separate(a, b, base=base, original_validation=held)
    # Exclusion only. Keep training data independent of reference answers.
    reserved = [t for case in fresh.cases() for t in case.turns]
    if len(reserved) != 255 or not all(map(role_overlap.key, reserved)):
        raise ValueError("incomplete reserved turns")
    separation(a, [*reserved, *(r["text"] for r in (*held, *b))])
    separation(b, [*reserved, *(r["text"] for r in (*base, *held, *a))])
    shared = reused(base, a)
    if shared["sha256"] != SHARED:
        raise ValueError("unexpected training overlap")
    public = overlap.evidence(
        {f"{name}_{i}": projected(rows, i) for name, rows in split.items() for i in (0, 1)}
    )
    return {
        "shared_training": shared,
        "earlier": role_overlap.PRIOR,
        "roles": ROLES,
        "bindings": BINDINGS,
        "public": public,
        "reserved_turns": len(reserved),
        "reserved_sha256": digest(sorted(reserved)),
    }
