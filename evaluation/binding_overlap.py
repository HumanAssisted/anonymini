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
    "train": "8d15bfb310e91b038ccafe8f884a05b4dd7d78ca5063e177cabf7649b835157f",
    "validation": "d6b1a7989152e6a9a2928345233db9a2786bf42a42164ff210f8b2048bf1c43b",
}
# Some ordinary words and names deliberately recur in different TRAINING
# contexts. Bind their identities as well as all shared four-word fragments.
SHARED = "5475e5d512614cd3329a531a51dcf68e2ebc91015e3db9c523b9699d7b5330a8"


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
    rows, other = list(rows), list(other)
    for slot in (0, 1):
        role_overlap.separate(projected(rows, slot), other)


def audit(split, earlier, roles):
    from . import fresh

    # Hashing a one-shot iterable must not consume the rows that the
    # subsequent exclusion checks need to inspect.
    split, earlier, roles = (
        {name: list(rows) for name, rows in data.items()} for data in (split, earlier, roles)
    )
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
    role_overlap.separate(roles["validation"], [r["text"] for r in (*a, *b)])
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
