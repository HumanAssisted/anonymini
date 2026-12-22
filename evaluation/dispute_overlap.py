"""Check every use of a focused term, including ordinary words and corrected values."""

from research import bindings, disputes, privacy
from research.corpus import digest

from . import binding_overlap, overlap, role_overlap

DISPUTES = {
    "train": "4e94770f90884f9d19674ab50685da0e4d7590587a195addc3d96e180d04db8f",
    "validation": "70140d48ef2afaac4f4486e569463fb7472c76889a4ee971707b223543283365",
}
SHARED = "a64aaf815575e6233801f7fa103de9da8e53076afd06a748f0fa29c518064bac"


RESERVED = "cb08c8b518b07ad987130add0422f76566286248050532536cd2f4c75ed7b71a"


def focus_keys(rows):
    for row in rows:
        for focus in row["focuses"]:
            phrase = role_overlap.key(bindings.value(row, focus))
            yield phrase
            # The job remains distinctive with the leading article removed,
            # including when the same phrase has an ordinary use.
            if (
                row.get("language") == "en"
                and row.get("topic") == "linkage"
                and phrase[:1] in {("a",), ("an",)}
            ):
                yield phrase[1:]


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
    terms = set(focus_keys(rows))
    if not all(terms) or any(not r["focuses"] for r in rows):
        raise ValueError("empty dispute term")
    # For a term of four or more words the paragraph test above already
    # excludes a match of any four consecutive words inside that term.
    for n in (1, 2, 3):
        if terms & overlap.grams(other, n):
            raise ValueError("reused dispute value")
    return len(terms)


def prior_values(rows, texts):
    """Also check previous validation labels and ordinary uses inside new prose."""
    terms = set()
    for r in rows:
        for f in [*r["spans"], *([r["focus"]] if "focus" in r else [])]:
            terms.add(role_overlap.key(bindings.value(r, f)))
    if not terms or not all(terms):
        raise ValueError("missing earlier terms")
    folded = [privacy.plain(text) for text in texts]
    # The four-word test in separate covers every longer span.
    if any(terms & overlap.grams(folded, n) for n in (1, 2, 3)):
        raise ValueError("reused earlier validation term")
    return len(terms)


def check_separation(split, *, data=disputes.DATA):
    if set(split) != set(DISPUTES):
        raise ValueError("missing dispute split")
    a, b = (list(split[s]) for s in ("train", "validation"))
    privacy.separate(a, b)
    for rows, other in ((a, b), (b, a)):
        separate(rows, [r["text"] for r in other])
        if len(list(disputes.siblings(rows, data=data))) * 2 != len(rows):
            raise ValueError("incomplete dispute pairs")


def exclude(rows, held, clues):
    return {
        "distinct_focus_phrases": separate(rows, [*held, *clues]),
        "reviewed_ordinary_nouns": overlap.role_clues(rows, clues, whole_text=True),
    }


def reserved_overlap(rows, cases):
    """Check short clues inside longer spans and pin the remaining shared words."""
    rows = list(rows)
    cases = list(cases)
    probes = [p for case in cases for p in case.probes]
    turns = [t for case in cases for t in case.turns]
    if not probes or not all(map(role_overlap.key, probes)):
        raise ValueError("missing reserved probes")
    if overlap.role_clues(rows, probes, whole_text=True):
        raise ValueError("reserved probe overlap")
    report = role_overlap.footprint(rows, turns)
    if report["shared_phrases"] or report["four_shared"] or report["overlap_sha256"] != RESERVED:
        raise ValueError("unexpected reserved overlap")
    return {
        "probe_occurrences": len(probes),
        "distinct_probes": len(set(map(role_overlap.key, probes))),
        **report,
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
    cases = list(fresh.cases())
    reserved = [t for case in cases for t in case.turns]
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
        "earlier_validation_terms": prior_values(earlier["validation"], texts),
        "reserved_turns": len(reserved),
        "reserved_overlap": reserved_overlap([*train, *dev], cases),
        "reserved_sha256": digest(sorted(reserved)),
    }
