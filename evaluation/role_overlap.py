"""Check the new roles against earlier synthetic material. Emit counts and hashes only."""

from collections import Counter

from anonymini.schema import clean
from research import privacy, roles
from research.corpus import annotations, digest

from . import overlap

# Bind the exact membership of each earlier split, including the records
# without an explicit split field (default, supplemental and objects).
PRIOR = {
    "train": "aaabeb0690bdf254327ff794892eb4578730fdbcf58412707764f92c0ea2f45a",
    "validation": "946a9611af38746865c6dbde6ccd71fdaf7d05e8537dd0848a6e9e41b53bdae9",
}


def records(rows):
    """Bind all reviewed fields. Labels derived by the tokenizer are checked in the fit."""
    return digest(
        sorted(
            ({k: v for k, v in row.items() if k != "labels"} for row in rows), key=lambda r: r["id"]
        )
    )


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
        or not all(keys)
        or not other
        or not all(map(key, other))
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
        membership[s] = records(prior)
        if membership[s] != PRIOR[s]:
            raise ValueError("invalid prior split")
    role_keys = {row["id"] for row in (*a, *b)}
    if len(role_keys) != len(a) + len(b) or ids.intersection(role_keys):
        raise ValueError("invalid role split")
    fingerprints = {k: records(v) for k, v in split.items()}
    privacy.separate(a, b, base=train, original_validation=validation)
    evidence = overlap.evidence(split)
    if any(evidence[k]["four_word_fragments_shared"] for k in split):
        raise ValueError("reused evaluation wording")
    earlier = [r["text"] for r in (*train, *validation)]
    # Input-only exclusion test. The new first-pass examples and their
    # answers are never sources of examples, labels or model inputs here.
    reserved = [t for case in fresh.cases() for t in case.turns]
    if not reserved or not all(map(key, reserved)):
        raise ValueError("missing reserved data")
    return {
        "public": evidence,
        "prior": len(earlier),
        "reserved_turns": len(reserved),
        "prior_splits_sha256": membership,
        "role_splits_sha256": fingerprints,
        "inputs_sha256": digest([membership, fingerprints, sorted(reserved)]),
        **{
            name: separate(rows, [*earlier, *reserved, *(r["text"] for r in other)])
            for name, rows, other in (("train", a, b), ("validation", b, a))
        },
    }


# The earlier corpora predate the reserved comparison. Freeze the
# intersections (3, 6, 1 four-word fragments). Adding or changing even
# one fragment requires another review. New roles permit no overlap.
EARLIER_FOUR = {
    "objects": "735d573cca2a697722f8994e6705e323009122578e69618107afb6ecd0e557b8",
    "prior": "98c75c04f98d2fd36f7c06f625355d59980b2a2d6a9f5855480c906a26ea5759",
    "prior_validation": "2c17bff7840fdeea9c1b9a6c22933f2a670e8038f4a3d8e40c6ac20c598e12c0",
}


def earlier_reserved(sources, turns):
    """Check vocabulary and wording using reserved input text alone."""
    turns = list(turns)
    reserved = [privacy.plain(t) for t in turns]
    terms = set(overlap.words(" ".join(reserved)))
    fragments = overlap.grams(reserved, 4)
    longer = overlap.grams(reserved, 5)
    passages = set(map(overlap.words, reserved))
    if not terms or not all(passages) or set(sources) != set(EARLIER_FOUR):
        raise ValueError("missing prior or reserved data")
    report = {}
    for name, rows in sources.items():
        rows = list(rows)
        if not rows or any(not key(row["text"]) for row in rows):
            raise ValueError("missing earlier rows")
        counts = overlap.screen(rows, turns, (), terms)
        folded = [privacy.plain(row["text"]) for row in rows]
        shared = overlap.grams(folded, 4) & fragments
        bound = digest(sorted(shared))
        if (
            bound != EARLIER_FOUR[name]
            or overlap.grams(folded, 5) & longer
            or passages.intersection(map(overlap.words, folded))
        ):
            raise ValueError("unreviewed earlier wording")
        report[name] = dict(counts, folded_four_shared=len(shared), folded_four_sha256=bound)
    return report


# Earlier sources can share names, prices and generic words with a later
# challenge. Record every typed phrase and constituent word found there,
# regardless of topic. These are counts of input text matches only.
EARLIER_LABELS = {
    "base": "aef1a5edb091c7ab3484a1c625278f0386a9129633a52e37dcf6a314c56aa593",
    "validation": "f747e35790836b674c1550be0fb1a420b7252ef94d7ff4debb0658e9053847f1",
    "objects": "6881d783a4c95eeda98dd072a3eac58fe2c2f07c23e3b53a10aa53340506bde7",
    "prior": "1fcdfddebcbbccc3ba75727b64657f1063bf30afe9d4f990832ce1648dd9345f",
    "prior_validation": "1e0a154e25e9d64663e6be82f87128d8307dd307d4ac69ab113170cc698d8001",
}


def footprint(rows, turns):
    """Check all typed phrases, words and four-grams against input text."""
    rows = list(rows)
    excluded = {key(text) for text in turns}
    if not rows or not excluded or not all(excluded):
        raise ValueError("missing prior or reserved data")
    available = {word for tokens in excluded for word in tokens}
    content = set()
    marked = set()
    terms = set()
    for row in rows:
        text = row["text"]
        tokens = key(text)
        if not tokens or tokens in excluded:
            raise ValueError("reused earlier paragraph")
        content.add(tokens)
        for span in annotations(row):
            phrase = key(text[span.start : span.end])
            if not phrase:
                raise ValueError("empty earlier label")
            marked.add((span.kind, phrase))
            terms.update((span.kind, token) for token in phrase)

    def windows(entries, n):
        return {w[i : i + n] for w in entries for i in range(len(w) - n + 1)}

    if windows(content, 5) & windows(excluded, 5):
        raise ValueError("reused earlier wording")
    fragments = sorted(windows(content, 4) & windows(excluded, 4))
    matches = {n: windows(excluded, n) for n in {len(p) for _, p in marked}}
    labels = sorted((k, p) for k, p in marked if p in matches[len(p)])
    words = sorted((k, v) for k, v in terms if v in available)
    return {
        "paragraphs": len(rows),
        "typed_phrases": len(marked),
        "typed_words": len(terms),
        "shared_phrases": len(labels),
        "shared_words": len(words),
        "shared_by_label": dict(sorted(Counter(k for k, _ in labels).items())),
        "four_shared": len(fragments),
        "overlap_sha256": digest([labels, words, fragments]),
    }


def prior_overlap(sources, turns):
    turns = list(turns)
    if set(sources) != set(EARLIER_LABELS):
        raise ValueError("missing prior source")
    result = {name: footprint(rows, turns) for name, rows in sources.items()}
    if any(result[k]["overlap_sha256"] != pin for k, pin in EARLIER_LABELS.items()):
        raise ValueError("unreviewed earlier labels")
    return result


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
    split = {k: list(v) for k, v in split.items()}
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
        "earlier_reserved": earlier_reserved(sources, turns),
        "all_earlier_labels": prior_overlap(
            {"base": base, "validation": validation, **sources}, turns
        ),
    }
