"""Audit fictional contrasts against the previous public synthetic evaluations.

Only aggregate counts and a digest enter the schedule. No evaluation turn,
model output, target, reference, or probe enters the training batches.
"""

import hashlib
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from anonymini.schema import clean, strict_json
from research.corpus import annotations, digest, paragraphs
from research.privacy import keywords, plain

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
    "stockholm estocolmo madrid valencia manchester lyon cash tarifa antika "
    "conservator konservator turquesa koppar cedar orange violeta rueda bronce green "
    "azul black blue blå bordado flytande lamp luz mässing restorer röd röda six two verde".split()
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


def role_clues(rows, clues, *, whole_text=False):
    """Fold accents in whole probes, including probes without a reference turn."""
    singles = defaultdict(set)
    phrases = set()
    for clue in clues:
        tokens = words(plain(clue))
        if len(tokens) == 1:
            singles[tokens[0]].add(clean(clue))
        elif tokens:
            phrases.add(tokens)
    # Compare the original token and its folded form at the same position.
    # Keep non-precomposable marks attached. Splitting first can turn an
    # unreviewed spelling into the one allowed Swedish noun.
    ordinary = 0
    folded = []
    for row in rows:
        text = row["text"]
        folded.append(plain(text))
        focuses = row.get("focuses") if whole_text else [row["focus"]]
        if not focuses:
            raise ValueError("missing contrast focus")
        for focus in focuses:
            a, b = focus["start"], focus["end"]
            if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(text):
                raise ValueError("invalid contrast clue offset")
            value = words(plain(text[a:b]))
            if not value or (not whole_text and len(value) > 4) or any(t in singles for t in value):
                raise ValueError("reused contrast clue")
        nfc = unicodedata.normalize("NFC", text)
        raw = "".join(c if c.isalnum() or unicodedata.combining(c) else " " for c in nfc)
        for token in raw.split():
            matches = singles.get(clean(plain(token)))
            if not matches:
                continue
            if row.get("language") != "sv" or token != "ålder" or matches != {"alder"}:
                raise ValueError("reused contrast clue")
            ordinary += 1
    for n in {len(p) for p in phrases}:
        if grams(folded, n) & phrases:
            raise ValueError("reused contrast clue")
    return ordinary


def screen(rows, reserved, clues, vocabulary):
    """Reject probes and copied contexts, retaining generic noun phrases."""
    rows = list(rows)
    reserved = list(reserved)
    clues = list(clues)
    # Role trials also require whole written values (including multiword
    # ages) and accent-insensitive four-word phrases to be new.
    roles = [r for r in rows if "role" in r]
    role_evidence = {}
    if roles:
        from .role_overlap import separate

        if reserved or clues:
            separate(roles, [*reserved, *clues])
        elif len({words(plain(r["text"])) for r in roles}) != len(roles):
            raise ValueError("reused role context")
        role_evidence["reviewed_ordinary_nouns"] = role_clues(roles, clues)
    vocabulary = {plain(w) for w in vocabulary}
    texts = [r["text"] for r in rows]
    lexical = set(keywords(rows))
    if any(plain(label) in vocabulary for label in lexical):
        raise ValueError("reused contrast keyword")
    content = "\n".join(" " + " ".join(words(t)) + " " for t in texts)
    if any(" " + " ".join(words(clue)) + " " in content for clue in clues if words(clue)):
        raise ValueError("reused contrast clue")
    if grams(texts, 5) & grams(reserved, 5) or set(map(words, texts)) & set(map(words, reserved)):
        raise ValueError("reused contrast wording")
    return {
        "four_word_fragments_shared": len(grams(texts, 4) & grams(reserved, 4)),
        "distinct_keywords": len(lexical),
        **role_evidence,
    }


def fixtures():
    files = {name: (ROOT / (name + ".jsonl")).read_bytes() for name in FIXTURES}
    if digest({k: hashlib.sha256(data).hexdigest() for k, data in files.items()}) != MANIFEST:
        raise ValueError("unrecognized evaluation fixtures")
    return {name: data.decode("utf-8") for name, data in files.items()}


# A bare object class alone gives no distinguishing evidence. Apply this
# exception only to the utility targets and repeated object mentions.
BARE_NOUNS = frozenset(
    "bag backpack bicycle suitcase bolsa bicicleta maleta mochila väska resväska "
    "resväskan ryggsäck ryggsäcken cykel lamp lámpara".split()
) | {"the suitcase", "the backpack", "la maleta", "la mochila"}


def marked(row):
    """Take source mentions. Never use the target labels themselves as clues."""
    seen = set()
    for i, start, end, label in row.get("mentions", ()):
        phrase = row["turns"][i][start:end]
        if label not in seen or clean(phrase) not in BARE_NOUNS:
            yield phrase
        seen.add(label)


def evidence(splits, *, extra_check=None):
    """Let longer multi-focus spans add checks against the same sealed inventory."""
    from research.dialogues import reviewed

    from . import attribution, frontier, objects, ownership, stress
    from .validation import _utility_probes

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
                # "people" encodes abstract link patterns such as ab/ba.
                public.update(row.get("probes", ()))
                if name in {"generalization", "utility"}:
                    public.update(p for p in _utility_probes(row) if clean(p) not in BARE_NOUNS)
                if name == "dialogue-pairs":
                    public.update(marked(row))
    public.update(p for r in generated for p in marked(r))
    previous = list(frontier.cases())
    public.update(p for c in previous for p in c.probes)
    common = {s for s in public if len(words(s)) == 1 and words(s)[0] in COMMON_PUBLIC_WORDS}
    clues.update(public - common)
    held.extend(t for r in generated for t in r["turns"])
    # The original frontier comparison is retired. Its passages remain
    # excluded from training and cannot supply teacher labels.
    retired = [t for c in previous for t in c.turns]
    held.extend(retired)
    terms = set(words(" ".join([*files.values(), *held])))
    shared = {words(s)[0] for s in common}

    def check(rows):
        texts = [r["text"] for r in rows]
        summary = {
            **screen(rows, held, clues, terms),
            "common_public_terms_shared": len(shared.intersection(words(" ".join(texts)))),
            "retired_shared_four_word_fragments": len(grams(texts, 4) & grams(retired, 4)),
        }
        if extra_check is not None:
            extra = extra_check(rows, tuple(held), frozenset(clues))
            if summary.keys() & extra.keys():
                raise ValueError("duplicate contrast metric")
            summary.update(extra)
        return summary

    return {
        "evidence_sha256": digest([MANIFEST, STRESS, sorted(held), sorted(clues), sorted(common)]),
        "probes": len(clues),
        "public_files": len(files),
        "stress_cases": len(generated),
        "reference_turns": len(held),
        **{k: check(rows) for k, rows in splits.items()},
    }
