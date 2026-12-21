"""Original paired paragraphs for learning context-dependent disclosure decisions.

The text is the only model input. A second label per annotated span explains
why a transformation is needed. Focus intervals and pairing are evaluation
metadata. They never select spans for the model or change the runtime policy.
"""

import argparse
import hashlib
import re
import unicodedata
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from anonymini.audit import probe_hits, residual
from anonymini.schema import LANGUAGES, Reject, Span, checked, clean, strict_json

from .corpus import digest, serialized
from .review import decisions, ticket, validate_policy

EDITION = "fiction-context-v1"
DATA = Path(__file__).with_name("privacy-pairs.jsonl")
LEDGER = Path(__file__).with_name("privacy-review.jsonl")
# Reviewer identity is part of the checked edition, alongside the text and proposal.
LEDGER_SHA256 = "782a111cf5384e3ae91409df05edbfe0b5fd1b83b635f8cd65370b24a80860e8"
SPLITS = {"train": (8, 6), "validation": (2, 2)}
TOPICS = (
    "collection",
    "name",
    "amount",
    "age",
    "origin",
    "job",
    "event",
    "item",
    "joint",
    "repeat",
)
REASONS = (
    "KEEP",
    "DIRECT_LOOKUP",
    "PERSONAL_TRAIT",
    "DISTINCTIVE_CLUE",
    "COMBINATION_CLUE",
    "REPEATED_CLUE",
)
ARITY = {
    "collection": 1,
    "name": 1,
    "amount": 1,
    "age": 1,
    "origin": 1,
    "job": 2,
    "event": 2,
    "item": 3,
    "joint": 2,
    "repeat": 4,
}
AGE_BANDS = ("30-49", "30-49", "50-69", "70+", "18-29", "50-69", "70+", "30-49")
MONEY_BANDS = {3: "HUNDREDS", 4: "THOUSANDS", 5: "TENS_OF_THOUSANDS"}
# A second, unrelated fact appears on both sides of half the contrasts.
# The same sender address can only occur in this one pair.
SECONDARY = {
    "en": (
        "Send the receipt to ^.",
        "My reply went to ^.",
        "Please write to ^ instead.",
        "I asked for a copy at ^.",
        "Use ^ for the return label.",
    ),
    "sv": (
        "Skicka kvittot till ^.",
        "Mitt svar gick till ^.",
        "Skriv till ^ i stället.",
        "Jag bad om en kopia till ^.",
        "Använd ^ på returetiketten.",
    ),
    "es": (
        "Envía el recibo a ^.",
        "Envié mi respuesta a ^.",
        "Escribe a ^ en su lugar.",
        "Pedí que me enviaran una copia a ^.",
        "Pueden responder a ^.",
    ),
}


def inventory(data=DATA):
    groups = {}
    for raw in data.read_bytes().splitlines():
        v = strict_json(raw)
        if not isinstance(v, dict) or v.keys() != {
            "topic",
            "language",
            "split",
            "frames",
            "values",
        }:
            raise Reject("contrast_schema")
        key = (topic, lang, split) = v["topic"], v["language"], v["split"]
        if (
            not all(isinstance(x, str) for x in key)
            or topic not in TOPICS
            or lang not in LANGUAGES
            or split not in SPLITS
            or key in groups
        ):
            raise Reject("contrast_schema")
        count, width = SPLITS[split]
        n = 1 if topic in {"event", "job", "repeat", "item"} else 2
        for field, num, arity in (("values", width, ARITY[topic]), ("frames", count, n)):
            items = v[field]
            if (
                not isinstance(items, list)
                or len(items) != num
                or any(
                    not isinstance(part, list)
                    or len(part) != arity
                    or any(not isinstance(s, str) or not s or s.strip() != s for s in part)
                    for part in items
                )
                or len({tuple(p) for p in items}) != num
            ):
                raise Reject("contrast_schema")
        groups[key] = v
    if len(groups) != len(TOPICS) * len(LANGUAGES) * len(SPLITS):
        raise Reject("contrast_inventory")
    return groups


def slots(groups, key, index, main):
    """Author labels independently of the rule seeder and policy renderer."""
    topic, lang, split = key
    v = groups[key]["values"][index]
    value = v[0]
    pos = index if split == "train" else index + 6
    result = {}
    if topic == "joint":
        # The job and age make a coarser geography necessary. The control
        # retains the country. The exact city never survives either way.
        country = v[1]
        region = {
            "en": f"a larger city in {country}",
            "sv": f"en större stad i {country}",
            "es": f"una ciudad grande de {country}".replace(" de el ", " del "),
        }[lang]
        if main:
            job = groups["job", lang, split]["values"][index][0]
            age = groups["age", lang, split]["values"][index][0]
            result["#"] = (age, "AGE", "[ADULT]", 4)
            result["%"] = (job, "JOB", "[JOB_1]", 3)
        city = {"en": "a city", "sv": "en stad", "es": "una ciudad"}[lang]
        result["@"] = (value, "PLACE", city if main else region, 4 if main else 3)
    elif topic == "repeat":
        initial, again, other, category = v
        owner = initial.split(" ")[0] + " " if lang == "sv" else ""
        label = owner + f"[{category}_1]"
        result["#"] = (initial, "DETAIL", label, 3)
        result["@"] = (again, "DETAIL", label, 5) if main else (other, None, other, 0)
    elif topic == "amount":
        if main:
            result["@"] = (value, "MONEY", f"[MONEY_{MONEY_BANDS[len(value)]}]", 2)
        else:
            result["@"] = (value, "ID", "[ID_1]", 1)
    elif not main:
        ordinary = v[1] if topic in {"job", "event", "item"} else value
        result["@"] = (ordinary, None, ordinary, 0)
    else:
        kind, label, reason = {
            "collection": ("ID", "[ID_1]", 1),
            "name": ("PERSON", "[PERSON_1]", 1),
            "age": ("AGE", f"[AGE_{AGE_BANDS[pos]}]", 2),
            "origin": ("ETHNICITY", "[ETHNICITY_1]", 2),
            "job": ("JOB", "[JOB_1]", 3),
            "event": ("EVENT", "[EVENT_1]", 3),
            "item": ("DETAIL", f"[{v[-1]}_1]", 3),
        }[topic]
        result["@"] = (value, kind, label, reason)
    return result


def generate(groups, key, i, j, main):
    topic, lang, split = key
    group = groups[key]
    frame = group["frames"][i]
    cluster = digest([EDITION, topic, split, i])[:16]
    pair = digest([cluster, lang, j])[:20]
    chosen = slots(groups, key, j, main)
    pattern = frame[0 if main else -1]
    if i % 2 == 1:
        auxiliary = SECONDARY[lang][i // 2 if split == "train" else 4]
        pattern = pattern + " " + auxiliary if i % 4 == 1 else auxiliary + " " + pattern
        chosen["^"] = (f"note{pair[:10]}@example.org", "CONTACT", "[CONTACT_1]", 1)
    spans, reasons, focus = [], [], None
    text = expected = ""
    marks = re.split(r"([@#%^])", pattern)
    if Counter(marks[1::2]) != Counter(chosen.keys()):
        raise Reject("contrast_marker")
    for k, part in enumerate(marks):
        if not k % 2:
            text += part
            expected += part
            continue
        content, kind, tag, reason = chosen[part]
        start, end = len(text), len(text) + len(content)
        if part == "@":
            focus = {"start": start, "end": end, "expected": tag, "reason": REASONS[reason]}
        if kind:
            spans.append(Span(start, end, kind))
            reasons.append(REASONS[reason])
        text += content
        expected += tag
    row = {
        "id": digest([EDITION, lang, text])[:24],
        "family": cluster,
        "language": lang,
        "text": text,
        "spans": [asdict(s) for s in checked(text, spans)],
        "pair": pair,
        "split": split,
        "topic": topic,
        "focus": focus,
        "reasons": reasons,
        "variant": "first" if main else "second",
    }
    return row, expected


def proposals(data=DATA):
    groups = inventory(data)
    for key in sorted(groups):
        frames, values = SPLITS[key[2]]
        for i in range(frames):
            for j in range(values):
                for main in (True, False):
                    yield generate(groups, key, i, j, main)


def review(row, expected):
    info = ticket(row)
    if info["target"] != expected or residual([expected]):
        raise Reject("contrast_target")
    validate_policy(row, expected)
    protected = [row["text"][s["start"] : s["end"]] for s in row["spans"]]
    if probe_hits([expected], protected):
        raise Reject("contrast_clue")
    return info


def queue(data=DATA):
    seen = set()
    for row, expected in proposals(data):
        value = clean(row["text"])
        if value in seen:
            raise Reject("duplicate")
        seen.add(value)
        yield row, review(row, expected)


def fragments(text, width):
    tokens = re.findall(r"[^\W_]+", clean(text))
    return {tuple(tokens[i : i + width]) for i in range(len(tokens) - width + 1)}


def phrase_key(text):
    """Compare words even when case, punctuation or spacing differ."""
    return tuple(re.findall(r"[^\W_]+", clean(text)))


def plain(word):
    return "".join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c))


def keywords(rows):
    # Single-word labels that can also function as ordinary vocabulary.
    for r in rows:
        if r.get("topic") in {"name", "collection", "origin", "amount"}:
            a, b = r["focus"]["start"], r["focus"]["end"]
            terms = phrase_key(r["text"][a:b])
            if len(terms) != 1:
                raise Reject("contrast_leakage")
            yield terms[0]
        elif r.get("topic") == "repeat":
            # All first mentions have an article or possessive followed
            # by one invented brand and a noun, in language-specific order.
            first = next((s for s in r.get("spans", ()) if s.get("kind") == "DETAIL"), None)
            if not first:
                raise Reject("contrast_leakage")
            terms = phrase_key(r["text"][first["start"] : first["end"]])
            if len(terms) != 3:
                raise Reject("contrast_leakage")
            yield terms[2 if r["language"] == "es" else 1]
        else:
            for s in r.get("spans", ()):
                if s.get("kind") in {"PERSON", "ID", "ETHNICITY"}:
                    terms = phrase_key(r["text"][s["start"] : s["end"]])
                    if len(terms) == 1:
                        yield terms[0]


def signature(rows):
    """Compare complete text, marked values, control terms and five-word fragments."""
    passages, phrases, parts, families = set(), set(), set(), set()
    for row in rows:
        families.add(row["family"])
        text = row["text"]
        passages.add(phrase_key(text))
        for span in row["spans"]:
            phrases.add(clean(text[span["start"] : span["end"]]))
        if focus := row.get("focus"):
            phrases.add(clean(text[focus["start"] : focus["end"]]))
        parts.update(fragments(text, 5))
    return passages, phrases, parts, families


def separate(train, validation, *, base=(), original_validation=()):
    """Reusing ordinary training vocabulary is allowed inside the training pool only."""
    train, validation = list(train), list(validation)
    original_validation, base = list(original_validation), list(base)
    local = {p for row in train for p in fragments(row["text"], 4)}
    held = {p for row in validation for p in fragments(row["text"], 4)}
    both = local | held
    if local & held or any(both & fragments(r["text"], 4) for r in original_validation):
        raise Reject("contrast_leakage")
    # A held-out code, name, or origin must not appear as one word of
    # a training name, even without its accents. Check both directions.
    for fresh, others in (
        (train, original_validation),
        (original_validation, [*train, *validation]),
        (validation, [*train, *base, *original_validation]),
    ):
        terms = {plain(w) for w in keywords(fresh)}
        if terms and any(plain(word) in terms for r in others for word in phrase_key(r["text"])):
            raise Reject("contrast_leakage")
    new = signature(train)
    test = signature(validation)
    old = signature(base)
    prior = signature(original_validation)

    def overlaps(a, b):
        return any(x.intersection(y) for x, y in zip(a, b, strict=True))

    if (
        new[0] & old[0]
        or overlaps(new, test)
        or overlaps(old, test)
        or overlaps(prior, new)
        or overlaps(prior, test)
    ):
        raise Reject("contrast_leakage")


def require_pair(first, second):
    """Keep the same lexical focus where the context alone is the intervention."""

    def focus(row):
        a, b = row["focus"]["start"], row["focus"]["end"]
        return row["text"][a:b]

    if (
        any(first[x] != second[x] for x in ("language", "topic", "split", "pair", "family"))
        or first["variant"] != "first"
        or second["variant"] != "second"
        or first["focus"]["reason"] == second["focus"]["reason"]
        or first["focus"]["expected"] == second["focus"]["expected"]
        or (
            first["topic"] in {"joint", "amount", "age", "collection", "origin", "name"}
            and focus(first) != focus(second)
        )
    ):
        raise Reject("contrast_pair")


def reviewed(path=LEDGER, data=DATA):
    # Check the same bytes that were parsed, for copies and aliases alike.
    if path is None:
        raise Reject("review_digest")
    approved = decisions(Path(path), expected_sha256=LEDGER_SHA256)
    result = {k: [] for k in SPLITS}
    for row, proposal in queue(data):
        item = approved.pop(row["id"], None)
        if not item or item["decision"] != "approve" or item["binding"] != proposal["binding"]:
            raise Reject("contrast_review")
        result[row["split"]].append(row)
    if approved:
        raise Reject("review_unmatched")
    for rows in result.values():
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            require_pair(a, b)
    separate(result["train"], result["validation"])
    return result


def lineage():
    return {
        "edition": EDITION,
        "files": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), DATA, LEDGER)
        },
    }


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("action", choices=("check", "queue"))
    args = parser.parse_args()
    if args.action == "queue":
        for row, proposal in queue():
            print(serialized({"record": row, "proposal": proposal}))
        return
    for split, rows in reviewed().items():
        print(serialized({"split": split, "count": len(rows), "sha256": digest(rows)}))


if __name__ == "__main__":
    main()
