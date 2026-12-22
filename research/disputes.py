"""Contrast ordinary facts, corrections and potentially identifying details.

The source supplies the two paragraphs, values and object categories. Targets
are determined before the first rule suggestion. Only the source text goes to the encoder.
Offsets and types supervise it. Pair keys and reasons are audit metadata.
"""

import argparse
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

from anonymini.descriptions import NOUNS, detail_kind
from anonymini.schema import LANGUAGES, Reject, strict_json

from . import bindings, privacy, roles
from .corpus import annotations, digest, serialized
from .review import decisions

EDITION = "fiction-disputes-v1"
DATA = Path(__file__).with_name("dispute-frames.jsonl")
LEDGER = Path(__file__).with_name("dispute-review.jsonl")
LEDGER_SHA256 = "8d2709bc7a628cbe09c0576bb24d7b8f6248221bb589505a419b9dc02c0a75f1"
# Each assignment refers to the named slots @ and %, irrespective of
# their order in the source. Denials and counteroffers still contain facts.
REVERSALS = {
    "age": ("AGE", "KEEP"),
    "pickup": ("ID", "KEEP"),
    "money": ("MONEY", "ID"),
    "handover": ("PERSON", "ID"),
}
TOPICS = (*REVERSALS, "sense", "feature", "linkage", "correction")
COUNTS = {"train": (12, 4), "validation": (6, 2)}
REASONS = {
    "KEEP": "KEEP",
    "PERSON": "DIRECT_LOOKUP",
    "ID": "DIRECT_LOOKUP",
    "AGE": "PERSONAL_TRAIT",
    "MONEY": "PERSONAL_TRAIT",
    "DETAIL": "DISTINCTIVE_CLUE",
    "JOB": "COMBINATION_CLUE",
}
# A correction can retract an earlier name, age, agreed word or amount.
# Its counterpart distinguishes a reference, order quantity or product color.
CORRECTIONS = ("age", "money", "handover", "pickup") * 3 + (
    "money",
    "age",
    "handover",
    "pickup",
    "handover",
    "money",
)
ITEMS = ("SUITCASE", "BACKPACK", "BICYCLE", "COAT", "INSTRUMENT_CASE", "TOOLBOX")
CATEGORIES = (*ITEMS, "BOX", "BAG", "CHAIR", "LAMP", "BOAT", "CAR", *ITEMS)
SLOTS = re.compile(r"[@%]")


def assignment(frame, variant):
    topic = frame["topic"]
    if topic in REVERSALS:
        types = REVERSALS[topic]
        return types[::-1] if variant else types
    if topic == "sense":
        return ("KEEP" if variant else "PERSON",)
    if topic == "feature":
        return ("KEEP" if variant else "DETAIL",)
    if topic == "linkage":
        return ("KEEP", "KEEP") if variant else ("AGE", "JOB")
    kind, other = REVERSALS[frame["subject"]]
    return (other if variant else kind, kind)


def make(frame, choice, variant):
    language, topic, split = (frame[k] for k in ("language", "topic", "split"))
    family = digest([EDITION, split, topic, frame["index"]])[:16]
    pair = digest([family, language, choice])[:20]
    kinds = assignment(frame, variant)
    values = [choice[variant]] if topic == "feature" else choice
    source = frame["pair"][variant]
    text = target = ""
    offset = 0
    focuses = []
    spans = []
    reasons = []
    frequencies = Counter()
    for marker in SLOTS.finditer(source):
        position = "@%".index(marker[0])
        kind, term = kinds[position], values[position]
        literal = source[offset : marker.start()]
        text += literal
        target += literal
        reason = REASONS[kind]
        frequencies[kind] += 1
        if topic == "linkage" and kind == "AGE":
            reason = "COMBINATION_CLUE"
            replacement = "[ADULT]"
        elif kind == "DETAIL":
            replacement = f"[{frame['category']}_1]"
        elif kind in ("PERSON", "ID", "JOB"):
            replacement = f"[{kind}_{frequencies[kind]}]"
        else:
            replacement = bindings.label(language, kind, term)
        if kinds == ("MONEY", "MONEY") and len(values[0]) == len(values[1]):
            replacement = f"{replacement[:-1]}_{frequencies[kind]}]"
        span = {"start": len(text), "end": len(text) + len(term), "kind": kind}
        focuses.append({**span, "reason": reason, "expected": replacement})
        if kind != "KEEP":
            spans.append(span)
            reasons.append(reason)
        text += term
        target += replacement
        offset = marker.end()
    text += source[offset:]
    target += source[offset:]
    row = {
        "id": digest([EDITION, language, text])[:24],
        "split": split,
        "topic": topic,
        "language": language,
        "family": family,
        "pair": pair,
        "variant": variant,
        "scope": "pipeline",
        "text": text,
        "focuses": focuses,
        "spans": spans,
        "reasons": reasons,
    }
    annotations(row)
    return row, target


def fill(frame):
    return [make(frame, c, v) for c in frame["choices"] for v in (0, 1)]


def check_choices(frame):
    topic, lang = frame["topic"], frame["language"]
    choices = frame["choices"]
    size = COUNTS[frame["split"]][1]
    if not isinstance(choices, list) or len(choices) != size:
        raise Reject("dispute_choices")
    used = set()
    arity = 1 if topic == "sense" else 2
    for choice in choices:
        if (
            not isinstance(choice, list)
            or len(choice) != arity
            or not all(
                isinstance(t, str)
                and 1 <= len(t) <= 128
                and t == t.strip()
                and re.fullmatch(r"[^\W_]+(?:[ -][^\W_]+)*", t)
                for t in choice
            )
        ):
            raise Reject("dispute_choice")
        if len(set(map(str.casefold, choice))) != arity or tuple(choice) in used:
            raise Reject("dispute_choice")
        used.add(tuple(choice))
        subject = frame.get("subject", topic)
        if subject == "sense":
            if not choice[0].isalpha() or choice[0] not in (
                choice[0].capitalize(),
                choice[0].lower(),
            ):
                raise Reject("dispute_name")
        elif subject == "feature":
            category = frame["category"]
            if (
                min(len(t.split()) for t in choice) < 3
                or detail_kind(choice[0], lang) != category
                or not any(
                    all(t.startswith(noun + " ") for t in choice)
                    for noun in NOUNS[category].split("|")
                )
            ):
                raise Reject("dispute_noun")
        elif subject == "linkage":
            bindings.shape("age", lang, choice[0])
            if choice[1] != choice[1].lower() or any(c.isdigit() for c in choice[1]):
                raise Reject("dispute_job")
        else:
            for term in choice:
                bindings.shape(
                    {"money": "price", "handover": "person_key"}.get(subject, subject), lang, term
                )


def inventory(path=DATA):
    """Require complete aligned families with no direction or split inferred from order."""
    result = {}
    ages = {s: set() for s in COUNTS}
    for line in Path(path).read_bytes().splitlines():
        f = strict_json(line)
        if not isinstance(f, dict):
            raise Reject("dispute_frame")
        lang, topic, index, split = (f.get(k) for k in ("language", "topic", "index", "split"))
        keys = {"language", "topic", "index", "split", "pair", "choices"}
        if (
            lang not in LANGUAGES
            or topic not in TOPICS
            or type(index) is not int
            or not 0 <= index < 18
            or split != ("train" if index < 12 else "validation")
        ):
            raise Reject("dispute_frame")
        if topic == "correction":
            keys.add("subject")
            if f.get("subject") != CORRECTIONS[index]:
                raise Reject("dispute_correction")
        if topic == "feature":
            keys.add("category")
            if f.get("category") != CATEGORIES[index]:
                raise Reject("dispute_category")
        key = (topic, index, lang)
        if f.keys() != keys or key in result:
            raise Reject("dispute_frame")
        pair = f["pair"]
        wanted = 1 if topic in ("sense", "feature") else 2
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(
                not isinstance(p, str)
                or not 20 <= len(p) <= 360
                or p.strip() != p
                or any(not c.isprintable() or c in "[]{}" for c in p)
                or p.count("@") != 1
                or p.count("%") != wanted - 1
                or re.search(r"\w[@%]|[@%]\w", p)
                for p in pair
            )
            or (pair[0] == pair[1]) != (topic == "feature")
        ):
            raise Reject("dispute_pair")
        check_choices(f)
        if f.get("subject", topic) in ("age", "linkage"):
            for c in f["choices"]:
                ages[split].update(
                    roles.age_value(w, lang) for w in (c[:1] if topic == "linkage" else c)
                )
        result[key] = f
    if result.keys() != {
        (topic, i, lang) for topic in TOPICS for i in range(18) for lang in LANGUAGES
    }:
        raise Reject("dispute_incomplete")
    if ages["train"] & ages["validation"]:
        raise Reject("dispute_ages")
    return result


def proposals(path=DATA):
    seen = set()
    for _, frame in sorted(inventory(path).items()):
        examples = fill(frame)
        for row, _ in examples:
            text = privacy.phrase_key(privacy.plain(row["text"]))
            if not text or text in seen:
                raise Reject("dispute_duplicate")
            seen.add(text)
        yield examples


def siblings(rows):
    pairs = defaultdict(list)
    for r in rows:
        pairs[r["pair"]].append(r)
    for pair in pairs.values():
        if (
            len(pair) != 2
            or {type(r["variant"]) for r in pair} != {int}
            or {r["variant"] for r in pair} != {0, 1}
            or any(pair[0][k] != pair[1][k] for k in ("split", "language", "family", "topic"))
            or pair[0]["id"] == pair[1]["id"]
        ):
            raise Reject("dispute_pair")
        yield sorted(pair, key=lambda r: r["variant"])


def review_frame(examples):
    checks = []
    for r, expected in examples:
        info = privacy.review(r, expected)
        if info["proposed"] != r["spans"] or r["scope"] != "pipeline":
            raise Reject("dispute_target")
        checks.append(
            {
                **info,
                "family": r["family"],
                "pair": r["pair"],
                "topic": r["topic"],
                "variant": r["variant"],
                "split": r["split"],
                "focuses": r["focuses"],
            }
        )
    return {
        "id": digest([EDITION, [r["id"] for r in checks]])[:24],
        "binding": digest(checks),
        "checks": checks,
    }


def reviewed_by_frame(path=LEDGER, data=DATA):
    receipts = decisions(Path(path), expected_sha256=LEDGER_SHA256)
    approved = {}
    split = {s: [] for s in COUNTS}
    for examples in proposals(data):
        frame = review_frame(examples)
        decision = receipts.pop(frame["id"], None)
        if (
            not decision
            or decision["decision"] != "approve"
            or decision["binding"] != frame["binding"]
        ):
            raise Reject("dispute_review")
        for row, _ in examples:
            if row["id"] in approved:
                raise Reject("dispute_duplicate")
            approved[row["id"]] = decision
            split[row["split"]].append(row)
    if receipts:
        raise Reject("review_unmatched")
    from evaluation.dispute_overlap import check_separation

    check_separation(split)
    return split, approved


def reviewed(path=LEDGER, data=DATA):
    return reviewed_by_frame(path, data)[0]


def lineage():
    return {
        "edition": EDITION,
        "files": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), DATA, LEDGER)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--queue", action="store_true", help="write proposals for review without issuing decisions"
    )
    args = parser.parse_args()
    if args.queue:
        for examples in proposals():
            print(serialized(review_frame(examples)))
    else:
        print(
            serialized(
                {s: dict(Counter(r["topic"] for r in rows)) for s, rows in reviewed().items()}
            )
        )


if __name__ == "__main__":
    main()
