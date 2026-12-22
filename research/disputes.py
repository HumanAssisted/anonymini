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

EDITION = "fiction-disputes-v3"
DATA = Path(__file__).with_name("dispute-frames.jsonl")
LEDGER = Path(__file__).with_name("dispute-review.jsonl")
LEDGER_SHA256 = "c95eac2999807dfd39154197db0eba5476db96d218027b5123462207c7b5ed8b"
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
# Each subject has one example of each mixed order in training. The
# remaining controls change both roles, e.g. two personal ages become a
# disputed chair count and its correction. No field enters the model.
BOTH_CHANGE = frozenset({0, 3, 5, 10, 13, 15})
OTHER_LAST = frozenset({4, 6, 9, 11, 16, 17})
DETERMINERS = {
    "en": {"a", "my", "our", "the"},
    "sv": {"min", "mitt", "vår", "vårt"},
    "es": {"mi", "el", "la", "un", "una", "nuestra", "nuestro", "esa"},
}
CONNECTORS = {"en": {"with", "bearing"}, "sv": {"med"}, "es": {"con"}}
OWNED = {"my", "our", "mi", "nuestra", "nuestro"} | DETERMINERS["sv"]


def age_word(lang, word):
    # Spanish shortens veintiuno before masculine nouns. The source
    # validator below checks the noun following every such occurrence.
    return "veintiuno" if (lang, word) == ("es", "veintiún") else word


def check_feature(lang, category, choice):
    prefix = None
    for term in choice:
        words = term.split()
        start = int(words[0] in DETERMINERS[lang])
        if not start and lang != "sv":
            raise Reject("dispute_noun")
        end = next((i for i, w in enumerate(words) if w in CONNECTORS[lang]), 0)
        if (
            not start < end < len(words) - 1
            or not any(
                " ".join(words[start:end]).startswith(noun + " ")
                or " ".join(words[start:end]) == noun
                for noun in NOUNS[category].split("|")
            )
            or detail_kind(term, lang) != category
        ):
            raise Reject("dispute_noun")
        if prefix is not None and (
            words[: end + 1] != prefix or len(words) != len(choice[0].split())
        ):
            raise Reject("dispute_feature")
        prefix = words[: end + 1]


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
    if variant and frame["index"] in BOTH_CHANGE:
        return (other, other)
    return (other if variant else kind, kind)


def keys(frame, choice):
    family = digest([EDITION, frame["split"], frame["topic"], frame["index"]])[:16]
    return family, digest([family, frame["language"], choice])[:20]


def make(frame, choice, variant):
    language, topic, split = (frame[k] for k in ("language", "topic", "split"))
    family, pair = keys(frame, choice)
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
            first = term.split()[0]
            prefix = first + " " if first in OWNED else ""
            replacement = prefix + f"[{frame['category']}_1]"
        elif kind in ("PERSON", "ID", "JOB"):
            replacement = f"[{kind}_{frequencies[kind]}]"
        else:
            word = age_word(language, term) if kind == "AGE" else term
            replacement = bindings.label(language, kind, word)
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
        names = frozenset(map(str.casefold, choice))
        if len(names) != arity or names in used:
            raise Reject("dispute_choice")
        used.add(names)
        for variant, source in enumerate(frame["pair"]):
            terms = (choice[variant],) if topic == "feature" else choice
            for position, value in enumerate(terms):
                source = source.replace("@%"[position], value)
            if (lang == "es" and re.search(r"\b(?:de|a) el\b", source, re.I)) or (
                lang == "sv" and re.search(r"\blösenord\w*\b", source, re.I)
            ):
                raise Reject("dispute_wording")
        subject = frame.get("subject", topic)
        if subject == "sense":
            if not choice[0].isalpha() or choice[0] not in (
                choice[0].capitalize(),
                choice[0].lower(),
            ):
                raise Reject("dispute_name")
        elif subject == "feature":
            check_feature(lang, frame["category"], choice)
        elif subject == "linkage":
            bindings.shape("age", lang, choice[0])
            if (
                choice[1] != choice[1].lower()
                or any(c.isdigit() for c in choice[1])
                or (lang == "en" and not re.match(r"^an? ", choice[1]))
            ):
                raise Reject("dispute_job")
        else:
            for index, term in enumerate(choice):
                if lang == "es" and subject == "age" and term == "veintiún":
                    for variant, text in enumerate(frame["pair"]):
                        suffix = text.partition("@%"[index])[2].split()
                        noun = suffix[0].strip(".,?!") if suffix else ""
                        kind = assignment(frame, variant)[index]
                        if noun not in (
                            {"años"}
                            if kind == "AGE"
                            else {"taburetes", "paquetes", "rollos", "extractos"}
                        ):
                            raise Reject("dispute_age")
                    term = age_word(lang, term)
                bindings.shape(
                    {"money": "price", "handover": "person_key"}.get(subject, subject), lang, term
                )
            if (
                topic == "correction"
                and frame["index"] == 13
                and roles.age_value(age_word(lang, choice[0]), lang)
                >= roles.age_value(age_word(lang, choice[1]), lang)
            ):
                raise Reject("dispute_chronology")


def inventory(path=DATA):
    """Require complete aligned families with no direction or split inferred from order."""
    result = {}
    ages = {s: set() for s in COUNTS}
    bands = defaultdict(set)
    prices = defaultdict(set)
    mixed = defaultdict(Counter)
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
            or (topic == "sense" and pair[0].startswith("@") != pair[1].startswith("@"))
            or (
                topic == "linkage"
                and (
                    pair[0].count("?") != pair[1].count("?")
                    or SLOTS.findall(pair[0]) != SLOTS.findall(pair[1])
                )
            )
            or (
                topic in {"handover", "pickup"}
                and any(re.search(r"[«»“”‘’'\"][@%]|[@%][«»“”‘’'\"]", s) for s in pair)
            )
            or (
                topic == "correction"
                and (
                    pair[0].index("%") < pair[0].index("@")
                    or (pair[1].index("%") < pair[1].index("@")) != (index in OTHER_LAST)
                )
            )
        ):
            raise Reject("dispute_pair")
        check_choices(f)
        subject = f.get("subject", topic)
        for c in f["choices"]:
            if subject in ("age", "linkage"):
                for word in c[:1] if topic == "linkage" else c:
                    value = age_word(lang, word)
                    ages[split].add(roles.age_value(value, lang))
                    if topic == "age":
                        bands[split, lang].add(bindings.label(lang, "AGE", value))
            if topic == "money":
                prices[split, lang].update(map(len, c))
            if topic == "correction" and index not in BOTH_CHANGE:
                balance = mixed[split, lang, subject]
                balance[c[0]] += 1
                balance[c[1]] -= 1
        result[key] = f
    if result.keys() != {
        (topic, i, lang) for topic in TOPICS for i in range(18) for lang in LANGUAGES
    }:
        raise Reject("dispute_incomplete")
    if ages["train"] & ages["validation"]:
        raise Reject("dispute_ages")
    for split in COUNTS:
        for lang in LANGUAGES:
            if bands[split, lang] != {f"[AGE_{b}]" for b in roles.AGE_BANDS} or prices[
                split, lang
            ] != set(privacy.MONEY_BANDS):
                raise Reject("dispute_bands")
    if any(any(c.values()) for c in mixed.values()):
        raise Reject("dispute_rotation")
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


def siblings(rows, *, data=DATA):
    """Accept both readings of the same source pair, in either order.

    Regenerating the two canonical records also checks the unmarked terms,
    role order, span boundaries, reasons and target placeholders. Only the
    tokenizer's derived labels are outside this source contract.
    """
    catalog = {keys(f, c)[1]: (f, c) for f in inventory(data).values() for c in f["choices"]}
    pairs = defaultdict(dict)
    for row in rows:
        key = row.get("pair")
        variant = row.get("variant")
        if (
            not isinstance(key, str)
            or key not in catalog
            or type(variant) is not int
            or variant not in (0, 1)
            or variant in pairs[key]
        ):
            raise Reject("dispute_pair")
        expected, _ = make(*catalog[key], variant)
        if serialized({k: v for k, v in row.items() if k != "labels"}) != serialized(expected):
            raise Reject("dispute_pair")
        pairs[key][variant] = row
    for group in pairs.values():
        if (
            len(group) != 2
            or len({privacy.phrase_key(privacy.plain(r["text"])) for r in group.values()}) != 2
        ):
            raise Reject("dispute_pair")
        yield [group[0], group[1]]


def review_frame(examples):
    checks = []
    for r, expected in examples:
        info = privacy.review(r, expected)
        if info["proposed"] != r["spans"] or r["scope"] != "pipeline":
            raise Reject("dispute_target")
        if any(span not in r["spans"] for span in info["seed"]):
            raise Reject("dispute_suggestion")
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

    check_separation(split, data=data)
    return split, approved


def reviewed(path=LEDGER, data=DATA):
    return reviewed_by_frame(path, data)[0]


def trace(path=LEDGER, data=DATA):
    """Resolve receipts to source keys and all row IDs without printing any text."""
    _, approved = reviewed_by_frame(path, data)
    for (topic, index, language), frame in sorted(inventory(data).items()):
        rows = [r["id"] for r, _ in fill(frame)]
        decision = approved.get(rows[0])
        if not decision or any(approved.pop(row, None) != decision for row in rows):
            raise Reject("dispute_review")
        yield {
            "edition": EDITION,
            "topic": topic,
            "index": index,
            "language": language,
            "split": frame["split"],
            "receipt": decision["id"],
            "binding": decision["binding"],
            "rows": rows,
        }
    if approved:
        raise Reject("review_unmatched")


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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--queue", action="store_true", help="write proposals for review without issuing decisions"
    )
    mode.add_argument(
        "--trace", action="store_true", help="map verified receipts to source keys and row IDs"
    )
    args = parser.parse_args()
    if args.trace:
        for record in trace():
            print(serialized(record))
    elif args.queue:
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
