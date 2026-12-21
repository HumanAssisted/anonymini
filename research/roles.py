"""Fictional, contrastive roles. No target, role, group or focus enters the text.

The same visible string acts as a person, lookup key, private measurement or
safe example. Gold labels are authored before the deterministic review. Each
receipt binds the full set of individual proposals for one frame.
"""

import argparse
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

from anonymini.rules import ADULT_AGES
from anonymini.schema import LANGUAGES, Reject, clean, strict_json

from . import privacy
from .corpus import digest, serialized
from .review import decisions

EDITION = "fiction-roles-v1"
DATA = Path(__file__).with_name("role-frames.jsonl")
LEDGER = Path(__file__).with_name("role-review.jsonl")
LEDGER_SHA256 = "2451c81bb3a8e0a0df910f59208b69f216f2aa40e530b0fb02533100a7de062f"
# Cycle through the value inventory, four distinct values per frame. Keep groups together in SGD.
SAMPLES = 4
KINDS = {
    "surface": ("PERSON", "ID", "KEEP"),
    "parcel": ("ID", "KEEP"),
    "age": ("AGE", "KEEP"),
    "amount": ("MONEY", "ID"),
}
SPLITS = {"train": 2400, "validation": 432}
AGE_BANDS = ("18-29", "30-49", "50-69", "70+")
REASON = {"PERSON": 1, "ID": 1, "AGE": 2, "MONEY": 2, "KEEP": 0}


# The detector also accepts alternate number forms across languages.
# These examples use standalone numbers in one declared language.
AGE_STARTS = {
    "en": "eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety".split(),
    "sv": "arton nitton tjugo trettio fyrtio femtio sextio sjuttio åttio nittio".split(),
    "es": "dieciocho diecinueve veinte veinti treinta cuarenta cincuenta sesenta setenta ochenta noventa".split(),
}


def age_value(word, lang):
    if not word.startswith(tuple(AGE_STARTS[lang])):
        return -1
    if lang == "es" and (
        word in {"veintiún", "veintiun"} or word.endswith(" y un") or word.startswith("veinte y ")
    ):
        return -1
    return ADULT_AGES.get(word, -1)


def inventory(path=DATA):
    groups = {}
    for line in path.read_bytes().splitlines():
        g = strict_json(line)
        if not isinstance(g, dict) or set(g) != {"language", "split", "topic", "values", "frames"}:
            raise Reject("role_inventory")
        lang, topic, split = (g[k] for k in ("language", "topic", "split"))
        key = lang, topic, split
        if (
            lang not in LANGUAGES
            or topic not in tuple(KINDS)
            or split not in tuple(SPLITS)
            or key in groups
        ):
            raise Reject("role_inventory")
        values, frames = g["values"], g["frames"]
        n = 16 if topic in ("surface", "parcel") else 12
        count = 16 if topic == "parcel" else 24
        if split == "validation":
            n = count = 4
        if (
            not isinstance(values, list)
            or len(values) != n
            or not isinstance(frames, list)
            or len(frames) != count
            or any(not isinstance(x, str) or not x or x.strip() != x for x in values)
            or len({privacy.plain(clean(x)) for x in values}) != n
        ):
            raise Reject("role_inventory")
        if topic == "age":
            # A reviewer's label comes from the position in the authored
            # word list. Cross-check it against the independent age lexicon.
            bands = ((18, 29), (30, 49), (50, 69), (70, 99))
            numbers = set()
            for j, word in enumerate(values):
                lo, hi = bands[j % SAMPLES]
                n = age_value(word, lang)
                if not lo <= n <= hi or n in numbers:
                    raise Reject("role_age")
                numbers.add(n)
        if topic == "surface" and any(not v.isalpha() or v != v.capitalize() for v in values):
            raise Reject("role_case")
        if topic == "amount" and (
            any(not re.fullmatch("[1-9][0-9]{2,4}", v) or 1900 <= int(v) <= 2099 for v in values)
            or {len(x) for x in values} != {3, 4, 5}
        ):
            raise Reject("role_number")
        for frame in frames:
            if (
                not isinstance(frame, list)
                or len(frame) != len(KINDS[topic])
                or any(not isinstance(p, str) or p.count("@") != 1 or p.strip() != p for p in frame)
                or len({p.startswith("@") for p in frame}) != 1
            ):
                raise Reject("role_frame")
        groups[key] = g
    if len(groups) != len(LANGUAGES) * len(KINDS) * len(SPLITS):
        raise Reject("role_inventory")
    for lang in LANGUAGES:
        for split in SPLITS:
            variants = [v.lower() for v in groups[lang, "surface", split]["values"]]
            if groups[lang, "parcel", split]["values"] != variants:
                raise Reject("role_case")
    return groups


def generate(key, i, frame, j, value):
    lang, topic, split = key
    family = digest([EDITION, split, topic, i])[:16]  # translations share a cluster
    group = digest([family, lang, j])[:20]
    if topic == "age" and frame[0].startswith("@"):
        value = value.capitalize()
    for pattern, kind in zip(frame, KINDS[topic], strict=True):
        text = pattern.replace("@", value)
        a = pattern.index("@")
        b = a + len(value)
        reason = privacy.REASONS[REASON[kind]]
        spans = []
        if kind == "KEEP":
            tag = value
        else:
            spans.append({"start": a, "end": b, "kind": kind})
            tag = f"[{kind}_1]"
            if kind == "AGE":
                tag = f"[AGE_{AGE_BANDS[j]}]"
            if kind == "MONEY":
                tag = f"[MONEY_{privacy.MONEY_BANDS[len(value)]}]"
        yield (
            {
                "id": digest([EDITION, lang, text])[:24],
                "language": lang,
                "split": split,
                "topic": topic,
                "text": text,
                "spans": spans,
                "reasons": [reason] if spans else [],
                "focus": {"start": a, "end": b, "expected": tag, "reason": reason},
                "role": kind,
                "family": family,
                "group": group,
            },
            pattern.replace("@", tag),
        )


def proposals(path=DATA):
    seen = set()
    for key, g in sorted(inventory(path).items()):
        values = g["values"]
        for i, frame in enumerate(g["frames"]):
            items = []
            for j in range(SAMPLES):
                v = values[(i * SAMPLES + j) % len(values)]
                for row, target in generate(key, i, frame, j, v):
                    key_text = privacy.phrase_key(row["text"])
                    if key_text in seen:
                        raise Reject("role_duplicate")
                    seen.add(key_text)
                    items.append((row, target))
            yield items


def review_frame(items):
    """Bind every language-specific paragraph, span, context, proposal and rewrite."""
    checks = []
    for row, expected in items:
        info = privacy.review(row, expected)
        # These deliberately probe gaps in the deterministic suggestions.
        # If the rules improve, require new receipts and update the baseline.
        if info["seed"]:
            raise Reject("role_seed")
        checks.append(info)
    return {
        "id": digest([EDITION, [c["id"] for c in checks]])[:24],
        "binding": digest(checks),
        "checks": checks,
    }


def focus(row):
    return row["text"][row["focus"]["start"] : row["focus"]["end"]]


def siblings(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    for batch in groups.values():
        r = batch[0]
        if (
            tuple(x["role"] for x in batch) != KINDS[r["topic"]]
            or len({privacy.phrase_key(x["text"]) for x in batch}) != len(batch)
            or len({(x["topic"], x["family"], x["language"], x["split"], focus(x)) for x in batch})
            != 1
            or len({x["focus"]["expected"] for x in batch}) != len(batch)
        ):
            raise Reject("role_siblings")
        yield batch


def reviewed_by_frame(path=LEDGER, data=DATA):
    """Map each verified paragraph to its frame receipt without inventing per-row approvals."""
    reviewed_by = {}
    if path is None:
        raise Reject("review_digest")
    approvals = decisions(Path(path), expected_sha256=LEDGER_SHA256)
    result = {s: [] for s in SPLITS}
    for items in proposals(data):
        proposal = review_frame(items)
        item = approvals.pop(proposal["id"], None)
        if not item or item["decision"] != "approve" or item["binding"] != proposal["binding"]:
            raise Reject("role_review")
        for row, _ in items:
            if row["id"] in reviewed_by:
                raise Reject("role_duplicate")
            reviewed_by[row["id"]] = item
            result[row["split"]].append(row)
    if approvals:
        raise Reject("review_unmatched")
    for split, rows in result.items():
        if (
            len(rows) != SPLITS[split]
            or len(list(siblings(rows))) != (1056 if split == "train" else 192)
            or Counter(x["language"] for x in rows) != dict.fromkeys(LANGUAGES, SPLITS[split] // 3)
        ):
            raise Reject("role_count")
    from evaluation.role_overlap import separate

    privacy.separate(result["train"], result["validation"])
    for name, other in (("train", "validation"), ("validation", "train")):
        separate(result[name], (row["text"] for row in result[other]))
    return result, reviewed_by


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
        "--queue", action="store_true", help="show grouped proposals, without issuing approvals"
    )
    args = parser.parse_args()
    if args.queue:
        for items in proposals():
            print(serialized(review_frame(items)))
    else:
        print(
            serialized(
                {s: dict(Counter(r["role"] for r in rows)) for s, rows in reviewed().items()}
            )
        )


if __name__ == "__main__":
    main()
