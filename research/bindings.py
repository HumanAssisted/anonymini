"""Fictional role reversals. Author both uses and both values before consulting any detector."""

import argparse
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

from anonymini.audit import probe_hits, residual
from anonymini.schema import LANGUAGES, Reject, strict_json

from . import privacy, roles
from .corpus import annotations, digest, serialized
from .review import decisions, ticket, validate_policy

EDITION = "fiction-bindings-v1"
DATA = Path(__file__).with_name("binding-frames.jsonl")
LEDGER = Path(__file__).with_name("binding-review.jsonl")
LEDGER_SHA256 = "62cd577f9b11ee06cdf313221cef711c67df3e93f5c2a2db69fd19a98bfe5bae"
# Record the exact permitted policy response to each identity proposal.
# These pins supplement v1 detector receipts without changing their labels.
# Each digest covers {row id: approved origin text or None for unsupported_detail}.
IDENTITY_POLICY = {
    "train": "fc118191766a458090b2d17144cdb45b9c887c98be264b8f100e68c7cbb94989",
    "validation": "7b16bd11585ccb3ee0b849e6aea07e5966458b916139aa165d9472fe20043336",
}
COUNTS = {"train": (16, 6), "validation": (8, 2)}
TYPES = {
    "pickup": ("ID", "KEEP"),
    "person_key": ("PERSON", "ID"),
    "price": ("MONEY", "ID"),
    "material": ("PERSON", "KEEP"),
    "age": ("AGE", "KEEP"),
    "identity": ("ETHNICITY", "KEEP"),
}
WORDS = re.compile(r"\w+|[^\w\s]")
CHOICE = re.compile(r"\{([^{}|]+)\|([^{}|]+)\}")


def shape(topic, lang, word):
    if not isinstance(word, str) or not word or word != word.strip() or len(word) > 35:
        raise Reject("binding_value")
    if topic == "price":
        if not re.fullmatch(r"[1-9][0-9]{2,4}", word) or 1900 <= int(word) <= 2099:
            raise Reject("binding_value")
        return "number"
    if topic == "age":
        if not 18 <= roles.age_value(word, lang) <= 99:
            raise Reject("binding_age")
        return "written"
    uppercase = topic in {"person_key", "material"} or (topic == "identity" and lang == "en")
    if not word.isalpha() or word != (word.capitalize() if uppercase else word.lower()):
        raise Reject("binding_case")
    return "name" if uppercase else "ordinary"


def inventory(path=DATA):
    groups = {}
    terms = {s: set() for s in COUNTS}
    ages = {s: set() for s in COUNTS}
    seen = set()
    inverse = {}
    for line in Path(path).read_bytes().splitlines():
        entry = strict_json(line)
        if not isinstance(entry, dict) or set(entry) != {
            "language",
            "topic",
            "split",
            "frames",
            "pairs",
            "reverse",
        }:
            raise Reject("binding_inventory")
        lang, topic, split = (entry[k] for k in ("language", "topic", "split"))
        if lang not in LANGUAGES or topic not in tuple(TYPES) or split not in tuple(COUNTS):
            raise Reject("binding_inventory")
        n, size = COUNTS[split]
        # Four validation pairs allow equal exposure to each adult age
        # band in each order, without mixing one- and three-word numbers.
        if topic == "age" and split == "validation":
            size = 4
        key = split, topic, lang
        frames_, pairs, rev = (entry[k] for k in ("frames", "pairs", "reverse"))
        if (
            key in groups
            or not isinstance(frames_, list)
            or len(frames_) != n
            or not isinstance(pairs, list)
            or len(pairs) != size
            or not isinstance(rev, list)
            or len(rev) != n // 2
            or any(type(i) is not int or not 0 <= i < n for i in rev)
            or rev != sorted(set(rev))
            or inverse.setdefault((split, topic), rev) != rev
        ):
            raise Reject("binding_inventory")
        for pair in pairs:
            if not isinstance(pair, list) or len(pair) != 2:
                raise Reject("binding_pair")
            if len({(shape(topic, lang, w), len(WORDS.findall(w))) for w in pair}) != 1:
                raise Reject("binding_width")
            for word in pair:
                normalized = privacy.phrase_key(privacy.plain(word))
                if (lang, normalized) in seen:
                    raise Reject("binding_duplicate")
                seen.add((lang, normalized))
                terms[split].add(normalized)
                if topic == "age":
                    ages[split].add(roles.age_value(word, lang))
        if topic == "price" and {len(w) for p in pairs for w in p} != {3, 4, 5}:
            raise Reject("binding_range")
        if topic == "age":
            bands = Counter(label(lang, "AGE", w) for pair in pairs for w in pair)
            if bands != {f"[AGE_{band}]": size // 2 for band in roles.AGE_BANDS}:
                raise Reject("binding_range")
        for frame in frames_:
            if not isinstance(frame, str):
                raise Reject("binding_frame")
            variants(frame)
        if len(set(frames_)) != n:
            raise Reject("binding_duplicate")
        groups[key] = entry
    if len(groups) != len(LANGUAGES) * len(TYPES) * len(COUNTS):
        raise Reject("binding_inventory")
    if terms["train"] & terms["validation"] or ages["train"] & ages["validation"]:
        raise Reject("binding_split")
    return [groups[k] for k in sorted(groups)]


def variants(frame):
    markers = CHOICE.findall(frame)
    if (
        len(markers) != 2
        or markers[0] != markers[1][::-1]
        or any(not w.strip() or w != w.strip() or "@" in w or "%" in w for w in markers[0])
    ):
        raise Reject("binding_frame")
    # One template supplies two assignments, keeping the two values
    # in their original order. Swapping values separately yields all four rows.
    left = CHOICE.sub(r"\1", frame)
    right = CHOICE.sub(r"\2", frame)
    if left == right or any(
        s.count("@") != 1
        or s.count("%") != 1
        or s.index("@") > s.index("%")
        or re.search(r"[{}|~]", s)
        or s != s.strip()
        for s in (left, right)
    ):
        raise Reject("binding_frame")
    return left, right


def label(lang, kind, value):
    if kind == "KEEP":
        return value
    if kind == "AGE":
        n = roles.age_value(value, lang)
        if not 18 <= n <= 99:
            raise Reject("binding_age")
        return f"[AGE_{roles.AGE_BANDS[sum(n >= k for k in (30, 50, 70))]}]"
    if kind == "MONEY":
        if not re.fullmatch(r"[1-9][0-9]{2,4}", value):
            raise Reject("binding_money")
        return f"[MONEY_{privacy.MONEY_BANDS[len(value)]}]"
    return f"[{kind}_1]"


def reason_for(kind):
    return privacy.REASONS[2 if kind == "ETHNICITY" else roles.REASON[kind]]


def scope_for(topic):
    return "detector_only" if topic == "identity" else "pipeline"


def build(entry, index, pattern, terms, flip):
    lang, topic, split = (entry[k] for k in ("language", "topic", "split"))
    family = digest([EDITION, split, topic, index])[:16]
    group = digest([family, lang, sorted(terms)])[:20]
    pair = digest([family, lang, terms])[:20]
    kinds = TYPES[topic][::-1] if flip else TYPES[topic]
    start, mid, end = re.split(r"[@%]", pattern)
    text = target = start
    spans = []
    focuses = []
    reasons = []
    for kind, term, after in zip(kinds, terms, (mid, end), strict=True):
        reason = reason_for(kind)
        tag = label(lang, kind, term)
        focus = {"start": len(text), "end": len(text) + len(term), "kind": kind}
        if kind != "KEEP":
            spans.append(focus.copy())
            reasons.append(reason)
        focuses.append({**focus, "expected": tag, "reason": reason})
        text += term + after
        target += tag + after
    scope = scope_for(topic)
    row = {
        "scope": scope,
        "order": "reverse" if index in entry["reverse"] else "same",
        "id": digest([EDITION, lang, text])[:24],
        "text": text,
        "language": lang,
        "split": split,
        "topic": topic,
        "family": family,
        "group": group,
        "pair": pair,
        "focuses": focuses,
        "spans": spans,
        "reasons": reasons,
    }
    annotations(row)
    return row, target


def quartet(entry, index, pair):
    patterns = variants(entry["frames"][index])
    return [
        build(entry, index, pattern, terms, flip)
        for terms in (pair, pair[::-1])
        for flip, pattern in enumerate(patterns)
    ]


def frames(groups):
    for g in groups:
        count = 2 if g["split"] == "train" else 1
        options = g["pairs"]
        for index in range(len(g["frames"])):
            examples = []
            for j in range(count):
                pair = options[(count * index + j) % len(options)]
                examples.extend(quartet(g, index, pair))
            yield g, index, examples


def value(row, focus):
    return row["text"][focus["start"] : focus["end"]]


def check_quartet(rows):
    """No single value, position, text length or word multiset can resolve a group."""
    if (
        len(rows) != 4
        or len(
            {
                (r["group"], r["family"], r["split"], r["language"], r["topic"], r["order"])
                for r in rows
            }
        )
        != 1
    ):
        raise Reject("binding_group")
    if len({privacy.phrase_key(r["text"]) for r in rows}) != 4:
        raise Reject("binding_duplicate")
    bag = Counter(WORDS.findall(rows[0]["text"]))
    assignments = set()
    terms = set()
    pairs = defaultdict(list)
    kinds = TYPES[rows[0]["topic"]]
    for r in rows:
        text = r["text"]
        if len(text) != len(rows[0]["text"]) or Counter(WORDS.findall(text)) != bag:
            raise Reject("binding_multiset")
        focus = r["focuses"]
        if len(focus) != 2 or tuple(f["kind"] for f in focus) not in (kinds, kinds[::-1]):
            raise Reject("binding_roles")
        if r.get("scope") != scope_for(r["topic"]):
            raise Reject("binding_scope")
        if r.get("reasons") != [reason_for(f["kind"]) for f in focus if f["kind"] != "KEEP"]:
            raise Reject("binding_reasons")
        for f in focus:
            if f.get("reason") != reason_for(f["kind"]):
                raise Reject("binding_reasons")
            a, b = f["start"], f["end"]
            if (
                type(a) is not int
                or type(b) is not int
                or not 0 <= a < b <= len(text)
                or (a and re.match(r"\w", text[a - 1]))
                or re.match(r"\w", text[b : b + 1])
            ):
                raise Reject("binding_focus")
            term = value(r, f)
            if text.count(term) != 1 or f["expected"] != label(r["language"], f["kind"], term):
                raise Reject("binding_focus")
        if focus[0]["end"] >= focus[1]["start"] or r["spans"] != [
            {k: f[k] for k in ("start", "end", "kind")} for f in focus if f["kind"] != "KEEP"
        ]:
            raise Reject("binding_roles")
        annotations(r)
        order = tuple(value(r, f) for f in focus)
        pairs[r["pair"]].append(order)
        terms.update(order)
        assignments.add((order[0], focus[0]["kind"]))
    if (
        len(terms) != 2
        or assignments != {(t, k) for t in terms for k in kinds}
        or len(pairs) != 2
        or any(len(group) != 2 or group[0] != group[1] for group in pairs.values())
    ):
        raise Reject("binding_permutation")


def siblings(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    for q in groups.values():
        check_quartet(q)
        yield q


def proposals(path=DATA):
    seen = set()
    for _, _, examples in frames(inventory(path)):
        for i in range(0, len(examples), 4):
            check_quartet([r for r, _ in examples[i : i + 4]])
        for row, _ in examples:
            phrase = privacy.phrase_key(privacy.plain(row["text"]))
            if phrase in seen:
                raise Reject("binding_duplicate")
            seen.add(phrase)
        yield examples


def verify_identity_policy(row, target):
    """Only detector supervision. A perfect guess still cannot assert ethnicity.

    Run the production merger on the literal text. It may generalize the
    term to an origin or withhold the draft. Any other outcome needs review.
    """
    if target.count("[ETHNICITY_1]") != 1:
        raise Reject("binding_target")
    allowed = target.replace("[ETHNICITY_1]", "[ORIGIN_1]")
    try:
        validate_policy(row, allowed)
    except Reject as err:
        if str(err) != "unsupported_detail":
            raise Reject("binding_disclosure") from None
        return None
    return allowed


def review_frame(examples, *, outcomes=None):
    checks = []
    for r, target in examples:
        if r.get("scope") != scope_for(r["topic"]):
            raise Reject("binding_scope")
        # An explicit ethnic self-description and a document language may
        # use the very same word. Author spans for the detector only here.
        # The merged policy may withhold or generalize a perfect proposal.
        if r["topic"] == "identity":
            info = ticket(r)
            protected = [s.source(r["text"]) for s in annotations(r)]
            if info["target"] != target or residual([target]) or probe_hits([target], protected):
                raise Reject("binding_target")
            if not info["seed"]:
                response = verify_identity_policy(r, target)
                if outcomes is not None:
                    outcomes[r["split"]][r["id"]] = response
        else:
            info = privacy.review(r, target)
        if info["seed"]:
            raise Reject("binding_seed")
        checks.append({**info, "scope": r["scope"], "focuses": r["focuses"], "order": r["order"]})
    return {
        "id": digest([EDITION, [c["id"] for c in checks]])[:24],
        "binding": digest(checks),
        "checks": checks,
    }


def reviewed_by_frame(path=LEDGER, data=DATA):
    receipts = decisions(Path(path), expected_sha256=LEDGER_SHA256)
    reviewed_by = {}
    outcomes = {s: {} for s in COUNTS}
    split = {k: [] for k in COUNTS}
    for examples in proposals(data):
        proposal = review_frame(examples, outcomes=outcomes)
        receipt = receipts.pop(proposal["id"], None)
        if (
            not receipt
            or receipt["decision"] != "approve"
            or receipt["binding"] != proposal["binding"]
        ):
            raise Reject("binding_review")
        for r, _ in examples:
            if r["id"] in reviewed_by:
                raise Reject("binding_duplicate")
            reviewed_by[r["id"]] = receipt
            split[r["split"]].append(r)
    if receipts:
        raise Reject("review_unmatched")
    for s, rows in split.items():
        expected = 64 if s == "train" else 16
        if Counter((r["topic"], r["language"], r["order"]) for r in rows) != {
            (topic, lang, order): expected
            for topic in TYPES
            for lang in LANGUAGES
            for order in ("same", "reverse")
        }:
            raise Reject("binding_balance")
    if {name: digest(values) for name, values in outcomes.items()} != IDENTITY_POLICY:
        raise Reject("binding_policy_changed")
    check_separation(split)
    return split, reviewed_by


def check_separation(split):
    """All reads check both focus values, including unmarked controls and ages."""
    from evaluation.binding_overlap import separation

    a, b = split["train"], split["validation"]
    privacy.separate(a, b)
    try:
        separation(a, [r["text"] for r in b])
        separation(b, [r["text"] for r in a])
    except ValueError as err:
        raise Reject("binding_split") from err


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
