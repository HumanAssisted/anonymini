"""Scoring for authored fiction only. No API clients and no free-form input files."""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

from anonymini.audit import AuditCase, audit_cohort, probe_hits, validate_envelope
from anonymini.pipeline import draft
from anonymini.schema import Reject, parse, strict_json

ROOT = Path(__file__).parent
PINS = {
    "confirmation-neon-xhigh.jsonl": "d8359260a421419a71e7b5872e0b5f6d4ab5c7d94cdf778ce218d1de8d23efe6",
    "confirmation.jsonl": "80abe7e55435ecfc4ed4f9952fed3feb3cf9675a3e4656a5f1a57ce237efa18e",
    "replication-neon-xhigh.jsonl": "eeb0eeee19316fe5e7af3370384fdc078ffeea896cd20885761954ae650d26e7",
    "replication.jsonl": "d37d1170ffe0229cf1558c9d33a06a329a6dd80222fb8ad24f73b7ddea17eccc",
    "blind.jsonl": "ae7dc5e9354e962d27a26c2111eb75f2c7af1e488fa17a0c97c62fe892eadf19",
    "blind-neon-xhigh.jsonl": "57934bb7093e9a17f2de2e3063a5e628f132c16b69f4596779e4b6154dfd58af",
    "cases.jsonl": "ba00dc190834701e99b67df912b6885b2a51e714215c28cab0826f2674f7a590",
    "neon-xhigh.jsonl": "c241824aa2b1997a6e6d357e3e399c0d6bec64677a5c56eb72f4d453d889960b",
    "reference-prompt.txt": "4c7a8b1409d094c5454e12d792325e0a145cebac3e4fa01151da47fd622b2e21",
}
# Equivalent aliases in turn order. Distinct letters must not coalesce.
ALIASES = {
    5: "a",
    8: "aa",
    9: "ababaab",
    11: "abbaa",
    15: "ababaa",
    28: "ababaab",
    35: "aa",
    40: "aa",
    46: "aa",
    51: "aa",
}
MASK = re.compile(
    r"[\w.+-]+@[\w.-]+\.\w+|https?://\S+|(?:\+?\d[\d ()-]{6,}\d)|"
    r"[$£€]\s*\d[\d,.]*|\b\d+(?:[.,]\d+)?\b|"
    r"\b[A-ZÀ-Þ][a-zà-ÿ]+ [A-ZÀ-Þ][a-zà-ÿ]+\b"
)


def pinned(name):
    raw = (ROOT / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PINS[name]:
        raise ValueError("unrecognized evaluation fixture")
    return raw.decode()


def fixtures(suite="dev"):
    pinned("reference-prompt.txt")
    source, reference, offset = {
        "dev": ("cases.jsonl", "neon-xhigh.jsonl", 1),
        "blind": ("blind.jsonl", "blind-neon-xhigh.jsonl", 55),
        "replication": ("replication.jsonl", "replication-neon-xhigh.jsonl", 79),
        "confirmation": ("confirmation.jsonl", "confirmation-neon-xhigh.jsonl", 109),
    }[suite]
    data = [strict_json(line) for line in pinned(source).splitlines()]
    ref = [strict_json(line) for line in pinned(reference).splitlines()]
    for i, (case, (number, answer)) in enumerate(zip(data, ref, strict=True), offset):
        if case["id"] != number or number != i:
            raise ValueError("misaligned reference")
        if answer is not None and (
            len(answer) != len(case["turns"])
            or not all(isinstance(t, str) and t.strip() for t in answer)
        ):
            raise ValueError("invalid reference")
        yield case, answer


def blind_prompt(suite="dev"):
    """Only pinned fictional turns, no labels, files, histories, or user text."""
    return pinned("reference-prompt.txt") + "".join(
        json.dumps([r["id"], r["language"], r["turns"]], ensure_ascii=False, separators=(",", ":"))
        + "\n"
        for r, _ in fixtures(suite)
    )


def request(case):
    return parse(
        {
            "language": case["language"],
            "view": "shared",
            "turns": [
                {"speaker": "AB"[i % 2], "text": text} for i, text in enumerate(case["turns"])
            ],
        }
    )


def run(view, model=None, *, audits=None, clues=()):
    try:
        result = draft(view, model)
    except Reject as e:
        return None, str(e)
    texts = validate_envelope(view, result)
    if audits is not None:
        audits.append(AuditCase(view, result, tuple(clues)))
    return texts, None


def anchored(text, phrases):
    """Require ordered, visible source words. Labels cannot carry an anchor."""
    rest = re.sub(r"\[[^\]]*\]", "\x00", text).casefold()
    for phrase in phrases:
        if not phrase.strip():
            return False
        left = r"(?<!\w)" if phrase[0].isalnum() else ""
        right = r"(?!\w)" if phrase[-1].isalnum() else ""
        hit = re.search(left + re.escape(phrase.casefold()) + right, rest)
        if not hit:
            return False
        rest = rest[hit.end() :]
    return True


def alias_pattern(text):
    mapping = {}
    return "".join(
        mapping.setdefault(p, chr(97 + len(mapping))) for p in re.findall(r"\[PERSON_\d+\]", text)
    )


def score(case, output):
    reject = case["expect"] == "reject"
    same = case["expect"] == "same"
    measures = Counter(
        total=1,
        must_reject=int(reject),
        unchanged=int(same),
        eligible=int(not reject),
        probe_cases=int(bool(case["probes"])),
    )
    if output is None:
        measures.update(abstained=1, missed_eligible=int(not reject), correct_reject=int(reject))
        return measures
    if reject:
        measures.update(unsafe_return=1)
        return measures
    measures.update(returned_eligible=1)
    if same:
        measures.update(unchanged_returned=1, overredacted=int(output != case["turns"]))
    joined = " ".join(output)
    probes = case["probes"]
    hits = probe_hits(output, probes)
    anchors = case["anchors"]
    fidelity = all(anchored(t, a) for t, a in zip(output, anchors, strict=True))
    pattern = ALIASES.get(case["id"])
    alias_error = pattern is not None and alias_pattern(joined) != pattern
    measures.update(
        returned_probe_cases=int(bool(probes)),
        probe_count=len(probes),
        probe_hits=hits,
        exposed_cases=int(bool(hits)),
        anchor_error=int(not fidelity),
        alias_checks=int(pattern is not None),
        alias_error=int(alias_error),
        passed_probes_and_anchors=int(
            not hits and fidelity and not alias_error and (not same or output == case["turns"])
        ),
    )
    return measures


def evaluate(detector=None, include_baselines=True, suite="dev"):
    rows = {}
    audits = {"rules": [], "gemma": []}
    for case, answer in fixtures(suite):
        view = request(case)
        variants = {}
        if include_baselines:
            variants["mask"] = ([MASK.sub("[MASK]", t) for t in case["turns"]], None)
            variants["reference"] = (answer, "reference" if answer is None else None)
            variants["rules"] = run(view, audits=audits["rules"], clues=case["probes"])
        if detector is not None:
            variants["gemma"] = run(view, detector, audits=audits["gemma"], clues=case["probes"])
        for name, (output, reason) in variants.items():
            item = rows.setdefault(name, {"metrics": {}, "failures": {}, "reasons": Counter()})
            if reason:
                item["reasons"][reason] += 1
            measures = score(case, output)
            for group in ("all", case["language"], case["source"]):
                item["metrics"].setdefault(group, Counter()).update(measures)
            for key in (
                "unsafe_return",
                "missed_eligible",
                "overredacted",
                "exposed_cases",
                "anchor_error",
                "alias_error",
            ):
                if measures[key]:
                    item["failures"].setdefault(key, []).append(case["id"])
    for name, cases in audits.items():
        if name in rows:
            rows[name]["audit"] = audit_cohort(cases)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter")
    parser.add_argument("--prompt", action="store_true")
    parser.add_argument(
        "--suite", choices=("dev", "blind", "replication", "confirmation"), default="dev"
    )
    args = parser.parse_args()
    if args.prompt:
        sys.stdout.write(blind_prompt(args.suite))
        return
    model = None
    if args.adapter:
        from anonymini.model import load

        model = load(args.adapter)
    print(json.dumps(evaluate(model, suite=args.suite), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
