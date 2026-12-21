"""Scoring for authored fiction only. No API clients and no free-form input files."""

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

from anonymini.audit import AuditCase, audit_cohort, probe_hits, validate_envelope
from anonymini.pipeline import draft
from anonymini.schema import Reject, parse, strict_json

from .field import REASONS

ROOT = Path(__file__).parent
SUITES = ("dev", "blind", "replication", "confirmation", "challenge", "transfer")
BY_LANGUAGE = {"challenge", "transfer"}
PINS = {
    "generalization.jsonl": "72d5bcef834cb917ffc6c98fe85789eea146122797026b38c717202bb6847742",
    "utility.jsonl": "0feb888b936afffd20bb83bbe1c59a1db3879dc0557c0ba300007ca7624c033e",
    "transfer.jsonl": "4a58f0aa484f54d9f460d63257d57a68093cbbe6a51344b1e5d1853452862d7b",
    "transfer-neon-xhigh.jsonl": "28bbf09b18d452e004e334bdc0f97a779c767376483b3a7d5281bf267c605c0e",
    "challenge-prompt.txt": "268ae85b43d5814c7d008e355934c96fdee4d539f929e7c049c16f76400460a9",
    "challenge.jsonl": "fbc631d9be65b52adfaa8962a8bc854c807cbca734e47c287606d7517dc145dc",
    "challenge-neon-xhigh.jsonl": "bdf42445618f50e4122ae67dcc34304d49e47464714b7187ec00d6ea9fcd2a9f",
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
    pinned("challenge-prompt.txt" if suite in BY_LANGUAGE else "reference-prompt.txt")
    source, reference, offset = {
        "dev": ("cases.jsonl", "neon-xhigh.jsonl", 1),
        "blind": ("blind.jsonl", "blind-neon-xhigh.jsonl", 55),
        "replication": ("replication.jsonl", "replication-neon-xhigh.jsonl", 79),
        "confirmation": ("confirmation.jsonl", "confirmation-neon-xhigh.jsonl", 109),
        "challenge": ("challenge.jsonl", "challenge-neon-xhigh.jsonl", 145),
        "transfer": ("transfer.jsonl", "transfer-neon-xhigh.jsonl", 253),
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


def blind_prompt(suite="dev", language=None):
    """Only pinned fictional turns, no labels, files, histories, or user text."""
    if language is not None and (suite not in BY_LANGUAGE or language not in {"en", "sv", "es"}):
        raise ValueError("per-language requests are only available for challenge and transfer")
    name = "challenge-prompt.txt" if suite in BY_LANGUAGE else "reference-prompt.txt"
    return pinned(name) + "".join(
        json.dumps([r["id"], r["language"], r["turns"]], ensure_ascii=False, separators=(",", ":"))
        + "\n"
        for r, _ in fixtures(suite)
        if language is None or r["language"] == language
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
        # Only policy refusals count. A broken model or an invalid output
        # envelope must abort a replay, never earn credit for withholding.
        if str(e) not in REASONS:
            raise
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


def actor_sequence(turns):
    """Compare mentions by their position in each turn, independent of ID choice."""
    mapping = {}
    return [
        "".join(
            mapping.setdefault(p, chr(97 + len(mapping)))
            for p in re.findall(r"\[PERSON_[1-9]\d*\]", text)
        )
        for text in turns
    ]


def alias_pattern(text):
    return actor_sequence([text])[0]


def proportion(successes, n):
    """Descriptive Wilson interval. Synthetic cases are not a population sample."""
    if not 0 <= successes <= n or n <= 0:
        raise ValueError("invalid denominator")
    p = successes / n
    z = 1.959963984540054
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {
        "numerator": successes,
        "denominator": n,
        "rate": round(p, 5),
        "wilson_95": [round(max(0, center - half), 5), round(min(1, center + half), 5)],
    }


def rates(counts):
    """Show both exposure among returns and successful coverage over all requests."""
    pairs = {
        "eligible_coverage": ("returned_eligible", "eligible"),
        "eligible_pass": ("passed_probes_and_anchors", "eligible"),
        "exposure_among_probed_returns": ("exposed_cases", "returned_probe_cases"),
        "returned_without_listed_clues": ("returned_without_hits", "probe_cases"),
        "missing_wording_among_returns": ("anchor_error", "returned_eligible"),
        "consistent_actor_returns": ("consistent_aliases", "alias_cases"),
        "exact_unchanged": ("unchanged_verbatim", "unchanged"),
        "required_refusals": ("correct_reject", "must_reject"),
    }
    return {
        key: proportion(counts.get(numerator, 0), counts[denominator])
        for key, (numerator, denominator) in pairs.items()
        if counts.get(denominator, 0)
    }


def score(case, output):
    reject = case["expect"] == "reject"
    same = case["expect"] == "same"
    pattern = ALIASES.get(case["id"])
    by_turn = case.get("people", [])
    check_alias = pattern is not None or bool(by_turn)
    measures = Counter(
        alias_cases=int(check_alias),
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
    probes = case["probes"]
    hits = probe_hits(output, probes)
    anchors = case["anchors"]
    fidelity = all(anchored(t, a) for t, a in zip(output, anchors, strict=True))
    alias_error = (
        actor_sequence(output) != by_turn
        if by_turn
        else pattern is not None and alias_pattern(" ".join(output)) != pattern
    )
    measures.update(
        returned_probe_cases=int(bool(probes)),
        probe_count=len(probes),
        probe_hits=hits,
        exposed_cases=int(bool(hits)),
        anchor_error=int(not fidelity),
        alias_checks=int(check_alias),
        consistent_aliases=int(check_alias and not alias_error),
        returned_without_hits=int(bool(probes) and not hits),
        unchanged_verbatim=int(same and output == case["turns"]),
        alias_error=int(alias_error),
        passed_probes_and_anchors=int(
            not hits and fidelity and not alias_error and (not same or output == case["turns"])
        ),
    )
    return measures


def reading_pairs(observations):
    """Score a person's name and its ordinary meaning as one paired decision.

    The same word occurs in separate views. An eligible abstention fails
    that half. The scorer never supplies either meaning or the pair to a
    detector, and never reads state from one conversation into another.
    """
    pairs = {}
    for language, focus, position, expect, passed in observations:
        pair = pairs.setdefault((language, focus), {})
        if expect not in ("rewrite", "same") or expect in pair:
            raise ValueError("invalid pair")
        pair[expect] = (position, passed)
    summary = {}
    for (lang, _), pair in pairs.items():
        if set(pair) != {"rewrite", "same"}:
            raise ValueError("missing paired case")
        position, sensitive = pair["rewrite"]
        control, ordinary = pair["same"]
        if position not in {"initial", "medial"} or control != "ordinary":
            raise ValueError("mismatched paired case")
        for key in ("all", lang, position):
            c = summary.setdefault(key, Counter())
            c.update(
                pairs=1,
                name_case_pass=int(sensitive),
                ordinary_unchanged=int(ordinary),
                both_pass=int(sensitive and ordinary),
            )
    return summary


def monitored(rows, check):
    """Permit bounded local experiments to stop even during long legacy suites."""
    for index, row in enumerate(rows):
        if check is not None and index % 16 == 0:
            check()
        yield row


def evaluate(detector=None, include_baselines=True, suite="dev", *, check=None):
    rows = {}
    observations = {}
    audits = {"rules": [], "gemma": []}
    for case, answer in monitored(fixtures(suite), check):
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
            groups = ["all", case["language"], case["source"]]
            if suite == "transfer":
                groups.append(case["slice"])
                if case["focus"]:
                    observations.setdefault(name, []).append(
                        (
                            case["language"],
                            case["focus"],
                            case["slice"],
                            case["expect"],
                            bool(measures["passed_probes_and_anchors"]),
                        )
                    )
            for group in groups:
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
    for name, pairs in observations.items():
        rows[name]["paired_readings"] = reading_pairs(pairs)
    for name, cases in audits.items():
        if name in rows:
            rows[name]["audit"] = audit_cohort(cases)
    for item in rows.values():
        item["rates"] = {
            key: rates(value)
            for key, value in item["metrics"].items()
            if key in ("all", "sv", "en", "es") or (suite == "transfer" and key != suite)
        }
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter")
    parser.add_argument("--prompt", action="store_true")
    parser.add_argument("--language", choices=("en", "sv", "es"))
    parser.add_argument(
        "--suite",
        choices=SUITES,
        default="dev",
    )
    args = parser.parse_args()
    if args.language and (not args.prompt or args.suite not in BY_LANGUAGE):
        parser.error("--language requires --prompt with challenge or transfer")
    if args.prompt:
        sys.stdout.write(blind_prompt(args.suite, args.language))
        return
    model = None
    if args.adapter:
        from anonymini.model import load

        model = load(args.adapter)
    print(json.dumps(evaluate(model, suite=args.suite), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
