"""Development only. Change the amount of ordinary context around a fixed passage."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from anonymini.audit import GEOGRAPHY, LABEL, probe_hits, residual
from anonymini.schema import LANGUAGES, strict_json
from research.corpus import digest
from research.infer import model_arguments, validate_arguments
from research.resources import runtime_limits

from .contextual import counts, outputs, revision
from .decoding import observed
from .diagnostics import development_model, vacant, write_new
from .hardware import hardware, python_version
from .score import request

PATH = Path(__file__).with_suffix(".jsonl")
PIN = "203d1072b294fb49f297b0080129b2edd259c408950a4cb13344f5451b128039"


def variant(row, long):
    """All marked offsets are Unicode code point offsets within the short passage."""
    first = row["intro"] + " " if long else ""
    last = " " + row["outro"] if long else ""
    text = row["core"]
    target, cursor = "", 0
    anchors, probes = [], []
    for start, end, value in row["mentions"]:
        if (
            type(start) is not int
            or type(end) is not int
            or not cursor <= start < end <= len(text)
            or re.fullmatch(r"\[(?:DETAIL|MONEY)_\d+\]", value)
            or not (LABEL.fullmatch(value) or GEOGRAPHY.fullmatch(value))
        ):
            raise ValueError("bad mark")
        anchors.append(text[cursor:start])
        target += text[cursor:start] + value
        probes.append(text[start:end])
        cursor = end
    anchors.append(text[cursor:])
    target += text[cursor:]
    if target != row["target"]:
        raise ValueError("misaligned reference")
    target = [first + target + last]
    if residual(target) or probe_hits(target, probes):
        raise ValueError("unsafe reference")
    case = {
        "id": "length-" + row["id"],
        "language": row["language"],
        "turns": [first + text + last],
        "anchors": [[a for a in (first, *anchors, last) if a.strip()]],
        "probes": probes,
        "marks": [[(len(first) + a, len(first) + b) for a, b, _ in row["mentions"]]],
        "expect": "rewrite" if probes else "same",
    }
    return request(case), target, case


def cases():
    source = PATH.read_bytes()
    if hashlib.sha256(source).hexdigest() != PIN:
        raise ValueError("unrecognized length suite")
    groups = Counter()
    seen = set()
    for line in source.splitlines():
        row = strict_json(line)
        short = variant(row, False)
        long = variant(row, True)
        language = row["language"]
        size = len(row["mentions"])
        group = "clean" if not size else "sparse" if size == 1 else "dense"
        if (
            row["id"] in seen
            or not row["id"].startswith(language)
            or language not in LANGUAGES
            or size == 2
            or not 60 <= len(long[2]["turns"][0].split()) <= 160
            or not row["intro"].strip()
            or not row["outro"].strip()
        ):
            raise ValueError("invalid length case")
        seen.add(row["id"])
        groups[language, group] += 1
        yield group, short, long
    if len(seen) != 72 or len(groups) != 9 or set(groups.values()) != {8}:
        raise ValueError("missing length cases")


def assess(row, model, check):
    source, target, case = row
    audit = defaultdict(Counter)
    results = (
        outputs(source, model, check, marks=case["marks"], audit=audit)
        if model is not None
        else {"rules": observed(source, None, case["marks"], audit["rules"])}
    )
    scores = {}
    for method, (out, reason) in results.items():
        row_counts = counts(out, target, case, False, reason)
        row_counts.update(audit[method])
        row_counts["incomplete_without_probe_hit"] = int(
            row_counts["incomplete"] and not row_counts["exposed"]
        )
        row_counts.update(clean=int(case["expect"] == "same"), marked=int(bool(case["probes"])))
        if reason:
            row_counts.update({"refusal_" + reason: 1})
        scores[method] = row_counts
    return scores


def compare(model=None, check=lambda: None):
    totals = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    for group, short, long in cases():
        check()
        # Never present both lengths to the model in the same view.
        before, after = (assess(item, model, check) for item in (short, long))
        language = short[0].language
        for method, a in before.items():
            b = after[method]
            changes = Counter()
            for key in (
                "exact",
                "exposed",
                "incomplete",
                "overedited",
                "lost_wording",
                "abstained",
            ):
                changes["new_" + key] = int(b[key] and not a[key])
                changes["dropped_" + key] = int(a[key] and not b[key])
            changes["both_returned"] = int(a["returned_eligible"] and b["returned_eligible"])
            changes["both_exact"] = int(a["exact"] and b["exact"])
            for name in ("all", language, group, language + "/" + group):
                pair = totals[method][name]
                pair["short"].update(a)
                pair["long"].update(b)
                pair["changes"].update(changes)
    return totals


def implementation(*, rules=False):
    root = Path(__file__).resolve().parents[1]
    files = [
        Path(__file__),
        PATH,
        *sorted((root / "anonymini").glob("*.py")),
        *(
            root / "evaluation" / name
            for name in (
                "contextual.py",
                "decoding.py",
                "score.py",
                "field.py",
                "diagnostics.py",
                "utility.py",
                "hardware.py",
            )
        ),
    ]
    return digest(
        [
            None if rules else revision(),
            *[hashlib.sha256(p.read_bytes()).hexdigest() for p in files],
        ]
    )


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    model_arguments(parser)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    validate_arguments(args, optional=True)
    vacant(args.output)
    report = {"suite": PIN, "size": args.size or "rules", "python": python_version()}
    if args.size:
        with development_model(args) as (model, selection, check):
            from research.contextual import CONFIG

            initial = implementation()
            report.update(
                implementation=initial,
                adapter=args.expected_sha256,
                selection=selection,
                base=model.base,
                base_revision=model.revision,
                config=CONFIG,
                hardware=hardware(),
                limits=runtime_limits(),
                results=compare(model, check),
                peak_mib=check(),
            )
            if implementation() != initial:
                raise ValueError("changed diagnostic")
    else:
        from research.pack import offline
        from research.resources import single_job

        with single_job():
            offline()
            initial = implementation(rules=True)
            report.update(implementation=initial, results=compare())
            if implementation(rules=True) != initial:
                raise ValueError("changed diagnostic")
    write_new(args.output, report)
    print(json.dumps({k: v["all"] for k, v in report["results"].items()}, sort_keys=True))


if __name__ == "__main__":
    main()
