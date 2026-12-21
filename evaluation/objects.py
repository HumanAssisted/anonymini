"""Post-selection object probes. The oracle marks initial descriptions only, never links."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from anonymini.audit import probe_hits, residual
from anonymini.descriptions import NOUNS
from anonymini.schema import LANGUAGES, Reject, Span, strict_json
from research.corpus import digest
from research.infer import model_arguments, validate_arguments
from research.resources import runtime_limits

from .contextual import revision
from .diagnostics import development_model, vacant, write_new
from .hardware import hardware, python_version
from .pairs import assess, kind
from .score import request

PATH = Path(__file__).with_suffix(".jsonl")
PIN = "e15c6d4a0017fac6827a8c6d461daf3f76e884951a2eb71c55646ccb55da5a98"
MARK = re.compile(r"\{([^{}|]+)\|([A-Z_]+_[1-9])(?:\|([^{}|]+))?\}")


def decode(raw):
    """Each third field contains a distinctive fragment of a first mention."""
    turns, target, mentions, probes, anchors = [], [], [], [], []
    labels = set()
    for i, turn in enumerate(raw["turns"]):
        source = result = ""
        cursor = 0
        group = []
        for found in MARK.finditer(turn):
            phrase, label, fragment = found.groups()
            value = "[" + label + "]"
            if kind(value) not in NOUNS or phrase.strip() != phrase:
                raise ValueError("invalid noun")
            source += turn[cursor : found.start()]
            result += turn[cursor : found.start()]
            a, b = len(source), len(source) + len(phrase)
            mentions.append((i, a, b, value))
            if fragment is not None:
                if fragment not in phrase or value in labels:
                    raise ValueError("invalid distinctive phrase")
                group.append(Span(a, b, "DETAIL"))
                probes.append(fragment)
                labels.add(value)
            elif value not in labels:
                raise ValueError("unknown referent")
            source += phrase
            result += value
            cursor = found.end()
        turns.append(source + turn[cursor:])
        target.append(result + turn[cursor:])
        anchors.append(group)
    i, claim = raw["claim"]
    if (
        not (2 <= len(turns) <= 4 and 0 <= i < len(turns))
        or not claim.strip()
        or turns[i].count(claim) != 1
        or target[i].count(claim) != 1
        or any(re.search(r"[\[\]{}|]", text) for text in turns)
        or bool(probes) == (raw["task"] == "control")
        or residual(target)
        or probe_hits(target, probes)
    ):
        raise ValueError("invalid object contrast")
    if "open_turn" in raw:
        j = raw["open_turn"]
        if not (0 <= j < len(turns) and len(labels) >= 2 and turns[j] == target[j]):
            raise ValueError("invalid ambiguity control")
    row = dict(raw, turns=turns, target=target, mentions=mentions, probes=probes)
    request(row)
    return row, anchors


def cases():
    raw = PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("unrecognized object probes")
    groups = Counter()
    seen = set()
    for line in raw.splitlines():
        row, anchors = decode(strict_json(line))
        if (
            row["id"] in seen
            or row["language"] not in LANGUAGES
            or row["task"] not in {"craft", "open", "control"}
        ):
            raise ValueError("invalid object probe")
        seen.add(row["id"])
        groups[row["language"], row["task"]] += 1
        yield row, anchors
    if len(groups) != 9 or set(groups.values()) != {8}:
        raise ValueError("missing object probes")


class Replay:
    def __init__(self, row, groups):
        self.inputs = iter(zip(row["turns"], groups, strict=True))

    def detect(self, text):
        original, spans = next(self.inputs)
        if text != original:
            raise ValueError("wrong turn")
        if isinstance(spans, Reject):
            raise Reject(str(spans))
        return list(spans)


def boundaries(anchors, predictions):
    """Attribute misses before the merger. One prediction may straddle two descriptions."""
    result = Counter()
    for expected, predicted in zip(anchors, predictions, strict=True):
        for mark in expected:
            result["anchors"] += 1
            if isinstance(predicted, Reject):
                result["raw_unscored"] += 1
                continue
            hits = [s for s in predicted if s.overlaps(mark)]
            if not hits:
                key = "no_span"
            elif hits == [mark]:
                key = "complete"
            elif any(s.kind != "DETAIL" for s in hits):
                key = "wrong_type"
            elif any(s.start < mark.start or s.end > mark.end for s in hits):
                key = "overextended"
            else:
                key = "fragment"
            result["raw_" + key] += 1
    return result


def compare(model=None, check=lambda: None):
    totals = defaultdict(lambda: defaultdict(Counter))
    for row, anchors in cases():
        check()
        if model is None:
            variants = {"rules": None, "oracle": anchors}
        else:
            from research.contextual import strategies

            variants = strategies(request(row), model, check)
        for method, groups in variants.items():
            reasons = Counter()
            detector = None if groups is None else Replay(row, groups)
            counts = assess(row, detector, reasons=reasons)
            counts.update({"refusal_" + k: n for k, n in reasons.items()})
            if groups is not None and method != "oracle":
                counts.update(boundaries(anchors, groups))
            for name in ("all", row["language"], row["task"], row["language"] + "/" + row["task"]):
                totals[method][name].update(counts)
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
                "pairs.py",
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
