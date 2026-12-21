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
from .field import REASONS
from .hardware import hardware, python_version
from .pairs import assess, kind
from .score import request

PATH = Path(__file__).with_suffix(".jsonl")
PIN = "e15c6d4a0017fac6827a8c6d461daf3f76e884951a2eb71c55646ccb55da5a98"
MARK = re.compile(r"\{([^{}|]+)\|([A-Z_]+_[1-9])(?:\|([^{}|]+))?\}")


# Follow-up references can repeat the revealing feature without its
# adjective, or use a different grammatical form. These are probes only.
FOLLOW_UP = {
    "object-en-03": "sundial",
    "object-en-06": "rhino",
    "object-en-12": "peacocks",
    "object-en-15": "staircase",
    "object-es-03": "sol",
    "object-es-06": "rinoceronte",
    "object-es-12": "pavos reales",
    "object-es-15": "escalera",
    "object-sv-03": "mässingssolen",
    "object-sv-06": "noshörningen",
    "object-sv-12": "påfåglar",
    "object-sv-15": "trappan",
}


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
    # Keep the full disclosing phrase and its narrowing noun. A repeated
    # generic word like "the chair" is assessed by coverage and links.
    initial = list(probes)
    if raw["language"] == "en":
        probes.extend(x.split()[-1] for x in initial)
    elif raw["language"] == "es":
        # "rayos de cobre" can survive as either "rayos" or "cobre".
        for x in initial:
            probes.append(x.split()[0])
            if " de " in x:
                probes.append(x.split()[-1])
    elif raw["id"] == "object-sv-15":
        probes.append("trappa")
    if feature := FOLLOW_UP.get(raw["id"]):
        if not any(i > 0 and feature in turns[i][a:b] for i, a, b, _ in mentions):
            raise ValueError("missing follow-up feature")
        probes.append(feature)
    probes = list(dict.fromkeys(probes))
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
    row = dict(
        raw, turns=turns, target=target, mentions=mentions, probes=probes, initial_probes=initial
    )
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
    if len(groups) != 9 or set(groups.values()) != {8} or not FOLLOW_UP.keys() <= seen:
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


def boundaries(anchors, predictions, turns=None):
    """Attribute misses before the merger. One prediction may straddle two descriptions."""
    result = Counter()
    if len(anchors) != len(predictions) or (turns is not None and len(turns) != len(anchors)):
        raise ValueError("unaligned boundary input")
    if any(isinstance(group, Reject) for group in predictions):
        # A partial view cannot be scored as if full-context processing ran.
        n = sum(map(len, anchors))
        return Counter(anchors=n, raw_unscored=n)
    for i, (expected, predicted) in enumerate(zip(anchors, predictions, strict=True)):
        for mark in expected:
            result["anchors"] += 1
            hits = [s for s in predicted if s.overlaps(mark)]
            if not hits:
                key = "no_span"
            elif hits == [mark]:
                key = "complete"
            elif any(s.kind != mark.kind for s in hits):
                key = "wrong_type"
            elif (
                turns is not None
                and mark.kind == "DETAIL"
                and len(hits) == 1
                and hits[0].start < mark.start
                and hits[0].end == mark.end
                and re.fullmatch(
                    r"(?:my|your|our|his|her|their|min|mitt|mina|din|ditt|dina|hans|hennes|vår|vårt|våra|deras|sin|sitt|sina|er|ert|era|mis?|tus?|sus?|nuestr[oa]s?|vuestr[oa]s?) +",
                    turns[i][hits[0].start : mark.start],
                    re.I,
                )
            ):
                key = "possessive"
            elif any(s.start < mark.start or s.end > mark.end for s in hits):
                key = "overextended"
            else:
                key = "fragment"
            result["raw_" + key] += 1
    return result


def observed_strategies(view, model, check, *, ablate=False):
    from research.contextual import strategies

    try:
        return strategies(view, model, check, ablate=ablate)
    except Reject as exc:
        if str(exc) not in REASONS:
            raise
        names = ["greedy", "contextual"]
        if ablate:
            names += ["legal", "bounded", "extended", "bounded_context"]
        return {n: [Reject(str(exc)) for _ in view.turns] for n in names}


def compare(model=None, check=lambda: None):
    totals = defaultdict(lambda: defaultdict(Counter))
    for row, anchors in cases():
        check()
        if model is None:
            variants = {"rules": None, "oracle": anchors}
        else:
            variants = observed_strategies(request(row), model, check)
        for method, groups in variants.items():
            reasons = Counter()
            detector = None if groups is None else Replay(row, groups)
            counts = assess(row, detector, reasons=reasons)
            counts.update({"refusal_" + k: n for k, n in reasons.items()})
            if groups is not None and method != "oracle":
                counts.update(boundaries(anchors, groups, row["turns"]))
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
