"""Paired ownership probes, for development only. The final speaker is the sole intervention."""

import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from anonymini.audit import probe_hits, residual
from anonymini.descriptions import NOUNS
from anonymini.schema import LANGUAGES, parse, strict_json
from research.corpus import digest
from research.infer import model_arguments, validate_arguments
from research.resources import single_job

from .attribution import Probe, implementation, measure, proposals
from .diagnostics import development_model, vacant, write_new
from .objects import Replay

PATH = Path(__file__).with_suffix(".jsonl")
PIN = "70a422ff314bec64d322ac1ff273a340c9dec9782c2139e1bee56ecd571b4442"
COUNTS = {"own": 4, "other": 4, "first": 1, "second": 1, "unclear": 2}


def paired(record):
    """The two initial mentions belong to two different known speakers.

    Retain the possessive and the entire claim around each noun. Unclear
    pronouns get no link, including when the last speaker changes.
    """
    if record.keys() != {"id", "language", "kind", "role", "context", "follow", "probes"}:
        raise ValueError("unexpected record")
    language, kind, role = record["language"], record["kind"], record["role"]
    context, clues = record["context"], record["probes"]
    if not isinstance(context, list) or any(
        not isinstance(item, list) or len(item) != 2 for item in context
    ):
        raise ValueError("invalid context")
    owners = [s for s, _ in context[:2]]
    if (
        language not in LANGUAGES
        or kind not in NOUNS
        or role not in COUNTS
        or len(context) != 3
        or sorted(owners) != ["A", "B"]
        or len(clues) != 2
        or len(set(clues)) != 2
        or any(not x.strip() for x in clues)
    ):
        raise ValueError("invalid contrast")
    for speaker in ("A", "B"):
        index = owners.index(speaker)
        resolved = {"own": index, "other": 1 - index, "first": 0, "second": 1, "unclear": None}[
            role
        ]
        turns, target, mentions, keep = [], [], [], []
        for i, (author, text) in enumerate([*context, (speaker, record["follow"])]):
            ordinal = (0, 1, None, resolved)[i]
            if ordinal is None:
                if "{" in text or "}" in text:
                    raise ValueError("unexpected mark")
                keep.append((i, 0, len(text), "ambiguous" if i == 3 else "claim"))
                expected = text
            else:
                if text.count("{") != 1 or text.count("}") != 1:
                    raise ValueError("missing mark")
                before, rest = text.split("{")
                phrase, after = rest.split("}")
                if not phrase or phrase.strip() != phrase or i < 2 and clues[i] not in phrase:
                    raise ValueError("invalid description")
                tag = f"[{kind}_{ordinal + 1}]"
                mentions.append((i, len(before), len(before) + len(phrase), tag))
                expected = before + tag + after
                text = before + phrase + after
            target.append(expected)
            turns.append({"speaker": author, "text": text})
        source = parse({"view": "shared", "language": language, "turns": turns})
        if residual(target) or probe_hits(target, clues):
            raise ValueError("unsafe target")
        yield Probe(source, target, mentions, keep, clues)


def cases():
    data = PATH.read_bytes()
    if hashlib.sha256(data).hexdigest() != PIN:
        raise ValueError("unexpected ownership set")
    groups = Counter()
    ids = set()
    seen = set()
    for raw in data.splitlines():
        row = strict_json(raw)
        pair = tuple(paired(row))
        text = tuple(t.text for t in pair[0].source.turns)
        if row["id"] in ids or text in seen:
            raise ValueError("duplicate ownership contrast")
        ids.add(row["id"])
        seen.add(text)
        groups[row["language"], row["role"]] += 1
        yield row["language"], row["role"], pair
    if groups != Counter({(lang, role): n for lang in LANGUAGES for role, n in COUNTS.items()}):
        raise ValueError("incomplete ownership contrasts")


def compare(model=None, check=lambda: None):
    totals = defaultdict(lambda: defaultdict(Counter))
    for lang, role, pair in cases():
        for method in ("rules", "first") if model is None else ("learned",):
            check()
            both = []
            for probe in pair:
                detector = model
                if method == "first":
                    groups, _ = proposals(probe)
                    detector = Replay({"turns": [t.text for t in probe.source.turns]}, groups)
                stats = measure(probe, detector)
                both.append(stats)
            combined = both[0] + both[1]
            combined.update(pairs=1, both_exact=int(combined["exact"] == 2))
            if role != "unclear":
                combined.update(
                    resolvable_pairs=1, both_link_cases_right=int(combined["link_cases_right"] == 2)
                )
            for group in ("all", lang, role):
                totals[group][method].update(combined)
    return totals


def fingerprint(rules):
    return digest(
        [implementation(rules=rules), PIN, hashlib.sha256(Path(__file__).read_bytes()).hexdigest()]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    model_arguments(parser)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    validate_arguments(args, optional=True)
    vacant(args.output)
    result = {
        "suite": PIN,
        "implementation": fingerprint(not args.size),
        "size": args.size or "rules",
    }
    if args.size:
        with development_model(args) as (model, selection, check):
            result.update(
                adapter=args.expected_sha256, selection=selection, results=compare(model, check)
            )
    else:
        from research.pack import offline

        with single_job():
            offline()
            result.update(results=compare())
    if (
        fingerprint(not args.size) != result["implementation"]
        or hashlib.sha256(PATH.read_bytes()).hexdigest() != PIN
    ):
        raise ValueError("changed ownership evaluation")
    write_new(args.output, result)


if __name__ == "__main__":
    main()
