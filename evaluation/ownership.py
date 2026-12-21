"""Paired ownership probes, for development only. The final speaker is the sole intervention."""

import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from anonymini.__main__ import _Once
from anonymini.audit import probe_hits, residual
from anonymini.descriptions import NOUNS
from anonymini.schema import LANGUAGES, Reject, checked, parse, strict_json
from research.corpus import digest
from research.infer import model_arguments, validate_arguments
from research.resources import runtime_limits

from .attribution import Probe, implementation, measure, proposals
from .decoding import CONTEXT_CONFIG
from .diagnostics import development_model, result_path, rules_session, write_new
from .hardware import hardware, python_version
from .objects import Replay, boundaries, observed_strategies

PATH = Path(__file__).with_suffix(".jsonl")
PIN = "70a422ff314bec64d322ac1ff273a340c9dec9782c2139e1bee56ecd571b4442"
COUNTS = {"own": 4, "other": 4, "first": 1, "second": 1, "unclear": 2}


def paired(record):
    """The two initial mentions belong to two different known speakers.

    Retain the possessive and the entire claim around each noun. Unclear
    pronouns get no link, including when the last speaker changes.
    """
    if not isinstance(record, dict) or record.keys() != {
        "id",
        "language",
        "kind",
        "role",
        "context",
        "follow",
        "probes",
    }:
        raise ValueError("unexpected record")
    language, kind, role = record["language"], record["kind"], record["role"]
    context, clues = record["context"], record["probes"]
    if not isinstance(clues, list) or any(
        not isinstance(s, str) or not s.strip()
        for s in [record["id"], language, role, kind, record["follow"], *clues]
    ):
        raise ValueError("invalid field")
    if not isinstance(context, list) or any(
        not isinstance(item, list)
        or len(item) != 2
        or any(not isinstance(x, str) or not x.strip() for x in item)
        for item in context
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
                for a, b in ((0, len(before)), (len(before) + len(phrase), len(text))):
                    if any(c.isalnum() for c in text[a:b]):
                        keep.append((i, a, b, "claim" if i == 3 else "context"))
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


def raw_turns(gold, groups, turns):
    """Count raw anchor and unmarked turns once, outside identity assignment.

    The last turn can be a generic phrase requiring a link. Report its
    tagger output separately, never as a required single-turn detection.
    """
    if not len(gold) == len(groups) == len(turns) == 4:
        raise ValueError("misaligned ownership turns")
    if any(isinstance(g, Reject) for g in groups):
        return Counter(raw_pairs_unscored=1)
    counts = Counter(raw_pairs_scored=1)
    for i, (expected, observed, text) in enumerate(zip(gold, groups, turns, strict=True)):
        truth = set(checked(text, expected))
        guesses = set(checked(text, observed))
        if i == 3 and truth:
            counts.update(
                raw_follow_turns=1,
                raw_follow_tagged=int(any(s.overlaps(t) for s in guesses for t in truth)),
                raw_follow_aligned=int(guesses == truth),
                raw_follow_extra_spans=sum(not any(s.overlaps(t) for t in truth) for s in guesses),
            )
            continue
        fp = len(guesses - truth)
        counts.update(
            raw_tp=len(guesses & truth),
            raw_fn=len(truth - guesses),
            raw_fp=fp,
            raw_extra_spans=sum(not any(s.overlaps(t) for t in truth) for s in guesses),
        )
        counts[f"raw_turn_{i}_tp"] += len(guesses & truth)
        counts[f"raw_turn_{i}_fn"] += len(truth - guesses)
        counts[f"raw_turn_{i}_fp"] += fp
        counts[f"raw_turn_{i}_exact"] += int(truth == guesses)
        if not truth:
            counts["raw_clean_turns"] += 1
            counts["raw_clean_turns_changed"] += int(bool(guesses))
    return counts


def compare(model=None, check=lambda: None):
    totals = defaultdict(lambda: defaultdict(Counter))
    for lang, role, pair in cases():
        check()
        # These decoders see only the same ordered texts and language.
        # The merger and renderer always run twice with the actual speakers.
        turns = [t.text for t in pair[0].source.turns]
        anchors, full = proposals(pair[0])
        if model is None:
            variants = {"rules": None, "first": anchors}
        else:
            variants = observed_strategies(pair[0].source, model, check, ablate=True)
            variants["learned"] = variants.pop("greedy")
        for method, groups in variants.items():
            both = []
            for probe in pair:
                detector = Replay({"turns": turns}, groups) if groups is not None else None
                stats = measure(
                    probe,
                    detector,
                    follow_turn=3 if role != "unclear" else None,
                    anchors_only=role == "unclear",
                )
                both.append(stats)
            combined = Counter()
            for stats in both:
                combined.update(stats)
            if model is not None:
                # One boundary audit per two-direction pair, before any identity assignment.
                combined.update(boundaries(anchors, groups, turns))
                combined.update(raw_turns(full, groups, turns))
            combined.update(
                pairs=1,
                both_exact=int(combined["exact"] == 2),
                one_exact=int(combined["exact"] == 1),
                both_returned=int(combined["returned"] == 2),
                both_wording_kept=int(combined["unmarked_wording_kept"] == 2),
            )
            if role != "unclear":
                combined.update(
                    resolvable_pairs=1,
                    both_link_cases_right=int(combined["link_cases_right"] == 2),
                    both_follow_right=int(combined["follow_link_right"] == 2),
                )
            for group in ("all", lang, role, f"{lang}/{role}"):
                totals[group][method].update(combined)
    return totals


def fingerprint(rules):
    root = Path(__file__).resolve().parents[1]
    return digest(
        [
            implementation(rules=rules),
            PIN,
            *[
                hashlib.sha256((root / f).read_bytes()).hexdigest()
                for f in (
                    "evaluation/ownership.py",
                    "research/infer.py",
                    "research/resources.py",
                    "research/qwen.py",
                    "research/mbert.py",
                )
            ],
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    model_arguments(parser)
    parser.add_argument("--output", type=Path, required=True, action=_Once)
    args = parser.parse_args()
    validate_arguments(args, optional=True)
    result_path(args)

    def collect(model, check):
        initial = fingerprint(model is None)
        result = {
            "suite": PIN,
            "implementation": initial,
            "size": args.size or "rules",
            "python": python_version(),
            "hardware": hardware(),
            "limits": runtime_limits(),
            "decoder": CONTEXT_CONFIG if args.size else None,
            "results": compare(model, check),
            "peak_mib": check(),
        }
        if (
            fingerprint(model is None) != initial
            or hashlib.sha256(PATH.read_bytes()).hexdigest() != PIN
        ):
            raise ValueError("changed ownership evaluation")
        return result

    if args.size:
        with development_model(args) as (model, selection, check):
            result = collect(model, check)
            result.update(
                adapter=args.expected_sha256,
                selection=selection,
                base=model.base,
                base_revision=model.revision,
            )
    else:
        with rules_session(args) as check:
            result = collect(None, check)
    write_new(args.output, result)


if __name__ == "__main__":
    main()
