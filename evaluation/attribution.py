"""Attribute errors on reviewed development conversations without providing identities.

First-mention and full-span interventions supply coarse tags to the standard merger.
They do not supply a rendered label, antecedent, ambiguity decision or reference map.
The learned strategies share each turn's logits. No record text leaves the scorer.
Cross-turn and within-turn relations have separate denominators. Literal exposure
is a probe indicator. It can miss lowercase follow-up features. Track incomplete
edit coverage even on returns without probe hits. Follow-up clues can be distinctive features or names.
Incomplete edit coverage includes missed generic references separately.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from anonymini.__main__ import _Once
from anonymini.audit import probe_hits
from anonymini.descriptions import NOUNS
from anonymini.pipeline import _trace_draft
from anonymini.schema import Reject, Span, View, checked
from research.corpus import digest
from research.dialogues import LEDGER, reviewed, view
from research.infer import model_arguments, validate_arguments
from research.resources import runtime_limits

from . import objects
from .contextual import clue as clue
from .contextual import clues_for
from .decoding import coverage
from .diagnostics import development_model, result_path, rules_session, write_new
from .field import REASONS, effective_edits
from .hardware import hardware, python_version
from .pairs import collateral, kind, link_scores
from .score import request


@dataclass(frozen=True)
class Probe:
    source: View
    target: list
    mentions: list
    # Each item is a turn, a source interval, and a reason to retain it.
    preserve: list
    clues: list


def examples(*, validation_only=False):
    for split, rows in reviewed().items():
        if validation_only and split != "validation":
            continue
        for row in rows:
            target = [t["target"] for t in row["turns"]]
            mentions, preserve, clues = [], [], []
            seen = set()
            for index, turn in enumerate(row["turns"]):
                for item in turn["mentions"]:
                    a, b, refs = item["start"], item["end"], item["referents"]
                    if item["action"] == "replace":
                        mentions.append((index, a, b, refs[0]))
                        for phrase in clues_for(refs[0], turn["text"][a:b], refs[0] not in seen):
                            if not probe_hits(target, [phrase]):
                                clues.append(phrase)
                        seen.add(refs[0])
                    else:
                        keep = "ambiguous" if len(refs) > 1 else "preserved"
                        preserve.append((index, a, b, keep))
            yield "dialogues_" + split, Probe(view(row), target, mentions, preserve, clues)
    if validation_only:
        return
    for row, anchors in objects.cases():
        i, fragment = row["claim"]
        start = row["turns"][i].index(fragment)
        keep = [(i, start, start + len(fragment), "claim")]
        if "open_turn" in row:
            j = row["open_turn"]
            keep.append((j, 0, len(row["turns"][j]), "ambiguous"))
        probe = Probe(request(row), row["target"], row["mentions"], keep, row["probes"])
        if proposals(probe)[0] != anchors:
            raise ValueError("inconsistent first mentions")
        yield "objects_" + row["task"], probe


def proposals(probe):
    """Only numbered referents have first mentions. Repeated bare bands need no link."""
    anchors = [[] for _ in probe.source.turns]
    full = [[] for _ in probe.source.turns]
    known = set()
    for i, start, end, tag in probe.mentions:
        if tag.removeprefix("-").removeprefix("+").startswith(("[MONEY_", "[PERCENT_")):
            role = "MONEY"
        elif kind(tag) in NOUNS:
            role = "DETAIL"
        elif kind(tag) == "PERSON":
            role = "PERSON"
        else:
            raise ValueError("unknown development label")
        span = Span(start, end, role)
        full[i].append(span)
        if kind(tag) and tag not in known:
            anchors[i].append(span)
            known.add(tag)
    for turn, group in zip(probe.source.turns, full, strict=True):
        checked(turn.text, group)
    return anchors, full


def measure(probe, detector, *, follow_turn=None, anchors_only=False):
    """A missed endpoint counts against unconditional accuracy, including on refusal."""
    source = probe.source
    stats = Counter(cases=1, marks=len(probe.mentions))
    predicted, edits = [], []
    outside = Counter()
    try:
        result, groups, values = _trace_draft(source, detector, include_replacements=True)
    except Reject as exc:
        if str(exc) not in REASONS:
            raise
        stats["refused"] += 1
        stats["refusal_" + str(exc)] += 1
        output = None
    else:
        output = [turn["text"] for turn in result["turns"]]
        edits = effective_edits(source, groups, values)
        outside = collateral(probe.mentions, edits)
        stats.update(
            extra_edits=sum(outside.values()),
            non_mention_overwritten=int(bool(outside)),
            unmarked_wording_kept=int(not outside),
        )
        marks = [[] for _ in source.turns]
        for i, start, end, _ in probe.mentions:
            marks[i].append((start, end))
        stats.update(coverage(source, marks, edits))
        stats.update(
            returned=1,
            exact=int(output == probe.target),
            probed_returns=int(bool(probe.clues)),
            exposed=int(bool(probe_hits(output, probe.clues))),
        )
        stats["incomplete_without_probe_hit"] += int(stats["incomplete"] and not stats["exposed"])
        predicted = [
            (i, span.start, span.end, label)
            for i, group in enumerate(edits)
            for span, label in group
            if label is not None
        ]
    if not probe.mentions:
        stats.update(
            controls=1,
            controls_returned=int(output is not None),
            untouched=int(output == probe.target),
            overedited=int(output is not None and output != probe.target),
        )
    preservation = set()
    for i, a, b, purpose in probe.preserve:
        # Count claim integrity once per turn. The check covers every edit
        # outside the authorized marks, including both sides of an object.
        if purpose in {"claim", "context"}:
            if (i, purpose) in preservation:
                continue
            preservation.add((i, purpose))
        stats[purpose] += 1
        if output is not None:
            stats[purpose + "_returned"] += 1
            changed = any(s.start < b and a < s.end for s, _ in edits[i])
            if purpose in {"claim", "context"} and outside[i]:
                changed = True
            stats[purpose + ("_overwritten" if changed else "_kept")] += 1
    across = relations(
        probe.mentions, predicted, output is not None, same_turn=False, intact=not outside
    )
    stats.update({"anchor_only_" + k: v for k, v in across.items()} if anchors_only else across)
    if follow_turn is not None:
        if anchors_only or type(follow_turn) is not int:
            raise ValueError("invalid follow-up")
        follow = [s for s in probe.mentions if s[0] == follow_turn]
        anchors = [s for s in probe.mentions if s[0] < follow_turn]
        if (
            follow_turn != len(source.turns) - 1
            or len(probe.mentions) != 3
            or len(follow) != 1
            or len(anchors) != 2
            or not 0 <= anchors[0][0] < anchors[1][0] < follow_turn
        ):
            raise ValueError("expected two anchors and one final follow-up")
        # Test both links to the last mention only. The initial items being
        # different is insufficient evidence of resolving the speaker switch.
        links = [
            relations([s, *follow], predicted, output is not None, same_turn=False) for s in anchors
        ]
        if any(x["link_pairs"] != 1 for x in links) or {x["same"] for x in links} != {0, 1}:
            raise ValueError("expected one same and one distinct relation")
        stats.update(
            follow_cases=1,
            follow_returned=int(output is not None),
            follow_labels_aligned=int(all(x["aligned"] for x in links)),
            follow_labels_right=int(all(x["right"] for x in links)),
            follow_aligned=int(not outside and all(x["aligned"] for x in links)),
            follow_link_right=int(not outside and all(x["right"] for x in links)),
        )
    local = relations(
        probe.mentions, predicted, output is not None, same_turn=True, intact=not outside
    )
    stats.update({"within_" + key: count for key, count in local.items()})
    return stats


def relations(mentions, predicted, returned, *, same_turn, intact=True):
    links = link_scores(mentions, predicted, same_turn=same_turn)
    stats = Counter(links)
    n = links["same"] + links["distinct"]
    aligned = links["same_aligned"] + links["distinct_aligned"]
    right = links["same_right"] + links["distinct_right"]
    if n:
        stats.update(
            link_cases=1,
            link_cases_returned=int(returned),
            link_pairs_returned=n * int(returned),
            unaligned_returned=(n - aligned) * int(returned),
            unaligned_refused=n * int(not returned),
            link_cases_aligned=int(aligned == n),
            link_labels_right=int(right == n),
            link_cases_right=int(right == n and intact),
            link_pairs=n,
            aligned=aligned,
            right=right,
            unaligned=n - aligned,
            wrong_relation=aligned - right,
        )
    return stats


def compare(model=None, check=lambda: None, *, validation_only=False):
    totals = defaultdict(lambda: defaultdict(Counter))
    for subset, probe in examples(validation_only=validation_only):
        check()
        source = probe.source
        first, full = proposals(probe)
        if model is None:
            variants = {"rules": None, "first": first, "full": full}
        else:
            variants = objects.observed_strategies(source, model, check, ablate=True)
        scores = {}
        for name, groups in variants.items():
            detector = None
            if groups is not None:
                detector = objects.Replay({"turns": [t.text for t in source.turns]}, groups)
            scores[name] = measure(probe, detector)
            if model is not None:
                scores[name].update(
                    objects.boundaries(first, groups, [t.text for t in source.turns])
                )
                # Context strategies require a complete view. A partial
                # prediction has not gone through the context decoder.
                # Complete raw views count even if the merger later refused.
                partial = any(isinstance(g, Reject) for g in groups)
                for gold, tagged in zip(full, groups, strict=True):
                    if gold:
                        continue
                    scores[name]["raw_clean_turns"] += 1
                    if partial:
                        scores[name]["raw_clean_turns_unscored"] += 1
                    else:
                        scores[name]["raw_clean_turns_changed"] += int(bool(tagged))
                        scores[name]["raw_clean_spans"] += len(tagged)
        baseline = scores["rules" if model is None else "greedy"]
        for name, stats in scores.items():
            for metric in ("exact", "exposed", "refused", "incomplete", "link_cases_right"):
                stats["gain_" + metric] = int(stats[metric] > baseline[metric])
                stats["loss_" + metric] = int(stats[metric] < baseline[metric])
            for group in (subset, subset + "/" + source.language, "all", source.language):
                totals[group][name].update(stats)
    return totals


def implementation(rules=False):
    root = Path(__file__).resolve().parents[1]
    files = [
        Path(__file__),
        LEDGER,
        root / "research/dialogues.py",
        root / "research/dialogue_frames.py",
        root / "research/review.py",
        root / "research/pack.py",
        root / "research/resources.py",
        root / "research/infer.py",
        root / "research/sweden-rechecks.jsonl",
        root / "evaluation/contextual.py",
        root / "research/corpus.py",
    ]
    return digest(
        [
            objects.implementation(rules=rules),
            *[hashlib.sha256(p.read_bytes()).hexdigest() for p in files],
        ]
    )


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    model_arguments(parser)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True, action=_Once)
    args = parser.parse_args()
    validate_arguments(args, optional=True)
    result_path(args)
    report = {
        "size": args.size or "rules",
        "python": python_version(),
        "validation_only": args.validation_only,
        "hardware": hardware(),
    }
    if args.size:
        with development_model(args) as (model, selection, check):
            from research.contextual import CONFIG

            report["limits"] = runtime_limits()
            initial = implementation()
            report.update(
                adapter=args.expected_sha256,
                selection=selection,
                config=CONFIG,
                base=model.base,
                base_revision=model.revision,
                results=compare(model, check, validation_only=args.validation_only),
                peak_mib=check(),
            )
            if initial != implementation():
                raise ValueError("changed diagnostic")
    else:
        with rules_session(args) as check:
            report["limits"] = runtime_limits()
            initial = implementation(rules=True)
            report.update(
                results=compare(None, check, validation_only=args.validation_only),
                peak_mib=check(),
                config=None,
            )
            if initial != implementation(rules=True):
                raise ValueError("changed diagnostic")
    report["implementation"] = initial
    write_new(args.output, report)
    print(
        json.dumps(
            {
                name: {
                    key: s[key]
                    for key in (
                        "cases",
                        "exact",
                        "returned",
                        "refused",
                        "probed_returns",
                        "exposed",
                        "incomplete",
                        "link_cases",
                        "link_cases_returned",
                        "link_cases_right",
                        "link_pairs",
                        "unaligned",
                        "unaligned_refused",
                        "unaligned_returned",
                        "wrong_relation",
                        "within_wrong_relation",
                        "ambiguous_returned",
                        "ambiguous_overwritten",
                        "controls_returned",
                        "claim_returned",
                        "claim_overwritten",
                        "overedited",
                        "non_mention_overwritten",
                        "unmarked_wording_kept",
                    )
                }
                for name, s in report["results"]["all"].items()
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
