"""Frozen dialogue contrasts. Measure mention links separately from tag order."""

import argparse
import hashlib
import itertools
import re
from collections import Counter, defaultdict
from pathlib import Path

from anonymini.audit import LABEL
from anonymini.pipeline import _trace_draft
from anonymini.schema import Reject, strict_json

from .field import REASONS
from .score import request

PAIRS = Path(__file__).with_name("dialogue-pairs.jsonl")
PIN = "d300929fc0ff1115708c455db9db50cedd9d696c910f651ae4f004338be68819"


def cases():
    raw = PAIRS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("unrecognized dialogues")
    for line in raw.splitlines():
        row = strict_json(line)
        if row["target"] is not None:
            target = list(row["turns"])
            for i, a, b, replacement in reversed(row["mentions"]):
                target[i] = target[i][:a] + replacement + target[i][b:]
            if target != row["target"]:
                raise ValueError("misaligned dialogue labels")
        yield row


def kind(label):
    """Only numbered referents can supply evidence of a link."""
    match = re.fullmatch(r"\[([A-Z_]+)_[1-9]\d*\]", label)
    return match[1] if match and LABEL.fullmatch(label) else None


def link_scores(mentions, predicted):
    """Score within-category relations across turns using exact mention positions.

    A missing label, a broad edit, a merge, a split or a refusal loses the
    opportunity. A repeated dollar band alone supplies no link. The dialogue
    metric counts each case once, even if several pairs test the same identity.
    """
    scores = Counter()
    linked = []
    for i, a, b, _ in mentions:
        matches = [(x, y, v) for t, x, y, v in predicted if t == i and x < b and a < y]
        if len(matches) == 1 and matches[0][:2] == (a, b):
            linked.append(matches[0][2])
        else:
            linked.append(None)
    for x, y in itertools.combinations(range(len(mentions)), 2):
        left, right = mentions[x], mentions[y]
        category = kind(left[3])
        if left[0] == right[0] or category is None or kind(right[3]) != category:
            continue
        relation = "same" if left[3] == right[3] else "distinct"
        scores[relation] += 1
        p, q = linked[x], linked[y]
        if p and q and kind(p) == kind(q) == category:
            scores[relation + "_aligned"] += 1
            if (p == q) == (relation == "same"):
                scores[relation + "_right"] += 1
    return scores


def assess(row, model):
    try:
        result, groups = _trace_draft(request(row), model)
    except Reject as exc:
        if str(exc) not in REASONS:
            raise
        output, reason = None, str(exc)
    else:
        output, reason = [t["text"] for t in result["turns"]], ""
    target = row["target"]
    if target is None:
        right = reason == row["expected_reason"]
        return Counter(
            cases=1,
            must_withhold=1,
            withheld_as_expected=int(right),
            unsafe_return=int(output is not None),
            exact=int(right),
        )
    predicted = []
    returned = output is not None
    marked = bool(row["mentions"])
    labels = False
    covered = False
    wording = False
    if returned:
        # Geographic phrases are scored on text and coverage, never as links.
        labels = [LABEL.findall(s) for s in output] == [LABEL.findall(s) for s in target]
        wording = [LABEL.sub("[]", s) for s in output] == [LABEL.sub("[]", s) for s in target]
        for t, spans in enumerate(groups):
            tags = LABEL.findall(output[t])
            if len(tags) == len(spans):
                predicted.extend(
                    (t, s.start, s.end, label) for s, label in zip(spans, tags, strict=True)
                )
        covered = all(
            all(
                row["turns"][i][j].isspace() or any(s.start <= j < s.end for s in groups[i])
                for j in range(a, b)
            )
            for i, a, b, _ in row["mentions"]
        )
    exact = output == target
    counts = Counter(
        cases=1,
        eligible=1,
        returned=int(returned),
        exact=int(exact),
        eligible_exact=int(exact),
        wording_exact=int(wording),
        label_cases=int(marked and row["task"] != "geography"),
        labels_exact=int(marked and row["task"] != "geography" and labels),
        marked=int(marked),
        marked_returned=int(marked and returned),
        covered=int(marked and covered),
        unchanged=int(not marked),
        untouched=int(not marked and exact),
    )
    if "open_turn" in row:
        i = row["open_turn"]
        counts["ambiguous"] = 1
        counts["ambiguity_preserved"] = int(returned and output[i] == row["turns"][i])
        counts["ambiguous_exact"] = int(exact)
    links = link_scores(row["mentions"], predicted)
    counts.update(links)
    n = links["same"] + links["distinct"]
    if n:
        counts["link_cases"] = 1
        counts["link_cases_right"] = int(links["same_right"] + links["distinct_right"] == n)
    return counts


def dialogues(model):
    metrics = defaultdict(Counter)
    pairs = defaultdict(list)
    outcomes = {}
    for row in cases():
        counts = assess(row, model)
        outcomes[row["id"]] = counts["exact"]
        for group in ("all", row["language"], row["task"]):
            metrics[group].update(counts)
        pairs[row["language"], row["family"], row["task"]].append(counts["exact"])
    for (lang, _, task), results in pairs.items():
        if len(results) != 2:
            raise ValueError("missing contrast")
        for group in ("all", lang, task):
            metrics[group].update(pairs=1, both_exact=int(all(results)))
    return {"metrics": dict(metrics), "outcomes": outcomes}


def existing(model, check):
    from research.train import prepare

    from .score import SUITES, evaluate
    from .utility import coreference, utility
    from .validation import transformations

    key = "gemma" if model is not None else "rules"
    validation, validation_hash = prepare("validation")
    result = {
        "validation_sha256": validation_hash,
        "validation": transformations(validation, model)[key]["all"],
        "utility": utility(model)[key]["metrics"]["all"],
        "generalization": utility(model, suite="generalization")[key]["metrics"]["all"],
        "coreference": coreference(model)[key]["metrics"]["all"],
    }
    for suite in SUITES:
        check()
        result[suite] = evaluate(model, suite=suite, include_baselines=model is None)[key][
            "metrics"
        ]["all"]
    return result


def run(args):
    import torch

    from anonymini.model import checksum
    from research.scale import budget

    from .experiment import detector, provenance, save

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.output.exists():
        raise ValueError("choose a fresh output path")
    args.output.parent.mkdir(exist_ok=True, parents=True)

    def check():
        return budget(args.output.parent, args.size)

    check()
    model, meta = detector(args.size, args.adapter, args.expected_sha256)
    check()
    pair_result = dialogues(model)
    print(pair_result["metrics"]["all"], flush=True)
    earlier = existing(model, check)
    save(
        args.output,
        {
            "model": meta,
            "implementation": provenance()["sha256"],
            "pair_scorer": checksum(Path(__file__)),
            "dialogues": PIN,
            "pairs": pair_result,
            "earlier": earlier,
            "budget": check(),
        },
    )
    print({"validation_targets": earlier["validation"]["exact_target"], **check()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", choices=["rules", "270m", "1b"], required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--expected-sha256")
    run(parser.parse_args())
