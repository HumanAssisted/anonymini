"""Exact output and reference checks on original, known development cases."""

import re
from collections import Counter, defaultdict

from anonymini.schema import strict_json
from research.dialogues import reviewed, view

from .score import monitored, pinned, request, run


def examples(suite="utility"):
    if suite not in {"utility", "generalization"}:
        raise ValueError("unknown utility suite")
    for line in pinned(f"{suite}.jsonl").splitlines():
        yield strict_json(line)


def labels_by_turn(turns):
    return [re.findall(r"\[[^\]]+\]", t) for t in turns]


def utility(detector=None, *, suite="utility", check=None):
    """Missing output fails eligible cases. Every comparison includes all turns."""
    methods = {"rules": None}
    if detector is not None:
        methods["gemma"] = detector
    summary = {}
    for method, model in methods.items():
        metrics = defaultdict(Counter)
        failures = []
        for row in monitored(examples(suite), check):
            target = row["target"]
            output, reason = run(request(row), model)
            eligible = target is not None
            references = eligible and row["group"] in {"reference", "offers", "ambiguity"}
            exact = output == target and (eligible or reason == "ambiguous")
            same_labels = (
                references
                and output is not None
                and labels_by_turn(output) == labels_by_turn(target)
            )
            if not exact:
                failures.append(row["id"])
            for key in ("all", row["group"], row["language"]):
                metrics[key].update(
                    cases=1,
                    exact=int(exact),
                    eligible=int(eligible),
                    eligible_exact=int(eligible and exact),
                    returned_eligible=int(eligible and output is not None),
                    required_abstentions=int(not eligible),
                    correct_abstentions=int(not eligible and exact),
                    reference_cases=int(references),
                    reference_labels_exact=int(same_labels),
                )
        summary[method] = {"metrics": dict(metrics), "failed": failures}
    return summary


def coreference(detector=None, *, check=None):
    """Compare entire dialogues. Preserved pronouns are not predicted links."""
    methods = {"rules": None}
    if detector is not None:
        methods["gemma"] = detector
    summary = {}
    rows = reviewed()["validation"]
    for method, model in methods.items():
        metrics = defaultdict(Counter)
        failed = []
        for row in monitored(rows, check):
            output, _ = run(view(row), model)
            target = [t["target"] for t in row["turns"]]
            exact = output == target
            labels = output is not None and labels_by_turn(output) == labels_by_turn(target)
            ambiguous = any(len(m["referents"]) > 1 for t in row["turns"] for m in t["mentions"])
            if not exact:
                failed.append(row["id"])
            for key in ("all", row["language"]):
                metrics[key].update(
                    cases=1,
                    returned=int(output is not None),
                    exact=int(exact),
                    labels_exact=int(labels),
                    ambiguous=int(ambiguous),
                    ambiguous_exact=int(ambiguous and exact),
                )
        summary[method] = {"metrics": dict(metrics), "failed": failed}
    return summary
