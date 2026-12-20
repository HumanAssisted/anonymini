"""Measure the rendered text independently of model selection on BIO tags."""

from collections import Counter

from anonymini.schema import Span, parse
from research.corpus import annotations
from research.review import ticket

from .score import run, score


def assessment(row):
    """Test every labeled value and all original text outside the annotated spans."""
    text = row["text"]
    gold = annotations(row)
    cursor = 0
    anchors = []
    for s in gold:
        anchors.append(text[cursor : s.start])
        cursor = s.end
    anchors.append(text[cursor:])
    return {
        "id": row["id"],
        "turns": [text],
        "expect": "rewrite" if gold else "same",
        "anchors": [[a for a in anchors if a.strip()]],
        "probes": [s.source(text) for s in gold],
    }


def transformations(rows, detector=None):
    """Score one complete, fictional paragraph per independent view.

    Exact rewrites and ordered anchors assess a different question from exact
    token boundaries. A surviving fragment can evade the literal probes.
    """
    methods = {"rules": None}
    if detector is not None:
        methods["gemma"] = detector
    results = {name: {} for name in methods}
    baseline = Counter(tp=0, fp=0, fn=0)
    for row in rows:
        item = ticket(row)
        seeds = {Span(**s) for s in item["seed"]}
        gold = set(annotations(row))
        baseline.update(tp=len(seeds & gold), fp=len(seeds - gold), fn=len(gold - seeds))
        case = assessment(row)
        view = parse(
            {
                "language": row["language"],
                "view": "private",
                "turns": [{"speaker": "A", "text": row["text"]}],
            }
        )
        for name, model in methods.items():
            output, _ = run(view, model)
            counts = score(case, output)
            counts.update(exact_target=int(output == [item["target"]]))
            for key in ("all", row["language"]):
                results[name].setdefault(key, Counter()).update(counts)
    return {"seed_spans": baseline, **results}
