"""Measure the rendered text independently of model selection on BIO tags."""

import re
from collections import Counter

from anonymini.schema import Span, parse
from research.contrast import CHECKS
from research.corpus import annotations, digest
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
    contexts = {
        digest([lang, text])[:16]
        for lang, block in CHECKS.items()
        for text in block.strip().splitlines()
    }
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
            group = "contrast" if row["family"] in contexts else "template"
            for key in ("all", row["language"], group):
                results[name].setdefault(key, Counter()).update(counts)
    return {"seed_spans": baseline, **results}


def overlap(training, validation, suites):
    """Report exact matches and shared wording without emitting a single phrase.

    Count each paragraph or turn once, even when several windows match. Treat
    accents as significant, ignore punctuation and case, and never join turns.
    Repeated words are a warning about similar writing, not evidence of copying.
    """

    def words(text):
        return tuple(re.findall(r"[^\W_]+", text.casefold()))

    def windows(tokens):
        return (tokens[i : i + 6] for i in range(len(tokens) - 5))

    originals = {r["text"].casefold() for r in training}
    utterances = {words(r["text"]) for r in training}
    phrases = {w for utterance in utterances for w in windows(utterance)}
    marked = {s.source(r["text"]).casefold() for r in training for s in annotations(r)}
    groups = {"validation": (assessment(row) for row in validation), **suites}
    evidence = {}
    for name, rows in groups.items():
        counts = Counter()
        for row in rows:
            for text in row["turns"]:
                tokens = words(text)
                counts.update(
                    turns=1,
                    duplicate_text=int(text.casefold() in originals),
                    duplicate_word_sequence=int(tokens in utterances),
                    shared_six_words=int(any(w in phrases for w in windows(tokens))),
                )
            counts.update(
                probes=len(row["probes"]),
                probes_matching_training_values=sum(p.casefold() in marked for p in row["probes"]),
            )
        evidence[name] = counts
    return evidence
