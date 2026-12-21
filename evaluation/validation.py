"""Measure the rendered text independently of model selection on BIO tags."""

import re
from collections import Counter

from anonymini.schema import LANGUAGES, MAX_CHARS, Span, clean, parse
from research.contrast import CHECKS
from research.corpus import annotations, digest
from research.review import ticket

from .score import monitored, run, score


def check_validation(item):
    """No copied strings, paths or row-level records in validation summaries."""
    counters = {"tp", "fp", "fn", "exact", "paragraphs", "unchanged", "overredacted"}
    languages = item.get("languages") if isinstance(item, dict) else None
    if not isinstance(languages, dict) or set(languages) != set(LANGUAGES):
        raise ValueError("invalid validation languages")
    for lang, row in [*languages.items(), ("all", item)]:
        fields = counters | {"f2"}
        if lang == "all":
            fields.update(("languages", "macro_f2"))
        if (
            not isinstance(row, dict)
            or set(row) != fields
            or any(type(row[k]) is not int or not 0 <= row[k] <= 207 * MAX_CHARS for k in counters)
            or row["exact"] > row["paragraphs"]
            or not row["overredacted"] <= row["unchanged"] <= row["paragraphs"]
        ):
            raise ValueError("invalid validation counts")
        tp = row["tp"]
        f2 = 5 * tp / max(1, 5 * tp + 4 * row["fn"] + row["fp"])
        if type(row["f2"]) is not float or round(f2, 5) != row["f2"]:
            raise ValueError("invalid validation F2")
    macro = sum(languages[lang]["f2"] for lang in LANGUAGES) / len(LANGUAGES)
    if (
        type(item["macro_f2"]) is not float
        or item["macro_f2"] != round(macro, 5)
        or item["paragraphs"] != 207
        or any(item[k] != sum(row[k] for row in languages.values()) for k in counters)
    ):
        raise ValueError("invalid validation aggregate")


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


def transformations(rows, detector=None, *, check=None):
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
    for row in monitored(rows, check):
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


def _utility_probes(row):
    """Recover replacement spans from the fixed, literal utility targets."""
    if row["target"] is None:
        return []
    marker = r"\[[^\[\]]+\]|(?:a larger city in|en större stad i|una ciudad grande de) [^\W\d_]+"
    probes = []
    for source, target in zip(row["turns"], row["target"], strict=True):
        if source == target:
            continue
        parts = re.split(marker, target)
        match = re.fullmatch("(.+?)".join(map(re.escape, parts)), source)
        if match is None:
            raise ValueError("unrecognized utility target")
        probes.extend(match.groups())
    return probes


def comparison_views():
    """Materialize evaluation turns only on the reporting side of the split."""
    from research.dialogues import reviewed, view

    from . import pairs, stress
    from .score import SUITES, fixtures
    from .utility import examples

    suites = {name: [case for case, _ in fixtures(name)] for name in SUITES}
    for suite in ("utility", "generalization"):
        suites[suite] = [dict(row, probes=_utility_probes(row)) for row in examples(suite)]
    suites["coreference"] = [
        {
            "turns": [t.text for t in view(row).turns],
            "probes": [
                t["text"][m["start"] : m["end"]]
                for t in row["turns"]
                for m in t["mentions"]
                if m["action"] == "replace"
            ],
        }
        for row in reviewed()["validation"]
    ]
    for name, tests in (("dialogue_pairs", pairs.cases()), ("stress", stress.cases())):
        suites[name] = [
            {
                "turns": row["turns"],
                "probes": []
                if row["target"] is None
                else [row["turns"][i][a:b] for i, a, b, _ in row["mentions"]],
            }
            for row in tests
        ]
    return suites


def overlap(training, validation, suites):
    """Report exact matches and shared wording without emitting a single phrase.

    Count each paragraph or turn once, even when several windows match. Treat
    accents as significant, ignore punctuation and case, and never join turns.
    Repeated words are a warning about similar writing, not evidence of copying.
    """

    def words(text):
        return tuple(re.findall(r"[^\W_]+", clean(text)))

    def windows(tokens):
        return (tokens[i : i + 6] for i in range(len(tokens) - 5))

    originals = {clean(r["text"]) for r in training}
    utterances = {words(r["text"]) for r in training}
    phrases = {w for utterance in utterances for w in windows(utterance)}
    marked = {clean(s.source(r["text"])) for r in training for s in annotations(r)}
    # Include withheld cases with no replacements and unlabeled mentions.
    # This conservative count can include ordinary words and short numbers.
    marked_words = {w for text in marked if (w := words(text))}
    lengths = sorted({len(w) for w in marked_words})
    groups = {"validation": (assessment(row) for row in validation), **suites}
    evidence = {}
    for name, rows in groups.items():
        counts = Counter()
        for row in rows:
            for text in row["turns"]:
                tokens = words(text)
                counts.update(
                    turns=1,
                    duplicate_text=int(clean(text) in originals),
                    contains_training_value_words=int(
                        any(
                            tokens[i : i + n] in marked_words
                            for n in lengths
                            if n <= len(tokens)
                            for i in range(len(tokens) - n + 1)
                        )
                    ),
                    duplicate_word_sequence=int(tokens in utterances),
                    shared_six_words=int(any(w in phrases for w in windows(tokens))),
                )
            counts.update(
                probes=len(row["probes"]),
                probes_matching_training_values=sum(clean(p) in marked for p in row["probes"]),
            )
        evidence[name] = counts
    return evidence
