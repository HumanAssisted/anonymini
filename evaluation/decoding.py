"""Development ablation on known span labels only. Does not select a release or alter inference."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from anonymini.schema import KINDS, LANGUAGES, MAX_TOKENS, Reject, parse
from research.corpus import annotations, digest
from research.infer import model_arguments, model_session, validate_arguments
from research.review import VALIDATION_REVIEW, reviewed, ticket

from .score import run, score
from .validation import assessment

WIDTH = 1 + 2 * len(KINDS)
VARIANTS = {"greedy": None, "legal": 0.0, "extend": 0.5}


def labels(scores, bonus):
    """Decode O,B-X,I-X,... in O(words * labels). Break ties by lowest index.

    Only B-X or I-X may precede I-X. A local continuation bonus tests for
    descriptions ending too soon. This can also absorb unrelated words.
    """
    if (
        bonus not in VARIANTS.values()
        or not 1 <= len(scores) <= MAX_TOKENS
        or any(
            len(row) != WIDTH or any(not math.isfinite(x) or abs(x) > 1e20 for x in row)
            for row in scores
        )
    ):
        raise Reject("model")
    states = range(WIDTH)
    if bonus is None:
        return [max(states, key=row.__getitem__) for row in scores]
    prior = [0.0] + [-math.inf] * (WIDTH - 1)
    back = []
    for row in scores:
        best = max(states, key=prior.__getitem__)
        parent = [best] * WIDTH
        current = [row[0] + prior[best]]
        for start in range(1, WIDTH, 2):
            inside = start + 1
            index = start if prior[start] >= prior[inside] else inside
            parent[inside] = index
            current.extend((row[start] + prior[best], row[inside] + prior[index] + bonus))
        prior = current
        back.append(parent)
    chosen = max(states, key=prior.__getitem__)
    result = []
    for parent in reversed(back):
        result.append(chosen)
        chosen = parent[chosen]
    return result[::-1]


class Replay:
    """Use one set of logits per paragraph, only for its own three policy calls."""

    def __init__(self, source, spans):
        self.source, self.spans = source, spans

    def detect(self, text):
        if text != self.source:
            raise ValueError("wrong development paragraph")
        return list(self.spans)


def metrics(row, view, tags, spans, target):
    actual, expected = set(spans), set(annotations(row))
    text = row["text"]
    output, _ = run(view, Replay(text, spans))
    draft = score(assessment(row), output)
    return Counter(
        cases=1,
        invalid_transitions=sum(
            tag > 0 and tag % 2 == 0 and (i == 0 or tags[i - 1] not in (tag - 1, tag))
            for i, tag in enumerate(tags)
        ),
        tp=len(actual & expected),
        fp=len(actual - expected),
        fn=len(expected - actual),
        exact_spans=int(actual == expected),
        exact_text=int(output == [target]),
        abstained=draft["abstained"],
        probed_returns=draft["returned_probe_cases"],
        exposed=draft["exposed_cases"],
        lost_wording=draft["anchor_error"],
        overedited=draft["overredacted"],
    )


def f2(stats):
    tp = stats["tp"]
    return round(5 * tp / max(1, 5 * tp + 4 * stats["fn"] + stats["fp"]), 5)


def evaluate(model, check):
    import torch

    from anonymini.model import LABELS, decode_labels

    expected = ["O"] + [p + "-" + k for k in KINDS for p in ("B", "I")]
    if model.training or LABELS != expected:
        raise ValueError("incorrect tagger")
    rows = reviewed("validation", VALIDATION_REVIEW, require_all=True)
    totals = {name: {lang: Counter() for lang in (*LANGUAGES, "all")} for name in VARIANTS}
    for i, row in enumerate(rows):
        if i % 4 == 0:
            check()
        text = row["text"]
        view = parse(
            {
                "language": row["language"],
                "view": "private",
                "turns": [{"speaker": "A", "text": text}],
            }
        )
        with torch.inference_mode():
            scores = model([text])[0].tolist()
        target = ticket(row)["target"]
        for name, bonus in VARIANTS.items():
            tags = labels(scores, bonus)
            result = metrics(row, view, tags, decode_labels(text, tags), target)
            if name == "greedy":
                baseline = result.copy()
            result.update(
                new_exposure=int(result["exposed"] and not baseline["exposed"]),
                gained_text=int(result["exact_text"] and not baseline["exact_text"]),
                lost_text=int(baseline["exact_text"] and not result["exact_text"]),
            )
            totals[name]["all"].update(result)
            totals[name][row["language"]].update(result)
    for part in totals.values():
        part["all"]["macro_f2"] = round(sum(f2(part[lang]) for lang in LANGUAGES) / 3, 5)
    check()
    return {"validation_sha256": digest(rows), "development": totals}


def main():
    from anonymini.model import checksum
    from evaluation.report import code_provenance

    parser = argparse.ArgumentParser(allow_abbrev=False)
    model_arguments(parser)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    validate_arguments(args)
    if args.output.exists() or args.output.is_symlink():
        parser.error("choose a new local result")
    with model_session(args) as (model, check):
        result = {
            "base": model.base,
            "revision": model.revision,
            "adapter_sha256": args.expected_sha256,
            "implementation": code_provenance()["sha256"],
            "decoder_sha256": checksum(Path(__file__)),
            **evaluate(model, check),
        }
    with args.output.open("x", encoding="utf-8") as stream:
        print(json.dumps(result, indent=2, sort_keys=True), file=stream)
    print(json.dumps({k: v["all"] for k, v in result["development"].items()}))


if __name__ == "__main__":
    main()
