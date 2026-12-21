"""Development ablation on known span labels only. Does not select a release or alter inference."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from anonymini.__main__ import _Once
from anonymini.audit import validate_envelope
from anonymini.pipeline import _trace_draft
from anonymini.schema import KINDS, LANGUAGES, MAX_TOKENS, Reject, parse
from research.corpus import annotations, digest
from research.infer import model_arguments, validate_arguments
from research.resources import runtime_limits
from research.review import VALIDATION_REVIEW, reviewed, ticket

from .diagnostics import development_model, result_path, write_new
from .field import REASONS, effective_edits
from .hardware import hardware, python_version
from .score import run, score
from .validation import assessment

# Keep this configuration importable by the rules-only audit without torch.
CONTEXT_CONFIG = {"description_bonus": 0.5, "min_anchor_margin": 2.0, "mention_bonus": 1.0}
WIDTH = 1 + 2 * len(KINDS)
VARIANTS = {"greedy": None, "legal": 0.0, "extend": 0.5}


def labels(scores, bonus):
    """Decode O,B-X,I-X,... in O(words * labels). Break ties from the last token
    to the first, choosing the lowest state, then its lowest legal parent.

    Only B-X or I-X may precede I-X. A local continuation bonus tests for
    descriptions ending too soon. This can also absorb unrelated words.
    """
    if (
        (bonus is not None and type(bonus) not in (int, float))
        or bonus not in VARIANTS.values()
        or not isinstance(scores, (list, tuple))
        or not 1 <= len(scores) <= MAX_TOKENS
        or any(
            not isinstance(row, (list, tuple))
            or len(row) != WIDTH
            or any(type(x) not in (int, float) or not -1e6 <= x <= 1e6 for x in row)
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


def coverage(view, marks, edits):
    """Count covered, partially edited and untouched reference spans on returned views.

    Whitespace is immaterial. An article or suffix left visible may be harmless.
    Even full source coverage does not measure recognition from remaining clues.
    """
    stats = Counter()
    for turn, gold, replacements in zip(view.turns, marks, edits, strict=True):
        edited = {i for s, _ in replacements for i in range(s.start, s.end)}
        last = 0
        for a, b in gold:
            if not last <= a < b <= len(turn.text):
                raise ValueError("invalid audit offsets")
            last = b
            target = {i for i in range(a, b) if not turn.text[i].isspace()}
            if not target:
                raise ValueError("empty audit reference")
            missing = target - edited
            stats.update(
                returned_marks=1,
                covered_marks=int(not missing),
                partial_marks=int(bool(missing and missing != target)),
                untouched_marks=int(missing == target),
                uncovered_characters=len(missing),
            )
    stats.update(
        marked_returns=int(bool(stats["returned_marks"])),
        incomplete=int(bool(stats["uncovered_characters"])),
        partial_cases=int(bool(stats["partial_marks"])),
    )
    return stats


def observed(view, detector, marks, audit):
    """Obtain coverage from the actual rendered edits. A refusal has no edits."""
    if marks is None:
        return run(view, detector)
    try:
        result, groups, values = _trace_draft(view, detector, include_replacements=True)
    except Reject as exc:
        if str(exc) not in REASONS:
            raise
        return None, str(exc)
    texts = validate_envelope(view, result)
    audit.update(coverage(view, marks, effective_edits(view, groups, values)))
    return texts, None


def metrics(row, view, tags, spans, target):
    actual, expected = set(spans), set(annotations(row))
    text = row["text"]
    marks = [[(s.start, s.end) for s in annotations(row)]]
    audit = Counter()
    output, reason = observed(view, Replay(text, spans), marks, audit)
    draft = score(assessment(row), output)
    return Counter(
        **audit,
        incomplete_without_probe_hit=int(audit["incomplete"] and not draft["exposed_cases"]),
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
    ), reason


def f2(stats):
    tp = stats["tp"]
    return round(5 * tp / max(1, 5 * tp + 4 * stats["fn"] + stats["fp"]), 5)


def paired(result, baseline):
    """Count both gains and regressions on the same paragraph."""
    gains = Counter()
    for key in ("exposed", "incomplete", "lost_wording", "overedited", "abstained", "exact_text"):
        gains["new_" + key] = int(result[key] and not baseline[key])
        gains["dropped_" + key] = int(baseline[key] and not result[key])
    return gains


def evaluate(model, check):
    import torch

    from anonymini.model import LABELS, decode_labels, words

    expected = ["O"] + [p + "-" + k for k in KINDS for p in ("B", "I")]
    if model.training or LABELS != expected:
        raise ValueError("incorrect tagger")
    rows = reviewed("validation", VALIDATION_REVIEW, require_all=True)
    totals = {name: {lang: Counter() for lang in (*LANGUAGES, "all")} for name in VARIANTS}
    refusals = {name: Counter() for name in VARIANTS}
    by_language = {name: {lang: Counter() for lang in LANGUAGES} for name in VARIANTS}
    for row in rows:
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
        if len(scores) != len(words(text)):
            raise Reject("model")
        target = ticket(row)["target"]
        by_variant = {}
        for name, bonus in VARIANTS.items():
            tags = labels(scores, bonus)
            result, reason = metrics(row, view, tags, decode_labels(text, tags), target)
            if reason is not None:
                refusals[name][reason] += 1
                by_language[name][row["language"]][reason] += 1
            by_variant[name] = result
        for name, result in by_variant.items():
            result.update(paired(result, by_variant["greedy"]))
            totals[name]["all"].update(result)
            totals[name][row["language"]].update(result)
    for part in totals.values():
        for group in part.values():
            group["f2"] = f2(group)
        part["all"]["macro_f2"] = round(
            sum(part[lang]["f2"] for lang in LANGUAGES) / len(LANGUAGES), 5
        )
    check()
    return {
        "validation_sha256": digest(rows),
        "development": totals,
        "refusals": refusals,
        "refusals_by_language": by_language,
    }


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    model_arguments(parser)
    parser.add_argument("--output", type=Path, required=True, action=_Once)
    args = parser.parse_args()
    validate_arguments(args)
    result_path(args)

    with development_model(args) as (model, selection, limits):
        from anonymini.model import checksum
        from evaluation.report import code_provenance

        provenance = code_provenance()["sha256"]
        result = {
            "base": model.base,
            "selection": selection,
            "revision": model.revision,
            "adapter_sha256": args.expected_sha256,
            "implementation": provenance,
            "size": args.size,
            "hardware": hardware(),
            "python": python_version(),
            "limits": runtime_limits(),
            "decoder_sha256": checksum(Path(__file__)),
            "diagnostics_sha256": checksum(Path(__file__).with_name("diagnostics.py")),
            "variants": VARIANTS,
            "validation_review_sha256": checksum(VALIDATION_REVIEW),
            **evaluate(model, limits),
            "peak_mib": limits(),
        }
        if (
            provenance != code_provenance()["sha256"]
            or result["validation_review_sha256"] != checksum(VALIDATION_REVIEW)
            or result["decoder_sha256"] != checksum(Path(__file__))
            or result["diagnostics_sha256"] != checksum(Path(__file__).with_name("diagnostics.py"))
        ):
            raise ValueError("development inputs changed")
    write_new(args.output, result)
    print(json.dumps({k: v["all"] for k, v in result["development"].items()}))


if __name__ == "__main__":
    main()
