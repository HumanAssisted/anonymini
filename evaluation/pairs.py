"""Frozen dialogue contrasts. Measure mention links separately from tag order."""

import argparse
import hashlib
import itertools
import re
from collections import Counter, defaultdict
from pathlib import Path

from anonymini.__main__ import _Once
from anonymini.audit import LABEL, probe_hits
from anonymini.pipeline import _trace_draft
from anonymini.schema import Reject, strict_json

from .field import REASONS, effective_edits, signed_label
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
    if label.startswith(("-[MONEY_", "+[MONEY_", "-[PERCENT_", "+[PERCENT_")):
        label = label[1:]
    match = re.fullmatch(r"\[([A-Z_]+)_[1-9]\d*\]", label)
    return match[1] if match and LABEL.fullmatch(label) else None


def link_scores(mentions, predicted, *, same_turn=False):
    """Score within-category relations across turns, or only within each turn.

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
        if (left[0] == right[0]) != same_turn or category is None or kind(right[3]) != category:
            continue
        relation = "same" if left[3] == right[3] else "distinct"
        scores[relation] += 1
        p, q = linked[x], linked[y]
        # Once kinds match, the leading character distinguishes +, - and [.
        if (
            p
            and q
            and kind(p) == kind(q) == category
            and p[:1] == left[3][:1]
            and q[:1] == right[3][:1]
        ):
            scores[relation + "_aligned"] += 1
            if (p == q) == (relation == "same"):
                scores[relation + "_right"] += 1
    return scores


def signed_labels(text):
    return [signed_label(text[: m.start()], m[0]) for m in LABEL.finditer(text)]


def collateral(mentions, edits):
    """Return edits that remove anything outside reviewed mention boundaries.

    Use effective edits, so preserved possessives and suffixes do not count
    against the claim. Aggregate by turn to catch a rewritten subject even
    when the short annotated claim fragment itself survives.
    """
    allowed = defaultdict(list)
    for i, start, end, _ in mentions:
        allowed[i].append((start, end))
    return Counter(
        i
        for i, group in enumerate(edits)
        for span, _ in group
        if not any(a <= span.start and span.end <= b for a, b in allowed[i])
    )


def assess(row, model, *, reasons=None):
    try:
        view = request(row)
        result, groups, values = _trace_draft(view, model, include_replacements=True)
    except Reject as exc:
        if str(exc) not in REASONS:
            raise
        output, reason = None, str(exc)
        if reasons is not None:
            reasons[reason] += 1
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
    outside = Counter()
    returned = output is not None
    marked = bool(row["mentions"])
    labels = False
    covered = False
    wording = False
    if returned:
        # Geographic phrases are scored on text and coverage, never as links.
        labels = [signed_labels(s) for s in output] == [signed_labels(s) for s in target]
        wording = [LABEL.sub("[]", s) for s in output] == [LABEL.sub("[]", s) for s in target]
        edits = effective_edits(view, groups, values)
        outside = collateral(row["mentions"], edits)
        predicted = [
            (t, s.start, s.end, tag)
            for t, turn in enumerate(edits)
            for s, tag in turn
            if tag is not None
        ]
        covered = all(
            all(
                row["turns"][i][j].isspace() or any(s.start <= j < s.end for s, _ in edits[i])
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
        extra_edits=sum(outside.values()),
        non_mention_overwritten=int(bool(outside)),
        unmarked_wording_kept=int(returned and not outside),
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
        counts["ambiguous_returned"] = int(returned)
        counts["ambiguity_preserved"] = int(returned and output[i] == row["turns"][i])
        counts["ambiguous_exact"] = int(exact)
    if "claim" in row:
        i, fragment = row["claim"]
        counts["claims"] = 1
        kept = returned and fragment in output[i] and not outside[i]
        counts["claim_preserved"] = int(kept)
        counts["claim_lost_on_return"] = int(returned and not kept)
        counts["probed_returns"] = int(returned and bool(row["probes"]))
        counts["exposed"] = int(returned and bool(probe_hits(output, row["probes"])))
    links = link_scores(row["mentions"], predicted)
    counts.update(links)
    n = links["same"] + links["distinct"]
    if n:
        counts["link_cases"] = 1
        linked = links["same_right"] + links["distinct_right"] == n
        counts["link_labels_right"] = int(linked)
        counts["link_cases_right"] = int(linked and not outside)
    return counts


def dialogues(model, check=lambda: None):
    metrics = defaultdict(Counter)
    pairs = defaultdict(list)
    outcomes = {}
    withheld = defaultdict(Counter)
    for i, row in enumerate(cases()):
        if i % 32 == 0:
            check()
        reasons = Counter()
        counts = assess(row, model, reasons=reasons)
        outcomes[row["id"]] = counts["exact"]
        for group in ("all", row["language"], row["task"]):
            metrics[group].update(counts)
            withheld[group].update(reasons)
        pairs[row["language"], row["family"], row["task"]].append(counts["exact"])
    for (lang, _, task), results in pairs.items():
        if len(results) != 2:
            raise ValueError("missing contrast")
        for group in ("all", lang, task):
            metrics[group].update(pairs=1, both_exact=int(all(results)))
    return {"metrics": dict(metrics), "outcomes": outcomes, "withheld": dict(withheld)}


def existing(model, check):
    from research.corpus import digest
    from research.review import VALIDATION_REVIEW, reviewed

    from .score import SUITES, evaluate
    from .utility import coreference, utility
    from .validation import transformations

    key = "gemma" if model is not None else "rules"
    validation = reviewed("validation", VALIDATION_REVIEW, require_all=True)
    result = {"validation_sha256": digest(validation)}
    earlier = {
        "validation": transformations(validation, model, check=check)[key],
        "utility": utility(model, check=check)[key]["metrics"],
        "generalization": utility(model, suite="generalization", check=check)[key]["metrics"],
        "coreference": coreference(model, check=check)[key]["metrics"],
    }
    for name, metrics in earlier.items():
        result[name] = metrics["all"]
        result.setdefault("language", {})[name] = {
            lang: metrics[lang] for lang in ("en", "sv", "es") if lang in metrics
        }
    for suite in SUITES:
        check()
        item = evaluate(model, suite=suite, include_baselines=model is None, check=check)[key]
        result[suite] = item["metrics"]["all"]
        result.setdefault("withheld", {})[suite] = item["reasons"]
        if item.get("paired_readings"):
            result.setdefault("paired_readings", {})[suite] = item["paired_readings"]
        result.setdefault("audits", {})[suite] = item["audit"]
        result.setdefault("language", {})[suite] = {
            lang: item["metrics"][lang] for lang in ("en", "sv", "es") if lang in item["metrics"]
        }
    return result


def inputs():
    from research.resources import runtime_limits

    from .hardware import hardware, python_version
    from .report import experiment_provenance, source_checksum

    pin = source_checksum(PAIRS)
    if pin != PIN:
        raise ValueError("unrecognized dialogues")
    return {
        "implementation": experiment_provenance()["sha256"],
        "pair_scorer": source_checksum(Path(__file__)),
        "dialogues": pin,
        "limits": runtime_limits(),
        "hardware": hardware(),
        "python": python_version(),
    }


def run(args, *, stress=False):
    """Use the same admission, recipe, provenance and write rules for both suites."""
    from research.infer import validate_arguments
    from research.pack import offline

    from .diagnostics import budget, result_path, write_new
    from .report import pin_replay, source_checksum

    if args.size not in {"rules", "270m", "1b", "e2b"}:
        raise ValueError("unsupported experiment size")
    if args.size == "e2b" and not args.supplement:
        raise ValueError("Gemma 4 requires the supplemental experiment")
    if args.size == "rules":
        if args.adapter is not None or args.expected_sha256 is not None:
            raise ValueError("rules take no adapter")
    else:
        validate_arguments(args)
    result_path(args, create_parent=True)
    offline()

    def binding():
        data = inputs()
        if stress:
            data["stress_scorer"] = source_checksum(Path(__file__).with_name("stress.py"))
        return data

    def check():
        import shutil

        if args.size != "rules":
            from .experiment import run_budget

            return run_budget(args.output.parent, args.size, args.supplement)
        peak = budget(args.output.parent, args.size)
        return {
            "peak_mib": peak,
            "free_gib": round(shutil.disk_usage(args.output.parent).free / 2**30, 1),
        }

    check()
    initial = binding()
    if args.size == "rules":
        model, meta = None, {"size": "rules"}
    else:
        pin_replay()
        from .experiment import detector

        model, meta = detector(
            args.size, args.adapter, args.expected_sha256, check=check, supplement=args.supplement
        )
    try:
        check()
        if stress:
            from .stress import stress as evaluate_stress

            report = evaluate_stress(model, check)
            summary = report["metrics"]["all"]
        else:
            pair_result = dialogues(model, check)
            earlier = existing(model, check)
            report = {"pairs": pair_result, "earlier": earlier}
            summary = {
                **pair_result["metrics"]["all"],
                "validation_targets": earlier["validation"]["exact_target"],
            }
        if initial != binding():
            raise ValueError("diagnostic inputs changed during evaluation")
        final = check()
        write_new(
            args.output,
            {"model": meta, **initial, **report, "budget": final},
            compress=args.output.suffix == ".gz",
        )
        print({**summary, **final})
    finally:
        if args.size == "e2b":
            model.close()


def main(*, stress=False):
    from research.infer import directory
    from research.resources import single_job

    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--output", type=Path, required=True, action=_Once)
    parser.add_argument(
        "--size", choices=["rules", "270m", "1b", "e2b"], required=True, action=_Once
    )
    parser.add_argument("--supplement", action="store_true")
    parser.add_argument("--adapter", type=directory, action=_Once)
    parser.add_argument("--expected-sha256", action=_Once)
    args = parser.parse_args()
    with single_job():
        run(args, stress=stress)


if __name__ == "__main__":
    main()
