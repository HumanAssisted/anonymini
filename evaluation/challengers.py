"""Run a pinned challenger on development data. No raw inputs or responses are written.

'retired' reuses the scorer from the completed first comparison. Results after
disclosure or a policy change are development observations, never first passes.
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

from anonymini.__main__ import _Once
from anonymini.audit import probe_hits
from anonymini.pipeline import _trace_draft
from anonymini.schema import Reject, parse
from research import privacy
from research.corpus import SEED, annotations, digest
from research.infer import CONTINUATIONS, DISK_BACKED, model_arguments, validate_arguments
from research.resources import runtime_limits, single_job
from research.review import TRAIN_REVIEW, VALIDATION_REVIEW, render_with_replacements

from . import attribution, frontier, frontier_stats, ownership
from .decoding import coverage
from .diagnostics import budget, development_model, vacant, write_new
from .field import REASONS, effective_edits
from .hardware import hardware
from .objects import Replay


def context_row(row, model):
    """Count coverage and utility on the rendered private view, including abstentions."""
    text = row["text"]
    f = row["focus"]
    a, b = f["start"], f["end"]
    keep = f["reason"] == "KEEP"
    spans = annotations(row)
    view = parse(
        {"language": row["language"], "view": "private", "turns": [{"speaker": "A", "text": text}]}
    )
    stats = Counter(
        rows=1, keep=int(keep), change=int(not keep), marks=len(spans), controls=int(not spans)
    )
    if model is not None:
        # The model only sees text. Replay that prediction through the same merger.
        try:
            raw = model.detect(text)
        except Reject as exc:
            if str(exc) not in REASONS:
                raise
            raw = Reject(str(exc))
        if not isinstance(raw, Reject):
            gold = set(spans)
            observed = set(raw)
            stats.update(
                raw_scored=1,
                raw_exact=int(gold == observed),
                raw_tp=len(gold & observed),
                raw_fn=len(gold - observed),
                raw_fp=len(observed - gold),
            )
        else:
            stats.update(raw_refused=1, raw_fn=len(spans))
        model = Replay({"turns": [text]}, [raw])
    try:
        result, groups, values = _trace_draft(view, model, include_replacements=True)
    except Reject as exc:
        if str(exc) not in REASONS:
            raise
        stats.update(refused=1)
        stats["refused_" + str(exc)] += 1
        return stats
    output = result["turns"][0]["text"]
    target, gold_values = render_with_replacements(row)
    stats.update(
        returned=1,
        exact=int(output == target),
        untouched_controls=int(not spans and output == text),
    )
    # Count focus success only for the exact reviewed intervention. Do not
    # let a matching replacement elsewhere stand in for the required edit.
    hits = [
        (s, value)
        for s, value in zip(groups[0], values[0], strict=True)
        if s.start < b and a < s.end
    ]
    success = (
        not hits
        if keep
        else len(hits) == 1
        and a <= hits[0][0].start < hits[0][0].end <= b
        and text[a : hits[0][0].start] + hits[0][1] + text[hits[0][0].end : b] == f["expected"]
    )
    stats.update(
        focus_right=int(success),
        keep_right=int(keep and success),
        changed_keep=int(keep and not success),
        change_right=int(not keep and success),
    )
    edits = effective_edits(view, groups, values)
    # Exclude copied possessives on both sides. In Swedish, 'min' in
    # 'min [SUITCASE_1]' is deliberately visible in the reviewed target.
    private = [s for s, _ in effective_edits(view, [spans], [gold_values])[0]]
    marks = [[(s.start, s.end) for s in private]]
    stats.update(coverage(view, marks, edits))
    probes = [s.source(text) for s in private if not probe_hits([target], [s.source(text)])]
    exposed = bool(probe_hits([output], probes))
    stats.update(
        probed=int(bool(probes)),
        exposed=int(exposed),
        incomplete_without_probe_hit=int(not exposed and stats["incomplete"]),
    )
    return stats


def context_scores(rows, model, check):
    totals = defaultdict(Counter)
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        privacy.require_pair(a, b)
        if a["split"] != "validation":
            raise ValueError("cannot evaluate training examples")
        check()
        pair = Counter()
        pair.update(context_row(a, model))
        pair.update(context_row(b, model))
        pair.update(
            pairs=1,
            both_exact=int(pair["exact"] == 2),
            both_focus_right=int(pair["focus_right"] == 2),
        )
        if model is not None:
            pair["both_raw_exact"] = int(pair["raw_exact"] == 2)
        for group in ("all", a["language"], a["topic"], a["language"] + "/" + a["topic"]):
            totals[group].update(pair)
    return totals


def retired(model, check):
    cases = frontier.cases()
    answers = frontier.run_records(
        "rules" if model is None else "local", cases, model=model, check=check
    )
    values = {k: r["score"] for k, r in answers.items()}
    return {
        "scope": "development-after-disclosure",
        "suite": frontier.DATA_SHA,
        "counts": frontier_stats.aggregate(cases, values),
        "joint_failures": sorted(k for k, s in values.items() if not s["joint"]),
        "violations": sorted(k for k, s in values.items() if s["violation"]),
    }


def code(rules):
    root = Path(__file__).resolve().parents[1]
    return digest(
        [
            frontier.implementation(),
            ownership.fingerprint(rules),
            *[
                hashlib.sha256((root / f).read_bytes()).hexdigest()
                for f in (
                    "evaluation/frontier_stats.py",
                    "evaluation/challengers.py",
                    "evaluation/diagnostics.py",
                    "evaluation/decoding.py",
                    "research/infer.py",
                    "research/pack.py",
                    "research/reasons.py",
                    "research/adaptation.py",
                    "research/gemma4.py",
                    "research/mbert.py",
                    "research/qwen.py",
                    "research/train.py",
                    "research/scale.py",
                    "research/expanded.py",
                    "research/resources.py",
                    "research/privacy.py",
                )
            ],
        ]
    )


def continuation_binding(meta, expected, size):
    from research.blend import ARMS as legacy
    from research.reasons import ARMS

    exp = meta["experiment"]
    plan = exp["adaptation"]
    arm = plan["schedule"]["arm"]
    if (
        expected != digest(plan)
        or exp["binding"] != expected
        or plan["size"] != size
        or plan["seed"] != SEED
        or arm not in (*ARMS, *legacy)
        or plan.get("context_edition") != (privacy.lineage() if arm in ARMS else None)
    ):
        raise ValueError("unrecognized development continuation")
    return {
        **plan["selection"],
        "arm": arm,
        "parent": plan["parent_sha256"],
        "plan_sha256": expected,
    }


@contextmanager
def participant(args):
    """Require the fit protocol or a separate trusted continuation plan digest."""
    if args.size and not args.plan_sha256:
        with development_model(args) as data:
            yield data
        return

    from research.infer import load_pinned
    from research.pack import offline

    from .report import pin_replay

    def check():
        return budget(args.output.parent, args.size or "rules")

    with single_job():
        check()
        if not args.size:
            yield None, None, check
            return
        offline()
        pin_replay()
        model, meta = load_pinned(args)
        try:
            check()
            yield model, continuation_binding(meta, args.plan_sha256, args.size), check
        finally:
            if args.size in DISK_BACKED:
                model.close()


def validation(selection, check):
    """The challenger and all continuation parents use the identical expanded fit."""
    from anonymini.model import checksum
    from research.train import EPOCHS, prepare

    if not selection["supplement"] or selection["seed"] != SEED or selection["epochs"] != EPOCHS:
        raise ValueError("unmatched parent")
    train, t = prepare("train", TRAIN_REVIEW, True, supplement=True)
    check()
    val, v = prepare("validation")
    if (
        t != selection["train_sha256"]
        or v != selection["validation_sha256"]
        or checksum(VALIDATION_REVIEW) != selection["validation_review_sha256"]
        or len(train) != 12906
        or len(val) != 207
    ):
        raise ValueError("unmatched reviewed data")
    check()
    return train, val


def run(args):
    validate_arguments(args, optional=True)
    vacant(args.output)
    if args.adapter and args.output.resolve().is_relative_to(args.adapter.resolve()):
        raise ValueError("write outside the adapter")
    if args.plan_sha256 is not None and (
        args.size not in CONTINUATIONS or not re.fullmatch("[0-9a-f]{64}", args.plan_sha256)
    ):
        raise ValueError("invalid development plan")
    report = {
        "size": args.size or "rules",
        "scope": "development",
        "adapter_sha256": args.expected_sha256,
        "suite": args.suite,
    }
    with participant(args) as (model, selection, check):
        before = code(model is None)
        report.update(
            implementation=before,
            hardware=hardware(),
            python=sys.version.split()[0],
            limits=runtime_limits(),
        )
        train = val = None
        if model is not None:
            from anonymini.model import runtime

            train, val = validation(selection, check)
            report.update(
                base=model.base,
                base_revision=model.revision,
                selection=selection,
                runtime=runtime(),
            )
        if args.suite in {"standard", "all"}:
            if model is not None:
                from research.adaptation import score

                report.update(score(model, val, check))
            else:
                report["dialogue_validation"] = attribution.compare(
                    None, check, validation_only=True
                )
            report.update(ownership=ownership.compare(model, check))
        if args.suite in {"pairs", "all"}:
            edition = privacy.lineage()
            split = privacy.reviewed()
            if model is not None:
                privacy.separate(
                    split["train"], split["validation"], base=train, original_validation=val
                )
            report.update(edition=edition, pairs=context_scores(split["validation"], model, check))
            if edition != privacy.lineage() or report["pairs"]["all"]["pairs"] != 120:
                raise ValueError("invalid validation edition")
        if args.suite in {"retired", "all"}:
            report["retired"] = retired(model, check)
        report.update(peak_mib=check())
        if before != code(model is None):
            raise ValueError("changed evaluation code")
    write_new(args.output, report)
    summary = {"peak_mib": report["peak_mib"]}
    if "validation" in report:
        summary["validation"] = report["validation"]["macro_f2"]
    if "pairs" in report:
        summary["pairs"] = report["pairs"]["all"]
    if "retired" in report:
        summary["retired"] = report["retired"]["counts"]["all"]
    print(json.dumps(summary, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    model_arguments(parser)
    parser.add_argument("--plan-sha256", action=_Once)
    parser.add_argument(
        "--suite", required=True, choices=("standard", "pairs", "retired", "all"), action=_Once
    )
    parser.add_argument("--output", type=Path, required=True, action=_Once)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
