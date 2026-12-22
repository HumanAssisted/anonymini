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
from copy import copy
from pathlib import Path

from anonymini.__main__ import _Once
from anonymini.audit import LABEL, probe_hits
from anonymini.pipeline import _trace_draft
from anonymini.schema import Reject, checked, parse, strict_json
from research import binding_training, bindings, disputes, privacy, role_training, roles
from research.corpus import SEED, annotations, digest
from research.infer import CONTINUATIONS, DISK_BACKED, model_arguments, validate_arguments
from research.resources import runtime_limits, single_job
from research.review import TRAIN_REVIEW, VALIDATION_REVIEW, render_with_replacements

from . import attribution, frontier, frontier_stats, ownership
from .decoding import CONTEXT_CONFIG, coverage
from .diagnostics import budget, development_model, result_path, rules_session, write_new
from .field import REASONS, effective_edits
from .hardware import hardware
from .objects import Replay
from .pairs import collateral, link_scores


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
    # Build denominators independently of whether inference can return a view.
    target, gold_values = render_with_replacements(row)
    expected = effective_edits(view, [spans], [gold_values])[0]
    private = [s for s, _ in expected]
    mentions = [(0, s.start, s.end, tag) for s, tag in expected]
    named = [v for v in mentions if v[3] is not None]
    opportunities = link_scores(named, [], same_turn=True)
    if f["reason"] == "REPEATED_CLUE" and not opportunities["same"]:
        raise ValueError("missing repeated-clue antecedent")
    n_links = opportunities["same"] + opportunities["distinct"]
    stats = Counter(
        rows=1,
        keep=int(keep),
        change=int(not keep),
        marks=len(spans),
        controls=int(not spans),
        links=n_links,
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
            observed = set(checked(text, raw))
            # The focus alone can look right on both sides of a joint
            # contrast even if every conditioning clue is missed.
            stats["raw_focus_only_right"] = int(
                {s for s in gold if s.start < b and a < s.end}
                == {s for s in observed if s.start < b and a < s.end}
            )
            raw_counts = coverage(
                view, [[(s.start, s.end) for s in spans]], [[(s, None) for s in raw]]
            )
            stats.update({"raw_" + k: v for k, v in raw_counts.items()})
            stats.update(
                raw_scored=1,
                raw_exact=int(gold == observed),
                raw_focus_right=int(gold == observed and stats["raw_focus_only_right"]),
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
    stats.update(
        returned=1,
        keep_returned=int(keep),
        change_returned=int(not keep),
        links_returned=n_links,
        exact=int(output == target),
        controls_returned=int(not spans),
        untouched_controls=int(not spans and output == text),
        overedited=int(not spans and output != text),
    )
    # Use the rendered boundaries on both sides. A copied possessive or a
    # retained suffix must not count as an edit to an adjacent word.
    edits = effective_edits(view, groups, values)
    marks = [[(s.start, s.end) for s in private]]
    stats.update(coverage(view, marks, edits))
    actual = []
    for (s, _), original, value in zip(edits[0], groups[0], values[0], strict=True):
        if s.start < b and a < s.end:
            # For possessives the effective span can exclude whitespace
            # before a retained suffix. Slice at the rendered label itself.
            end = len(value)
            if s.end != original.end:
                label = LABEL.search(value)
                if label is None:
                    raise ValueError("missing rendered label")
                end = label.end()
            actual.append((s, value[s.start - original.start : end]))
    focused = (
        not actual
        if keep
        else len(actual) == 1
        and a <= actual[0][0].start < actual[0][0].end <= b
        and text[a : actual[0][0].start] + actual[0][1] + text[actual[0][0].end : b]
        == f["expected"]
    )
    # A removed repeated word must resolve to its antecedent. An exact
    # location alone gets no credit if the age or profession survived.
    outside = collateral(mentions, edits)
    links = link_scores(
        named,
        [(0, s.start, s.end, tag) for s, tag in edits[0] if tag is not None],
        same_turn=True,
    )
    n_right = links["same_right"] + links["distinct_right"]
    stats.update(
        focus_only_right=int(focused),
        extra_edits=sum(outside.values()),
        non_mention_overwritten=int(bool(outside)),
        links_right=n_right,
    )
    probes = [s.source(text) for s in private if not probe_hits([target], [s.source(text)])]
    exposed = bool(probe_hits([output], probes))
    stats.update(
        probed=int(bool(probes)),
        exposed=int(exposed),
        incomplete_without_probe_hit=int(not exposed and stats["incomplete"]),
    )
    # Full credit requires all other replacements and surrounding wording
    # too. Hiding a job with a person tag must not count as success.
    success = (
        focused
        and output == target
        and n_links == n_right
        and not (outside or stats["incomplete"] or exposed)
    )
    stats.update(
        focus_right=int(success),
        keep_right=int(keep and success),
        changed_keep=int(keep and not focused),
        change_right=int(not keep and success),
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
            both_returned=int(pair["returned"] == 2),
            both_focus_only_right=int(pair["focus_only_right"] == 2),
            both_focus_right=int(pair["focus_right"] == 2),
        )
        if model is not None:
            pair["both_raw_exact"] = int(pair["raw_exact"] == 2)
            pair["both_raw_focus_right"] = int(pair["raw_focus_right"] == 2)
            pair["both_raw_focus_only_right"] = int(pair["raw_focus_only_right"] == 2)
        for group in ("all", a["language"], a["topic"], a["language"] + "/" + a["topic"]):
            totals[group].update(pair)
    return totals


def quantities(rows, model, check):
    """Count false alarms and abstentions separately for ordinary numbers.

    The normal release policy rejects unexplained residual digits. These
    controls test the cost of that rule. They are never training examples.
    """
    forms = {
        "en": (
            "The sample book contains @ pages.",
            "We counted @ marbles in the exercise.",
            "The printed sample has @ dots.",
        ),
        "sv": (
            "Provboken innehåller @ sidor.",
            "Vi räknade @ kulor i övningen.",
            "Tryckprovet har @ prickar.",
        ),
        "es": (
            "El libro de muestra contiene @ páginas.",
            "Contamos @ canicas en el ejercicio.",
            "La muestra impresa tiene @ puntos.",
        ),
    }
    rows = list(rows)
    if any(r["split"] != "validation" for r in rows):
        raise ValueError("cannot evaluate training examples")
    languages = defaultdict(Counter)
    terms = {
        (r["language"], roles.focus(r))
        for r in rows
        if r["split"] == "validation" and r["topic"] == "amount"
    }
    if len(terms) != 12:
        raise ValueError("missing quantity controls")
    for lang, value in sorted(terms):
        check()
        totals = languages[lang]
        for pattern in forms[lang]:
            text = pattern.replace("@", value)
            view = parse(
                {"language": lang, "view": "private", "turns": [{"speaker": "A", "text": text}]}
            )
            totals["cases"] += 1
            detector = None
            if model is not None:
                try:
                    spans = checked(text, model.detect(text))
                except Reject as exc:
                    if str(exc) not in REASONS:
                        raise
                    totals["raw_refused"] += 1
                    spans = Reject(str(exc))
                else:
                    start = pattern.index("@")
                    totals["raw_any_flagged"] += int(bool(spans))
                    for kind in {s.kind for s in spans}:
                        totals["raw_flagged_" + kind] += 1
                    totals["raw_number_flagged"] += int(
                        any(s.start < start + len(value) and start < s.end for s in spans)
                    )
                detector = Replay({"turns": [text]}, [spans])
            try:
                result, _ = _trace_draft(view, detector)
                totals["returned"] += 1
                unchanged = result["turns"][0]["text"] == text
                totals["unchanged"] += int(unchanged)
                totals["overedited"] += int(not unchanged)
            except Reject as exc:
                if str(exc) not in REASONS:
                    raise
                totals["refused"] += 1
                totals["refused_" + str(exc)] += 1
    combined = Counter(cases=0, returned=0, refused=0, overedited=0, unchanged=0)
    for lang in forms:
        if languages[lang]["cases"] != 12:
            raise ValueError("unbalanced quantity controls")
        combined.update(languages[lang])
    return {**combined, "languages": dict(languages)}


def role_scores(rows, model, check):
    """All siblings must be right to count a group. Count refusals separately."""
    totals = defaultdict(Counter)
    for group in roles.siblings(rows):
        r = group[0]
        if r["split"] != "validation":
            raise ValueError("cannot evaluate training examples")
        check()
        stats = Counter()
        for item in group:
            counts = context_row(item, model)
            stats.update(counts)
            totals["role/" + item["role"]].update(counts)
        stats.update(
            groups=1,
            group_exact=int(stats["exact"] == len(group)),
            group_returned=int(stats["returned"] == len(group)),
        )
        if model is not None:
            stats["group_raw_exact"] = int(stats["raw_exact"] == len(group))
        for key in ("all", r["language"], r["topic"], r["language"] + "/" + r["topic"]):
            totals[key].update(stats)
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
                    "evaluation/report.py",
                    "research/blend.py",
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
                    "research/roles.py",
                    "research/role_training.py",
                    "research/bindings.py",
                    "research/disputes.py",
                    "evaluation/dispute_overlap.py",
                    "evaluation/dispute_scores.py",
                    "research/binding_training.py",
                    "evaluation/binding_overlap.py",
                    "evaluation/privacy_compare.py",
                    "evaluation/binding_scores.py",
                    "evaluation/role_overlap.py",
                    "evaluation/overlap.py",
                    "research/edge.py",
                    "research/edge-contrasts.jsonl",
                    "research/edge-review.jsonl",
                )
            ],
        ]
    )


def continuation_binding(meta, expected, size):
    from research.blend import ARMS as legacy
    from research.reasons import ARMS

    exp = meta.get("experiment") if isinstance(meta, dict) else None
    plan = exp.get("adaptation") if isinstance(exp, dict) else None
    if not isinstance(plan, dict) or not isinstance(plan.get("schedule"), dict):
        raise ValueError("invalid development continuation")
    arm = plan["schedule"].get("arm")
    paired = arm in binding_training.ALL_ARMS
    is_role = paired or arm in role_training.ARMS
    module = binding_training if paired else role_training
    if (
        not isinstance(expected, str)
        or not re.fullmatch("[0-9a-f]{64}", expected)
        or expected != digest(plan)
        or exp.get("binding") != expected
        or plan.get("scope")
        != (
            "development-disputes-v1"
            if arm in binding_training.DISPUTE_ARMS
            else "development-bindings-v1"
            if paired
            else "development-roles-v1"
            if is_role
            else "development-continuation-v5"
        )
        or plan.get("decoder") != CONTEXT_CONFIG
        or not isinstance(plan.get("parent_sha256"), str)
        or not re.fullmatch("[0-9a-f]{64}", plan["parent_sha256"])
        or not isinstance(plan.get("selection"), dict)
        or plan.get("size") != size
        or size not in CONTINUATIONS
        or plan.get("seed") != SEED
        or arm not in (*ARMS, *legacy, *role_training.ARMS, *binding_training.ALL_ARMS)
        or (paired and plan["schedule"].get("binding_edition") != bindings.lineage())
        or (
            arm in binding_training.DISPUTE_ARMS
            and plan["schedule"].get("dispute_edition") != disputes.lineage()
        )
        or (arm == "bindings_rate" and plan.get("adapter_lr") != binding_training.PEAK_RATE)
        or (
            is_role
            and (
                plan["schedule"].get("edition") != roles.lineage()
                or plan["schedule"].get("objective") != module.objective(arm)
            )
        )
        or plan.get("context_edition") != (privacy.lineage() if is_role or arm in ARMS else None)
    ):
        raise ValueError("unrecognized development continuation")
    return {
        **plan["selection"],
        "arm": arm,
        "parent": plan["parent_sha256"],
        "plan_sha256": expected,
    }


def preflight_binding_fit(args, *, replay=False):
    """Fail before allocating a model if a matched continuation cannot be compared."""
    from research import adaptation
    from research.infer import open_directory, regular_bytes
    from research.pack import clean_limits

    from .privacy_compare import arms, selection_id

    try:
        with open_directory(args.adapter) as root:
            meta = strict_json(regular_bytes("adapter.json", 65536, parent=root))
    except (Reject, OSError, ValueError):
        raise ValueError("invalid continuation manifest") from None
    choice = continuation_binding(meta, args.plan_sha256, args.size)
    if (
        choice["arm"] in binding_training.DISPUTE_ARMS
        and not replay
        and getattr(args, "suite", None) != "disputes"
    ):
        raise ValueError("dispute continuations require the disputes suite")
    suite = getattr(args, "suite", None)
    if not replay:
        # The individual legacy suites predate matched controls. Keep them
        # available for those fits only. All contextual fits use a matched suite.
        if suite in ("standard", "pairs", "retired"):
            if choice["arm"] in adaptation.CONTEXT_ARMS:
                raise ValueError("incompatible continuation suite")
        elif suite is not None and choice["arm"] not in arms(suite):
            raise ValueError("incompatible continuation suite")
    plan = meta["experiment"]["adaptation"]
    selection = plan["selection"]
    required = selection_id(selection).keys() | {"epoch", "epochs", "seed", "supplement"}
    if selection.keys() != required:
        raise ValueError("unrecognized selection")
    if replay and choice["arm"] not in adaptation.CONTEXT_ARMS:
        return choice
    current = adaptation.recipe(
        argparse.Namespace(size=args.size, arm=choice["arm"], expected_sha256=choice["parent"]),
        plan["selection"],
        plan["schedule"],
    )
    if plan.get("implementation_sha256") != current["implementation_sha256"]:
        raise ValueError("retrain matched controls with the current implementation")
    for key in ("adapter_lr", "head_lr", "ordinary_weight", "max_grad_norm"):
        if type(plan.get(key)) is not type(current[key]) or plan[key] != current[key]:
            raise ValueError("unrecognized continuation hyperparameters")
    if replay:
        # The training machine need not be the replay machine. Still
        # validate its CPU limits and every non-environment field.
        clean_limits(plan.get("limits"))
        for key in ("limits", "python", "hardware", "runtime"):
            if key not in plan or type(plan[key]) is not type(current[key]):
                raise ValueError("incompatible continuation environment")
            current[key] = plan[key]
    if digest(plan) != digest(current):
        raise ValueError("incompatible continuation environment or plan")
    return choice


@contextmanager
def participant(args):
    """Require the fit protocol or a separate trusted continuation plan digest."""
    if not args.size:
        with rules_session(args) as check:
            yield None, None, check
        return
    if not args.plan_sha256:
        with development_model(args) as data:
            yield data
        return

    from research.infer import adapter_files, load_pinned
    from research.pack import offline

    from .report import pin_replay

    def check():
        return budget(args.output.parent, args.size)

    with single_job():
        check()
        offline()
        pin_replay()
        # The archived conversation replay does not select a development
        # suite. Verify its local continuation before opening the base too.
        suite = getattr(args, "suite", None)
        with adapter_files(args.adapter) as folder:
            local = copy(args)
            local.adapter = folder
            before = preflight_binding_fit(local, replay=suite is None)
            check()
            model, meta = load_pinned(local)
        try:
            check()
            choice = continuation_binding(meta, args.plan_sha256, args.size)
            if choice != before:
                raise ValueError("changed continuation manifest")
            yield model, choice, check
            check()
        finally:
            if args.size in DISK_BACKED:
                model.close()


def validation(selection, check):
    """The challenger and all continuation parents use the identical expanded fit."""
    from anonymini.model import checksum
    from research.train import EPOCHS, prepare

    if (
        not isinstance(selection, dict)
        or selection.get("supplement") is not True
        or selection.get("seed") != SEED
        or selection.get("epochs") != EPOCHS
        or type(selection.get("epoch")) is not int
        or not 1 <= selection["epoch"] <= EPOCHS
        or not {"validation_sha256", "train_sha256", "validation_review_sha256"} <= selection.keys()
    ):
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
    result_path(args)
    if args.plan_sha256 is not None and (
        args.size not in CONTINUATIONS or not re.fullmatch("[0-9a-f]{64}", args.plan_sha256)
    ):
        raise ValueError("invalid development plan")
    report = {
        "size": args.size or "rules",
        "scope": "development",
        "decoder": CONTEXT_CONFIG if args.size else None,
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
        prior = None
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
        if args.suite in {"roles", "bindings", "disputes"}:
            edition = roles.lineage()
            split = roles.reviewed()
            if model is not None:
                from research import edge

                from .role_overlap import complete

                prior = privacy.reviewed()
                check()
                items = edge.reviewed_rows()
                report["input_audit_sha256"] = digest(complete(split, train, val, items, prior))
                check()
            report.update(
                role_edition=edition,
                roles=role_scores(split["validation"], model, check),
                quantities=quantities(split["validation"], model, check),
            )
            if edition != roles.lineage() or report["roles"]["all"]["groups"] != 192:
                raise ValueError("invalid role edition")
            if args.suite in {"bindings", "disputes"}:
                from . import binding_overlap, binding_scores

                edition = bindings.lineage()
                added = bindings.reviewed()
                check()
                if model is not None:
                    earlier = {
                        "train": [*train, *items, *prior["train"]],
                        "validation": [*val, *prior["validation"]],
                    }
                    report["binding_audit_sha256"] = digest(
                        binding_overlap.audit(added, earlier, split)
                    )
                report.update(
                    binding_edition=edition,
                    bindings=binding_scores.score(added["validation"], model, check),
                )
                if edition != bindings.lineage():
                    raise ValueError("changed binding evidence")
                if args.suite == "disputes":
                    from . import dispute_overlap, dispute_scores

                    edition = disputes.lineage()
                    current = disputes.reviewed()
                    check()
                    if model is not None:
                        report["dispute_audit_sha256"] = digest(
                            dispute_overlap.audit(current, earlier, split, added)
                        )
                        check()
                    report.update(
                        dispute_edition=edition,
                        disputes=dispute_scores.score(current["validation"], model, check),
                    )
                    if edition != disputes.lineage():
                        raise ValueError("changed dispute evidence")
        if args.suite in {"standard", "all", "roles", "bindings", "disputes"}:
            if model is not None:
                from research.adaptation import score

                report.update(score(model, val, check))
            else:
                report["dialogue_validation"] = attribution.compare(
                    None, check, validation_only=True
                )
            report.update(ownership=ownership.compare(model, check))
        if args.suite in {"pairs", "all", "roles", "bindings", "disputes"}:
            edition = privacy.lineage()
            split = prior if prior is not None else privacy.reviewed()
            if model is not None:
                privacy.separate(
                    split["train"], split["validation"], base=train, original_validation=val
                )
            report.update(edition=edition, pairs=context_scores(split["validation"], model, check))
            if edition != privacy.lineage() or report["pairs"]["all"]["pairs"] != 120:
                raise ValueError("invalid validation edition")
        if args.suite in {"retired", "all", "roles", "bindings", "disputes"}:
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
    if "roles" in report:
        summary["roles"] = report["roles"]["all"]
        summary["quantities"] = {k: v for k, v in report["quantities"].items() if k != "languages"}
    if "bindings" in report:
        summary["bindings"] = report["bindings"]["counts"]["all"]
        for scope in ("pipeline", "detector_only"):
            summary["bindings_" + scope] = report["bindings"]["counts"][scope]
    if "disputes" in report:
        summary["disputes"] = report["disputes"]["counts"]["all"]
    if "retired" in report:
        summary["retired"] = report["retired"]["counts"]["all"]
    print(json.dumps(summary, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    model_arguments(parser)
    parser.add_argument("--plan-sha256", action=_Once)
    parser.add_argument(
        "--suite",
        required=True,
        choices=("standard", "pairs", "retired", "all", "roles", "bindings", "disputes"),
        help="all combines standard, pairs and retired. roles adds the meaning groups and ordinary numbers to all. bindings also requires assigning two values in context. disputes adds naturalistic pairs and corrections.",
        action=_Once,
    )
    parser.add_argument("--output", type=Path, required=True, action=_Once)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
