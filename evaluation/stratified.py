"""Report a serial multilingual sample. Check batching separately, never for production."""

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from anonymini.rules import screen_view
from anonymini.schema import LANGUAGES, Reject, checked
from research.corpus import digest
from research.pack import offline, require_digest
from research.resources import runtime_limits, single_job

from .diagnostics import budget, write_new
from .field import REASONS, measure, prepare_view
from .hardware import hardware, python_version
from .sources import CROSSWALK, SOURCES, documents, fingerprint

# One document may contain several paragraphs. A bounded block may be retried after
# memory pressure. Sample blocks retain integer counts in input order for paired
# comparisons. No identifiers, per-item hashes or source strings are recorded.
BLOCK = 64
BATCH = 8
SHAPES = {
    "sample": (2170, 2002, 12053, 1303, 2332),
    "paired": (2170, 2002, 12053, 1303, 2332),
    "batch": (24679, 23162, 149278, 13726, 26596),
}
FACTS = ("documents", "positive", "targets", "screen_passed", "eligible_paragraphs")
ROW = (
    "positive",
    "targets",
    "screen_passed",
    "risk_label",
    "returned",
    "covered",
    "full",
    "with_probe",
    "negative_untouched",
)


def sample(docs, design=None):
    """Take entire upstream groups, stratified by source and language membership."""
    lengths = Counter((d.source, d.group) for d in docs)
    languages = defaultdict(set)
    for doc in docs:
        languages[doc.source, doc.group].add(doc.language)
    strata = defaultdict(list)
    for (source, key), langs in languages.items():
        strata[source, tuple(sorted(langs))].append(key)
    selected = set()
    for (source, languages_present), keys in sorted(strata.items()):
        stride = 1 if source == "maskera" else 16 if "en" in languages_present else 4
        n = (len(keys) + stride - 1) // stride
        ranked = sorted(keys, key=lambda key, name=source: fingerprint(name + "\0" + key))
        selected.update((source, k) for k in ranked[:n])
        if design is not None:
            design.append(
                {
                    "source": source,
                    "languages": list(languages_present),
                    "stride": stride,
                    "groups": len(keys),
                    "selected_groups": n,
                    "documents": sum(lengths[source, k] for k in keys),
                    "selected_documents": sum(lengths[source, k] for k in ranked[:n]),
                }
            )
    return [d for d in docs if (d.source, d.group) in selected]


def inputs(part):
    """Never present rejected views to the neural detector, even for timing."""
    views = []
    for doc in part:
        try:
            _, view = prepare_view(doc)
            screen_view(view)
        except Reject as exc:
            if str(exc) not in REASONS:
                raise
            views.append([])
        else:
            views.append([t.text for t in view.turns])
    return views


def decode(model, texts, check):
    """Return tuples of spans, or the exact individual refusal reason."""
    import torch

    from anonymini.model import LABELS, decode_labels, words

    if model.training or not 1 <= len(texts) <= BATCH:
        raise ValueError("invalid inference batch")
    check()
    with torch.inference_mode():
        try:
            logits = model(texts)
        except Reject as exc:
            if str(exc) not in {"size", "alignment"}:
                raise
            if len(texts) == 1:
                return [str(exc)]
        else:
            lengths = [len(words(t)) for t in texts]
            if (
                logits.ndim != 3
                or tuple(logits.shape) != (len(texts), max(lengths), len(LABELS))
                or not torch.isfinite(logits).all()
            ):
                raise Reject("model")
            ids = logits.argmax(-1).tolist()
            return [
                tuple(checked(t, decode_labels(t, row[:length])))
                for t, row, length in zip(texts, ids, lengths, strict=True)
            ]
    # Split only a rejected group. Don't let one long view reject another.
    pivot = len(texts) // 2
    return decode(model, texts[:pivot], check) + decode(model, texts[pivot:], check)


def predict(views, model, check):
    """Length sort inside a block. Restore by position, never by text equality."""
    order = sorted(
        (len(text), i, j) for i, items in enumerate(views) for j, text in enumerate(items)
    )
    values = [[None] * len(texts) for texts in views]
    for start in range(0, len(order), BATCH):
        group = order[start : start + BATCH]
        results = decode(model, [views[i][j] for _, i, j in group], check)
        for (_, i, j), item in zip(group, results, strict=True):
            values[i][j] = item
    return values


class Trace:
    """One view per instance. Record actual serial calls, or replay their batched equivalents."""

    def __init__(self, texts, *, model=None, predictions=None, check):
        if (model is None) == (predictions is None) or (
            predictions is not None and len(texts) != len(predictions)
        ):
            raise ValueError("missing predictions")
        self.model = model
        self.predictions = predictions
        self.texts = texts
        self.check = check
        self.actual = []

    def detect(self, text):
        n = len(self.actual)
        if (
            n >= len(self.texts)
            or text != self.texts[n]
            or (n and isinstance(self.actual[-1], str))
        ):
            raise ValueError("detector order changed")
        if self.model is not None:
            self.check()
            try:
                value = tuple(checked(text, self.model.detect(text)))
            except Reject as exc:
                if str(exc) not in {"size", "alignment"}:
                    raise
                value = str(exc)
        else:
            value = self.predictions[n]
        self.actual.append(value)
        if isinstance(value, str):
            raise Reject(value)
        return list(value)

    def finish(self):
        # Capture.complete in field.measure stops on the first detector error.
        if len(self.actual) != len(self.texts) and not (
            self.actual and isinstance(self.actual[-1], str)
        ):
            raise ValueError("missing detector calls")
        return self.actual


def measured(doc, trace):
    from .compare import check_row

    counts, kinds, reason, micros = measure(doc, trace)
    check_row([doc.source, doc.language, 0, dict(counts), kinds, reason, micros])
    if counts["screen_passed"]:
        counts["eligible_paragraphs"] = counts["paragraphs"]
    return (counts, kinds, reason), trace.finish() if trace else []


def reporting_groups(doc, counts):
    groups = ["all", doc.source, doc.language, doc.source + "/" + doc.language]
    groups.append("screen_passed" if counts["screen_passed"] else "preflight_withheld")
    groups.append("risk_label" if counts["risk_label"] else "no_risk_label")
    if counts["screen_passed"] and not counts["risk_label"]:
        groups.append("unflagged_after_screen")
    return groups


def block_results(part, model, mode, check):
    if mode not in SHAPES or mode != "sample" and model is None:
        raise ValueError("unknown diagnostic mode")
    views = inputs(part)
    timing = Counter()
    outcomes, reasons = defaultdict(Counter), Counter()
    by_language = defaultdict(Counter)
    by_kind = defaultdict(Counter)
    stats = Counter()
    earlier = []
    if mode != "batch":
        start = time.perf_counter_ns()
        for doc, texts in zip(part, views, strict=True):
            trace = Trace(texts, model=model, check=check) if model is not None else None
            earlier.append(measured(doc, trace))
        timing["serial_us"] = (time.perf_counter_ns() - start) // 1000
    if mode != "sample":
        start = time.perf_counter_ns()
        predictions = predict(views, model, check)
        for i, doc in enumerate(part):
            trace = Trace(views[i], predictions=predictions[i], check=check)
            replay = measured(doc, trace)
            if mode == "batch":
                earlier.append(replay)
            else:
                before, actual = earlier[i]
                stats.update(
                    compared=len(actual),
                    changed_calls=sum(
                        a != b for a, b in zip(actual, predictions[i][: len(actual)], strict=True)
                    ),
                    changed_traces=int(actual != replay[1]),
                    changed_metrics=int(before != replay[0]),
                )
        timing["batch_us"] = (time.perf_counter_ns() - start) // 1000
    for doc, ((counts, kinds, reason), _) in zip(part, earlier, strict=True):
        for name, measures in kinds.items():
            by_kind[name].update(measures)
        for key in reporting_groups(doc, counts):
            outcomes[key].update(counts)
        if reason:
            reasons[reason] += 1
            by_language[doc.language][reason] += 1
    if outcomes["all"]["eligible_paragraphs"] != sum(map(len, views)):
        raise ValueError("screening or paragraph order changed")
    local = {}
    if mode != "batch":
        local["rows"] = [[counts[k] for k in ROW] for (counts, _, _), _ in earlier]
    return {
        **local,
        "scores": dict(outcomes),
        "refusals": reasons,
        "by_language": dict(by_language),
        "by_kind": dict(by_kind),
        "parity": stats,
        "timing": timing,
    }


def implementation():
    from anonymini.model import checksum

    from .experiment import provenance

    root = Path(__file__).parent
    return digest(
        [
            provenance()["sha256"],
            *(
                checksum(root / name)
                for name in (
                    "stratified.py",
                    "diagnostics.py",
                    "compare.py",
                )
            ),
        ]
    )


_SOURCES = frozenset(SOURCES)
_PAIRS = frozenset(f"{s}/{lang}" for s in _SOURCES for lang in LANGUAGES)
_PASS = {"screen_passed", "preflight_withheld"}
_RISK = {"risk_label", "no_risk_label"}
_GROUPS = _SOURCES | _PAIRS | _PASS | _RISK | set(LANGUAGES) | {"all", "unflagged_after_screen"}


def validate_slice(counts):
    from .compare import CALLS, FIELDS, GOLD, checked_counts

    fields = FIELDS | {"eligible_paragraphs"}
    c = checked_counts(counts, fields)
    screened = c["screen_passed"]
    if (
        not 0 <= c["returned"] <= screened <= c["documents"]
        or c["risk_label"] > c["documents"]
        or c["raw_complete"] + c["detector_failed"] + c["supplementary_failed"] > screened
        or c["raw_complete"] > c["detector_calls"] + c["supplementary_calls"]
        or sum(c[k] for k in CALLS) > c["eligible_paragraphs"]
        or not screened <= c["eligible_paragraphs"] <= c["paragraphs"]
        or not screened
        and any(c[k] for k in fields - set(GOLD) - {"documents"})
        or not c["documents"]
        and any(c.values())
    ):
        raise ValueError("inconsistent sample totals")


def validate_replay(overall, parity, mode):
    from .compare import CALLS, checked_counts

    fields = (
        {"compared", "changed_calls", "changed_traces", "changed_metrics"}
        if mode == "paired"
        else set()
    )
    stats = checked_counts(parity, fields)
    if set(parity) != fields:
        raise ValueError("invalid sample mode")
    if mode != "sample" and (
        overall["raw_complete"] + overall["detector_failed"] + overall["supplementary_failed"]
        != overall["screen_passed"]
    ):
        raise ValueError("missing detector activity")
    if mode == "paired" and (
        stats["compared"] != sum(overall[k] for k in CALLS)
        or stats["changed_calls"] > stats["compared"]
        or stats["changed_calls"]
        and not stats["changed_traces"]
        or stats["changed_traces"] > min(stats["changed_calls"], overall["screen_passed"])
        or stats["changed_metrics"] > stats["changed_traces"]
        # Each screened document accounts for at least one call. Only
        # additional calls can differ again within an already changed trace.
        or stats["changed_calls"] - stats["changed_traces"]
        > stats["compared"] - overall["screen_passed"]
    ):
        raise ValueError("invalid replay counts")


def validate_groups(scores, by_language, reasons):
    """Every displayed partition must account for the same documents."""
    if not scores.keys() <= _GROUPS or not by_language.keys() <= set(LANGUAGES):
        raise ValueError("unknown sample group")
    for counts in scores.values():
        if not counts.get("documents"):
            raise ValueError("invalid sample count")
        validate_slice(counts)
    all_counts = Counter(scores["all"])

    def combined(keys):
        return sum((Counter(scores[k]) for k in keys if k in scores), Counter())

    for group in (_PASS, _RISK):
        if combined(group) != all_counts:
            raise ValueError("inconsistent sample totals")
    screened = Counter(scores.get("screen_passed", {}))
    unflagged = Counter(scores.get("unflagged_after_screen", {}))
    risk = Counter(scores.get("risk_label", {}))
    no_risk = Counter(scores.get("no_risk_label", {}))
    if (
        screened["documents"] != all_counts["screen_passed"]
        or screened["screen_passed"] != screened["documents"]
        or scores.get("risk_label", {}).get("documents", 0) != all_counts["risk_label"]
        or scores.get("risk_label", {}).get("risk_label", 0) != all_counts["risk_label"]
        or unflagged["documents"] != screened["documents"] - screened["risk_label"]
        or unflagged["screen_passed"] != unflagged["documents"]
        or unflagged["risk_label"]
        or not unflagged <= screened
        or not unflagged <= no_risk
        or not screened - unflagged <= risk
        or unflagged["screen_passed"] != no_risk["screen_passed"]
    ):
        raise ValueError("inconsistent sample totals")
    # The intersections must also be possible samples. When all no-risk
    # documents pass, no counts can remain in the withheld intersection.
    for intersection in (screened - unflagged, no_risk - unflagged, risk - (screened - unflagged)):
        validate_slice(intersection)
    for source in _SOURCES:
        if combined(f"{source}/{lang}" for lang in LANGUAGES) != Counter(scores.get(source, {})):
            raise ValueError("inconsistent sample totals")
    for lang in LANGUAGES:
        counts = Counter(scores.get(lang, {}))
        if combined(f"{source}/{lang}" for source in _SOURCES) != counts:
            raise ValueError("inconsistent sample totals")
        if sum(by_language.get(lang, {}).values()) != counts["documents"] - counts["returned"]:
            raise ValueError("inconsistent language refusals")
    if combined(_PAIRS) != all_counts:
        raise ValueError("inconsistent sample totals")
    if sum(reasons.values()) != all_counts["documents"] - all_counts["returned"]:
        raise ValueError("inconsistent language refusals")


def check_part(part, mode, n, *, persisted=True):
    """Reject unknown data or malformed numeric blocks before merging or resuming."""
    from .compare import KIND_FIELDS, checked_counts

    if not isinstance(mode, str) or mode not in SHAPES or type(n) is not int or n < 1:
        raise ValueError("invalid sample mode or count")

    fields = {"scores", "refusals", "by_language", "by_kind", "parity", "timing"}
    if persisted:
        fields.add("peak_mib")
    if mode != "batch":
        fields.add("rows")
    if (
        not isinstance(part, dict)
        or set(part) != fields
        or any(not isinstance(part[k], dict) for k in fields - {"rows", "peak_mib"})
        or persisted
        and (type(part["peak_mib"]) is not int or part["peak_mib"] < 0)
        or mode != "batch"
        and (
            not isinstance(part["rows"], list)
            or len(part["rows"]) != n
            or any(
                not isinstance(row, list)
                or len(row) != len(ROW)
                or any(type(v) is not int or v < 0 for v in row)
                for row in part["rows"]
            )
        )
        or not part["by_kind"].keys() <= CROSSWALK.keys()
        or not part["by_language"].keys() <= set(LANGUAGES)
        or "all" not in part["scores"]
    ):
        raise ValueError("invalid sample block")
    if any(not isinstance(c, dict) for c in part["scores"].values()):
        raise ValueError("invalid sample count")
    overall = Counter(part["scores"]["all"])
    if overall["documents"] != n:
        raise ValueError("invalid sample count")
    for counts in part["by_kind"].values():
        c = checked_counts(counts, KIND_FIELDS)
        if not (
            c["covered"] <= c["returned"] <= c["targets"]
            and c["raw_covered"] <= c["raw_targets"] <= c["targets"]
            and c["raw_typed_matches"] <= min(c["raw_typed"], c["raw_covered"])
            and c["raw_typed"] <= c["raw_targets"]
        ):
            raise ValueError("invalid entity counts")
    reasons = checked_counts(part["refusals"], REASONS)
    combined = Counter()
    for counts in part["by_language"].values():
        combined.update(checked_counts(counts, REASONS))
    validate_groups(part["scores"], part["by_language"], reasons)
    if reasons != combined:
        raise ValueError("inconsistent language refusals")
    expected = {"sample": {"serial_us"}, "paired": {"serial_us", "batch_us"}, "batch": {"batch_us"}}
    if set(part["timing"]) != expected[mode]:
        raise ValueError("invalid sample mode")
    checked_counts(part["timing"], expected[mode])
    validate_replay(overall, part["parity"], mode)


def summarize(parts, mode, rules):
    from .compare import rates

    if not isinstance(mode, str) or mode not in SHAPES:
        raise ValueError("invalid sample mode")
    totals, by_language = defaultdict(Counter), defaultdict(Counter)
    timing, reasons, parity = Counter(), Counter(), Counter()
    by_kind = defaultdict(Counter)
    for part in parts:
        for name, measures in part["by_kind"].items():
            by_kind[name].update(measures)
        for key, values in part["scores"].items():
            totals[key].update(values)
        for lang, values in part["by_language"].items():
            by_language[lang].update(values)
        timing.update(part["timing"])
        reasons.update(part["refusals"])
        parity.update(part["parity"])
    overall = totals["all"]
    for key in (
        "targets",
        "returned",
        "covered",
        "raw_targets",
        "raw_covered",
        "raw_typed",
        "raw_typed_matches",
    ):
        total = "returned_targets" if key == "returned" else key
        if sum(v[key] for v in by_kind.values()) != overall[total]:
            raise ValueError("missing entity categories")
    completed = (
        overall["raw_complete"] + overall["detector_failed"] + overall["supplementary_failed"]
    )
    attempted = overall["detector_calls"] + overall["supplementary_calls"]
    if sum(by_language.values(), Counter()) != reasons:
        raise ValueError("inconsistent language refusals")
    if (
        attempted + overall["detector_failed"] + overall["supplementary_failed"]
        > overall["eligible_paragraphs"]
    ):
        raise ValueError("unexpected detector activity")
    if rules:
        if completed or attempted:
            raise ValueError("unexpected detector activity")
    elif completed != overall["screen_passed"] or not (
        overall["raw_complete"] <= attempted <= overall["eligible_paragraphs"]
    ):
        raise ValueError("missing detector activity")
    validate_groups(totals, by_language, reasons)
    if tuple(overall[k] for k in FACTS) != SHAPES[mode] or (
        overall["returned"] + sum(reasons.values()) != overall["documents"]
    ):
        raise ValueError("incomplete diagnostic")
    validate_replay(overall, parity, mode)
    return {
        "scores": {
            key: {"counts": counts, "rates": rates(counts, rules=rules)}
            for key, counts in totals.items()
        },
        "refusals": reasons,
        "refusals_by_language": dict(by_language),
        "by_kind": dict(by_kind),
        "comparison": "Compare only identical sample selections. The sample intentionally oversamples non-English groups. Compare full runs separately.",
        "population": "full_selection" if mode == "batch" else "unweighted_sample",
        "timing_note": "Diagnostic only. Includes resource checks at different frequencies. No speed comparison.",
        "peak_mib": max(p["peak_mib"] for p in parts),
        "parity": parity,
        "timing": timing,
    }


def verify_gate(reference, signature):
    """Only try the full batched secondary when all compared serial calls agree."""
    if not isinstance(reference, dict) or reference.get("mode") != "paired":
        raise ValueError("run paired first")
    result = reference.get("result")
    if (
        not isinstance(signature, str)
        or not signature
        or reference.get("signature") != signature
        or not isinstance(result, dict)
        or reference.get("digest") != digest(["paired", signature, result])
    ):
        raise ValueError("different paired inputs")
    try:
        values = result["scores"]["all"]["counts"]
        parity = result["parity"]
    except (KeyError, TypeError):
        raise ValueError("missing paired counts") from None
    if (
        not isinstance(values, dict)
        or not isinstance(parity, dict)
        or any(type(x) is not int or x < 0 for x in values.values())
    ):
        raise ValueError("invalid paired counts")
    counts = Counter(values)
    if (
        tuple(counts[k] for k in FACTS) != SHAPES["paired"]
        or type(parity.get("compared")) is not int
        or not counts["screen_passed"] <= parity["compared"] <= counts["eligible_paragraphs"]
        or parity["compared"]
        != sum(
            counts[k]
            for k in (
                "detector_calls",
                "detector_failed",
                "supplementary_calls",
                "supplementary_failed",
            )
        )
        or any(
            type(parity.get(k)) is not int or parity[k] != 0
            for k in ("changed_calls", "changed_traces", "changed_metrics")
        )
    ):
        raise ValueError("serial/batch disagreement")


def preflight(reference, args, revision):
    """Reject a different candidate before loading corpora or model weights."""
    verify_gate(reference, reference.get("signature") if isinstance(reference, dict) else None)
    run = reference.get("run")
    header = run.get("provenance") if isinstance(run, dict) else None
    if (
        not isinstance(header, dict)
        or header.get("limits") != runtime_limits()
        or not isinstance(header.get("model"), dict)
        or ("supplement" in header["model"]) != args.supplement
        or run.get("model") != args.size
        or run.get("adapter") != args.expected_sha256
        or run.get("implementation") != revision
    ):
        raise ValueError("different paired candidate")


def order_digest(docs):
    """No individual identifiers, text or per-document hashes in the report."""
    return digest([[d.source, d.language, d.group, fingerprint(d.text)] for d in docs])


def trial(args, model, meta, check, start_revision, docs, audit):
    import pyarrow

    from .compare import check_header
    from .experiment import authored_keys, check_overlap, dialogue_keys, provenance, read

    header = {
        "model": meta,
        "implementation": provenance(),
        "python": python_version(),
        "hardware": hardware(),
        "pyarrow": pyarrow.__version__,
        "limits": runtime_limits(),
    }
    check_header(header, sample=args.mode == "sample")
    design = []
    selected = sample(docs, design)
    signature = digest([start_revision, header, audit, order_digest(selected)])
    gate = None
    if args.mode == "batch":
        reference = read(args.paired)
        verify_gate(reference, signature)
        gate = reference["digest"]
    else:
        docs = selected
    root = args.output
    header = {
        "provenance": header,
        "audit": audit,
        "sample_design": design,
        "paired_digest": gate,
        "signature": signature,
        "scope": args.mode,
        "count": len(docs),
        "data": order_digest(docs),
        "implementation": start_revision,
        "adapter": meta.get("adapter_sha256"),
        "model": meta["size"],
    }
    head = root / "run.json"
    if args.resume:
        if read(head) != header:
            raise ValueError("changed inputs")
    else:
        if implementation() != start_revision:
            raise ValueError("diagnostic changed")
        root.mkdir(mode=0o700, parents=True)
        write_new(head, header)
    authored = authored_keys() | dialogue_keys()
    parts = []
    started = time.monotonic()
    for i in range(0, len(docs), BLOCK):
        check()
        part = docs[i : i + BLOCK]
        for d in part:
            check_overlap(d.text, authored)
        path = root / f"{i // BLOCK:04d}.json"
        key = digest([header, i, order_digest(part)])
        if path.is_symlink():
            raise ValueError("unexpected symlink")
        if args.resume and path.exists():
            block = read(path)
            if (
                not isinstance(block, dict)
                or set(block) != {"digest", "result"}
                or not isinstance(block.get("result"), dict)
                or block.get("digest") != digest([key, block["result"]])
            ):
                raise ValueError("corrupted block")
            result = block["result"]
            check_part(result, args.mode, len(part))
        else:
            result = block_results(part, model, args.mode, check)
            result["peak_mib"] = check()
            check_part(result, args.mode, len(part))
            if implementation() != start_revision:
                raise ValueError("diagnostic changed")
            write_new(path, {"digest": digest([key, result]), "result": result})
        parts.append(result)
        if not i % (BLOCK * 4):
            print(
                json.dumps(
                    {
                        "processed": i + len(part),
                        "elapsed_s": round(time.monotonic() - started),
                        "peak_mib": check(),
                    }
                ),
                flush=True,
            )
    result = summarize(parts, args.mode, model is None)
    if implementation() != start_revision:
        raise ValueError("diagnostic changed")
    check()
    report = {
        "run": header,
        "mode": args.mode,
        "signature": signature,
        "result": result,
        "digest": digest([args.mode, signature, result]),
    }
    write_new(root / "complete.json", report)
    print(json.dumps({k: v for k, v in result.items() if k != "scores"} | result["scores"]["all"]))


def validate_trial(args):
    if (args.mode == "batch") != bool(args.paired):
        raise ValueError("paired inputs")
    if args.size == "rules":
        if (
            args.mode != "sample"
            or args.supplement
            or args.adapter is not None
            or args.expected_sha256 is not None
        ):
            raise ValueError("rules only")
    else:
        require_digest(args.expected_sha256)
        if args.size in {"mbert", "qwen2b"} and (args.mode != "sample" or not args.supplement):
            raise ValueError("challengers require an expanded serial sample")
        if args.adapter is None or args.size == "e2b" and not args.supplement:
            raise ValueError("adapter arguments")
    if args.paired and (args.paired.is_symlink() or not args.paired.is_file()):
        raise ValueError("missing parity check")
    complete = args.output / "complete.json"
    if (
        args.output.is_symlink()
        or complete.is_symlink()
        or complete.exists()
        or not args.resume
        and args.output.exists()
        or args.resume
        and ((args.output / "run.json").is_symlink() or not (args.output / "run.json").is_file())
    ):
        raise ValueError("result directory")


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--size", choices=["rules", "270m", "1b", "e2b", "mbert", "qwen2b"], required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--supplement", action="store_true")
    parser.add_argument("--mode", choices=SHAPES, required=True)
    parser.add_argument("--paired", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        validate_trial(args)
    except ValueError:
        parser.error("invalid diagnostic arguments or result directory")

    def check():
        directory = next(path for path in (args.output, *args.output.parents) if path.is_dir())
        return budget(directory, args.size)

    with single_job():
        check()
        offline()
        from .compare import check_selection
        from .experiment import detector, read
        from .report import pin_replay

        start_revision = implementation()
        if args.paired:
            preflight(read(args.paired), args, start_revision)
        pin_replay()
        check()
        audit = {}
        docs = list(documents(args.data, audit))
        check_selection(audit)
        check()
        model, meta = detector(
            args.size, args.adapter, args.expected_sha256, check=check, supplement=args.supplement
        )
        try:
            check()
            trial(args, model, meta, check, start_revision, docs, audit)
        finally:
            if args.size in {"e2b", "qwen2b"}:
                model.close()


if __name__ == "__main__":
    main()
