"""Replay a local checkpoint and print only aggregate evidence and fictional case IDs."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from anonymini.__main__ import _Once
from anonymini.schema import KINDS, Reject
from research.corpus import annotations, digest
from research.dialogues import LEDGER
from research.infer import adapter_files
from research.resources import check_pressure
from research.review import TRAIN_REVIEW, VALIDATION_REVIEW

from .hardware import python_version
from .score import PINS, SUITES, evaluate
from .utility import coreference, utility
from .validation import comparison_views, overlap, transformations


def pin_replay():
    """Match the one-threaded reference fits when reporting or staging."""
    python_version()
    import torch

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)


def source_checksum(path):
    """Fingerprint small source files without importing the model stack."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def experiment_provenance():
    root = Path(__file__).resolve().parents[1]
    files = code_provenance()["files"]
    files.update(
        (name, source_checksum(root / name))
        for name in (
            "research/train-review.jsonl",
            "research/validation-review.jsonl",
            "research/supplement-review.jsonl",
            "research/dialogue-review.jsonl",
            "evaluation/sources.json",
        )
    )
    return {"sha256": digest(files), "files": files}


def code_provenance():
    """Pin the code around the weights, including the replacement and rejection policy."""
    root = Path(__file__).resolve().parents[1]
    files = {
        "anonymini": "__init__ __main__ schema characters audit annotation amounts descriptions references rules pipeline hai model",
        "research": "__init__ adaptation bindings binding_training disputes export_rust roles role_training blend contextual edge privacy reasons context contrast corpus dialogue_frames dialogues frames lexicon meaning mixed ordinary readings review train pack resources scale recovery supplement supplement_frames expanded gemma4 mbert qwen release verify infer",
        "evaluation": "__init__ attribution binding_overlap binding_scores challengers compare contextual decoding diagnostics dispute_overlap dispute_scores experiment field fresh fresh_stats frontier frontier_stats hardware narratives native objects overlap ownership pairs performance privacy_compare report role_overlap role_replay sample_compare score sensitivity sources startup stratified stress utility validation",
    }
    values = {
        f"{package}/{module}.py": source_checksum(root / package / f"{module}.py")
        for package, modules in files.items()
        for module in modules.split()
    }
    values["evaluation/dialogue-pairs.jsonl"] = source_checksum(
        root / "evaluation/dialogue-pairs.jsonl"
    )
    values["research/verification.json"] = source_checksum(root / "research/verification.json")
    return {"sha256": digest(values), "files": values}


def span_breakdown(model, rows):
    import torch

    from anonymini.model import decode_labels
    from research.train import batches

    by_kind = {k: Counter(tp=0, fp=0, fn=0) for k in KINDS}
    with torch.inference_mode():
        for part in batches(rows):
            check_pressure()
            tags = model([r["text"] for r in part]).argmax(-1).tolist()
            for row, pred in zip(part, tags, strict=True):
                guess = set(decode_labels(row["text"], pred[: len(row["labels"])]))
                truth = set(annotations(row))
                for label, spans in (
                    ("tp", guess & truth),
                    ("fp", guess - truth),
                    ("fn", truth - guess),
                ):
                    for s in spans:
                        by_kind[s.kind][label] += 1
    return by_kind


def comparison_only(directory, *, expected_sha256=None):
    """Apply today's policy and scoring to an earlier compatible adapter.

    This is an inference comparison only. Its training hashes are the ones
    recorded with the earlier experiment. Never stage it as a current fit.
    """
    from anonymini.model import checksum, load_with_manifest

    python_version()
    with adapter_files(directory) as snapshot:
        model, meta = load_with_manifest(snapshot, expected_sha256=expected_sha256)
    exp = meta["experiment"]
    keys = ("train_sha256", "validation_sha256", "review_sha256", "validation_review_sha256")
    if (
        not isinstance(exp, dict)
        or type(exp.get("selected_epoch")) is not int
        or not 1 <= exp["selected_epoch"] <= 12
        or any(
            not isinstance(exp.get(k), str) or not re.fullmatch(r"[0-9a-f]{64}", exp[k])
            for k in keys
        )
    ):
        raise ValueError("invalid comparison metadata")
    return {
        "adapter_sha256": meta["sha256"],
        "base_revision": meta["revision"],
        "selected_epoch": exp["selected_epoch"],
        "implementation": code_provenance(),
        "inputs": {
            **{key: exp[key] for key in keys},
            "evaluation_sha256": PINS,
            "coreference_review_sha256": checksum(LEDGER),
        },
        "transfer": evaluate(
            model, include_baselines=False, suite="transfer", check=check_pressure
        ),
        "utility": utility(model, check=check_pressure),
        "generalization": utility(model, suite="generalization", check=check_pressure),
        "coreference": coreference(model, check=check_pressure),
    }


def report(directory, *, expected_sha256=None):
    from anonymini.model import load_with_manifest

    python_version()
    with adapter_files(directory) as snapshot:
        instance, meta = load_with_manifest(snapshot, expected_sha256=expected_sha256)
    return replay(instance, meta)


def replay(model, meta, *, progress=lambda name: None):
    from anonymini.model import LABELS, checksum
    from research.pack import clean_progress, clean_recipe
    from research.train import prepare, validate

    python_version()
    before = experiment_provenance()
    packaged = clean_recipe(meta)
    fit = meta["experiment"]
    history = clean_progress(fit)
    training, training_id = prepare(
        "train", TRAIN_REVIEW, require_all=True, supplement="supplement" in packaged
    )
    if "supplement" in packaged and packaged["training_rows"] != len(training):
        raise ValueError("mismatched training count")
    validation, validation_id = prepare("validation")
    if (
        fit.get("review_sha256") != checksum(TRAIN_REVIEW)
        or fit.get("validation_review_sha256") != checksum(VALIDATION_REVIEW)
        or fit.get("train_sha256") != training_id
        or fit.get("validation_sha256") != validation_id
    ):
        raise ValueError("mismatched corpus")
    progress("validation")
    observed = validate(model, validation, check=check_pressure)
    selected = history["history"][history["selected_epoch"] - 1]
    if any(selected[k] != value for k, value in observed.items()):
        raise ValueError("validation replay changed")
    progress("span_counts")
    by_kind = span_breakdown(model, validation)
    if any(sum(c[k] for c in by_kind.values()) != observed[k] for k in ("tp", "fp", "fn")):
        raise ValueError("category totals changed")
    progress("validation_drafts")
    result = {
        "implementation": code_provenance(),
        "training_overlap": overlap(training, validation, comparison_views()),
        "adapter_sha256": meta["sha256"],
        "base_revision": meta["revision"],
        "inputs": {
            **packaged,
            "train": len(training),
            "train_spans": sum(len(row["spans"]) for row in training),
            "validation": len(validation),
            "labels": len(LABELS),
            "train_sha256": training_id,
            "validation_sha256": validation_id,
            "review_sha256": checksum(TRAIN_REVIEW),
            "validation_review_sha256": checksum(VALIDATION_REVIEW),
            "evaluation_sha256": PINS,
            "coreference_review_sha256": checksum(LEDGER),
        },
        "selected_epoch": fit["selected_epoch"],
        "validation": observed,
        "span_counts": by_kind,
        "validation_drafts": transformations(validation, model, check=check_pressure),
    }
    progress("utility")
    result["utility"] = utility(model, check=check_pressure)
    progress("generalization")
    result["generalization"] = utility(model, suite="generalization", check=check_pressure)
    progress("coreference")
    result["coreference"] = coreference(model, check=check_pressure)
    for name in SUITES:
        progress(name)
        result[name] = evaluate(model, suite=name, check=check_pressure)
    if experiment_provenance() != before or clean_recipe(meta) != packaged:
        raise ValueError("changed replay inputs")
    return result


def main():
    from research.pack import offline, require_digest
    from research.resources import single_job

    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--adapter", required=True, type=Path, action=_Once)
    parser.add_argument(
        "--expected-sha256", required=True, action=_Once, help="trusted adapter digest"
    )
    parser.add_argument(
        "--comparison-only",
        action="store_true",
        help="score a prior checkpoint on transfer with the current runtime, without staging",
    )
    try:
        args = parser.parse_args()
        require_digest(args.expected_sha256)
    except Reject:
        parser.error("invalid or duplicate arguments")

    with single_job():
        check_pressure()
        offline()
        pin_replay()
        scorer = comparison_only if args.comparison_only else report
        result = scorer(args.adapter, expected_sha256=args.expected_sha256)
        check_pressure()
        print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
