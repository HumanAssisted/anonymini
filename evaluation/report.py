"""Replay a local checkpoint and print only aggregate evidence and fictional case IDs."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from anonymini.model import LABELS, checksum, decode_labels, load_with_manifest
from anonymini.schema import KINDS
from research.corpus import annotations, digest
from research.dialogues import LEDGER
from research.review import TRAIN_REVIEW, VALIDATION_REVIEW
from research.train import batches, prepare, validate

from .score import PINS, SUITES, evaluate, fixtures
from .utility import coreference, examples, utility
from .validation import overlap, transformations


def code_provenance():
    """Pin the code around the weights, including the replacement and rejection policy."""
    root = Path(__file__).resolve().parents[1]
    files = {
        "anonymini": "__init__ __main__ schema audit amounts descriptions references rules pipeline hai model",
        "research": "context contrast corpus dialogue_frames dialogues frames lexicon meaning mixed ordinary readings review train pack",
        "evaluation": "report score utility validation",
    }
    values = {
        f"{package}/{module}.py": checksum(root / package / f"{module}.py")
        for package, modules in files.items()
        for module in modules.split()
    }
    return {"sha256": digest(values), "files": values}


def span_breakdown(model, rows):
    import torch

    by_kind = {k: Counter(tp=0, fp=0, fn=0) for k in KINDS}
    with torch.inference_mode():
        for part in batches(rows):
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


def comparison_only(directory):
    """Apply today's policy and scoring to an earlier compatible adapter.

    This is an inference comparison only. Its training hashes are the ones
    recorded with the earlier experiment. Never stage it as a current fit.
    """
    model, meta = load_with_manifest(directory)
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
        "transfer": evaluate(model, include_baselines=False, suite="transfer"),
        "utility": utility(model),
        "generalization": utility(model, suite="generalization"),
        "coreference": coreference(model),
    }


def report(directory):
    instance, meta = load_with_manifest(directory)
    return replay(instance, meta)


def replay(model, meta):
    fit = meta["experiment"]
    training, training_id = prepare("train", TRAIN_REVIEW, require_all=True)
    validation, validation_id = prepare("validation")
    if (
        fit["review_sha256"] != checksum(TRAIN_REVIEW)
        or fit["validation_review_sha256"] != checksum(VALIDATION_REVIEW)
        or fit["train_sha256"] != training_id
        or fit["validation_sha256"] != validation_id
    ):
        raise ValueError("mismatched corpus")
    observed = validate(model, validation)
    history = fit["history"]
    if (
        not 1 <= len(history) <= 12
        or [r["epoch"] for r in history] != list(range(1, len(history) + 1))
        or max(history, key=lambda r: (r["macro_f2"], -r["overredacted"]))["epoch"]
        != fit["selected_epoch"]
    ):
        raise ValueError("inconsistent model selection")
    selected = history[fit["selected_epoch"] - 1]
    if any(selected[k] != value for k, value in observed.items()):
        raise ValueError("validation replay changed")
    by_kind = span_breakdown(model, validation)
    if any(sum(c[k] for c in by_kind.values()) != observed[k] for k in ("tp", "fp", "fn")):
        raise ValueError("category totals changed")
    return {
        "implementation": code_provenance(),
        "training_overlap": overlap(
            training,
            validation,
            {name: [case for case, _ in fixtures(name)] for name in SUITES}
            | {
                suite: [dict(row, probes=[]) for row in examples(suite)]
                for suite in ("utility", "generalization")
            },
        ),
        "adapter_sha256": meta["sha256"],
        "base_revision": meta["revision"],
        "inputs": {
            "train": len(training),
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
        "validation_drafts": transformations(validation, model),
        "utility": utility(model),
        "generalization": utility(model, suite="generalization"),
        "coreference": coreference(model),
        **{name: evaluate(model, suite=name) for name in SUITES},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument(
        "--comparison-only",
        action="store_true",
        help="score a prior checkpoint on transfer with the current runtime, without staging",
    )
    args = parser.parse_args()
    result = comparison_only(args.adapter) if args.comparison_only else report(args.adapter)
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
