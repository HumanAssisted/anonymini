"""Replay a local checkpoint and print only aggregate evidence and fictional case IDs."""

import argparse
import json
from collections import Counter
from pathlib import Path

from anonymini.model import LABELS, checksum, decode_labels, load_with_manifest
from anonymini.schema import KINDS
from research.corpus import annotations, digest
from research.review import TRAIN_REVIEW, VALIDATION_REVIEW
from research.train import batches, prepare, validate

from .score import PINS, evaluate, fixtures
from .validation import overlap, transformations


def code_provenance():
    """Pin the code around the weights, including the replacement and rejection policy."""
    root = Path(__file__).resolve().parents[1]
    files = {
        "anonymini": "__init__ __main__ schema audit rules pipeline hai model",
        "research": "context contrast corpus frames lexicon mixed ordinary readings review train pack",
        "evaluation": "report score validation",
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
    suites = ("dev", "blind", "replication", "confirmation", "challenge")
    return {
        "implementation": code_provenance(),
        "training_overlap": overlap(
            training, validation, {name: [case for case, _ in fixtures(name)] for name in suites}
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
        },
        "selected_epoch": fit["selected_epoch"],
        "validation": observed,
        "span_counts": by_kind,
        "validation_drafts": transformations(validation, model),
        **{name: evaluate(model, suite=name) for name in suites},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.adapter), indent=2, ensure_ascii=False, sort_keys=True))
