"""Build a local Gemma 4 adapter draft from a complete expanded fit. No Hub client."""

import argparse
import gc
import re
import subprocess
import sys
from pathlib import Path

from anonymini.schema import Reject
from evaluation.hardware import python_version

from .corpus import SEED, serialized
from .pack import (
    ROOT,
    card,
    checksums,
    clean_progress,
    clean_recipe,
    comparison,
    dataset,
    require_digest,
    staging,
    vacant,
    write_text,
)
from .review import TRAIN_REVIEW, VALIDATION_REVIEW

SCOPE = (
    "anonymini",
    "research",
    "evaluation",
    "examples",
    "pyproject.toml",
    "cards",
    "LICENSE",
    "README.md",
)


def revision(root=ROOT):
    """Link to the exact checkout including inference, policy, data and scoring code."""

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, timeout=20)

    value = git("rev-parse", "--verify", "HEAD").strip()
    if not re.fullmatch(rb"[0-9a-f]{40}", value) or git(
        "status", "--porcelain=v1", "--untracked-files=all", "--", *SCOPE
    ):
        raise Reject("source_changed")
    return value.decode("ascii")


def experiment(meta, ids):
    """Reconstruct the fixed recipe. Drop unrelated manifest fields or paths."""
    from anonymini.model import checksum

    from .gemma4 import BASE, REVISION
    from .train import EPOCHS

    fit = clean_recipe(meta)
    exp = meta["experiment"]
    progress = clean_progress(exp)
    inputs = {
        "train_sha256": ids["train"],
        "validation_sha256": ids["validation"],
        "review_sha256": checksum(TRAIN_REVIEW),
        "validation_review_sha256": checksum(VALIDATION_REVIEW),
    }
    if (
        meta.get("base") != BASE
        or meta.get("revision") != REVISION
        or "supplement" not in fit
        or fit["training_rows"] != 12906
        or progress["seed"] != SEED
        or len(progress["history"]) != EPOCHS
        or any(exp.get(k) != v for k, v in inputs.items())
    ):
        raise Reject("dataset_mismatch")
    return {**inputs, **fit, **progress}


def describe(report, version, parameters):
    validation = report["validation"]
    drafts = report["validation_drafts"]["gemma"]["all"]
    return card(
        "model-gemma4",
        code=version,
        parameters=parameters,
        spans=f"{report['inputs']['train_spans']:,}",
        artifact=report["adapter_sha256"],
        base_revision=report["base_revision"],
        implementation=report["implementation"]["sha256"],
        selected=report["selected_epoch"],
        macro_f2=validation["macro_f2"],
        exact_spans=validation["exact"],
        exact_text=drafts.get("exact_target", 0),
        coreference=report["coreference"]["gemma"]["metrics"]["all"].get("labels_exact", 0),
        comparison=comparison(report["transfer"]),
    )


def stage_model(root, adapter, expected, ids, version):
    from evaluation.report import replay

    from .expanded import load_experiment
    from .scale import budget

    budget(root.parent, "e2b")
    original, meta = load_experiment("e2b", adapter, expected)
    try:
        safe = experiment(meta, ids)
        original.save(root, safe)
    finally:
        original.close()
    del original
    gc.collect()
    budget(root.parent, "e2b")

    # Run the full scorer against the re-encoded bytes. Only one base open at a time.
    final, staged = load_experiment("e2b", root, expected)
    try:
        if staged["experiment"] != safe:
            raise Reject("checkpoint_changed")
        report = replay(final, staged, progress=log_phase)
        parameters = sum(p.numel() for p in final.adapter().values())
    finally:
        final.close()
    if report["adapter_sha256"] != expected:
        raise Reject("checkpoint_changed")
    budget(root.parent, "e2b")
    write_text(root / "evaluation.json", serialized({**report, "code_revision": version}) + "\n")
    write_text(root / "README.md", describe(report, version, parameters))
    write_text(root / "LICENSE", (ROOT / "LICENSE").read_text(encoding="utf-8"))
    write_text(
        root / "NOTICE",
        "Anonymini Gemma 4 adapter\n"
        "Copyright 2026 HumanAssisted\n"
        "Based on Gemma 4 E2B-it by Google DeepMind, licensed under Apache 2.0.\n"
        "Anonymini trained new LoRA parameters and a word classifier.\n"
        "The original checkpoint and tokenizer are distributed separately by Google.\n",
    )


def log_phase(name):
    print("Replaying", name, file=sys.stderr, flush=True)


def stage(output, adapter, expected):
    require_digest(expected)
    vacant(output)
    python_version()
    version = revision()
    with staging(output, with_model=True) as root:
        from .scale import budget

        budget(output.parent, "e2b")
        ids = dataset(root / "dataset", supplement=True)
        checksums(root / "dataset")
        stage_model(root / "model", adapter, expected, ids, version)
        checksums(root / "model")
        budget(output.parent, "e2b")
        if revision() != version:
            raise Reject("source_changed")


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args()
    stage(args.output, args.adapter, args.expected_sha256)


if __name__ == "__main__":
    main()
