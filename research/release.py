"""Build a local Apache 2.0 adapter draft from a complete expanded fit. No Hub client."""

import argparse
import gc
import re
import subprocess
import sys
from pathlib import Path

from anonymini.__main__ import _Once
from anonymini.schema import Reject
from evaluation.hardware import python_version

from .corpus import SEED, serialized
from .pack import (
    ROOT,
    bind_dataset,
    card,
    checksums,
    clean_progress,
    clean_recipe,
    comparison,
    dataset,
    require_digest,
    require_revision,
    staging,
    vacant,
    write_text,
)
from .review import TRAIN_REVIEW, VALIDATION_REVIEW

SCOPE = (
    "anonymini",
    "research",
    "rust",
    "tests",
    "evaluation",
    "examples",
    "pyproject.toml",
    "cards",
    "LICENSE",
    "README.md",
    ".gitignore",
    "CHANGELOG.md",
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


def _expected_base(size):
    if size == "e2b":
        from .gemma4 import BASE, REVISION
    elif size == "mbert":
        from .mbert import BASE, REVISION
    elif size == "270m":
        from anonymini.model import BASE, REVISION
    elif size == "1b":
        from .scale import ONE_B as BASE
        from .scale import REVISION
    elif size == "qwen2b":
        from .qwen import BASE, REVISION
    else:
        raise Reject("arguments")
    return BASE, REVISION


def checked_experiment(meta, expected, *, size="e2b"):
    """Validate an expanded fit manifest against the fixed release recipe."""
    if size not in ("270m", "1b", "e2b", "qwen2b", "mbert"):
        raise Reject("arguments")
    exp = meta.get("experiment") if isinstance(meta, dict) else None
    if (
        not isinstance(exp, dict)
        or not isinstance(expected, dict)
        or not expected
        or any(exp.get(k) != v for k, v in expected.items())
    ):
        raise Reject("dataset_mismatch")
    base, rev = _expected_base(size)
    if meta.get("base") != base or meta.get("revision") != rev:
        raise Reject("dataset_mismatch")
    from .train import EPOCHS

    fit = clean_recipe(meta)
    progress = clean_progress(exp)
    if (
        "supplement" not in fit
        or fit["training_rows"] != 12906
        or progress["seed"] != SEED
        or len(progress["history"]) != EPOCHS
    ):
        raise Reject("dataset_mismatch")
    extras = {}
    if size in ("mbert", "qwen2b"):
        if size == "mbert":
            from .mbert import implementation
        else:
            from .qwen import implementation

        code = implementation()
        if exp.get("challenger_code") != code:
            raise Reject("invalid_fit")
        extras["challenger_code"] = code
    return {**expected, **extras, **fit, **progress}


def experiment(meta, ids, *, size="e2b"):
    """Reconstruct the fixed recipe. Drop unrelated manifest fields or paths."""
    from anonymini.model import checksum

    if size not in ("e2b", "mbert"):
        raise Reject("arguments")
    inputs = {
        "train_sha256": ids["train"],
        "validation_sha256": ids["validation"],
        "review_sha256": checksum(TRAIN_REVIEW),
        "validation_review_sha256": checksum(VALIDATION_REVIEW),
    }
    return checked_experiment(meta, inputs, size=size)


def describe(report, version, parameters, *, size="e2b"):
    validation = report["validation"]
    drafts = report["validation_drafts"]["gemma"]["all"]
    table = comparison(report["transfer"])
    if size == "mbert":
        table = table.replace("Gemma", "mBERT")
    return card(
        {"e2b": "model-gemma4", "mbert": "model-mbert"}[size],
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
        comparison=table,
    )


def stage_model(root, adapter, expected, ids, version, *, size="e2b"):
    from evaluation.diagnostics import budget
    from evaluation.report import replay

    require_revision(version)

    def load(directory):
        from .infer import load_pinned

        return load_pinned(
            argparse.Namespace(size=size, adapter=directory, expected_sha256=expected)
        )

    budget(root.parent, size)
    original, meta = load(Path(adapter))
    try:
        safe = experiment(meta, ids, size=size)
        original.save(root, safe)
    finally:
        if size == "e2b":
            original.close()
    del original
    gc.collect()
    budget(root.parent, size)

    # Run the full scorer against the re-encoded bytes. Only one base open at a time.
    final, staged = load(root)
    try:
        if staged["experiment"] != safe:
            raise Reject("checkpoint_changed")
        report = replay(final, staged, progress=log_phase)
        parameters = sum(p.numel() for p in final.adapter().values())
    finally:
        if size == "e2b":
            final.close()
    if report["adapter_sha256"] != expected:
        raise Reject("checkpoint_changed")
    budget(root.parent, size)
    text = describe(report, version, parameters, size=size)
    title, origin = "Gemma 4", "Gemma 4 E2B-it by Google DeepMind"
    if size == "mbert":
        title, origin = "multilingual BERT", "BERT Base Multilingual Cased by Google"
        # The common replay schema historically named the learned column
        # gemma. Publish the actual model name without touching example IDs.
        report = dict(report)
        for key, suite in report.items():
            if isinstance(suite, dict) and "gemma" in suite:
                if size in suite:
                    raise Reject("ambiguous_result")
                report[key] = {(size if k == "gemma" else k): v for k, v in suite.items()}
    write_text(root / "evaluation.json", serialized({**report, "code_revision": version}) + "\n")
    write_text(root / "README.md", text)
    write_text(root / "LICENSE", (ROOT / "LICENSE").read_text(encoding="utf-8"))
    write_text(
        root / "NOTICE",
        f"Anonymini {title} adapter\n"
        "Copyright 2026 HumanAssisted\n"
        f"Based on {origin}, licensed under Apache 2.0.\n"
        "Anonymini trained new LoRA parameters and a word classifier.\n"
        "The original checkpoint and tokenizer are distributed separately by Google.\n",
    )


def log_phase(name):
    print("Replaying", name, file=sys.stderr, flush=True)


def stage(output, adapter, expected, *, size="e2b"):
    if size not in {"e2b", "mbert"}:
        raise Reject("arguments")
    require_digest(expected)
    output, adapter = Path(output), Path(adapter)
    vacant(output)
    if output.resolve().is_relative_to(adapter.resolve()):
        raise Reject("overlapping_paths")
    python_version()
    version = revision()
    with staging(output, with_model=True, size=size) as root:
        ids = dataset(root / "dataset", supplement=True, code=version)
        checksums(root / "dataset")
        stage_model(root / "model", adapter, expected, ids, version, size=size)
        bind_dataset(root, ids)
        checksums(root / "model")
        if revision() != version:
            raise Reject("source_changed")


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--size", choices=("e2b", "mbert"), action=_Once)
    parser.add_argument("--output", type=Path, required=True, action=_Once)
    parser.add_argument("--adapter", type=Path, required=True, action=_Once)
    parser.add_argument("--expected-sha256", required=True, action=_Once)
    args = parser.parse_args()
    stage(args.output, args.adapter, args.expected_sha256, size=args.size or "e2b")


if __name__ == "__main__":
    main()
