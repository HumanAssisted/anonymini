"""Local-only files and tighter limits for secondary CPU experiments."""

import gzip
import json
import os
import resource
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from research.resources import check_pressure, disk_reserve, monitoring, single_job


def budget(volume, size):
    # No dense 7 GiB prefix in the streamed E2B benchmark.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak /= 2**20 if sys.platform == "darwin" else 1024
    cap = {"rules": 4096, "270m": 4096, "1b": 8192, "e2b": 4096, "qwen2b": 9216, "mbert": 4096}[
        size
    ]
    if peak > cap:
        raise SystemExit("Peak memory limit exceeded.")
    if shutil.disk_usage(volume).free < disk_reserve(20) * 2**30:
        raise SystemExit("Low disk reserve.")
    check_pressure()
    return round(peak)


def vacant(path):
    if not path.parent.is_dir() or path.exists() or path.is_symlink():
        raise FileExistsError("choose a new path in an existing directory")


def result_path(args, *, create_parent=False):
    if args.adapter and args.output.resolve().is_relative_to(args.adapter.resolve()):
        raise ValueError("write outside the adapter")
    if create_parent:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    vacant(args.output)


@contextmanager
def rules_session(args):
    from research.pack import offline

    from .hardware import python_version

    def check():
        return budget(args.output.parent, "rules")

    with single_job():
        python_version()
        offline()
        check()
        yield check
        check()


def write_new(path, data, *, compress=False):
    """Never replace a prior result, including a concurrent or broken symlink."""
    vacant(path)
    raw = json.dumps(data, indent=2, sort_keys=True, allow_nan=False).encode() + b"\n"
    if compress:
        raw = gzip.compress(raw, compresslevel=3, mtime=0)
    temp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with temp:
            temp.write(raw)
            temp.flush()
            os.fsync(temp.fileno())
        os.link(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


@contextmanager
def development_model(args, *, training=False, prepare_resume=None):
    """Load a pinned experiment for diagnostics or a guarded development continuation."""
    from research.infer import CONTINUATIONS, DISK_BACKED, load_pinned
    from research.pack import clean_progress, clean_recipe, offline

    if training and args.size not in CONTINUATIONS:
        raise ValueError("unsupported continuation backbone")
    if training and sys.platform == "darwin" and not monitoring():
        raise SystemExit("Set ANONYMINI_MONITOR_SWAP=1 before training on macOS.")

    def check():
        if training:
            from research.scale import budget as fit_budget

            # mBERT uses the same 4 GiB resident limit as the small Gemma fit.
            size = "270m" if args.size == "mbert" else args.size
            return fit_budget(args.output.parent, size)["peak_mib"]
        return budget(args.output.parent, args.size)

    with single_job():
        # Import heavy extras only after the host and offline preflight.
        check_pressure()
        offline()
        check()
        from anonymini.model import checksum
        from evaluation.report import pin_replay
        from research.review import VALIDATION_REVIEW
        from research.train import EPOCHS, prepare

        def parent_selection(meta):
            recipe = clean_recipe(meta)
            fit = clean_progress(meta["experiment"])
            _, validation_id = prepare("validation")
            experiment = meta["experiment"]
            review_id = checksum(VALIDATION_REVIEW)
            if (
                experiment.get("validation_sha256") != validation_id
                or experiment.get("validation_review_sha256") != review_id
                or len(fit["history"]) != EPOCHS
                or ("supplement" in recipe and recipe.get("training_rows") != 12906)
                or (args.size not in ("270m", "1b") and "supplement" not in recipe)
            ):
                raise ValueError("different validation data or incomplete experiment")
            selection = {
                "seed": fit["seed"],
                "epochs": len(fit["history"]),
                "validation_sha256": validation_id,
                "validation_review_sha256": review_id,
                "epoch": fit["selected_epoch"],
                "supplement": "supplement" in recipe,
                "train_sha256": experiment.get("train_sha256"),
            }
            if (
                not isinstance(selection["train_sha256"], str)
                or len(selection["train_sha256"]) != 64
                or not all(c in "0123456789abcdef" for c in selection["train_sha256"])
            ):
                raise ValueError("bad training digest")
            return selection

        pin_replay()
        original = None
        if prepare_resume is not None:
            from copy import copy

            from anonymini.schema import strict_json
            from research.infer import adapter_files

            with adapter_files(args.adapter) as folder:
                local = copy(args)
                local.adapter = folder
                original = strict_json((folder / "adapter.json").read_bytes())
                selection = parent_selection(original)
                prepare_resume(selection, check)
                check()
                model, meta = load_pinned(local)
        else:
            model, meta = load_pinned(args)
        try:
            check()
            if original is None:
                selection = parent_selection(meta)
            elif meta != original:
                raise ValueError("changed resume parent")
            yield model, selection, check
            # For training the last check runs under checkpoint protection,
            # before publishing the completed result.
            if not training:
                check()
        finally:
            if args.size in DISK_BACKED:
                model.close()
