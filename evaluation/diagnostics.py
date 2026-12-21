"""Local-only files and tighter limits for secondary CPU experiments."""

import json
import os
import resource
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from research.resources import MemoryPressure, check_pressure, disk_reserve, single_job


def budget(volume, size):
    # No dense 7 GiB prefix in the streamed E2B benchmark.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak /= 2**20 if sys.platform == "darwin" else 1024
    cap = {"rules": 4096, "270m": 4096, "1b": 8192, "e2b": 4096}[size]
    if peak > cap:
        raise SystemExit("Peak memory limit exceeded.")
    if shutil.disk_usage(volume).free < disk_reserve(20) * 2**30:
        raise MemoryPressure("Low disk reserve.")
    check_pressure()
    return round(peak)


def vacant(path):
    if not path.parent.is_dir() or path.exists() or path.is_symlink():
        raise FileExistsError("choose a new path in an existing directory")


def write_new(path, data):
    """Never replace a prior result, including a concurrent or broken symlink."""
    vacant(path)
    raw = json.dumps(data, indent=2, sort_keys=True, allow_nan=False).encode() + b"\n"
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
def development_model(args):
    """For the diagnostic CLIs only. Bind the selection and limits to each record."""
    from research.pack import clean_progress, clean_recipe, offline

    def check():
        return budget(args.output.parent, args.size)

    with single_job():
        check()
        offline()
        from evaluation.report import pin_replay
        from research.expanded import load_experiment

        pin_replay()
        model, meta = load_experiment(args.size, args.adapter, args.expected_sha256)
        try:
            check()
            recipe = clean_recipe(meta)
            fit = clean_progress(meta["experiment"])
            selection = {
                "seed": fit["seed"],
                "epoch": fit["selected_epoch"],
                "supplement": "supplement" in recipe,
                "train_sha256": meta["experiment"]["train_sha256"],
            }
            if (
                not isinstance(selection["train_sha256"], str)
                or len(selection["train_sha256"]) != 64
                or not all(c in "0123456789abcdef" for c in selection["train_sha256"])
            ):
                raise ValueError("bad training digest")
            yield model, selection, check
            check()
        finally:
            if args.size == "e2b":
                model.close()
