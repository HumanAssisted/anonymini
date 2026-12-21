"""Offline, matched Gemma 3 size experiment. The public command stays on 270M."""

import argparse
import resource
import shutil
import sys
from pathlib import Path

from anonymini.model import FILES, Tagger, _load_checked, verified_base
from anonymini.schema import Reject

from .corpus import SEED
from .resources import MemoryPressure, check_pressure, disk_reserve, single_job
from .train import EPOCHS, _fit

SEEDS = (SEED, SEED + 1, SEED + 2)
ONE_B = "google/gemma-3-1b-pt"
REVISION = "fcf18a2a879aab110ca39f8bffbccd5d49d8eb29"
ONE_B_FILES = {
    **FILES,
    "config.json": "4dd5218cebc4fdea9004b944d34672a2d47f9ef930e3bb16a3fc4bbbe0fcee81",
    "generation_config.json": "fd9324becc53c4be610db39e13a613006f09fd6ef71a95fb6320dc33157490a3",
    "tokenizer_config.json": "4d97b6d876fd05ffaf72c3243231975c50263ad4fc620bc9f0b44be2ca11fa31",
    "model.safetensors": "ee5250f6eb1aa7cfb729dfd4dc8d9964fd772324776c6d00bf2bc674c069cb27",
}


class OneB(Tagger):
    """Same head and rank. Tap the nearest state to 10/18 depth and the final state."""

    base = ONE_B
    revision = REVISION
    parameter_count = 999885952
    width = 1152
    tap = 14
    targets = r"layers\.(23|24|25)\.self_attn\.[qv]_proj"

    @staticmethod
    def resolve():
        return verified_base(ONE_B, REVISION, ONE_B_FILES, "ANONYMINI_BASE_1B")


SIZES = {"270m": Tagger, "1b": OneB}


def budget(volume, size):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak /= 2**20 if sys.platform == "darwin" else 1024
    free = shutil.disk_usage(volume).free / 2**30
    reserve = disk_reserve(20)
    if free < reserve - 1 or peak > {"270m": 4096, "1b": 8192, "e2b": 11264, "rules": 4096}[size]:
        raise SystemExit("Size experiment stopped at resource limit.")
    if free < reserve:
        raise MemoryPressure("Low space. Preserve a bounded recovery file and stop.")
    check_pressure()
    return {"free_gib": round(free, 1), "peak_mib": round(peak)}


def load_experiment(size, directory, sha256):
    if not sha256:
        raise Reject("incompatible_adapter")
    return _load_checked(directory, sha256, SIZES[size])


def experiment(size, output, seed, *, on_pressure=None, resume_from=None, resume_sha256=None):
    if seed not in SEEDS:
        raise ValueError("unexpected seed")
    _fit(
        output,
        EPOCHS,
        None,
        True,
        1,
        SIZES[size],
        seed,
        lambda volume: budget(volume, size),
        on_pressure=on_pressure,
        resume_from=resume_from,
        resume_sha256=resume_sha256,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=SIZES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEED)
    parser.add_argument("--on-pressure", type=Path, help="new recovery file on a pressure stop")
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--resume-sha256", help="digest printed by the interrupted fit")
    args = parser.parse_args()

    with single_job():
        experiment(
            args.size,
            args.output,
            args.seed,
            on_pressure=args.on_pressure,
            resume_from=args.resume_from,
            resume_sha256=args.resume_sha256,
        )
