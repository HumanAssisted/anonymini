"""Compare expanded-corpus fits separately from the original matched size study."""

import argparse
from pathlib import Path

from anonymini.model import Tagger, _load_checked
from anonymini.schema import Reject

from .corpus import SEED
from .gemma4 import E2B
from .resources import single_job
from .scale import OneB, budget
from .train import EPOCHS, _fit

SIZES = {"270m": Tagger, "1b": OneB, "e2b": E2B}


def load_experiment(size, directory, expected):
    if not expected:
        raise Reject("incompatible_adapter")
    return _load_checked(directory, expected, SIZES[size])


def fit(size, output, **recovery):
    _fit(
        output,
        EPOCHS,
        None,
        True,
        1,
        SIZES[size],
        SEED,
        lambda volume: budget(volume, size),
        supplement=True,
        **recovery,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=SIZES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--on-pressure", type=Path)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--resume-sha256")
    args = parser.parse_args()
    with single_job():
        fit(**vars(args))


if __name__ == "__main__":
    main()
