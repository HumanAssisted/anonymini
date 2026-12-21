"""Compare new CLI processes, including verification, model loading and process exit.

The operating system can cache files. Only the process is cold. Use release
binaries and the two pinned local fictional examples on the same machine.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import tomllib
import unicodedata
from collections import defaultdict
from pathlib import Path

from anonymini.schema import strict_json
from research.resources import single_job

from .hardware import hardware
from .native import (
    ADAPTER,
    ROOT,
    THREADS,
    check_resources,
    digest,
    encoded,
    fingerprint,
    normalized,
    output_directory,
    summary,
)

FIXTURES = {"city": "review", "decline": "instruction"}


def order(pass_number):
    return ("python", "rust") if pass_number % 2 == 0 else ("rust", "python")


def build_info(runner):
    """Inspect the exact CLI that will be timed without loading a model."""
    p = subprocess.run(
        [str(runner.resolve()), "--build-info"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=10,
    )
    if p.returncode or p.stderr:
        raise ValueError("unexpected build diagnostic")
    info = strict_json(p.stdout)
    version = tomllib.loads((ROOT / "rust/Cargo.toml").read_text(encoding="utf-8"))["package"][
        "version"
    ]
    if not isinstance(info, dict) or set(info) != {
        "backend",
        "debug_assertions",
        "version",
        "default_sha256",
    }:
        raise ValueError("unexpected CPU build")
    backend = info.get("backend")
    if (
        not isinstance(backend, str)
        or backend not in {"portable", "accelerate" if sys.platform == "darwin" else "openblas"}
        or info.get("debug_assertions") is not False
        or info.get("version") != version
        or info.get("default_sha256") != ADAPTER
    ):
        raise ValueError("unexpected CPU build")
    return {"backend": backend, "version": version, "debug_assertions": False}


def invoke(command, raw, expected):
    before = time.perf_counter_ns()
    p = subprocess.run(command, input=raw, capture_output=True, timeout=120)
    elapsed = time.perf_counter_ns() - before
    if p.stderr or p.returncode != (0 if expected == "review" else 2):
        raise ValueError("unexpected CLI exit")
    result = normalized(strict_json(raw), strict_json(p.stdout))
    if result[0] != expected:
        raise ValueError("unexpected CLI outcome")
    return elapsed, result


def measure(runner, adapter, output, passes):
    args = ["--adapter", str(adapter), "--expected-sha256", ADAPTER]
    commands = {
        "python": [sys.executable, "-m", "anonymini", *args],
        "rust": [str(runner.resolve()), *args],
    }
    code = fingerprint()
    code["evaluation/startup.py"] = digest(Path(__file__).read_bytes())
    runner_sha = digest(runner.read_bytes())
    build = build_info(runner)
    trials = {}
    for fixture, expected in FIXTURES.items():
        raw = (ROOT / "examples" / f"{fixture}.json").read_bytes()
        times = defaultdict(list)
        reference = None
        for i in range(passes):
            for backend in order(i):
                check_resources(output.parent)
                elapsed, result = invoke(commands[backend], raw, expected)
                if reference is None:
                    reference = result
                elif reference != result:
                    raise ValueError("different CLI outputs")
                times[backend].append(elapsed)
        trials[fixture] = {
            "outcome": expected,
            "input_sha256": digest(raw),
            "python": summary(times["python"]),
            "rust": summary(times["rust"]),
        }
    if runner_sha != digest(runner.read_bytes()) or any(
        digest((ROOT / path).read_bytes()) != pin for path, pin in code.items()
    ):
        raise ValueError("benchmark implementation changed")
    report = {
        "build": build,
        "python_version": list(sys.version_info[:3]),
        "unicode": unicodedata.unidata_version,
        "cpu_sha256": hardware()["cpu_sha256"],
        "system": platform.system(),
        "machine": platform.machine(),
        "runner_sha256": runner_sha,
        "code_sha256": digest(encoded(dict(sorted(code.items())))),
        "adapter_sha256": ADAPTER,
        "threads": {k: os.environ[k] for k in THREADS},
        "nice": os.getpriority(os.PRIO_PROCESS, 0),
        "first": [order(i)[0] for i in range(passes)],
        "trials": trials,
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(trials))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runner", "base", "adapter", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--passes", type=int, choices=range(2, 13, 2), default=4)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("choose a fresh output file")
    if sys.version_info[:2] != (3, 11) or unicodedata.unidata_version != "14.0.0":
        parser.error("use Python 3.11 with the pinned Unicode 14.0 policy")
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        ANONYMINI_BASE=str(args.base),
    )
    os.environ.update(dict.fromkeys(THREADS, "1"))
    with single_job():
        output_directory(args.output)
        measure(args.runner, args.adapter, args.output, args.passes)


if __name__ == "__main__":
    main()
