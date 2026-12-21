"""Compare new CLI processes, including verification, model loading and process exit.

The operating system can cache files. Only the process is cold. Use release
binaries and the same fixed inputs on one machine. Prime each backend once.
"""

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
import tomllib
import unicodedata
from collections import defaultdict
from pathlib import Path

from anonymini.schema import MAX_BYTES, strict_json
from research.resources import monitoring, single_job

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
    private,
    runtime_versions,
    rust_revision,
    single_core_usage,
    summary,
)

FIXTURES = {"city": "review", "district": "review", "token_limit": "size", "decline": "instruction"}


def fixture_bytes(name):
    # A valid single paragraph reaches both model paths but exceeds 256 words.
    if name == "token_limit":
        return encoded(private("yes " * 300))
    return (ROOT / "examples" / f"{name}.json").read_bytes()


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
        "source_sha256",
    }:
        raise ValueError("unexpected CPU build")
    backend = info.get("backend")
    if (
        not isinstance(backend, str)
        or backend not in {"portable", "accelerate" if sys.platform == "darwin" else "openblas"}
        or info.get("debug_assertions") is not False
        or info.get("version") != version
        or info.get("default_sha256") != ADAPTER
        or info.get("source_sha256") != rust_revision()
    ):
        raise ValueError("unexpected CPU build")
    return info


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


def sample():
    # Measure just one subprocess in this interpreter, so RUSAGE_CHILDREN
    # tracks the actual CLI peak independently of any preceding CLI.
    duration, result = invoke(sys.argv[2:], sys.stdin.buffer.read(MAX_BYTES + 1), sys.argv[1])
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    peak = usage.ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)
    print(json.dumps([duration, result, peak, usage.ru_utime + usage.ru_stime]))


def isolated(command, raw, expected):
    # The extra interpreter and IPC are outside the child-process timer.
    p = subprocess.run(
        [
            sys.executable,
            "-c",
            "from evaluation.startup import sample; sample()",
            expected,
            *command,
        ],
        input=raw,
        capture_output=True,
        timeout=150,
    )
    if p.returncode or p.stderr:
        raise ValueError("unexpected CLI measurement failure")
    sample_data = strict_json(p.stdout)
    if not isinstance(sample_data, list) or len(sample_data) != 4:
        raise ValueError("missing CLI usage")
    duration, result, peak, cpu = sample_data
    if (
        type(duration) is not int
        or duration <= 0
        or any(type(n) not in (int, float) or not 0 < n < float("inf") for n in (cpu, peak))
    ):
        raise ValueError("missing CLI usage")
    peak, cpu = round(peak, 1), round(cpu, 6)
    if not peak or not cpu or not round(duration / 1e6, 3):
        raise ValueError("missing CLI usage")
    return duration, result, peak, cpu


def startup_sources():
    return {**fingerprint(), "evaluation/startup.py": digest(Path(__file__).read_bytes())}


def measure(runner, adapter, output, passes):
    args = ["--adapter", str(adapter), "--expected-sha256", ADAPTER]
    commands = {
        "python": [sys.executable, "-m", "anonymini", *args],
        "rust": [str(runner.resolve()), *args],
    }
    code = startup_sources()
    runner_sha = digest(runner.read_bytes())
    build = build_info(runner)
    trials = {}
    for fixture, expected in FIXTURES.items():
        raw = fixture_bytes(fixture)
        usage = defaultdict(list)
        times = defaultdict(list)
        reference = None
        # Prime both paths with an untimed fresh process before alternating.
        for i in range(-1, passes):
            for backend in order(i):
                check_resources(output.parent)
                elapsed, result, peak, cpu = isolated(commands[backend], raw, expected)
                if reference is None:
                    reference = result
                elif reference != result:
                    raise ValueError("different CLI outputs")
                if i >= 0:
                    times[backend].append(elapsed)
                    usage[backend].append(
                        {
                            "wall_ms": round(elapsed / 1e6, 3),
                            "peak_mib": peak,
                            "cpu_s": cpu,
                            "cpu_per_wall": round(cpu / (elapsed / 1e9), 4),
                            "within_cpu_budget": single_core_usage(cpu, elapsed / 1e9),
                        }
                    )
        trials[fixture] = {
            "outcome": expected,
            "passes": dict(usage),
            "input_sha256": digest(raw),
            **{
                backend: {
                    **summary(times[backend]),
                    "within_cpu_budget": all(v["within_cpu_budget"] for v in usage[backend]),
                }
                for backend in ("python", "rust")
            },
        }
    if runner_sha != digest(runner.read_bytes()) or code != startup_sources():
        raise ValueError("benchmark implementation changed")
    report = {
        "build": build,
        "priming_passes": 1,
        "monitor_swap": monitoring(),
        "libraries": runtime_versions(),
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
