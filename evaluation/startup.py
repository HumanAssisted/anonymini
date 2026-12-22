"""Compare new CLI processes, including verification, model loading and process exit.

The operating system can cache files. Only the process is cold. Use release
binaries and the same fixed inputs on one machine. Prime each backend once.
"""

import argparse
import fcntl
import json
import os
import platform
import resource
import signal
import subprocess
import sys
import time
import tomllib
import unicodedata
from collections import defaultdict
from contextlib import contextmanager, nullcontext, suppress
from pathlib import Path

from anonymini.schema import MAX_BYTES, strict_json
from research.resources import monitoring, single_job

from .hardware import hardware
from .native import (
    ADAPTER,
    BASE_VARIABLES,
    PINS,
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
from .performance import weight_protocol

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


def _interrupt(_signum, _frame):
    # subprocess.run kills and reaps its CLI on an exception. Never leave
    # a model worker behind if the parent can only signal the wrapper.
    raise SystemExit(143)


def sample():
    # Measure just one subprocess in this interpreter, so RUSAGE_CHILDREN
    # tracks the actual CLI peak independently of any preceding CLI.
    command = sys.argv[2:]
    # research.infer takes the checkout lock itself. A cold Rust process
    # needs this helper to take it instead. The 270M pair has a parent lock.
    slot = single_job() if "--size" in command and command[0] != sys.executable else nullcontext()
    previous = signal.signal(signal.SIGTERM, _interrupt)
    try:
        with slot:
            duration, result = invoke(command, sys.stdin.buffer.read(MAX_BYTES + 1), sys.argv[1])
    finally:
        signal.signal(signal.SIGTERM, previous)
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    peak = usage.ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)
    print(json.dumps([duration, result, peak, usage.ru_utime + usage.ru_stime]))


def _stop_measurement(child):
    """Stop only the isolated group belonging to this measurement.

    We observed intermittent EPERM on Darwin at 10 ms from launch. Keep
    the leader unreaped while retrying so its process ID cannot be reused.
    On persistent denial ask the wrapper to unwind its nested CLI first.
    """
    if child.returncode is not None:
        return
    for attempt in range(5):
        try:
            os.killpg(child.pid, signal.SIGKILL)
            break
        except ProcessLookupError:
            break
        except PermissionError:
            if sys.platform == "darwin" and attempt < 4:
                time.sleep(0.01 * (2**attempt))
                continue
            with suppress(ProcessLookupError):
                child.terminate()
            try:
                child.wait(timeout=1.0)
                return
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    child.kill()
            break
    child.wait(timeout=5.0)


def measurement_environment():
    """The supervisor monitors swap throughout both fresh CLI runs.

    With a live macOS baseline in the parent, keep the child on the strict
    memory-pressure policy. A warning aborts that CLI, and the timed interval
    does not include a second three-second stabilization wait for Python.
    """
    from research import resources

    env = os.environ.copy()
    if sys.platform == "darwin" and monitoring() and resources._initial_swapouts is not None:
        env.pop("ANONYMINI_MONITOR_SWAP", None)
    return env


def supervise(command, raw, volume, *, timeout=150.0):
    """Keep both the measuring process and the nested CLI within the deadline."""
    deadline = time.monotonic() + timeout
    with subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        process_group=0,
        env=measurement_environment(),
    ) as child:
        try:
            data = raw
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise ValueError("CLI measurement timeout")
                try:
                    stdout, stderr = child.communicate(input=data, timeout=min(1.0, left))
                    break
                except subprocess.TimeoutExpired:
                    data = None
                    if time.monotonic() >= deadline:
                        raise ValueError("CLI measurement timeout") from None
                    check_resources(volume)
        except BaseException:
            _stop_measurement(child)
            raise
        return subprocess.CompletedProcess(command, child.returncode, stdout, stderr)


def isolated(command, raw, expected, *, volume=ROOT):
    # The extra interpreter and IPC are outside the child-process timer.
    p = supervise(
        [
            sys.executable,
            "-c",
            "from evaluation.startup import sample; sample()",
            expected,
            *command,
        ],
        raw,
        volume,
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
    files = [
        "evaluation/startup.py",
        "evaluation/report.py",
        "research/infer.py",
        "research/expanded.py",
        "research/scale.py",
        "research/train.py",
    ]
    return {**fingerprint(), **{name: digest((ROOT / name).read_bytes()) for name in files}}


def cli_pair(runner, adapter, architecture):
    pin = PINS[architecture]
    args = ["--adapter", str(adapter), "--expected-sha256", pin]
    if architecture != "270m":
        args.extend(["--size", architecture])
    return pin, {
        "python": [
            sys.executable,
            "-m",
            "anonymini" if architecture == "270m" else "research.infer",
            *args,
        ],
        "rust": [str(runner.resolve()), *args],
    }


def measure(runner, adapter, output, passes, *, architecture="270m"):
    pin, commands = cli_pair(runner, adapter, architecture)
    code = startup_sources()
    runner_sha = digest(runner.read_bytes())
    # The 270M parent owns the experiment lock for its whole series.
    # Larger CLIs own it per process. Protect the initial probe as well.
    with single_job() if architecture != "270m" else nullcontext():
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
                elapsed, result, peak, cpu = isolated(
                    commands[backend], raw, expected, volume=output.parent
                )
                check_resources(output.parent)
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
        **weight_protocol(architecture),
        "startup_scope": "fresh CLI through exit, swap checks in supervisor",
        "job_lock": "parent" if architecture == "270m" else "per_cli",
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
        "architecture": architecture,
        "python_cli": commands["python"][2],
        "adapter_sha256": pin,
        "threads": {k: os.environ[k] for k in THREADS},
        "nice": os.getpriority(os.PRIO_PROCESS, 0),
        "first": [order(i)[0] for i in range(passes)],
        "trials": trials,
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(trials))


@contextmanager
def measurement_series():
    """Prevent two cold series from interleaving between individual CLI locks."""
    with Path(__file__).open("rb") as session:
        try:
            fcntl.flock(session, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("A cold CLI benchmark is already running.") from None
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runner", "base", "adapter", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--size", choices=tuple(PINS), default="270m")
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
        **{BASE_VARIABLES[args.size]: str(args.base)},
    )
    os.environ.update(dict.fromkeys(THREADS, "1"))
    with measurement_series():
        with single_job():
            output_directory(args.output)
            if args.size == "270m":
                measure(args.runner, args.adapter, args.output, args.passes)
                return
        # A research CLI takes the checkout lock itself. Abort if another
        # job acquired it between calls. Never nest a new load inside one.
        measure(args.runner, args.adapter, args.output, args.passes, architecture=args.size)


if __name__ == "__main__":
    main()
