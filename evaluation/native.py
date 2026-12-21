"""Offline differential and latency checks for the local Rust implementation.

Use only the bundled fictional fixtures and the hash-verified synthetic benchmarks.
Each invocation runs one child model. The parent keeps only metrics and hashes.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import threading
import time
import tomllib
import unicodedata
import uuid
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from anonymini.pipeline import draft
from anonymini.schema import MAX_BYTES, Reject, parse, strict_json

from .hardware import hardware, python_version

# Fixed, data-free labels for public timing groups. Never copy unchecked
# group names from local worker output into an aggregate.
GROUPS = {
    "examples": {"examples": 13},
    "latency": {"examples": 13, "transfer": 90, "short": 72, "long": 27, "near_limit": 3},
    "authored": {
        "examples": 13,
        "validation": 207,
        "dev": 54,
        "blind": 24,
        "replication": 30,
        "confirmation": 36,
        "challenge": 108,
        "transfer": 90,
        "utility": 72,
        "generalization": 36,
        "dialogues": 24,
        "pairs": 180,
        "stress": 1059,
    },
    "field": {
        "finance": 3827,
        "gretel": 5000,
        "mozilla": 2486,
        "openpii": 2088,
        "nemotron": 9628,
        "presidio": 1392,
        "maskera": 258,
    },
}
SUITES = {name: sum(items.values()) for name, items in GROUPS.items()}

ROOT = Path(__file__).resolve().parents[1]
# Let oversized fixtures reach the same front-door refusal on both backends.
FRAME_LIMIT = 2 * MAX_BYTES
ADAPTER = "48e253ee81d775fddbceaac9dbe703de20c7c621ffc4cbc3c2d35fcfad073a3b"
LIBRARIES = ("torch", "transformers", "safetensors", "peft", "tokenizers")
THREADS = (
    "RAYON_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_MAX_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "ARROW_NUM_THREADS",
)


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def private(text, language="en"):
    return {"language": language, "view": "private", "turns": [{"speaker": "A", "text": text}]}


def validation():
    from research.review import VALIDATION_REVIEW, reviewed

    return reviewed("validation", VALIDATION_REVIEW, require_all=True)


def examples():
    for path in sorted((ROOT / "examples").glob("*.json")):
        yield path.stem, strict_json(path.read_bytes())


def single_turns():
    """72 short, 27 longer, and 3 near-capacity single-paragraph requests."""
    from .narratives import cases

    counts = Counter()
    controls = {}
    for group, short, long in cases():
        language = short[0].language
        yield "short", private(short[0].turns[0].text, language)
        if counts[language, group] < 3:
            yield "long", private(long[0].turns[0].text, language)
        counts[language, group] += 1
        if group == "clean":
            controls.setdefault(language, []).append(
                (short[0].turns[0].text, long[0].turns[0].text)
            )
    for language, passages in sorted(controls.items()):
        # Concatenate only clean synthetic controls. Swedish takes more tokens.
        parts = [b for _, b in passages[:3]]
        if language == "sv":
            intro, core, _ = parts[-1].partition(passages[2][0])
            parts[-1] = intro + core
        elif language == "en":
            parts.extend(a for a, _ in passages[3:5])
        yield "near_limit", private(" ".join(parts), language)


def requests(suite, data=None):
    from .score import SUITES, fixtures, request

    if suite == "examples":
        for _, value in examples():
            yield "examples", value
    elif suite == "latency":
        # Same fixed order for every backend. Include successful drafts and
        # refusals. Measure repeat passes after one unmeasured warm-up pass.
        for _, value in examples():
            yield "examples", value
        for item, _ in fixtures("transfer"):
            yield "transfer", asdict(request(item))
        yield from single_turns()
    elif suite == "field":
        from .field import paragraphs
        from .sources import documents

        for doc in documents(data, {}):
            # Mirror field.prepare_view before parsing. Invalid requests need
            # to reach both front doors to compare their refusal behavior.
            text = doc.text.replace("\r", " ").replace("\n", " ")
            turns = [
                {"speaker": "A", "text": text[a:b].strip(" ")}
                for a, b in paragraphs(doc.text)
                if text[a:b].strip(" ")
            ]
            yield doc.source, {"language": doc.language, "view": "private", "turns": turns}
    elif suite == "authored":
        from research import dialogues

        from . import pairs, stress, utility

        yield from requests("examples")
        for row in validation():
            yield "validation", private(row["text"], row["language"])
        for group in SUITES:
            for row, _ in fixtures(group):
                yield group, asdict(request(row))
        for group in ("utility", "generalization"):
            for row in utility.examples(group):
                yield group, asdict(request(row))
        for row in dialogues.reviewed()["validation"]:
            yield "dialogues", asdict(dialogues.view(row))
        for group, rows in [("pairs", pairs.cases()), ("stress", stress.cases())]:
            for row in rows:
                yield group, asdict(request(row))
    else:
        raise ValueError("unknown fixture suite")


def check_resources(root):
    # Only local timing records or a small logit fixture are written.
    from research.resources import check_pressure, disk_reserve

    if shutil.disk_usage(root).free < disk_reserve(16) * 2**30:
        raise SystemExit("Disk limit reached.")
    check_pressure()


def python_model(adapter):
    import torch

    from anonymini.model import load

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    return load(adapter, expected_sha256=ADAPTER)


def logits(adapter, output):
    """Local, temporary fixtures of synthetic text, ids, boundaries and logits."""
    import torch

    from anonymini.model import decode_labels, words

    model = python_model(adapter)
    texts = [row["text"] for row in validation()]
    texts.extend(t["text"] for _, value in examples() for t in value["turns"])
    texts.extend(
        [
            " ".join(["offer"] * 250),
            "A fee of £1.50. Åsa’s café in Malmö.",
            "Dejó la maleta.",
            "A 💡 and a 🪲. It was £22.",
            "§2 ※ fee in Łódź: 45 €.",
            "They said ▁yes. Then came a no.",
            "Devolví el baúl el martes ☃.",
            "We paid ¥25.00—then stopped.",
        ]
    )
    cases = []
    with torch.inference_mode():
        for idx, text in enumerate(texts):
            if idx % 32 == 0:
                check_resources(output.parent)
            tokenized = model.tokenizer(text, return_offsets_mapping=True)
            columns = []
            j = 0
            for _, b in words(text):
                while tokenized["offset_mapping"][j][1] < b:
                    j += 1
                columns.append(j)
            values = model([text])[0]
            spans = decode_labels(text, values.argmax(-1).tolist())
            byte_offsets = [0]
            for ch in text:
                byte_offsets.append(byte_offsets[-1] + len(ch.encode()))
            cases.append(
                {
                    "text": text,
                    "ids": tokenized["input_ids"],
                    "columns": columns,
                    "spans": [[byte_offsets[s.start], byte_offsets[s.end], s.kind] for s in spans],
                    "logits": values.tolist(),
                }
            )
    with output.open("xb") as stream:
        stream.write(encoded(cases))
    print(json.dumps({"logit_cases": len(cases), "words": sum(len(c["columns"]) for c in cases)}))


def review_wire(raw, model):
    try:
        if len(raw) > MAX_BYTES:
            raise Reject("size")
        return draft(parse(strict_json(raw)), model)
    except Reject as exc:
        return {"status": "abstain", "reason": str(exc)}


def worker(adapter):
    """Same request boundary and timer placement as rust/examples/measure.rs."""
    import logging

    # Suppress a fixed import-time PyTorch warning about unsupported macOS
    # training redirects. The supervisor rejects any other stderr output.
    if sys.platform == "darwin":
        logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").addFilter(
            lambda r: r.getMessage() != "NOTE: Redirects are currently not supported in MacOs."
        )
    start = time.perf_counter_ns()
    model = python_model(adapter)
    header = {"backend": "python", "load_ns": time.perf_counter_ns() - start}
    print(json.dumps(header), flush=True)
    while line := sys.stdin.buffer.readline(FRAME_LIMIT + 2):
        if not line.endswith(b"\n") or len(line) > FRAME_LIMIT + 1:
            raise SystemExit(2)
        raw = line[:-1]
        start = time.perf_counter_ns()
        response = encoded(review_wire(raw, model))
        elapsed = time.perf_counter_ns() - start
        sys.stdout.buffer.write(str(elapsed).encode() + b"\t" + response + b"\n")
        sys.stdout.buffer.flush()


def summary(durations):
    if not durations or any(type(t) is not int or t <= 0 for t in durations):
        raise ValueError("non-positive or missing clock sample")
    ordered = sorted(durations)
    return {
        "count": len(ordered),
        "p50_ms": round(statistics.median(ordered) / 1e6, 7),
        "p95_ms": round(ordered[(len(ordered) * 95 - 1) // 100] / 1e6, 6),
        "max_ms": round(ordered[-1] / 1e6, 6),
        "views_per_s": round(1e9 * len(ordered) / sum(ordered), 3),
    }


def normalized(value, reply):
    from anonymini.audit import validate_envelope

    from .field import REASONS

    if not isinstance(reply, dict):
        raise ValueError("invalid worker response")
    if reply.get("status") == "review":
        view = parse(value)
        texts = validate_envelope(view, reply)
        return "review", digest(encoded(texts))
    if (
        set(reply) != {"status", "reason"}
        or reply["status"] != "abstain"
        or not isinstance(reply["reason"], str)
        or reply["reason"] not in REASONS | {"pattern_limit"}
    ):
        raise ValueError("invalid worker response")
    return reply["reason"], None


def fingerprint():
    paths = list((ROOT / "anonymini").glob("*.py")) + list((ROOT / "rust/src").rglob("*.rs"))
    paths.extend(
        ROOT / name
        for name in (
            "evaluation/native.py",
            "evaluation/performance.py",
            "evaluation/narratives.py",
            "evaluation/narratives.jsonl",
            "evaluation/hardware.py",
            "evaluation/field.py",
            "evaluation/sources.py",
            "evaluation/sources.json",
            "research/resources.py",
            "rust/build.rs",
            "rust/Cargo.toml",
            "rust/Cargo.lock",
            "rust/accelerate/Cargo.toml",
            "rust/accelerate/src/lib.rs",
            "rust/openblas/Cargo.toml",
            "rust/openblas/build.rs",
            "rust/openblas/src/lib.rs",
            "rust/src/policy.json",
            "rust/examples/measure.rs",
        )
    )
    return {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in sorted(paths)}


def rust_revision():
    """Check the exact benchmark build, including the embedded policy and helpers."""
    sha = hashlib.sha256()
    for path, pin in sorted(fingerprint().items()):
        if path.startswith("rust/"):
            sha.update(path.encode() + b"\0")
            sha.update(bytes.fromhex(pin))
    return sha.hexdigest()


def runtime_versions():
    # Reading distribution metadata keeps the parent free of torch and CUDA.
    return {name: importlib.metadata.version(name) for name in LIBRARIES}


def wait_usage(child):
    """Reap just this child. Other helpers (ps, vm_stat) must not affect CPU or RSS."""
    deadline = time.monotonic() + 30
    while True:
        pid, status, usage = os.wait4(child.pid, os.WNOHANG)
        if pid:
            child.returncode = os.waitstatus_to_exitcode(status)
            return usage
        if time.monotonic() >= deadline:
            raise ValueError("worker exit timeout")
        time.sleep(0.002)


def drain(stream, diagnostic):
    # Drain without logging or storing arbitrary dependency diagnostics.
    while stream.read(8192):
        diagnostic.set()


def rss_mib(pid):
    if sys.platform == "linux":
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:") and line.endswith(" kB"):
                return round(int(line.split()[1]) / 1024, 1)
        raise SystemExit("Missing Linux process memory counters.")
    if sys.platform != "darwin":
        return None
    current = subprocess.check_output(["ps", "-p", str(pid), "-o", "rss="], timeout=5)
    return round(int(current) / 1024, 1)


def compare(reference, rows):
    diff = Counter()
    indices = []
    for i, (left, right) in enumerate(zip(reference, rows, strict=True)):
        if left[:2] != right[:2]:
            raise ValueError("fixture order changed")
        if left[2:] == right[2:]:
            diff["exact"] += 1
        else:
            if left[2] == right[2] == "review":
                kind = "different_text"
            elif left[2] == "review":
                kind = "extra_abstention"
            elif right[2] == "review":
                kind = "unexpected_draft"
            else:
                kind = "different_refusal"
            diff[kind] += 1
            indices.append([i, kind, left[2], right[2]])
    return dict(diff), indices


def boot_digest():
    """Local-only comparison key. A monotonic start time resets on reboot."""
    if sys.platform == "darwin":
        raw = subprocess.check_output(["/usr/sbin/sysctl", "-n", "kern.bootsessionuuid"], timeout=5)
    elif sys.platform == "linux":
        raw = Path("/proc/sys/kernel/random/boot_id").read_bytes()
    else:
        raise ValueError("unsupported timing platform")
    try:
        return digest(uuid.UUID(raw.decode("ascii").strip()).bytes)
    except ValueError:
        raise ValueError("cannot verify boot session") from None


def output_directory(output):
    """Create private parents only after securing the single-job slot."""
    for parent in reversed(output.parents):
        if not parent.is_dir():
            parent.mkdir(mode=0o700, exist_ok=True)


def worker_end_ns(report):
    # worker_wall_s was measured from the same monotonic start, in nanoseconds.
    return report["started_ns"] + round(report["worker_wall_s"] * 1e9)


def single_core_usage(cpu_s, wall_s):
    """Flag sustained use of more than one core. Allow timer noise on short runs."""
    return cpu_s <= wall_s * 1.1 + 0.05


def reference_run(path, protocol):
    """Reject a stale or incomplete reference before loading a model."""
    if not path.is_file() or path.stat().st_size > 16 * 2**20:
        raise ValueError("invalid reference")
    with path.open("rb") as stream:
        raw = stream.read(16 * 2**20 + 1)
    if len(raw) > 16 * 2**20:
        raise ValueError("invalid reference")
    reference = strict_json(raw)
    from .performance import validate

    try:
        validate(reference, native=False)
    except ValueError:
        raise ValueError("different benchmark protocol") from None
    if (
        any(reference.get(k) != v for k, v in protocol.items())
        or worker_end_ns(reference) > time.monotonic_ns()
    ):
        raise ValueError("different benchmark protocol")
    return reference


def worker_header(intro, native, ready_ns):
    keys = {"backend", "load_ns"}
    if native:
        keys.update({"debug_assertions", "version", "default_sha256", "source_sha256"})
        expected = tomllib.loads((ROOT / "rust/Cargo.toml").read_text())["package"]["version"]
    if (
        not isinstance(intro, dict)
        or set(intro) != keys
        or type(intro["load_ns"]) is not int
        or not 0 < intro["load_ns"] <= ready_ns
        or intro["backend"]
        not in (
            ("portable", "accelerate" if sys.platform == "darwin" else "openblas")
            if native
            else ("python",)
        )
        or native
        and (
            intro["debug_assertions"] is not False
            or intro["default_sha256"] != ADAPTER
            or intro["version"] != expected
            or intro["source_sha256"] != rust_revision()
        )
    ):
        raise ValueError("invalid worker startup")
    return intro["backend"]


def measure(args):
    # Keep one child resident at a time. Do not import torch in the parent
    # and do not let the two backends compete for memory bandwidth.
    if args.runner:
        command = [str(args.runner.resolve()), str(args.base), str(args.adapter)]
    else:
        command = [
            sys.executable,
            "-m",
            "evaluation.native",
            "--worker",
            "--adapter",
            str(args.adapter),
        ]
    timed = []
    wall = []
    by_group = {}
    by_outcome = {}
    by_turns = {}
    first_pass = []
    first_call = None
    rows = []
    reasons = Counter()
    rss_samples = []
    request_digest = hashlib.sha256()
    backend = None
    before = fingerprint()
    binary = digest(args.runner.read_bytes()) if args.runner else None
    baseline = []
    if args.suite == "latency":
        bench = list(requests(args.suite))
        passes = [(n, iter(bench)) for n in range(args.repeats + 1)]
    else:
        passes = [(1, requests(args.suite, args.data))]
    check_resources(args.output.parent)
    from research.resources import monitoring

    protocol = {
        "python": list(sys.version_info[:3]),
        "libraries": runtime_versions(),
        "monitor_swap": monitoring(),
        "unicode": unicodedata.unidata_version,
        "warmup": len(bench) if args.suite == "latency" else 0,
        "repeats": args.repeats if args.suite == "latency" else 1,
        "nice": os.getpriority(os.PRIO_PROCESS, 0),
        "suite": args.suite,
        "adapter_sha256": ADAPTER,
        "implementation": before,
        "cpu_sha256": hardware()["cpu_sha256"],
        "boot_sha256": boot_digest(),
        "machine": platform.machine(),
        "system": platform.system(),
        "thread_limits": {name: os.environ[name] for name in THREADS},
    }
    reference = reference_run(args.reference, protocol) if args.reference else None
    if (
        reference
        and args.suite == "latency"
        and (
            len(bench) != SUITES["latency"]
            or any(
                reference["rows"][i][:2] != [group, digest(encoded(value))]
                for i, (group, value) in enumerate(bench)
            )
        )
    ):
        raise ValueError("fixture order changed")
    # Paired runs share one boot on one host. This clock is unaffected
    # by wall-time corrections between adjacent measurements.
    process_start = time.monotonic_ns()
    cold = time.perf_counter_ns()
    child = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=os.environ.copy(),
    )
    diagnostic = threading.Event()
    reader = threading.Thread(target=drain, args=(child.stderr, diagnostic), daemon=True)
    reader.start()
    try:
        intro = strict_json(child.stdout.readline(1024))
        ready_ns = time.perf_counter_ns() - cold
        backend = worker_header(intro, bool(args.runner), ready_ns)
        rss_samples.append(rss_mib(child.pid))
        for n, batch in passes:
            for index, (group, value) in enumerate(batch):
                raw = encoded(value)
                if len(raw) > FRAME_LIMIT:
                    raise ValueError("oversized benchmark frame")
                if index % 64 == 0:
                    check_resources(args.output.parent)
                key = [group, digest(raw)]
                if (
                    reference
                    and n
                    and (
                        len(rows) >= len(reference["rows"])
                        or reference["rows"][len(rows)][:2] != key
                    )
                ):
                    raise ValueError("fixture order changed")
                start = time.perf_counter_ns()
                child.stdin.write(raw + b"\n")
                child.stdin.flush()
                response = child.stdout.readline(2**20)
                duration = time.perf_counter_ns() - start
                if not response.endswith(b"\n") or b"\t" not in response:
                    raise ValueError("benchmark worker failed")
                elapsed, payload = response.split(b"\t", 1)
                measured = int(elapsed)
                if not 0 < measured <= duration:
                    raise ValueError("invalid worker timing")
                # Dataclass fixtures can have tuple-backed turns. Both workers
                # see a JSON array. Validate against that same wire value.
                reason, text_digest = normalized(strict_json(raw), strict_json(payload))
                row = [*key, reason, text_digest]
                if first_call is None:
                    first_call = measured
                if not n:
                    baseline.append(row)
                    first_pass.append(measured)
                    continue
                if baseline and row != baseline[index]:
                    raise ValueError("nondeterministic result across passes")
                reasons[reason] += 1
                request_digest.update(raw + b"\n")
                rows.append(row)
                timed.append(measured)
                wall.append(duration)
                by_group.setdefault(group, []).append(measured)
                outcome = "review" if reason == "review" else "abstain"
                by_outcome.setdefault(outcome, []).append(measured)
                if not value["turns"]:
                    raise ValueError("benchmark requires at least one turn")
                size = "single" if len(value["turns"]) == 1 else "multiple"
                by_turns.setdefault(size, []).append(measured)
                if len(timed) % 1024 == 0:
                    rss_samples.append(rss_mib(child.pid))
                    print(
                        json.dumps(
                            {"backend": backend, "count": len(timed), "rss_mib": rss_samples[-1]}
                        ),
                        flush=True,
                    )
            rss_samples.append(rss_mib(child.pid))
        child.stdin.close()
        usage = wait_usage(child)
        elapsed_ns = time.monotonic_ns() - process_start
        reader.join(timeout=5)
        if child.returncode or reader.is_alive() or diagnostic.is_set() or child.stdout.read(1):
            raise ValueError("invalid worker exit or diagnostic")
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=30)
        reader.join(timeout=5)
        child.stderr.close()
        child.stdout.close()
        child.stdin.close()
    peak = usage.ru_maxrss
    if before != fingerprint() or (args.runner and binary != digest(args.runner.read_bytes())):
        raise ValueError("implementation changed during benchmark")
    report = {
        "backend": backend,
        "runner_sha256": binary,
        "started_ns": process_start,
        "worker_cpu_s": usage.ru_utime + usage.ru_stime,
        "worker_wall_s": elapsed_ns / 1e9,
        "debug_assertions": intro.get("debug_assertions"),
        **protocol,
        "first_call_ms": first_call / 1e6,
        "first_pass": summary(first_pass) if first_pass else None,
        "requests_sha256": request_digest.hexdigest(),
        "ready_ms": round(ready_ns / 1e6, 3),
        "load_ms": round(intro["load_ns"] / 1e6, 3),
        "peak_mib": round(peak / (2**20 if sys.platform == "darwin" else 1024), 1),
        "rss_mib": rss_samples,
        "review": summary(timed),
        "pipe": summary(wall),
        "groups": {k: summary(v) for k, v in by_group.items()},
        "timing_by_outcome": {k: summary(v) for k, v in by_outcome.items()},
        "timing_by_turns": {k: summary(v) for k, v in by_turns.items()},
        "outcomes": reasons,
        "rows": rows,
    }
    if reference is not None:
        if reference["requests_sha256"] != report["requests_sha256"]:
            raise ValueError("different benchmark inputs")
        report["parity"], report["differences"] = compare(reference["rows"], rows)
    elif args.runner:
        report["deferred"] = True
    with args.output.open("xb") as f:
        f.write(encoded(report) + b"\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k
                in (
                    "backend",
                    "suite",
                    "ready_ms",
                    "peak_mib",
                    "review",
                    "pipe",
                    "parity",
                    "outcomes",
                )
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--base", type=Path)
    parser.add_argument(
        "--suite",
        choices=("authored", "field", "latency", "examples", "logits"),
        default="authored",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--data", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--reference", type=Path)
    group.add_argument(
        "--defer-comparison",
        action="store_true",
        help="run Rust first, pair with evaluation.performance later",
    )
    parser.add_argument("--runner", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    for name in THREADS:
        os.environ[name] = "1"
    os.environ.update(
        TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1"
    )
    if args.base:
        os.environ["ANONYMINI_BASE"] = str(args.base)
    python_version()
    if args.worker:
        worker(args.adapter)
        return
    if not args.output or args.output.exists() or args.output.is_symlink():
        parser.error("supply a fresh output path under an ignored artifacts directory")
    if not 1 <= args.repeats <= 30:
        parser.error("use 1 to 30 timed passes")
    if args.suite == "field" and not args.data:
        parser.error("supply the local pinned data directory")
    if args.suite == "logits" and args.runner:
        parser.error("logits use the Python reference")
    if args.runner and not (args.base and (args.reference or args.defer_comparison)):
        parser.error("Rust requires --base and either --reference or --defer-comparison")
    if (args.reference or args.defer_comparison) and not args.runner:
        parser.error("reference is for a Rust comparison")
    from research.resources import single_job

    with single_job():
        output_directory(args.output)
        check_resources(args.output.parent)
        if args.suite == "logits":
            logits(args.adapter, args.output)
        else:
            measure(args)


if __name__ == "__main__":
    main()
