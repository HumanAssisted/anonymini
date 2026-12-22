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
import selectors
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
from anonymini.schema import MAX_BYTES, MAX_TOKENS, Reject, parse, strict_json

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
E2B_ADAPTER = "ced55fcabfb3c38d7166fd4a7f806fac19252caf53f68bf0a469f4ecd32d0957"
MBERT_ADAPTER = "cf688a69de8e276c7f82f3824cc09041d2acbd253d9914cf49e22ae02551a64f"
PINS = {"270m": ADAPTER, "e2b": E2B_ADAPTER, "mbert": MBERT_ADAPTER}
BASE_VARIABLES = {
    "270m": "ANONYMINI_BASE",
    "e2b": "ANONYMINI_BASE_E2B",
    "mbert": "ANONYMINI_BASE_MBERT",
}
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


def e2b_model(adapter):
    import torch

    from anonymini.model import _load_checked
    from research.gemma4 import E2B

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    return _load_checked(adapter, E2B_ADAPTER, E2B)[0]


def mbert_model(adapter):
    import torch

    from research.infer import load_pinned

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    return load_pinned(
        argparse.Namespace(size="mbert", adapter=adapter, expected_sha256=MBERT_ADAPTER)
    )[0]


def load_reference(adapter, architecture):
    return {"270m": python_model, "e2b": e2b_model, "mbert": mbert_model}[architecture](adapter)


def logits(adapter, output, *, architecture="270m"):
    """Local, temporary fixtures of synthetic text, ids, boundaries and logits."""
    model = load_reference(adapter, architecture)
    try:
        return save_logits(model, output, architecture=architecture)
    finally:
        if architecture == "e2b":
            model.close()


def token_columns(model, text, words):
    encoded_turn = model.tokenizer(
        [text],
        padding=True,
        truncation=False,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    tokenized = {key: encoded_turn[key][0].tolist() for key in ("input_ids", "offset_mapping")}
    offsets = tokenized["offset_mapping"]
    if len(tokenized["input_ids"]) > MAX_TOKENS:
        raise Reject("size")
    if not 0 < len(offsets) == len(tokenized["input_ids"]) <= MAX_TOKENS or encoded_turn[
        "attention_mask"
    ][0].tolist() != [1] * len(offsets):
        raise Reject("alignment")
    columns = []
    j = 0
    for _, b in words(text):
        while j < len(offsets) and offsets[j][1] < b:
            j += 1
        if j == len(offsets) or offsets[j][0] >= b:
            raise Reject("alignment")
        columns.append(j)
    return tokenized["input_ids"], columns


def save_logits(model, output, *, architecture):
    import torch

    from anonymini.model import decode_labels, words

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
    if architecture == "mbert":
        # WordPiece expands long strings differently and adds both CLS and SEP.
        # Check the exact boundary without assuming the Gemma token count.
        limit = " ".join(["offer"] * (MAX_TOKENS - 2))
        if len(token_columns(model, limit, words)[0]) != MAX_TOKENS:
            raise Reject("alignment")
        try:
            token_columns(model, limit + " offer", words)
        except Reject as exc:
            if str(exc) != "size":
                raise
        else:
            raise Reject("size")
        texts.extend([limit, "a" * 110])
    cases = []
    with torch.inference_mode():
        for idx, text in enumerate(texts):
            if idx % (4 if architecture == "e2b" else 32) == 0:
                check_resources(output.parent)
            # Use the exact training wrapper for each graph, including BOS
            # and the token limit. An isolated paragraph needs no extra padding.
            ids, columns = token_columns(model, text, words)
            values = model([text])[0]
            if not torch.isfinite(values).all():
                raise Reject("model")
            spans = decode_labels(text, values.argmax(-1).tolist())
            byte_offsets = [0]
            for ch in text:
                byte_offsets.append(byte_offsets[-1] + len(ch.encode()))
            cases.append(
                {
                    "text": text,
                    "ids": ids,
                    "columns": columns,
                    "spans": [[byte_offsets[s.start], byte_offsets[s.end], s.kind] for s in spans],
                    "logits": values.tolist(),
                }
            )
    with output.open("xb") as stream:
        stream.write(encoded(cases))
    print(
        json.dumps(
            {
                "logit_cases": len(cases),
                "words": sum(len(c["columns"]) for c in cases),
                "architecture": architecture,
                "adapter_sha256": PINS[architecture],
                "fixture_sha256": digest(output.read_bytes()),
            }
        )
    )


def review_wire(raw, model):
    try:
        if len(raw) > MAX_BYTES:
            raise Reject("size")
        return draft(parse(strict_json(raw)), model)
    except Reject as exc:
        return {"status": "abstain", "reason": str(exc)}


def worker(adapter, *, architecture="270m"):
    """Same request boundary and timer placement as rust/examples/measure.rs."""
    import logging

    # Suppress a fixed import-time PyTorch warning about unsupported macOS
    # training redirects. The supervisor rejects any other stderr output.
    if sys.platform == "darwin":
        logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").addFilter(
            lambda r: r.getMessage() != "NOTE: Redirects are currently not supported in MacOs."
        )
    if architecture != "270m":
        supervised_startup()
    start = time.monotonic_ns()
    model = load_reference(adapter, architecture)
    header = {"backend": "python", "load_ns": time.monotonic_ns() - start}
    if architecture != "270m":
        header.update(architecture=architecture, adapter_sha256=PINS[architecture])
    try:
        serve(model, header)
    finally:
        if architecture == "e2b":
            model.close()


def serve(model, header):
    print(json.dumps(header), flush=True)
    while line := sys.stdin.buffer.readline(FRAME_LIMIT + 2):
        if not line.endswith(b"\n") or len(line) > FRAME_LIMIT + 1:
            raise SystemExit(2)
        raw = line[:-1]
        start = time.monotonic_ns()
        response = encoded(review_wire(raw, model))
        elapsed = time.monotonic_ns() - start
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
            "research/gemma4.py",
            "research/mbert.py",
            "research/infer.py",
            "research/expanded.py",
            "research/scale.py",
            "research/pack.py",
            "research/train.py",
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


def worker_header(intro, native, ready_ns, *, architecture="270m"):
    if architecture not in PINS:
        raise ValueError("unknown architecture")
    keys = {"backend", "load_ns"}
    if architecture != "270m":
        keys.update({"architecture", "adapter_sha256"})
    if native:
        keys.update({"debug_assertions", "version", "source_sha256"})
        if architecture == "270m":
            keys.add("default_sha256")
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
        or architecture != "270m"
        and (intro["architecture"] != architecture or intro["adapter_sha256"] != PINS[architecture])
        or native
        and (
            intro["debug_assertions"] is not False
            or (architecture == "270m" and intro["default_sha256"] != ADAPTER)
            or intro["version"] != expected
            or intro["source_sha256"] != rust_revision()
        )
    ):
        raise ValueError("invalid worker startup")
    return intro["backend"]


def worker_intro(stream, root, *, timeout=300):
    """Check the host while a worker loads, including partial or missing headers."""
    deadline = time.monotonic() + timeout
    raw = bytearray()
    with selectors.DefaultSelector() as poll:
        poll.register(stream, selectors.EVENT_READ)
        while len(raw) < 1024:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ValueError("worker startup timed out")
            if not poll.select(min(remaining, 0.5)):
                check_resources(root)
                continue
            part = os.read(stream.fileno(), 1024 - len(raw))
            if not part:
                break
            raw.extend(part)
            if b"\n" in part:
                if raw.endswith(b"\n") and raw.count(b"\n") == 1:
                    return strict_json(bytes(raw))
                break
            check_resources(root)
    raise ValueError("invalid worker startup")


_SWAP_BASELINE = "ANONYMINI_TIMING_SWAPOUTS"


def worker_environment(supervised_load):
    """Keep the supervisor's swap baseline and pressure policy in the Python loader."""
    from research import resources

    env = os.environ.copy()
    env.pop(_SWAP_BASELINE, None)
    if supervised_load and sys.platform == "darwin" and resources.monitoring():
        initial = resources._initial_swapouts
        if initial is not None:
            env[_SWAP_BASELINE] = str(initial)
    return env


def supervised_startup():
    """Inside the private measurement child only. Recheck before loading weights."""
    from research import resources

    baseline = os.environ.pop(_SWAP_BASELINE, None)
    if baseline is not None and sys.platform == "darwin" and resources.monitoring():
        if not baseline.isascii() or not baseline.isdecimal() or len(baseline) > 24:
            raise ValueError("invalid monitoring baseline")
        resources._initial_swapouts = int(baseline)
        resources.check_pressure()


def exchange(request, response, frame, root, *, timeout=300):
    """Nonblocking child I/O with a single deadline for both writes and reads."""
    deadline = time.monotonic() + timeout
    next_poll = time.monotonic() + 0.5
    data = memoryview(frame)
    limit = 2**20
    raw = bytearray()
    with selectors.DefaultSelector() as poll:
        poll.register(request, selectors.EVENT_WRITE)
        while len(raw) < limit:
            now = time.monotonic()
            if now >= deadline:
                raise ValueError("worker request timed out")
            if now >= next_poll:
                check_resources(root)
                next_poll = time.monotonic() + 0.5
                continue
            if not poll.select(min(deadline, next_poll) - now):
                continue
            if data:
                try:
                    count = os.write(request.fileno(), data)
                except BrokenPipeError:
                    raise ValueError("invalid worker response") from None
                except BlockingIOError:
                    continue
                if not count:
                    break
                data = data[count:]
                if not data:
                    poll.unregister(request)
                    poll.register(response, selectors.EVENT_READ)
                continue
            part = os.read(response.fileno(), min(65536, limit - len(raw)))
            if not part:
                break
            raw.extend(part)
            if b"\n" in part:
                if raw.endswith(b"\n") and raw.count(b"\n") == 1 and time.monotonic() <= deadline:
                    return bytes(raw)
                break
    raise ValueError("invalid worker response")


def measure(args):
    # Keep one child resident at a time. Do not import torch in the parent
    # and do not let the two backends compete for memory bandwidth.
    architecture = getattr(args, "size", "270m")
    if architecture not in PINS:
        raise ValueError("unsupported benchmark architecture")
    if args.runner:
        command = [str(args.runner.resolve()), str(args.base), str(args.adapter)]
        if architecture != "270m":
            command.extend([architecture, PINS[architecture]])
    else:
        command = [
            sys.executable,
            "-m",
            "evaluation.native",
            "--worker",
            "--adapter",
            str(args.adapter),
        ]
        if architecture != "270m":
            command.extend(["--size", architecture])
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
        "architecture": architecture,
        "warmup": len(bench) if args.suite == "latency" else 0,
        "repeats": args.repeats if args.suite == "latency" else 1,
        "nice": os.getpriority(os.PRIO_PROCESS, 0),
        "suite": args.suite,
        "adapter_sha256": PINS[architecture],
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
    cold = time.monotonic_ns()
    environment = worker_environment(architecture != "270m" and not args.runner)
    if not args.runner and getattr(args, "base", None):
        environment[BASE_VARIABLES[architecture]] = str(args.base)
    child = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=environment,
    )
    diagnostic = threading.Event()
    reader = threading.Thread(target=drain, args=(child.stderr, diagnostic), daemon=True)
    reader.start()
    try:
        intro = worker_intro(child.stdout, args.output.parent)
        ready_ns = time.monotonic_ns() - cold
        check_resources(args.output.parent)
        backend = worker_header(intro, bool(args.runner), ready_ns, architecture=architecture)
        rss_samples.append(rss_mib(child.pid))
        os.set_blocking(child.stdin.fileno(), False)
        active_ns = ready_ns
        last_check = time.monotonic()
        for n, batch in passes:
            for index, (group, value) in enumerate(batch):
                raw = encoded(value)
                if len(raw) > FRAME_LIMIT:
                    raise ValueError("oversized benchmark frame")
                if time.monotonic() - last_check >= 0.5:
                    check_resources(args.output.parent)
                    last_check = time.monotonic()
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
                start = time.monotonic_ns()
                response = exchange(child.stdin, child.stdout, raw + b"\n", args.output.parent)
                duration = time.monotonic_ns() - start
                active_ns += duration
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
        check_resources(args.output.parent)
        end_start = time.monotonic_ns()
        child.stdin.close()
        usage = wait_usage(child)
        active_ns += time.monotonic_ns() - end_start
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
        "worker_active_s": active_ns / 1e9,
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
    parser.add_argument("--size", choices=tuple(PINS), default="270m")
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
    architecture = args.size
    if args.base:
        os.environ[BASE_VARIABLES[architecture]] = str(args.base)
    python_version()
    if args.worker:
        worker(args.adapter, architecture=architecture)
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
            logits(args.adapter, args.output, architecture=architecture)
        else:
            measure(args)


if __name__ == "__main__":
    main()
