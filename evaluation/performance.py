"""Check paired local native benchmarks and export only protocol and aggregates."""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

from anonymini.schema import strict_json

from .field import REASONS
from .native import (
    GROUPS,
    LIBRARIES,
    PINS,
    SUITES,
    THREADS,
    compare,
    digest,
    encoded,
    fingerprint,
    single_core_usage,
    worker_end_ns,
)

SHA256 = re.compile("[a-f0-9]{64}")
OUTCOMES = REASONS | {"review", "pattern_limit"}
FIELDS = ("p50_ms", "p95_ms", "max_ms", "views_per_s")


PROTOCOL = (
    "suite",
    "architecture",
    "machine",
    "cpu_sha256",
    "system",
    "nice",
    "adapter_sha256",
    "requests_sha256",
    "warmup",
    "repeats",
    "thread_limits",
    "libraries",
    "monitor_swap",
    "python",
    "unicode",
)
REPORT_FIELDS = set(PROTOCOL) | set(
    "backend runner_sha256 started_ns debug_assertions implementation boot_sha256 "
    "first_call_ms first_pass ready_ms load_ms peak_mib rss_mib review pipe groups worker_cpu_s worker_wall_s worker_active_s "
    "timing_by_outcome timing_by_turns outcomes rows".split()
)


def is_digest(value):
    return isinstance(value, str) and SHA256.fullmatch(value)


def positive(value):
    if type(value) not in (int, float) or not 0 < value < 1e20 or not math.isfinite(value):
        raise ValueError("invalid measurement")
    return value


def timing(item):
    if not isinstance(item, dict) or set(item) != {"count", *FIELDS}:
        raise ValueError("invalid timing fields")
    count = item["count"]
    result = {key: positive(item[key]) for key in FIELDS}
    if (
        type(count) is not int
        or count < 1
        or not result["p50_ms"] <= result["p95_ms"] <= result["max_ms"]
    ):
        raise ValueError("invalid sample")
    return {"count": count, **result}


def clean(report, n):
    if not isinstance(report["rss_mib"], list) or any(
        not isinstance(report[k], dict)
        for k in ("groups", "outcomes", "timing_by_outcome", "timing_by_turns")
    ):
        raise ValueError("invalid measurement shape")
    measurements = {k: positive(report[k]) for k in ("load_ms", "ready_ms", "peak_mib")}
    for key in ("worker_cpu_s", "worker_wall_s", "worker_active_s"):
        measurements[key] = positive(report[key])
    measurements["cpu_per_wall"] = round(
        measurements["worker_cpu_s"] / measurements["worker_wall_s"], 4
    )
    if (
        measurements["worker_active_s"] > measurements["worker_wall_s"]
        or measurements["worker_active_s"] + 1e-6 < measurements["ready_ms"] / 1000
    ):
        raise ValueError("invalid worker interval for measured activity")
    measurements["cpu_per_active"] = round(
        measurements["worker_cpu_s"] / measurements["worker_active_s"], 4
    )
    measurements["within_cpu_budget"] = single_core_usage(
        measurements["worker_cpu_s"], measurements["worker_active_s"]
    )
    samples = [positive(v) for v in report["rss_mib"]]
    if len(samples) < 2 or measurements["ready_ms"] < measurements["load_ms"]:
        raise ValueError("missing startup data")
    measurements.update(
        rss_loaded_mib=samples[0],
        rss_final_mib=samples[-1],
        first_call_ms=positive(report["first_call_ms"]),
    )
    if report["warmup"]:
        measurements["first_pass"] = timing(report["first_pass"])
        if measurements["first_pass"]["count"] != report["warmup"]:
            raise ValueError("invalid first pass")
    elif report["first_pass"] is not None:
        raise ValueError("unexpected first pass")
    for k in ("review", "pipe"):
        measurements[k] = timing(report[k])
        if measurements[k]["count"] != n:
            raise ValueError("inconsistent timing count")
    expected_groups = {k: count * report["repeats"] for k, count in GROUPS[report["suite"]].items()}
    if (
        set(report["groups"]) != set(expected_groups)
        or Counter(r[0] for r in report["rows"]) != expected_groups
        or any(
            timing(report["groups"][k])["count"] != count for k, count in expected_groups.items()
        )
    ):
        raise ValueError("inconsistent source timings")
    measurements["groups"] = {k: timing(report["groups"][k]) for k in expected_groups}
    if (
        any(type(v) is not int for v in report["outcomes"].values())
        or dict(outcomes(report["rows"])) != report["outcomes"]
    ):
        raise ValueError("inconsistent outcomes")
    returned = report["outcomes"].get("review", 0)
    expected = {"review": returned, "abstain": n - returned}
    if set(report["timing_by_outcome"]) != {k for k, count in expected.items() if count}:
        raise ValueError("missing or unexpected outcome subgroup")
    for k, sample in report["timing_by_outcome"].items():
        measurements[k + "_only"] = timing(sample)
        if sample["count"] != expected[k]:
            raise ValueError("invalid subgroup")
    parts = report["timing_by_turns"]
    if not parts.keys() <= {"single", "multiple"}:
        raise ValueError("unknown turn group")
    for k, sample in parts.items():
        measurements[k + "_turn"] = timing(sample)
    if report["suite"] == "latency" and (
        {k: sample["count"] for k, sample in parts.items()}
        != {
            "single": 103 * report["repeats"],
            "multiple": 102 * report["repeats"],
        }
        or len({r[1] for r in report["rows"]}) != SUITES["latency"]
    ):
        raise ValueError("unbalanced latency fixtures")
    if report["suite"] == "latency":
        # Identical EN, ES and SV strings. Their WordPiece lengths are
        # 269, 278 and 247 including CLS and SEP. The limit is 256.
        expected = (
            ["size", "size", "review"] if report["architecture"] == "mbert" else ["review"] * 3
        )
        near = [row[2] for row in report["rows"] if row[0] == "near_limit"]
        if near != expected * report["repeats"]:
            raise ValueError("unexpected near-limit outcomes")
    if sum(sample["count"] for sample in parts.values()) != n:
        raise ValueError("invalid turn counts")
    return measurements


def outcomes(rows):
    totals = Counter()
    if not isinstance(rows, list):
        raise ValueError("unrecognized local evidence")
    for row in rows:
        if not isinstance(row, list) or len(row) != 4 or not isinstance(row[0], str):
            raise ValueError("invalid local row")
        _, request, reason, response = row
        if (
            not is_digest(request)
            or not isinstance(reason, str)
            or reason not in OUTCOMES
            or (reason == "review" and not is_digest(response))
            or (reason != "review" and response is not None)
        ):
            raise ValueError("invalid local evidence")
        totals[reason] += 1
    return totals


def validate(report, *, native):
    """Validate each record independently before matching the two measurement passes."""
    if not isinstance(report, dict):
        raise ValueError("expected a benchmark report")
    extra = set()
    if native:
        extra = {"deferred"} if report.get("deferred") is True else {"parity", "differences"}
    if set(report) != REPORT_FIELDS | extra:
        raise ValueError("unexpected benchmark fields")
    if any(not isinstance(report[k], str) for k in ("backend", "system", "machine", "suite")):
        raise ValueError("invalid platform type")
    system = report["system"]
    if native:
        backend = "accelerate" if system == "Darwin" else "openblas"
        if (
            report["backend"] not in ("portable", backend)
            or report["debug_assertions"] is not False
            or not is_digest(report["runner_sha256"])
        ):
            raise ValueError("expected an optimized Rust build")
    elif (
        report["backend"] != "python"
        or report["runner_sha256"] is not None
        or report["debug_assertions"] is not None
    ):
        raise ValueError("expected a Python reference")
    version = report["python"]
    libraries = report["libraries"]
    if (
        not isinstance(libraries, dict)
        or set(libraries) != set(LIBRARIES)
        or any(
            not isinstance(v, str) or not re.fullmatch(r"\d+(?:\.\d+){1,4}(?:\+cpu)?", v)
            for v in libraries.values()
        )
        or type(report["monitor_swap"]) is not bool
    ):
        raise ValueError("unknown runtime")
    if (
        system not in {"Darwin", "Linux"}
        or report["machine"] not in {"arm64", "aarch64", "x86_64"}
        or report["unicode"] != "14.0.0"
        or not isinstance(version, list)
        or len(version) != 3
        or version[:2] != [3, 11]
        or any(type(v) is not int or v < 0 for v in version)
        or type(report["started_ns"]) is not int
        or not 0 < report["started_ns"] < 2**63
        or type(report["nice"]) is not int
        or report["nice"] != (20 if system == "Darwin" else 19)
        or (report["architecture"], report["adapter_sha256"]) not in PINS.items()
        or report["thread_limits"] != dict.fromkeys(THREADS, "1")
        or not all(is_digest(report[k]) for k in ("cpu_sha256", "boot_sha256", "requests_sha256"))
    ):
        raise ValueError("unknown platform or inputs")
    suite, repeats = report["suite"], report["repeats"]
    if (
        suite not in SUITES
        or type(repeats) is not int
        or not 1 <= repeats <= 30
        or type(report["warmup"]) is not int
        or report["warmup"] != (SUITES[suite] if suite == "latency" else 0)
        or suite != "latency"
        and repeats != 1
    ):
        raise ValueError("unexpected repetitions")
    rows = report["rows"]
    n = SUITES[suite] * repeats
    if not isinstance(rows, list) or len(rows) != n:
        raise ValueError("missing requests")
    outcomes(rows)
    if repeats > 1 and any(row != rows[i % SUITES[suite]] for i, row in enumerate(rows)):
        raise ValueError("inconsistent repeated fixture")
    measurements = clean(report, n)
    if not report["started_ns"] < worker_end_ns(report) < 2**63:
        raise ValueError("invalid worker interval")
    return measurements


def record_interval(intervals, report):
    """Allow reuse of one identical Python reference, never concurrent timings."""
    start, end = report["started_ns"], worker_end_ns(report)
    boot = report["boot_sha256"]
    reference = digest(encoded(report)) if report["backend"] == "python" else None
    for old_boot, left, right, old_reference in intervals:
        if old_boot == boot and start < right and left < end:
            if reference and old_reference == reference:
                return
            raise ValueError("overlapping worker runs")
    intervals.append((boot, start, end, reference))


def weight_protocol(architecture):
    if architecture not in PINS:
        raise ValueError("unknown benchmark architecture")
    resident = {"python": "resident", "rust": "resident"}
    return {
        "comparison_scope": "streamed Python vs resident Rust decoder on this host"
        if architecture == "e2b"
        else "matched resident encoders on this host"
        if architecture == "mbert"
        else "matched resident decoders on this host",
        "weight_access": (
            {
                "python": "streamed_prefix_and_embedding_rows",
                "rust": "resident_decoder_streamed_embedding_rows",
            }
            if architecture == "e2b"
            else resident
        ),
        "matched_weight_access": architecture != "e2b",
    }


def trial(reference, native, implementation):
    python = validate(reference, native=False)
    rust = validate(native, native=True)
    if (
        any(reference[k] != native[k] for k in (*PROTOCOL, "boot_sha256"))
        or any(r["implementation"] != implementation for r in (reference, native))
        or reference["started_ns"] == native["started_ns"]
    ):
        raise ValueError("different benchmark protocols")
    first, second = sorted((reference, native), key=lambda r: r["started_ns"])
    if worker_end_ns(first) > second["started_ns"]:
        raise ValueError("overlapping worker runs")
    parity, differences = compare(reference["rows"], native["rows"])
    if "deferred" not in native and (
        reference["started_ns"] >= native["started_ns"]
        or encoded(native["parity"]) != encoded(parity)
        or encoded(native["differences"]) != encoded(differences)
    ):
        raise ValueError("inconsistent comparison")
    access = weight_protocol(native["architecture"])
    comparable = (
        access["matched_weight_access"]
        and not differences
        and python["within_cpu_budget"]
        and rust["within_cpu_budget"]
    )
    comparisons = {}
    for group in ("single_turn", "multiple_turn", "review_only", "abstain_only"):
        if group.endswith("_turn") and python.get(group, {}).get("count") != rust.get(
            group, {}
        ).get("count"):
            raise ValueError("mismatched turn counts")
        # Compare subgroups only when the same requests had the same dispositions.
        if group in python and group in rust and comparable:
            comparisons[group] = round(python[group]["p50_ms"] / rust[group]["p50_ms"], 3)
    # Count a mismatching fixture once regardless of the number of passes.
    # Both sides have identical, independently validated repeated rows.
    size = SUITES[reference["suite"]]
    transitions = Counter(
        f"{kind}/{left}/{right}" for i, kind, left, right in differences if i < size
    )
    return {
        **{k: native[k] for k in PROTOCOL if k != "python"},
        **access,
        "fixtures": size,
        "mismatched_fixtures": sum(transitions.values()),
        "transitions": dict(transitions),
        "turn_fixtures": {
            k: v["count"] // reference["repeats"] for k, v in reference["timing_by_turns"].items()
        },
        "start_gap_s": round(abs(reference["started_ns"] - native["started_ns"]) / 1e9, 3),
        "reference_id": digest(
            encoded([reference[k] for k in ("started_ns", "boot_sha256", "requests_sha256")])
        ),
        "python_version": native["python"],
        "first": "python" if reference["started_ns"] < native["started_ns"] else "rust",
        "subgroup_median_ratio_python_over_rust": comparisons,
        "backend": native["backend"],
        "runner_sha256": native["runner_sha256"],
        "python": python,
        "rust": rust,
        "python_outcomes": outcomes(reference["rows"]),
        "rust_outcomes": outcomes(native["rows"]),
        "parity": parity,
        "median_ratio_python_over_rust": None
        if not comparable
        else round(python["review"]["p50_ms"] / rust["review"]["p50_ms"], 3),
        "throughput_ratio_rust_over_python": None
        if not comparable
        else round(rust["review"]["views_per_s"] / python["review"]["views_per_s"], 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pair", nargs=2, required=True, action="append", type=Path, metavar=("PYTHON", "RUST")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    code = fingerprint()
    results = []
    seen = set()
    intervals = []
    for reference, rust in args.pair:
        python = strict_json(reference.read_bytes())
        native = strict_json(rust.read_bytes())
        result = trial(python, native, code)
        identity = (native["boot_sha256"], native["started_ns"])
        if identity in seen:
            raise ValueError("duplicate native run")
        seen.add(identity)
        record_interval(intervals, python)
        record_interval(intervals, native)
        results.append(result)
    reuse = Counter(r["reference_id"] for r in results)
    for result in results:
        result["reference_uses"] = reuse[result["reference_id"]]
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(
            {"code_sha256": digest(encoded(dict(sorted(code.items())))), "trials": results},
            stream,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        stream.write("\n")


if __name__ == "__main__":
    main()
