"""Paired comparison by language-specific scenario, never by individual turn."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from anonymini.schema import LANGUAGES, strict_json

from .frontier import (
    DATA_SHA,
    MODEL,
    PROMPT_SHA,
    REFERENCE,
    cases,
    grade,
    implementation,
    reference_answers,
    sha,
)

SEED = 1729
DRAWS = 20000
PRIMARY = "e2b-expanded"
REFERENCE_KEY = "neon"
SYSTEMS = (
    "mask",
    "rules",
    "270m-original",
    "270m-expanded",
    "1b-original",
    "1b-expanded",
    PRIMARY,
    REFERENCE_KEY,
)


def checked(path, system, rows, code):
    """Reject incomplete, mixed-policy and stale scores. Recompute on synthetic outputs."""
    data = strict_json(path.read_bytes())
    if (
        not isinstance(data, dict)
        or set(data) != {"data", "prompt", "model", "implementation", "cases"}
        or (data["data"], data["prompt"], data["implementation"]) != (DATA_SHA, PROMPT_SHA, code)
        or set(data["cases"]) != {c.id for c in rows}
    ):
        raise ValueError("incompatible run")
    meta = data["model"]
    size, _, edition = system.partition("-")
    if meta["size"] != size:
        raise ValueError("size mismatch")
    answers = {}
    if edition:
        if (
            meta["seed"] != SEED
            or (edition == "expanded") != ("supplement" in meta)
            or edition == "expanded"
            and meta["training_rows"] != 12906
        ):
            raise ValueError("training mismatch")
    if system == REFERENCE_KEY:
        raw = REFERENCE.read_bytes()
        if sha(raw) != meta["reference_sha256"]:
            raise ValueError("changed reference")
        answers = reference_answers(rows, raw)
    observations = {}
    for c in rows:
        record = data["cases"][c.id]
        value, bad = record["turns"], record["invalid"]
        if (
            type(bad) is not bool
            or bad
            and (system != REFERENCE_KEY or value is not None)
            or value is not None
            and (
                not isinstance(value, list)
                or len(value) != len(c.turns)
                or not all(type(t) is str and t.strip() for t in value)
            )
            or answers
            and answers[c.id] != (value, bad)
        ):
            raise ValueError("bad prediction")
        score = grade(c, value, bad)
        if score != record["score"]:
            raise ValueError("wrong score")
        observations[c.id] = score
    return meta, observations


def aggregate(rows, observations):
    totals = defaultdict(Counter)
    for case in rows:
        for key in ("all", case.lang, case.task):
            totals[key].update(observations[case.id])
    return {k: dict(v) for k, v in sorted(totals.items())}


def paired(rows, local, reference, draws=DRAWS):
    """Same draws across metrics, sampling both siblings together within language."""
    rng = random.Random(SEED)
    groups = defaultdict(lambda: defaultdict(list))
    for case in rows:
        groups[case.lang][case.id[:-1]].append(case.id)
    if set(groups) != set(LANGUAGES) or any(
        len(ids) != 2 for g in groups.values() for ids in g.values()
    ):
        raise ValueError("incomplete cluster")
    metrics = ("joint", "violation")
    differences = []
    for lang in LANGUAGES:
        differences.append(
            [
                tuple(sum(local[j][name] - reference[j][name] for j in ids) for name in metrics)
                for _, ids in sorted(groups[lang].items())
            ]
        )
    samples = {name: [] for name in metrics}
    for _ in range(draws):
        batch = [rng.choice(g) for g in differences for _ in g]
        for i, name in enumerate(metrics):
            samples[name].append(sum(item[i] for item in batch))
    summary = {}
    for name in metrics:
        delta = [local[c.id][name] - reference[c.id][name] for c in rows]
        ordered = sorted(samples[name])

        def points(count):
            return round(100 * count / len(rows), 3)

        summary[name] = {
            "delta_pp": points(sum(delta)),
            "local_only": delta.count(1),
            "reference_only": delta.count(-1),
            "cluster_ci95_pp": [
                points(ordered[int(draws * 0.025)]),
                points(ordered[int(draws * 0.975) - 1]),
            ],
        }
    return summary


def summarize(root, systems=SYSTEMS):
    rows = cases()
    code = implementation()
    if not {PRIMARY, REFERENCE_KEY, "mask", "rules"}.issubset(systems) or set(systems) - set(
        SYSTEMS
    ):
        raise ValueError("missing primary or unknown system")
    results = {}
    samples = {}
    splits = {}
    for system in systems:
        meta, values = checked(root / f"{system}.json", system, rows, code)
        if "adapter_sha256" in meta:
            edition = system.split("-")[-1]
            for name in ("train_sha256", "validation_sha256", "review_sha256", "recipe"):
                key = (name, edition if name == "train_sha256" else "all")
                if splits.setdefault(key, meta[name]) != meta[name]:
                    raise ValueError("different data or training code")
        samples[system] = values
        result = {
            k: meta[k]
            for k in (
                "size",
                "base",
                "revision",
                "seed",
                "epoch",
                "train_sha256",
                "validation_sha256",
                "adapter_sha256",
                "reference_sha256",
            )
            if k in meta
        }
        result.update(
            counts=aggregate(rows, values),
            joint_failures=sorted(k for k, x in values.items() if not x["joint"]),
            violations=sorted(k for k, x in values.items() if x["violation"]),
        )
        results[system] = result
    delta = paired(rows, samples[PRIMARY], samples[REFERENCE_KEY])
    win = (
        delta["joint"]["cluster_ci95_pp"][0] > 0
        and delta["violation"]["cluster_ci95_pp"][1] <= 0
        and delta["violation"]["local_only"] == 0
        and results[PRIMARY]["counts"]["all"]["invalid"] == 0
        and results[REFERENCE_KEY]["counts"]["all"]["invalid"] == 0
    )
    return {
        "data_sha256": DATA_SHA,
        "prompt_sha256": PROMPT_SHA,
        "reference": MODEL,
        "implementation": code,
        "analysis_sha256": sha(Path(__file__).read_bytes()),
        "systems": results,
        "unmeasured": sorted(set(SYSTEMS) - set(systems)),
        "primary": PRIMARY,
        "draws": DRAWS,
        "seed": SEED,
        "local_minus_reference": delta,
        "benchmark_gate_passed": win,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.runs)
    with args.output.open("x", encoding="utf-8") as f:
        print(json.dumps(report, sort_keys=True, indent=2), file=f)
    print(json.dumps(report["local_minus_reference"]))
