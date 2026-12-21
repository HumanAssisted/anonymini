"""Recheck synthetic predictions against the frozen scorer and trusted development pins.

Only aggregate counts, paired intervals and digests leave the local work area.
Without an independently authorized reference this reports local contrasts only.
"""

import argparse
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from anonymini.__main__ import _Once
from anonymini.schema import LANGUAGES, strict_json
from research.corpus import digest

from . import fresh, frontier, frontier_stats
from .diagnostics import vacant, write_new

DRAWS = 20_000
SEED = 1729
METRICS = ("joint", "violation", "both_joint")


def require(value):
    if not value:
        raise ValueError("incompatible challenge run")


def read(path):
    with path.open("rb") as stream:
        raw = stream.read(2**22 + 1)
    require(len(raw) <= 2**22)
    return raw


def checked(run, rows, binding, development, reference=None):
    """Regrade raw local synthetic outputs. Never take stored totals on trust."""
    require(isinstance(run, dict) and set(run) == {"binding", "system", "meta", "cases"})
    require(run["binding"] == binding and set(run["cases"]) == {c.id for c in rows})
    key = run["system"]
    meta = run["meta"]
    answers = None
    if key == "neon":
        require(reference is not None)
        require(meta == {"model": frontier.MODEL, "reference_sha256": frontier.sha(reference)})
        answers = frontier.reference_answers(rows, reference)
    elif key == "mask":
        require(meta == {})
    else:
        require(key in development)
        expected = development[key]
        require(expected["implementation"] == binding["rules" if key == "rules" else "learned"])
        fields = [] if key == "rules" else ["base", "base_revision", "adapter_sha256"]
        if "/" in key:
            fields.extend(["plan_sha256", "parent"])
            require(expected["parent"] == development[key.split("/")[0]]["adapter_sha256"])
        require(meta == {f: expected[f] for f in fields})
        if key == fresh.PRIMARY:
            require(meta["parent"] == fresh.PRIMARY_PARENT)
    observations = {}
    for c in rows:
        record = run["cases"][c.id]
        require(isinstance(record, dict) and set(record) == {"turns", "invalid", "score"})
        turns, bad = record["turns"], record["invalid"]
        require(type(bad) is bool and (not bad or (answers is not None and turns is None)))
        if turns is not None:
            require(
                isinstance(turns, list)
                and len(turns) == len(c.turns)
                and all(isinstance(t, str) and t.strip() for t in turns)
            )
        if answers is not None:
            require((turns, bad) == answers[c.id])
        elif key == "mask":
            require(turns == [frontier.MASK.sub("[MASK]", t) for t in c.turns])
        score = frontier.grade(c, turns, bad)
        require(digest(score) == digest(record["score"]))
        observations[c.id] = score
    return observations


def siblings(rows):
    d = defaultdict(list)
    for c in rows:
        d[c.id[:-1]].append(c)
    by_topic = defaultdict(set)
    pairs = []
    for _, group in sorted(d.items()):
        require(len(group) == 2 and {c.id[-1] for c in group} == {"a", "b"})
        a, b = group
        require(a.task == b.task and a.lang not in by_topic[a.task])
        by_topic[a.task].add(a.lang)
        pairs.append((a, b))
    require(
        len(by_topic) == fresh.TOPICS
        and all(langs == set(LANGUAGES) for langs in by_topic.values())
    )
    return pairs


def aggregate(rows, observations):
    totals = frontier_stats.aggregate(rows, observations)
    pair_totals = defaultdict(Counter)
    for a, b in siblings(rows):
        for k in ("all", a.lang, a.task):
            x, y = observations[a.id], observations[b.id]
            pair_totals[k].update(
                pairs=1,
                both_joint=x["joint"] * y["joint"],
                either_violation=max(x["violation"], y["violation"]),
            )
    for key, v in pair_totals.items():
        totals[key].update(v)
    return totals


def paired(rows, local, reference, draws=DRAWS):
    """Resample 24 whole topics, each containing both siblings in all languages."""
    differences = defaultdict(lambda: defaultdict(list))
    for a, b in siblings(rows):
        group = differences[a.task]
        for metric in METRICS[:2]:
            group[metric].extend(local[c.id][metric] - reference[c.id][metric] for c in (a, b))

        group["both_joint"].append(
            local[a.id]["joint"] * local[b.id]["joint"]
            - reference[a.id]["joint"] * reference[b.id]["joint"]
        )
    groups = [differences[k] for k in sorted(differences)]
    rng = random.Random(SEED)
    contributions = [tuple(sum(g[m]) for m in METRICS) for g in groups]
    samples = {metric: [] for metric in METRICS}
    for _ in range(draws):
        draw = rng.choices(contributions, k=len(groups))
        for i, metric in enumerate(METRICS):
            samples[metric].append(sum(t[i] for t in draw))
    report = {}
    for metric in METRICS:
        offsets = [offset for group in groups for offset in group[metric]]
        values = sorted(samples[metric])

        count = len(offsets)

        def pp(n, denominator=count):
            return round(100 * n / denominator, 3)

        report[metric] = {
            "n": len(offsets),
            "delta_pp": pp(sum(offsets)),
            "local_only": offsets.count(1),
            "reference_only": offsets.count(-1),
            "cluster_ci95_pp": [pp(values[int(0.025 * draws)]), pp(values[int(0.975 * draws) - 1])],
        }
    return report


def summarize(paths, development, expected_sha, reference=None):
    require(
        re.fullmatch("[a-f0-9]{64}", expected_sha) and frontier.sha(development) == expected_sha
    )
    evidence = strict_json(development)
    require(evidence["scope"] == "development-only" and evidence["seed"] == SEED)
    runs = evidence["runs"]
    rows = fresh.cases()
    binding = fresh.fingerprint()
    scores = {}
    counts = {}
    for path in paths:
        raw = read(path)
        run = strict_json(raw)
        values = checked(run, rows, binding, runs, reference)
        key = run["system"]
        require(key not in scores)
        scores[key] = values
        counts[key] = {
            "sha256": frontier.sha(raw),
            "meta": run["meta"],
            "counts": aggregate(rows, values),
        }
    require({"mask", "rules", "mbert", fresh.PRIMARY} <= scores.keys())
    require(("neon" in scores) == (reference is not None))
    contrasts = {}
    for key in sorted(scores):
        if "/" in key:
            parent = key.split("/")[0]
            require(parent in scores)
            contrasts[key + " vs " + parent] = paired(rows, scores[key], scores[parent])
    verdict = "no_reference"
    if reference is not None:
        for key in sorted(scores.keys() - {"neon"}):
            contrasts[key + " vs neon"] = paired(rows, scores[key], scores["neon"])
        primary = contrasts[fresh.PRIMARY + " vs neon"]
        better = (
            primary["joint"]["cluster_ci95_pp"][0] > 0 and primary["violation"]["delta_pp"] <= 0
        )
        verdict = "criterion_met" if better else "criterion_not_met"
    require(binding == fresh.fingerprint())
    return {
        "binding": binding,
        "development_sha256": expected_sha,
        "analysis_sha256": frontier.sha(Path(__file__).read_bytes()),
        "seed": SEED,
        "draws": DRAWS,
        "clusters": fresh.TOPICS,
        "primary": fresh.PRIMARY,
        "verdict": verdict,
        "systems": counts,
        "paired": contrasts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--development", required=True, type=Path, action=_Once)
    parser.add_argument("--development-sha256", required=True, action=_Once)
    parser.add_argument(
        "--reference", action="store_true", help="Verify existing offline reference answers"
    )
    parser.add_argument("--run", action="append", required=True, type=Path)
    parser.add_argument("--output", type=Path, required=True, action=_Once)
    args = parser.parse_args()
    vacant(args.output)
    raw = read(fresh.REFERENCE) if args.reference else None
    report = summarize(args.run, read(args.development), args.development_sha256, raw)
    write_new(args.output, report)


if __name__ == "__main__":
    main()
