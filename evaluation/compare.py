"""Paired comparisons from verified numeric blocks. No external input text is read."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from anonymini.model import checksum
from anonymini.schema import LANGUAGES
from research.corpus import digest
from research.scale import SEEDS

from . import pairs, stress
from .experiment import BLOCK, provenance, read
from .field import REASONS
from .sources import CROSSWALK, SOURCES

SAMPLES = 2000
RNG = 7531
POSITIVE = ("positive", "targets", "keep", "unmapped", "parsed", "paragraphs")


def groups(source, language):
    return ("all", source, language, source + "/" + language)


def rates(c):
    """Success requires a returned positive. Rates with a zero denominator are undefined."""

    def fraction(n, d):
        return round(n / d, 6) if d else None

    return {
        "return_rate": fraction(c["returned"], c["documents"]),
        "full_per_positive": fraction(c["full"], c["positive"]),
        "strict_per_positive": fraction(c["full_no_probe"], c["positive"]),
        "full_per_positive_returned": fraction(c["full"], c["positive_returned"]),
        "covered_per_returned_target": fraction(c["covered"], c["returned_targets"]),
        "covered_per_target": fraction(c["covered"], c["targets"]),
        "extra_character_rate": fraction(c["extra_characters"], c["unlabelled_characters"]),
        "raw_boundary_f1": fraction(
            2 * c["raw_matches"], c["raw_boundaries"] + c["raw_predictions"]
        ),
        "raw_typed_recall": fraction(c["raw_typed_matches"], c["raw_typed"]),
    }


def check_row(row):
    source, language, group, fields, kinds, reason, us = row
    counts = Counter(fields)
    if (
        source not in SOURCES
        or language not in LANGUAGES
        or type(group) is not int
        or (reason and reason not in REASONS)
        or type(us) is not int
        or us < 0
        or any(type(v) is not int or v < 0 for v in fields.values())
        or not set(kinds) <= set(CROSSWALK)
        or counts["documents"] != 1
        or counts["positive"] != int(counts["targets"] > 0)
        or counts["returned"] != int(not reason)
        or counts["positive_returned"] != counts["positive"] * counts["returned"]
        or counts["returned_targets"] != counts["targets"] * counts["returned"]
        or counts["covered"] + counts["partial"] > counts["returned_targets"]
        or counts["full"] != int(counts["positive"] and counts["covered"] == counts["targets"])
        or counts["full_no_probe"] != int(counts["full"] and not counts["with_probe"])
        or counts["extra_characters"] > counts["unlabelled_characters"]
        or counts["keep_changed"] > counts["returned_keep"]
        or counts["raw_matches"] > min(counts["raw_predictions"], counts["raw_boundaries"])
        or counts["raw_typed_matches"] > counts["raw_typed"]
    ):
        raise ValueError("invalid accounting")
    for field, total in (
        ("targets", "targets"),
        ("returned", "returned_targets"),
        ("covered", "covered"),
        ("raw_targets", "raw_targets"),
        ("raw_covered", "raw_covered"),
        ("raw_typed", "raw_typed"),
        ("raw_typed_matches", "raw_typed_matches"),
    ):
        if sum(v.get(field, 0) for v in kinds.values()) != counts[total]:
            raise ValueError("inconsistent entity totals")
    return counts


class Run:
    def __init__(self, root, key, implementation):
        self.key = key
        self.path = root / key
        self.header = read(self.path / "run.json")
        self.checks = read(self.path / "complete.json")
        self.pair = read(root / "pairs" / (key + ".json"))
        self.stress = read(root / "stress" / (key + ".json"))
        meta = self.header["model"]
        if (
            self.header["implementation"] != implementation
            or self.checks["run_sha256"] != checksum(self.path / "run.json")
            or self.pair["model"] != meta
            or self.pair["implementation"] != implementation["sha256"]
            or self.pair["dialogues"] != pairs.PIN
            or self.pair["pair_scorer"] != checksum(Path(pairs.__file__))
            or self.stress["pair_scorer"] != self.pair["pair_scorer"]
            or self.stress["stress_scorer"] != checksum(Path(stress.__file__))
            or self.stress["implementation"] != implementation["sha256"]
            or self.stress["model"] != meta
            or self.stress["inputs"] != digest(list(stress.cases()))
            or key != ("rules" if meta["size"] == "rules" else f"{meta['size']}-{meta['seed']}")
        ):
            raise ValueError("mismatched provenance")
        self.counts = defaultdict(Counter)
        self.kinds = defaultdict(Counter)
        self.reasons = defaultdict(Counter)
        self.elapsed = []
        self.scored = []
        self.peak = 0

    def block(self, index):
        filename = f"{index:04d}.json.gz"
        path = self.path / filename
        if checksum(path) != self.checks["files"][filename]:
            raise ValueError("numeric block changed")
        block = read(path)
        if block["signature"] != digest([self.header, block["order"]]):
            raise ValueError("unmatched run block")
        self.peak = max(self.peak, block["budget"]["peak_mib"])
        return block["order"], block["rows"]

    def collect(self, row):
        source, language, _, _, kinds, reason, us = row
        counts = check_row(row)
        self.elapsed.append(us)
        if counts["raw_complete"]:
            self.scored.append(us)
        for group in groups(source, language):
            self.counts[group].update(counts)
            if reason:
                self.reasons[group][reason] += 1
        for kind, data in kinds.items():
            self.kinds[kind].update(data)
        return counts

    def result(self):
        if dict(self.counts["all"]) != self.checks["totals"]:
            raise ValueError("incomplete inputs")
        for source, audit in self.checks["audit"].items():
            if (self.counts[source]["documents"], self.counts[source]["targets"]) != (
                audit["selected"],
                audit["targets"],
            ):
                raise ValueError("source totals changed")

        def timing(values):
            if not values:
                return None
            v = sorted(values)
            return {
                "n": len(v),
                "seconds": round(sum(v) / 1e6, 2),
                "median_ms": round(float(np.median(v)) / 1000, 3),
                "p95_ms": round(v[math.ceil(0.95 * len(v)) - 1] / 1000, 3),
            }

        return {
            "model": self.header["model"],
            "counts": dict(self.counts),
            "overall": rates(self.counts["all"]),
            "withheld": dict(self.reasons),
            "kinds": dict(self.kinds),
            "resource": {
                "peak_mib": self.peak,
                "all": timing(self.elapsed),
                "raw_complete": timing(self.scored),
            },
            "dialogues": self.pair["pairs"]["metrics"],
            "stress": self.stress["metrics"],
            "previous_suites": self.pair["earlier"],
        }


def compare_row(left, right):
    c = Counter()
    if any(left[k] != right[k] for k in POSITIVE):
        raise ValueError("unpaired gold")
    if not left["positive"]:
        return c
    c["positive"] = 1
    for key in ("full", "full_no_probe", "returned"):
        c[key + "_gains"] = int(right[key] > left[key])
        c[key + "_losses"] = int(right[key] < left[key])
    if left["returned"] and right["returned"]:
        c.update(
            both_returned=1,
            both_targets=left["targets"],
            left_covered=left["covered"],
            right_covered=right["covered"],
            left_full=left["full"],
            right_full=right["full"],
            left_probes=left["with_probe"],
            right_probes=right["with_probe"],
            left_extra=left["extra_characters"],
            right_extra=right["extra_characters"],
            unlabelled=left["unlabelled_characters"],
        )
    if left["raw_complete"] and right["raw_complete"]:
        c.update(
            both_raw=1,
            raw_boundaries=left["raw_boundaries"],
            left_predictions=left["raw_predictions"],
            right_predictions=right["raw_predictions"],
            left_boundary_matches=left["raw_matches"],
            right_boundary_matches=right["raw_matches"],
            raw_typed=left["raw_typed"],
            left_matches=left["raw_typed_matches"],
            right_matches=right["raw_typed_matches"],
            raw_targets=left["raw_targets"],
            left_raw_covered=left["raw_covered"],
            right_raw_covered=right["raw_covered"],
        )
    return c


def interval(clusters):
    """Stratify by corpus. Resample groups, carrying all seeds of a document together."""
    rng = np.random.default_rng(RNG)
    trials = np.zeros((SAMPLES, 3), dtype=np.int64)
    observed = np.zeros(3, dtype=np.int64)
    for name in sorted(clusters):
        values = np.asarray(list(clusters[name].values()), dtype=np.int64)
        observed += values.sum(axis=0)
        for i in range(0, SAMPLES, 32):
            take = rng.integers(0, len(values), size=(min(32, SAMPLES - i), len(values)))
            trials[i : i + len(take)] += values[take].sum(axis=1)
    if not observed[0] or not trials[:, 0].all():
        raise ValueError("no positives")
    result = {"groups": sum(len(d) for d in clusters.values())}
    for i, name in enumerate(("full", "full_no_probe"), 1):
        changes = trials[:, i] / trials[:, 0]
        result[name] = {
            "difference": round(float(observed[i] / observed[0]), 6),
            "percentile_95": [round(float(v), 6) for v in np.quantile(changes, [0.025, 0.975])],
        }
    return result


def dialogue_changes(left, right):
    outcomes = [r.pair["pairs"]["outcomes"] for r in (left, right)]
    rows = list(pairs.cases())
    if any(set(x) != {row["id"] for row in rows} for x in outcomes):
        raise ValueError("unpaired conversations")
    good = Counter()
    for row in rows:
        a, b = (o[row["id"]] for o in outcomes)
        if a != b:
            good["gains" if b else "losses"] += 1
    return good


def comparisons(root):
    impl = provenance()
    rules = Run(root, "rules", impl)
    runs = {"rules": rules}
    systems = []
    for seed in SEEDS:
        a, b = (Run(root, f"{size}-{seed}", impl) for size in ("270m", "1b"))
        systems.append((a.key, b.key))
        runs.update({a.key: a, b.key: b})
    common = [
        "train_sha256",
        "validation_sha256",
        "review_sha256",
        "validation_review_sha256",
        "batch_size",
        "threads",
        "runtime",
    ]
    for run in runs.values():
        if (
            run.checks["audit"] != rules.checks["audit"]
            or run.checks["groups"] != rules.checks["groups"]
            or run.checks["authored_texts_checked"] != rules.checks["authored_texts_checked"]
            or set(run.checks["files"]) != set(rules.checks["files"])
            or any(run.header[k] != rules.header[k] for k in ("python", "pyarrow"))
        ):
            raise ValueError("different experiment inputs")
        if run is not rules and any(
            run.header["model"][k] != runs[systems[0][0]].header["model"][k] for k in common
        ):
            raise ValueError("different training recipe")
    for size in ("270m", "1b"):
        if len({runs[f"{size}-{s}"].header["model"]["adapter_sha256"] for s in SEEDS}) != len(
            SEEDS
        ):
            raise ValueError("same adapter used twice")
    all_metrics = defaultdict(lambda: defaultdict(Counter))
    # Collapse paired replicates before drawing clusters. Never treat six
    # predictions of the same document as six observations.
    clusters = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    n_blocks = len(rules.checks["files"])
    for idx in range(n_blocks):
        blocks = [r.block(idx) for r in runs.values()]
        if len({b[0] for b in blocks}) != 1 or (idx < n_blocks - 1 and len(blocks[0][1]) != BLOCK):
            raise ValueError("different row order")
        for rows in zip(*(b[1] for b in blocks), strict=True):
            if len({tuple(r[:3]) for r in rows}) != 1:
                raise ValueError("different row metadata")
            source, language, group = rows[0][:3]
            counts = {k: run.collect(row) for (k, run), row in zip(runs.items(), rows, strict=True)}
            if not counts["rules"]["positive"]:
                if any(c["positive"] for c in counts.values()):
                    raise ValueError("mismatched positive")
                continue
            cl = clusters[source][group]
            for a, b in systems:
                c = compare_row(counts[a], counts[b])
                cl[0] += 1
                cl[1] += c["full_gains"] - c["full_losses"]
                cl[2] += c["full_no_probe_gains"] - c["full_no_probe_losses"]
                for g in ("all", source, language):
                    all_metrics[b][g].update(c)

    by_size = {}
    for size in ("270m", "1b"):
        current = [runs[f"{size}-{s}"] for s in SEEDS]
        pooled = Counter()
        dialogue = Counter()
        for run in current:
            pooled.update(run.counts["all"])
            dialogue.update(run.pair["pairs"]["metrics"]["all"])
        by_size[size] = {
            "pooled": rates(pooled),
            "three_dialogue_passes": dialogue,
            "validation_macro_f2": [r.header["model"]["validation"]["macro_f2"] for r in current],
            "validation_exact": [r.pair["earlier"]["validation"]["exact_target"] for r in current],
        }
    return {
        "implementation": impl,
        "comparison_sha256": checksum(Path(__file__)),
        "pair_scorer": checksum(Path(pairs.__file__)),
        "dialogues": pairs.PIN,
        "diagnostic_inputs": rules.stress["inputs"],
        "stress_scorer": rules.stress["stress_scorer"],
        "environment": {
            "python": rules.header["python"],
            "pyarrow": rules.header["pyarrow"],
            "numpy": np.__version__,
        },
        "sources": rules.checks["audit"],
        "authored_texts_checked": rules.checks["authored_texts_checked"],
        "seeds": list(SEEDS),
        "groups": rules.checks["groups"],
        "runs": {k: r.result() for k, r in runs.items()},
        "size": by_size,
        "paired_1b_vs_270m": {
            b: {"documents": dict(all_metrics[b]), "dialogues": dialogue_changes(runs[a], runs[b])}
            for a, b in systems
        },
        "bootstrap": {
            "samples": SAMPLES,
            "seed": RNG,
            "all": interval(clusters),
            "by_source": {name: interval({name: cl}) for name, cl in clusters.items()},
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = comparisons(args.runs)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, sort_keys=True, separators=(",", ":"), allow_nan=False)
        file.write("\n")
    print(json.dumps({"size": report["size"], "difference": report["bootstrap"]["all"]}, indent=2))
