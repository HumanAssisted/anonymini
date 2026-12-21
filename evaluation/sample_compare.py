"""Compare the same stratified serial sample across six or eight systems. Export counts only."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from anonymini.model import checksum
from anonymini.schema import LANGUAGES
from research.corpus import digest
from research.scale import SEEDS

from . import compare, stratified
from .diagnostics import vacant, write_new
from .experiment import provenance, read
from .hardware import python_version
from .sources import SOURCES, documents

SYSTEMS = ("rules", "270m-original", "1b-original", "270m-expanded", "1b-expanded", "e2b-expanded")
CHALLENGERS = ("mbert-expanded", "qwen2b-expanded")
CHALLENGER_PAIRS = (
    *(
        (base, model)
        for model in CHALLENGERS
        for base in ("rules", "270m-expanded", "1b-expanded", "e2b-expanded")
    ),
    CHALLENGERS,
)
PAIRS = (
    *(("rules", key) for key in SYSTEMS[1:]),
    ("270m-original", "270m-expanded"),
    ("1b-original", "1b-expanded"),
    ("270m-original", "1b-original"),
    ("270m-expanded", "1b-expanded"),
    ("270m-expanded", "e2b-expanded"),
    ("1b-expanded", "e2b-expanded"),
)
METRICS = ("full", "full_no_probe", "incomplete", "with_probe", "negative_untouched")
PAIRED = set(
    "positive negative negative_returned_gains negative_returned_losses "
    "negative_untouched_gains negative_untouched_losses both_negative_returned "
    "negative_gains negative_losses "
    "new_incomplete resolved_incomplete abstain_to_incomplete incomplete_to_abstain "
    "new_probe_return resolved_probe_return abstain_to_probe_return probe_return_to_abstain "
    "full_gains full_losses full_no_probe_gains full_no_probe_losses returned_gains "
    "returned_losses both_returned full_gains_on_both full_losses_on_both both_targets "
    "left_covered right_covered left_full right_full left_probes right_probes".split()
)


def unpack(row, doc, passed):
    if (
        not isinstance(row, list)
        or len(row) != len(stratified.ROW)
        or any(type(n) is not int or n < 0 for n in row)
    ):
        raise ValueError("invalid sample row")
    c = Counter(dict(zip(stratified.ROW, row, strict=True)))
    c.update(
        documents=1,
        positive_returned=c["positive"] * c["returned"],
        returned_targets=c["targets"] * c["returned"],
        full_no_probe=int(c["full"] and not c["with_probe"]),
    )
    if (
        c["positive"] != int(bool(doc.marks))
        or c["targets"] != len(doc.marks)
        or c["risk_label"] != int(doc.risk_label)
        or c["screen_passed"] != int(passed)
        or c["returned"] > c["screen_passed"]
        or c["covered"] > c["returned_targets"]
        or c["full"] != int(c["positive"] and c["covered"] == c["targets"])
        or c["with_probe"] > c["positive_returned"]
        or c["negative_untouched"] > c["returned"] - c["positive_returned"]
    ):
        raise ValueError("inconsistent sample row")
    c["incomplete"] = c["positive_returned"] - c["full"]
    return c


def checked_rows(part, docs, screening, mode="sample", *, persisted=False):
    stratified.check_part(part, mode, len(docs), persisted=persisted)
    rows = []
    targets, returned = Counter(), Counter()
    totals = defaultdict(Counter)
    for doc, passed, row in zip(docs, screening, part["rows"], strict=True):
        c = unpack(row, doc, passed)
        rows.append(c)
        for mark in doc.marks:
            targets[mark.kind] += 1
            returned[mark.kind] += c["returned"]
        for key in stratified.reporting_groups(doc, c):
            totals[key].update(c)
    if set(totals) != set(part["scores"]) or set(targets) != set(part["by_kind"]):
        raise ValueError("unrecognized group")
    for name, counts in part["by_kind"].items():
        if counts.get("targets") != targets[name] or counts.get("returned", 0) != returned[name]:
            raise ValueError("inconsistent entity totals")
    for key, counts in part["scores"].items():
        values = compare.checked_counts(counts, compare.FIELDS | {"eligible_paragraphs"})
        if any(values[k] != n for k, n in totals[key].items() if k != "incomplete"):
            raise ValueError("inconsistent sample totals")
    return rows


def load_run(root, name, docs, screening, common):
    mode = "paired" if name == "e2b-expanded" else "sample"
    path = root / f"{name}-{mode}"
    if path.is_symlink():
        raise ValueError("invalid run directory")
    header = read(path / "run.json")
    if not isinstance(header, dict) or not isinstance(header.get("provenance"), dict):
        raise ValueError("invalid sample run")
    env = header["provenance"]
    compare.check_header(env, sample=mode == "sample")
    model = env["model"]
    size = name.split("-")[0]
    signature = digest([common["implementation"], env, common["audit"], common["data"]])
    expected = {
        **common,
        "provenance": env,
        "model": size,
        "adapter": model.get("adapter_sha256"),
        "signature": signature,
        "scope": mode,
        "paired_digest": None,
    }
    if (
        digest(header) != digest(expected)
        or env["implementation"] != provenance()
        or model["size"] != size
        or ("supplement" in model) != name.endswith("-expanded")
        or (size != "rules" and (model["seed"] != SEEDS[0] or model["limits"] != env["limits"]))
    ):
        raise ValueError("wrong sample or model")
    rows = []
    parts = []
    for i in range(0, len(docs), stratified.BLOCK):
        block = read(path / f"{i // stratified.BLOCK:04d}.json")
        section = slice(i, i + stratified.BLOCK)
        key = digest([header, i, stratified.order_digest(docs[section])])
        if not isinstance(block, dict) or set(block) != {"digest", "result"}:
            raise ValueError("invalid sample record")
        result = block["result"]
        if block["digest"] != digest([key, result]):
            raise ValueError("damaged sample block")
        rows.extend(checked_rows(result, docs[section], screening[section], mode, persisted=True))
        parts.append(result)
    summary = stratified.summarize(parts, mode, size == "rules")
    report = {
        "run": header,
        "mode": mode,
        "signature": signature,
        "result": summary,
        "digest": digest([mode, signature, summary]),
    }
    if digest(read(path / "complete.json")) != digest(report):
        raise ValueError("inconsistent sample summary")
    # Only whitelisted names and numeric fields from the local results are released.
    scores = {
        k: summary[k] for k in ("scores", "by_kind", "refusals", "refusals_by_language", "parity")
    }
    scores["mode"] = mode
    return env, rows, scores


def check_models(headers):
    adapters = set()
    fits = {}
    for name, env in headers.items():
        if any(env[k] != headers["rules"][k] for k in ("python", "pyarrow", "limits", "hardware")):
            raise ValueError("mixed evaluation environments")
        if name == "rules":
            continue
        model = env["model"]
        if model["adapter_sha256"] in adapters:
            raise ValueError("repeated adapter")
        adapters.add(model["adapter_sha256"])
        edition = name.split("-")[1]
        training = (model["train_sha256"], model.get("supplement"))
        if fits.setdefault(edition, training) != training:
            raise ValueError("different training data")
        # The later challenger fits reserved more disk. Keep every
        # execution limit and every other training setting identical.
        reference = headers["270m-original"]["model"]
        baseline_limits = reference["fit_limits"]
        limits = model["fit_limits"]
        if name in CHALLENGERS:
            if not isinstance(limits, dict) or not isinstance(baseline_limits, dict):
                raise ValueError("invalid challenger limits")
            limits = {**limits, "reserve_override_gib": baseline_limits.get("reserve_override_gib")}
        if limits != baseline_limits or any(
            model[k] != reference[k]
            for k in (
                "validation_sha256",
                "review_sha256",
                "validation_review_sha256",
                "runtime",
                "batch_size",
                "threads",
                "recipe",
                "rank",
            )
        ):
            raise ValueError("mixed fit settings")
    if fits["original"][0] == fits["expanded"][0]:
        raise ValueError("repeated training data")


def compare_rows(docs, left, right):
    """Keep translations, paired interventions and rows from one template together."""
    groups = defaultdict(lambda: defaultdict(Counter))
    slices = {"all", "screen_passed", "unflagged_after_screen", *LANGUAGES, *SOURCES}
    langs = defaultdict(set)
    changes = defaultdict(Counter)
    for doc, before, after in zip(docs, left, right, strict=True):
        delta = compare.compare_row(before, after)
        index = doc.source, doc.group
        langs[index].add(doc.language)
        for key in stratified.reporting_groups(doc, before):
            changes[key].update({k: v for k, v in delta.items() if k in PAIRED})
            if key in slices:
                groups[key][index].update(
                    positive=before["positive"], negative=1 - before["positive"]
                )
                groups[key][index].update({k: after[k] - before[k] for k in METRICS})
    overall = intervals(groups.pop("all"), langs)
    return {
        "transitions": dict(changes),
        **overall,
        "slices": {key: intervals(values, langs) for key, values in groups.items()},
    }


def intervals(groups, langs):
    """Resample the original strata, including zeros for a group with no slice members."""
    strata = defaultdict(list)
    for index in sorted(langs):
        v = groups.get(index, Counter())
        strata[index[0], tuple(sorted(langs[index]))].append(
            [v["positive"], v["negative"], *(v[k] for k in METRICS)]
        )
    rng = np.random.default_rng(compare.RNG)
    observed = np.zeros(2 + len(METRICS), dtype=np.int64)
    draws = np.zeros((compare.SAMPLES, len(observed)), dtype=np.int64)
    for name in sorted(strata):
        values = np.asarray(strata[name], dtype=np.int64)
        observed += values.sum(axis=0)
        for i in range(0, len(draws), 32):
            block = draws[i : i + 32]
            indices = rng.integers(0, len(values), size=(len(block), len(values)))
            block += values[indices].sum(axis=1)

    def points(x):
        return round(100 * float(x), 4)

    effects = {}
    for i, key in enumerate(METRICS, 2):
        divisor = 1 if key == "negative_untouched" else 0
        interval = None
        if draws[:, divisor].all():
            bounds = np.quantile(draws[:, i] / draws[:, divisor], [0.025, 0.975])
            interval = list(map(points, bounds))
        effects[key] = {
            "change_pp": points(observed[i] / observed[divisor]) if observed[divisor] else None,
            "ci95_pp": interval,
        }
    support = {}
    for key in ("positive", "negative"):
        sizes = [v[key] for v in groups.values() if v[key]]
        support[key] = {
            "groups": len(sizes),
            "max_group_share": round(max(sizes) / sum(sizes), 6) if sizes else None,
            "few_or_dominant_groups": len(sizes) < 20 or max(sizes) * 4 > sum(sizes),
        }
    singleton = sum(len(values) == 1 and any(values[0][:2]) for values in strata.values())
    return {"effects": effects, "support": support, "singleton_strata": singleton}


def report(root, docs, audit, *, challengers=False):
    python_version()
    compare.check_selection(audit)
    design = []
    docs = stratified.sample(docs, design)
    if len(docs) != stratified.SHAPES["sample"][0]:
        raise ValueError("unexpected sample size")
    common = {
        "audit": audit,
        "implementation": stratified.implementation(),
        "sample_design": design,
        "data": stratified.order_digest(docs),
        "count": len(docs),
    }
    screening = list(map(bool, stratified.inputs(docs)))
    headers, rows, summaries = {}, {}, {}
    systems = SYSTEMS + CHALLENGERS if challengers else SYSTEMS
    pairs = PAIRS + CHALLENGER_PAIRS if challengers else PAIRS
    for name in systems:
        env, rows[name], summaries[name] = load_run(root, name, docs, screening, common)
        headers[name] = env
        if name != "rules":
            model = env["model"]
            summaries[name].update(
                {
                    k: model[k]
                    for k in (
                        "adapter_sha256",
                        "train_sha256",
                        "validation_sha256",
                        "seed",
                        "epoch",
                    )
                }
            )
            summaries[name]["supplement"] = "supplement" in model
            if challengers:
                summaries[name]["fit_reserve_gib"] = model["fit_limits"]["reserve_override_gib"]
    check_models(headers)
    return {
        "population": "unweighted_sample",
        "comparison": "Compare identical serial samples only. Non-English groups are oversampled. Full-corpus runs must be compared separately.",
        "sample_compare_sha256": checksum(Path(__file__)),
        "design": design,
        "documents": len(docs),
        "groups": sum(d["selected_groups"] for d in design),
        "implementation": common["implementation"],
        "sample_sha256": common["data"],
        "bootstrap": {
            "seed": compare.RNG,
            "draws": compare.SAMPLES,
            "unit": "source group",
            "strata": "source and set of group languages",
            "note": "Paired, conditional on one fitted seed. Unweighted. Percentile intervals, no multiplicity correction. Only negative_untouched uses negative documents as the denominator.",
        },
        "systems": summaries,
        "paired": {f"{b}_minus_{a}": compare_rows(docs, rows[a], rows[b]) for a, b in pairs},
    }


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--challengers",
        action="store_true",
        help="Also require and compare both multilingual BERT and Qwen3.5-2B serial samples",
    )
    args = parser.parse_args()
    python_version()
    vacant(args.output)
    audit = {}
    selected = list(documents(args.data, audit))
    result = report(args.runs, selected, audit, challengers=args.challengers)
    write_new(args.output, result)
    print(json.dumps({k: v["scores"]["all"]["counts"] for k, v in result["systems"].items()}))


if __name__ == "__main__":
    main()
