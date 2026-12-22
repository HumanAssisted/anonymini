"""Exploratory role comparisons with the *same* archived reference answers.

This command never changes the registered comparison or issues a second verdict.
It requires the pinned aggregate of the original experiment and regrades both
the original reference and every new local output. No model calls or uploads.
"""

import argparse
from pathlib import Path

from anonymini.__main__ import _Once
from anonymini.schema import strict_json
from research import role_training, roles
from research.infer import MODELS

from . import fresh, fresh_stats, frontier
from .diagnostics import vacant, write_new
from .fresh_stats import aggregate, checked, paired, require
from .privacy_compare import read_payload


def read(path):
    return read_payload(path, 2**22)


def pinned(path, expected):
    payload = read(path)
    require(frontier.sha(payload) == expected)
    data = strict_json(payload)
    require(isinstance(data, dict))
    return data


def analysis(paths, development, comparison, answers):
    require(isinstance(comparison, dict) and isinstance(development, dict))
    require(isinstance(comparison.get("binding"), dict))
    inputs = fresh.fingerprint()
    require(
        comparison["primary"] == fresh.PRIMARY
        and comparison["seed"] == development["seed"] == fresh_stats.SEED
        and comparison["draws"] == fresh_stats.DRAWS
        and comparison["clusters"] == fresh.TOPICS
        and comparison["analysis_sha256"] == frontier.sha(Path(fresh_stats.__file__).read_bytes())
        and comparison["verdict"] in ("criterion_met", "criterion_not_met")
        and development["scope"] == "development-only"
        and development["suite"] == "roles"
        and development["role_edition"] == roles.lineage()
        and all(comparison["binding"][k] == inputs[k] for k in ("protocol", "prompt", "data"))
    )
    originals = comparison["systems"]
    record = originals["neon"]
    require(record["meta"] == {"model": frontier.MODEL, "reference_sha256": frontier.sha(answers)})
    rows = fresh.cases()
    response = frontier.reference_answers(rows, answers)
    reference = {c.id: frontier.grade(c, *response[c.id]) for c in rows}
    require(aggregate(rows, reference) == record["counts"])
    observations = {}
    systems = {}
    margins = {}
    for path in paths:
        raw = read(path)
        run = strict_json(raw)
        require(isinstance(run, dict) and isinstance(run.get("system"), str))
        key = run["system"]
        size, slash, arm = key.partition("/")
        require(size in MODELS and key not in observations)
        if slash:
            require(arm in role_training.ARMS)
        require(
            originals[size]["meta"]["adapter_sha256"] == development["runs"][size]["adapter_sha256"]
        )
        scores = checked(run, rows, inputs, development["runs"])
        observations[key] = scores
        systems[key] = {
            "sha256": frontier.sha(raw),
            "meta": run["meta"],
            "counts": aggregate(rows, scores),
        }
    children = [k for k in observations if "/" in k]
    require(children and all(k.split("/")[0] in observations for k in children))
    for key, scores in observations.items():
        if "/" in key:
            parent = key.split("/")[0]
            margins[key + " vs " + parent] = paired(rows, scores, observations[parent])
        margins[key + " vs neon"] = paired(rows, scores, reference)
    require(inputs == fresh.fingerprint())
    return {
        "scope": "exploratory-role-replay",
        "archived_binding": comparison["binding"],
        "binding": inputs,
        "analysis_sha256": frontier.sha(Path(__file__).read_bytes()),
        "reference_sha256": frontier.sha(answers),
        "seed": fresh_stats.SEED,
        "draws": fresh_stats.DRAWS,
        "clusters": fresh.TOPICS,
        "reference_counts": aggregate(rows, reference),
        "systems": systems,
        "paired": margins,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for option in ("development", "comparison"):
        parser.add_argument("--" + option, required=True, type=Path, action=_Once)
        parser.add_argument("--" + option + "-sha256", required=True, action=_Once)
    parser.add_argument("--reference", required=True, type=Path, action=_Once)
    parser.add_argument("--run", required=True, type=Path, action="append")
    parser.add_argument("--output", required=True, type=Path, action=_Once)
    args = parser.parse_args()
    vacant(args.output)
    result = analysis(
        args.run,
        pinned(args.development, args.development_sha256),
        pinned(args.comparison, args.comparison_sha256),
        read(args.reference),
    )
    result.update(
        development_sha256=args.development_sha256, comparison_sha256=args.comparison_sha256
    )
    write_new(args.output, result)


if __name__ == "__main__":
    main()
