"""Exploratory role comparisons with the *same* archived reference answers.

This command never changes the registered comparison or issues a second verdict.
It requires the pinned aggregate of the original experiment and regrades both
the original reference and every new local output. No model calls or uploads.
"""

import argparse
from pathlib import Path

from anonymini.__main__ import _Once
from anonymini.schema import strict_json
from research import binding_training, bindings, disputes, roles
from research.corpus import digest
from research.infer import CONTINUATIONS, MODELS

from . import fresh, fresh_stats, frontier
from .diagnostics import vacant, write_new
from .fresh_stats import aggregate, checked, paired, require
from .privacy_compare import arms, pin, read_payload, section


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
    archived = section(comparison, "binding")
    inputs = fresh.fingerprint()
    require(archived.keys() == inputs.keys())
    for value in archived.values():
        pin(value)
    suite = development.get("suite")
    require(suite in ("roles", "bindings", "disputes"))
    if suite in ("bindings", "disputes"):
        require(development.get("binding_edition") == bindings.lineage())
    if suite == "disputes":
        require(development.get("dispute_edition") == disputes.lineage())
    current = section(development, "runs")
    require(
        comparison.get("primary") == fresh.PRIMARY
        and comparison.get("seed") == development.get("seed") == fresh_stats.SEED
        and comparison.get("draws") == fresh_stats.DRAWS
        and comparison.get("clusters") == fresh.TOPICS
        and comparison.get("analysis_sha256")
        == frontier.sha(Path(fresh_stats.__file__).read_bytes())
        and comparison.get("verdict") in ("criterion_met", "criterion_not_met")
        and development.get("scope") == "development-only"
        and development.get("role_edition") == roles.lineage()
        and all(archived[k] == inputs[k] for k in ("protocol", "prompt", "data"))
    )
    originals = section(comparison, "systems")
    record = section(originals, "neon")
    require(
        record.get("meta") == {"model": frontier.MODEL, "reference_sha256": frontier.sha(answers)}
    )
    rows = fresh.cases()
    response = frontier.reference_answers(rows, answers)
    reference = {c.id: frontier.grade(c, *response[c.id]) for c in rows}
    require(
        isinstance(record.get("counts"), dict)
        and digest(aggregate(rows, reference)) == digest(record["counts"])
    )
    observations = {}
    systems = {}
    margins = {}
    for path in paths:
        raw = read(path)
        run = strict_json(raw)
        require(isinstance(run, dict) and isinstance(run.get("system"), str))
        key = run["system"]
        size, slash, arm = key.partition("/")
        require(size in (CONTINUATIONS if slash else MODELS) and key not in observations)
        if slash:
            require(arm in arms(suite))
        expected = section(current, key)
        parent = pin(section(originals, size, "meta").get("adapter_sha256"))
        require(parent == section(current, size).get("adapter_sha256"))
        pin(expected.get("adapter_sha256"))
        if slash:
            pin(expected.get("plan_sha256"))
            require(expected.get("parent") == parent)
        require(expected.get("implementation") == inputs["learned"])
        require(
            all(isinstance(expected.get(k), str) and expected[k] for k in ("base", "base_revision"))
        )
        section(run, "meta")
        section(run, "cases")
        scores = checked(run, rows, inputs, current)
        observations[key] = scores
        systems[key] = {
            "sha256": frontier.sha(raw),
            "meta": run["meta"],
            "counts": aggregate(rows, scores),
        }
    children = [k for k in observations if "/" in k]
    require(children and all(k.split("/")[0] in observations for k in children))
    controls = {}
    for key in children:
        parent, arm = key.split("/")
        required = [parent]
        if arm in binding_training.ALL_ARMS:
            required.append(parent + "/roles_token")
            if arm != "bindings_token":
                required.append(parent + "/bindings_token")
        require(all(k in observations for k in required))
        controls[key] = required
    for key, scores in observations.items():
        for control in controls.get(key, ()):
            margins[key + " vs " + control] = paired(rows, scores, observations[control])
        margins[key + " vs neon"] = paired(rows, scores, reference)
    require(inputs == fresh.fingerprint())
    return {
        "scope": "exploratory-role-replay",
        "suite": suite,
        "archived_binding": dict(archived),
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
