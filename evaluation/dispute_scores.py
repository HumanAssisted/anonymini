"""Score paired, naturalistic disputes. Only counters and fictional IDs leave the scorer."""

from collections import Counter, defaultdict
from dataclasses import asdict

from anonymini.rules import deterministic
from anonymini.schema import LANGUAGES
from research import disputes

from . import binding_scores as common
from . import dispute_overlap, role_overlap


def validate_split(rows):
    if (
        len(rows) != 576
        or any(r["split"] != "validation" or r["scope"] != "pipeline" for r in rows)
        or role_overlap.records(rows) != dispute_overlap.DISPUTES["validation"]
    ):
        raise ValueError("invalid dispute validation set")


def groups(rows, observations, rules):
    """Two readings per substitution. All six pairs in a family stay together."""
    validate_split(rows)
    if not isinstance(observations, dict) or observations.keys() != {r["id"] for r in rows}:
        raise ValueError("missing dispute results")
    for a, b in disputes.siblings(rows):
        pair = Counter(groups=1)
        results = []
        for r in (a, b):
            c = common.validate(observations[r["id"]], r, rules, single=True)
            pair.update(c)
            results.append(c)
        pair.update(group_exact=int(pair["exact"] == 2), group_returned=int(pair["returned"] == 2))
        if not rules:
            pair["group_raw_exact"] = int(pair["raw_exact"] == 2)
        yield a, b, pair, results


def seed_status(row):
    """Recompute rule coverage from the source, including false hits on ordinary rows."""
    seeds = [asdict(s) for s in deterministic(row["text"], row["language"])]
    if any(s not in row["spans"] for s in seeds):
        raise ValueError("unexpected rule conflict")
    if not row["spans"]:
        return "ordinary"
    return "none" if not seeds else "all" if seeds == row["spans"] else "partial"


def summary(rows, observations, rules):
    totals = defaultdict(Counter)
    for a, b, pair, results in groups(rows, observations, rules):
        for key in ("all", a["topic"], a["language"], a["language"] + "/" + a["topic"]):
            totals[key].update(pair)
        for r, c in zip((a, b), results, strict=True):
            totals["private" if r["spans"] else "ordinary"].update(c)
            totals["variant/" + str(r["variant"])].update(c)
            # A rule-only success can hide a weak model. Compute the
            # strata independently of the detector and its predictions.
            status = seed_status(r)
            if status != "ordinary":
                totals["seed/" + status].update(c)
    if (totals["all"]["groups"], totals["ordinary"]["rows"], totals["private"]["rows"]) != (
        288,
        120,
        456,
    ):
        raise ValueError("incomplete dispute coverage")
    return {"counts": dict(totals), "observations": observations}


def score(rows, model, check):
    validate_split(rows)
    observations = {}
    for r in rows:
        check()
        stats = common.measure(r, model)
        observations[r["id"]] = {k: v for k, v in stats.items() if v}
    return summary(rows, observations, model is None)


def paired(rows, left, right, check=None):
    """Report count differences. The number of unseeded rows may vary across draws."""
    validate_split(rows)
    coverage = {r["id"]: seed_status(r) for r in rows}
    outcomes = ("raw_exact", "exact", "refused", "changed_keep", "raw_changed_keep")
    unseeded = (*outcomes, "incomplete", "exposed")
    by_language = (*unseeded, "group_exact", "group_raw_exact", "group_returned")

    def collect(observations):
        totals = defaultdict(Counter)
        for a, b, pair, results in groups(rows, observations, False):
            family = totals[a["family"]]
            family.update(pair)
            lang = a["language"]
            family["pairs/" + lang] += 1
            for label in by_language:
                family[lang + "/" + label] += pair[label]
            for r, c in zip((a, b), results, strict=True):
                kind = "private" if r["spans"] else "ordinary"
                for label in outcomes:
                    family[kind + "/" + label] += c[label]
                if coverage[r["id"]] == "none":
                    for label in unseeded:
                        family["seed/none/" + label] += c[label]
        return totals

    clusters = collect(left)
    previous = collect(right)
    if len(clusters) != 48 or clusters.keys() != previous.keys():
        raise ValueError("incomplete dispute families")
    for family, c in clusters.items():
        if any(c["pairs/" + lang] != 2 for lang in LANGUAGES):
            raise ValueError("incomplete dispute family")
        c.subtract(previous[family])
    measures = (
        "group_exact",
        "group_returned",
        "group_raw_exact",
        "raw_exact",
        "raw_changed_keep",
        "raw_marks_right",
        "raw_reversed",
        "raw_exchanged",
        "raw_refused",
        "exact",
        "refused",
        "incomplete",
        "exposed",
        "changed_keep",
        *(kind + "/" + key for kind in ("private", "ordinary") for key in outcomes),
        *("seed/none/" + key for key in unseeded),
        *(lang + "/" + key for lang in sorted(LANGUAGES) for key in by_language),
    )
    # Keep all translations and substitutions together. The correction
    # topic includes both mixed and fully private pairs. Resample those
    # separately to preserve 120 ordinary rows, 456 private rows and
    # the total number of pairs in each topic on every draw.
    ordinary = Counter(r["family"] for r in rows if not r["spans"])
    strata = {r["family"]: (r["topic"], ordinary[r["family"]]) for r in rows}
    return {
        "draws": common.DRAWS,
        "seed": common.SEED,
        "resampling": "family_by_topic_and_ordinary_count",
        "private_rows": len(rows) - sum(ordinary.values()),
        "ordinary_rows": sum(ordinary.values()),
        "seed_none_rows": sum(v == "none" for v in coverage.values()),
        "families_in_smallest_stratum": min(Counter(strata.values()).values()),
        "language_rows": dict(sorted(Counter(r["language"] for r in rows).items())),
        **common._intervals(clusters, measures, check, groups_per_family=6, strata=strata),
    }
