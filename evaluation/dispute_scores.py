"""Score paired, naturalistic disputes. Only counters and fictional IDs leave the scorer."""

from collections import Counter, defaultdict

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


def summary(rows, observations, rules):
    totals = defaultdict(Counter)
    for a, b, pair, results in groups(rows, observations, rules):
        for key in ("all", a["topic"], a["language"], a["language"] + "/" + a["topic"]):
            totals[key].update(pair)
        for r, c in zip((a, b), results, strict=True):
            totals["private" if r["spans"] else "ordinary"].update(c)
            totals["variant/" + str(r["variant"])].update(c)
    if (totals["all"]["groups"], totals["ordinary"]["rows"], totals["private"]["rows"]) != (
        288,
        108,
        468,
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
    """Compare exact pairs, probes, refusals and ordinary information on fixed denominators."""

    def collect(observations):
        totals = defaultdict(Counter)
        for a, b, pair, results in groups(rows, observations, False):
            family = totals[a["family"]]
            family.update(pair)
            family["pairs/" + a["language"]] += 1
            for r, c in zip((a, b), results, strict=True):
                kind = "private" if r["spans"] else "ordinary"
                for label in ("raw_exact", "exact", "refused"):
                    family[kind + "/" + label] += c[label]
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
        "raw_refused",
        "exact",
        "refused",
        "incomplete",
        "exposed",
        "changed_keep",
        "private/exact",
        "private/raw_exact",
        "private/refused",
        "ordinary/exact",
        "ordinary/raw_exact",
        "ordinary/refused",
    )
    return common._intervals(clusters, measures, check, groups_per_family=6)
