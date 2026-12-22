"""Measure role assignment using the original text only. Never retain detector output."""

import random
import re
from collections import Counter, defaultdict

from anonymini.audit import probe_hits
from anonymini.pipeline import _trace_draft
from anonymini.schema import LANGUAGES, Reject, checked, parse
from research import bindings
from research.corpus import annotations
from research.review import render_with_replacements

from .decoding import coverage
from .field import REASONS, effective_edits
from .objects import Replay

DRAWS = 20000
SEED = 1729


def measure(row, model):
    """Raw detection and merged output use the same prediction, including a refusal."""
    text = row["text"]
    view = parse(
        {"language": row["language"], "view": "private", "turns": [{"speaker": "A", "text": text}]}
    )
    gold = annotations(row)
    target, values = render_with_replacements(row)
    # Use the same treatment of a retained possessive on both sides.
    # Full annotated noun phrases remain the raw detector target.
    protected = [s for s, _ in effective_edits(view, [gold], [values])[0]]
    ordinary = [f for f in row["focuses"] if f["kind"] == "KEEP"]

    def changes_ordinary(spans):
        return any(s.start < f["end"] and f["start"] < s.end for s in spans for f in ordinary)

    probes = [s.source(text) for s in protected]
    if probe_hits([target], probes):
        raise ValueError("ambiguous binding probe")
    stats = Counter(rows=1, marks=len(gold), keep=int(bool(ordinary)))
    detector = None
    if model is not None:
        try:
            raw = model.detect(text)
        except Reject as err:
            if str(err) not in REASONS:
                raise
            raw = Reject(str(err))
            stats["raw_refused"] = 1
            stats[f"raw_refusal/{err}"] = 1
        else:
            raw = checked(text, raw)
            expected = {(s.start, s.end): s.kind for s in gold}
            found = {(s.start, s.end): s.kind for s in raw}
            same = expected.keys() == found.keys()
            stats.update(
                raw_scored=1,
                raw_exact=int(found == expected),
                raw_boundaries=int(same),
                raw_exchanged=int(
                    same
                    and len(gold) == 2
                    and gold[0].kind != gold[1].kind
                    and list(expected.values()) == list(found.values())[::-1]
                ),
                raw_marks_right=len(expected.items() & found.items()),
                raw_reversed=int(
                    len(ordinary) == len(gold) == 1
                    and found == {(ordinary[0]["start"], ordinary[0]["end"]): gold[0].kind}
                ),
                raw_changed_keep=int(changes_ordinary(raw)),
            )
        detector = Replay({"turns": [text]}, [raw])
    try:
        draft, groups, replacements = _trace_draft(view, detector, include_replacements=True)
    except Reject as err:
        if str(err) not in REASONS:
            raise
        stats["refused"] = 1
        stats[f"refusal/{err}"] = 1
        return stats
    output = draft["turns"][0]["text"]
    if row["scope"] == "detector_only" and "[ETHNICITY_" in output:
        raise ValueError("unverified demographic label")
    edits = effective_edits(view, groups, replacements)
    covered = coverage(view, [[(s.start, s.end) for s in protected]], edits)
    exposed = bool(probe_hits([output], probes))
    changed = changes_ordinary(s for s, _ in edits[0])
    if row["scope"] == "detector_only":
        # An origin is the only permitted generalization for these reference
        # spans. An invented person, city or other label can also hide the
        # literal word. Count those errors independently from missed clues.
        allowed = target.replace("[ETHNICITY_1]", "[ORIGIN_1]")
        correct = output == allowed and not (changed or exposed or covered["incomplete"])
        # A false positive on the earlier, ordinary word may consume the
        # first ordinal. Count it as a utility error, regardless of order.
        wrong_type = any(
            s.overlaps(gold[0])
            and (not isinstance(tag, str) or not re.fullmatch(r"\[ORIGIN_[1-9][0-9]*\]", tag))
            for s, tag in edits[0]
        )
        stats.update(
            origin_generalized=int(correct),
            wrong_type_return=int(wrong_type),
            other_return=int(not correct and not wrong_type),
        )
    stats.update(
        returned=1,
        exposed=int(exposed),
        incomplete=int(covered["incomplete"] > 0),
        changed_keep=int(changed),
        exact=int(output == target and not (changed or exposed or covered["incomplete"])),
    )
    return stats


def possible(group):
    """Independent focus decisions only. Bound any lookup table for each feature set.

    Give the lookup table the true focus boundaries and the entire word
    multiset. For a given feature key, contradictory labels make it impossible
    to get every member of this quartet right. No fitted baseline is implied.
    """
    decisions = defaultdict(lambda: defaultdict(set))
    for row in group:
        tokens = list(bindings.WORDS.finditer(row["text"]))
        words = tuple(m[0] for m in tokens)
        starts = {m.start(): i for i, m in enumerate(tokens)}
        ends = {m.end(): i + 1 for i, m in enumerate(tokens)}
        for index, f in enumerate(row["focuses"]):
            lo, hi = starts[f["start"]], ends[f["end"]]
            term = words[lo:hi]
            kind = f["kind"]
            decisions["surface"][term].add(kind)
            decisions["ordinal"][index, term].add(kind)
            decisions["absolute"][lo, term].add(kind)
            for width in (2, 3):
                local = (words[max(lo - width, 0) : lo], term, words[hi : hi + width])
                decisions[f"window{width}"][local].add(kind)
                decisions[f"absolute_window{width}"][lo, local].add(kind)
    return {k: int(all(len(s) == 1 for s in table.values())) for k, table in decisions.items()}


def group_score(group, model, check):
    counts = Counter()
    for row in group:
        check()
        counts.update(measure(row, model))
    return {k: v for k, v in counts.items() if v}


def validate(counts, row, rules, *, single=False):
    """Rebuild either a fixed quartet or one variable-width dispute observation."""
    raw = {
        "raw_refused",
        "raw_scored",
        "raw_exact",
        "raw_boundaries",
        "raw_exchanged",
        "raw_marks_right",
        "raw_changed_keep",
        "raw_reversed",
    }
    keys = {
        "rows",
        "marks",
        "keep",
        "returned",
        "refused",
        "exposed",
        "incomplete",
        "changed_keep",
        "exact",
    }
    detector_only = row["scope"] == "detector_only"
    if detector_only:
        keys.update(("origin_generalized", "wrong_type_return", "other_return"))
    keys.update("refusal/" + reason for reason in REASONS)
    if not rules:
        keys.update(raw)
        keys.update("raw_refusal/" + reason for reason in REASONS)
    if (
        not isinstance(counts, dict)
        or not set(counts) <= keys
        or any(type(v) is not int or v < 1 for v in counts.values())
    ):
        raise ValueError("invalid binding counts")
    c = Counter(counts)
    if detector_only:
        if c["exact"]:
            raise ValueError("unverified demographic label")
        if (
            c["origin_generalized"] + c["wrong_type_return"] + c["other_return"] != c["returned"]
            or c["origin_generalized"] + max(c["exposed"], c["changed_keep"], c["incomplete"])
            > c["returned"]
        ):
            raise ValueError("invalid identity outcomes")
    n = 1 if single else 4
    if single:
        keep = int(any(f["kind"] == "KEEP" for f in row["focuses"]))
        marks = len(row["spans"])
    else:
        keep = 4 if "KEEP" in bindings.TYPES[row["topic"]] else 0
        marks = 8 - keep
    if single and (
        detector_only
        or c["raw_reversed"]
        and not (keep and marks == 1)
        or c["raw_exchanged"]
        and len({s["kind"] for s in row["spans"]}) < 2
        or not marks
        and (c["exposed"] or c["incomplete"] or c["raw_exact"] != c["raw_boundaries"])
    ):
        raise ValueError("invalid dispute outcomes")
    if not (
        c["rows"] == n == c["returned"] + c["refused"]
        and sum(c["refusal/" + reason] for reason in REASONS) == c["refused"]
        and c["marks"] == marks
        and c["keep"] == keep
        and max(c["exposed"], c["incomplete"], c["changed_keep"]) <= c["returned"] - c["exact"]
        and c["changed_keep"] <= keep
    ):
        raise ValueError("invalid binding outcomes")
    if not rules and not (
        c["raw_refused"] + c["raw_scored"] == n
        and all(c["raw_refusal/" + why] <= c["refusal/" + why] for why in REASONS)
        and c["raw_refused"] <= c["refused"]
        and sum(c["raw_refusal/" + reason] for reason in REASONS) == c["raw_refused"]
        and c["raw_exact"] + c["raw_exchanged"] <= c["raw_boundaries"] <= c["raw_scored"]
        and c["raw_reversed"]
        <= c["raw_changed_keep"]
        <= min(keep, c["raw_scored"] - c["raw_boundaries"])
        and c["raw_exact"] * len(row["spans"])
        <= c["raw_marks_right"]
        <= (c["raw_scored"] - c["raw_exchanged"] - c["raw_reversed"]) * len(row["spans"])
        - (c["raw_boundaries"] - c["raw_exact"] - c["raw_exchanged"])
        and (not keep or not c["raw_exchanged"])
    ):
        raise ValueError("invalid detector outcomes")
    if single:
        return c
    c.update(groups=1, group_exact=int(c["exact"] == 4), group_returned=int(c["returned"] == 4))
    if not rules:
        c["group_raw_exact"] = int(c["raw_exact"] == 4)
    return c


def summary(rows, counts, rules):
    totals = defaultdict(Counter)
    possible_counts = defaultdict(Counter)
    seen = set()
    for group in bindings.siblings(rows):
        r = group[0]
        key = r["group"]
        if key not in counts or r["split"] != "validation":
            raise ValueError("missing binding test group")
        seen.add(key)
        c = validate(counts[key], r, rules)
        ceilings = possible(group)
        if ceilings["surface"] or ceilings["ordinal"]:
            raise ValueError("unbalanced binding group")
        ceilings["cue_order"] = int(r["order"] == "same")
        # Only raw detector metrics have a common target across both scopes.
        # In particular a perfect detector can never produce the ethnicity
        # label as a rewrite. Keep end-to-end denominators separate.
        pooled = {
            k: v
            for k, v in c.items()
            if k.startswith("raw_") or k in {"rows", "groups", "marks", "keep", "group_raw_exact"}
        }
        for label in ("all", r["language"], r["order"]):
            totals[label].update(pooled)
            possible_counts[label].update(ceilings)
        if r["scope"] == "detector_only":
            for k in ("group_exact", "exact", "raw_exchanged", "group_returned"):
                c.pop(k, None)
        for label in (
            r["scope"],
            r["scope"] + "/" + r["language"],
            r["scope"] + "/" + r["order"],
            r["topic"],
            r["language"] + "/" + r["topic"],
        ):
            totals[label].update(c)
            possible_counts[label].update(ceilings)
    if set(counts) != seen or len(seen) != 144 or possible_counts["all"]["cue_order"] != 72:
        raise ValueError("incorrect binding coverage")
    return {"counts": dict(totals), "shortcut_groups": dict(possible_counts), "groups": counts}


def score(rows, model, check):
    if len(rows) != 576 or any(r["split"] != "validation" for r in rows):
        raise ValueError("invalid binding validation set")
    counts = {g[0]["group"]: group_score(g, model, check) for g in bindings.siblings(rows)}
    return summary(rows, counts, model is None)


def _intervals(clusters, measures, check, *, groups_per_family=3, strata=None):
    """Resample whole families. All measures in a scope use the same draws."""
    rng = random.Random(SEED)
    keys = sorted(clusters)
    n = len(keys)
    groups = defaultdict(list)
    if strata is not None and strata.keys() != clusters.keys():
        raise ValueError("invalid bootstrap strata")
    for i, k in enumerate(keys):
        groups[strata[k] if strata is not None else ""].append(i)
    result = {"families": n, "groups": groups_per_family * n, "rows": 12 * n}
    varying = {}
    for measure in measures:
        values = [clusters[k][measure] for k in keys]
        delta = sum(values)
        result[measure] = {"delta": delta, "interval95": [delta, delta]}
        if len(set(values)) > 1:
            varying[measure] = values
    if varying:
        samples = {name: [] for name in varying}
        for i in range(DRAWS):
            if i % 1000 == 0 and check is not None:
                check()
            draw = [j for group in groups.values() for j in rng.choices(group, k=len(group))]
            for name, values in varying.items():
                samples[name].append(sum(values[j] for j in draw))
        for name, draws in samples.items():
            draws.sort()
            result[name]["interval95"] = [draws[DRAWS // 40], draws[DRAWS - DRAWS // 40 - 1]]
    return result


def paired(rows, left, right, check=None):
    """Signed count differences. The primary endpoint uses all raw detector groups.

    Only pipeline groups test releasable rewrites. Report refusals and
    exposed rows alongside complete rewrites, on the same fixed denominator.
    """
    families = defaultdict(Counter)
    languages = defaultdict(set)
    scopes = {}
    seen = set()
    for group in bindings.siblings(rows):
        r = group[0]
        key, family, scope = r["group"], r["family"], r["scope"]
        if (
            r["split"] != "validation"
            or key not in left
            or key not in right
            or key in seen
            or scope != scopes.setdefault(family, scope)
        ):
            raise ValueError("invalid binding comparison")
        seen.add(key)
        languages[family].add(r["language"])
        difference = validate(left[key], r, False)
        difference.subtract(validate(right[key], r, False))
        families[family].update(difference)
    if (
        set(left) != seen
        or set(right) != seen
        or len(seen) != 144
        or len(families) != 48
        or any(s != set(LANGUAGES) for s in languages.values())
        or Counter(scopes.values()) != {"pipeline": 40, "detector_only": 8}
    ):
        raise ValueError("incomplete binding clusters")
    raw = (
        "group_raw_exact",
        "raw_exact",
        "raw_marks_right",
        "raw_exchanged",
        "raw_reversed",
        "raw_changed_keep",
        "raw_refused",
    )
    merged = (
        "group_exact",
        "group_returned",
        "exact",
        "refused",
        "exposed",
        "incomplete",
        "changed_keep",
    )
    identity = tuple(k for k in raw if k != "raw_exchanged") + (
        "refused",
        "exposed",
        "incomplete",
        "changed_keep",
        "origin_generalized",
        "wrong_type_return",
        "other_return",
    )
    all_runs = _intervals(families, raw, check)
    by_scope = {
        scope: _intervals(
            {k: v for k, v in families.items() if scopes[k] == scope},
            raw + merged if scope == "pipeline" else identity,
            check,
        )
        for scope in ("pipeline", "detector_only")
    }
    return {
        "families": len(families),
        "groups": len(seen),
        "draws": DRAWS,
        "seed": SEED,
        "raw_group_delta": all_runs["group_raw_exact"]["delta"],
        "interval95_groups": all_runs["group_raw_exact"]["interval95"],
        "all": all_runs,
        **by_scope,
    }
