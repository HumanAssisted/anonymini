"""Measure role assignment using the original text only. Never retain detector output."""

import random
from collections import Counter, defaultdict

from anonymini.audit import probe_hits
from anonymini.pipeline import _trace_draft
from anonymini.schema import Reject, checked, parse
from research import bindings
from research.corpus import annotations
from research.review import render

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
    target = render(row)
    ordinary = next((f for f in row["focuses"] if f["kind"] == "KEEP"), None)
    probes = [s.source(text) for s in gold]
    if probe_hits([target], probes):
        raise ValueError("ambiguous binding probe")
    stats = Counter(rows=1, marks=len(gold), keep=int(ordinary is not None))
    detector = None
    if model is not None:
        try:
            raw = model.detect(text)
        except Reject as err:
            if str(err) not in REASONS:
                raise
            raw = Reject(str(err))
            stats["raw_refused"] = 1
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
                    and list(expected.values()) == list(found.values())[::-1]
                ),
                raw_marks_right=len(expected.items() & found.items()),
                raw_changed_keep=int(
                    any(
                        ordinary and s.start < ordinary["end"] and ordinary["start"] < s.end
                        for s in raw
                    )
                ),
            )
        detector = Replay({"turns": [text]}, [raw])
    try:
        draft, groups, replacements = _trace_draft(view, detector, include_replacements=True)
    except Reject as err:
        if str(err) not in REASONS:
            raise
        stats["refused"] = 1
        return stats
    output = draft["turns"][0]["text"]
    edits = effective_edits(view, groups, replacements)
    covered = coverage(view, [[(s.start, s.end) for s in gold]], edits)
    exposed = bool(probe_hits([output], probes))
    changed = any(
        ordinary and s.start < ordinary["end"] and ordinary["start"] < s.end for s, _ in edits[0]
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


def validate(counts, row, rules):
    raw = {
        "raw_refused",
        "raw_scored",
        "raw_exact",
        "raw_boundaries",
        "raw_exchanged",
        "raw_marks_right",
        "raw_changed_keep",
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
    if not rules:
        keys.update(raw)
    if (
        not isinstance(counts, dict)
        or not set(counts) <= keys
        or any(type(v) is not int or v < 1 for v in counts.values())
    ):
        raise ValueError("invalid binding counts")
    c = Counter(counts)
    keep = 4 if "KEEP" in bindings.TYPES[row["topic"]] else 0
    marks = 8 - keep
    if not (
        c["rows"] == 4 == c["returned"] + c["refused"]
        and c["marks"] == marks
        and c["keep"] == keep
        and max(c["exposed"], c["incomplete"], c["changed_keep"]) <= c["returned"] - c["exact"]
        and c["changed_keep"] <= keep
    ):
        raise ValueError("invalid binding outcomes")
    if not rules and not (
        c["raw_refused"] + c["raw_scored"] == 4
        and c["raw_exact"] + c["raw_exchanged"] <= c["raw_boundaries"] <= c["raw_scored"]
        and c["raw_changed_keep"] <= min(keep, c["raw_scored"] - c["raw_boundaries"])
        and c["raw_exact"] * len(row["spans"])
        <= c["raw_marks_right"]
        <= (c["raw_scored"] - c["raw_exchanged"]) * len(row["spans"])
        and (not keep or not c["raw_exchanged"])
    ):
        raise ValueError("invalid detector outcomes")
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
        for label in (
            "all",
            r["scope"],
            r["language"],
            r["topic"],
            r["order"],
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


def paired(rows, left, right):
    """Delta in detector groups passed. Bootstrap families with all translations together."""
    families = defaultdict(list)
    for group in bindings.siblings(rows):
        r = group[0]
        key = r["group"]
        if r["split"] != "validation":
            raise ValueError("binding split")
        passed = int(left[key].get("raw_exact") == 4) - int(right[key].get("raw_exact") == 4)
        families[r["family"]].append(passed)
    if len(families) != 48 or any(len(v) != 3 for v in families.values()):
        raise ValueError("incomplete binding clusters")
    diffs = [sum(families[k]) for k in sorted(families)]
    rng = random.Random(SEED)
    samples = sorted(sum(rng.choices(diffs, k=len(diffs))) for _ in range(DRAWS))
    return {
        "families": len(diffs),
        "groups": 144,
        "draws": DRAWS,
        "seed": SEED,
        "raw_group_delta": sum(diffs),
        "interval95_groups": [samples[DRAWS // 40], samples[DRAWS - DRAWS // 40 - 1]],
    }
