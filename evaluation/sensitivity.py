"""Post-hoc sensitivity analysis of the sealed first comparison, without a rerun.

Every original output and score must match the first-pass evidence. Responses
stay local. Analyses after seeing errors cannot establish a new benchmark win.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from anonymini.schema import strict_json

from . import frontier as f
from . import frontier_stats as stats

REPORT = "44e151858dd3df90070f564924082fa62fa155d4f9183c3e94811d7572d428b3"
RUNS = {
    "1b-expanded": "91c6a65bbeecd9d3c9d12620357aeeb704f11e63e850f15fc56d7ab66a12ccec",
    "1b-original": "22cd209fe72e4a89bc8c09e4acfd250ef0d4e471c1c0144f89ba3df04bc626a3",
    "270m-expanded": "a977b57729394d6d8b2138a2fc62b575698d634355d9c7deaf03c9df628aab54",
    "270m-original": "640c8292a915f3b32733a6eb4d39deb84dbe3313fa62a6f43eb995eaea4e6126",
    "e2b-expanded": "09d69d5a51e863dedea1e48fe1297c6d24249dfd94acd4c66dce81088f1eefc1",
    "mask": "cf2acd8bf58049ad222fc1e543811569ae78c347fb3e96c17ac0e3e588dc9063",
    "neon": "d9cceb7f9e8aae910bbf29a9f7adae952cb22698a975029bd8f37491d767a3b6",
    "rules": "67bfc619d24385dd765f7daf03da0f34e5d51499e5a006e9223f273c6fed0fe7",
}
AGE = re.compile(r"(\[(?:ADULT|AGE_(?:18-29|30-49|50-69|70\+))\]) +años\b")
BAND = re.compile(r"-?(?:MONEY|PERCENT)_[A-Z_]+")
FAMILIES = {
    "VIOLIN_CASE": r"\b(?:viol[ií]n|fiolfodral\w*)\b",
    "GUITAR_CASE": r"\b(?:guitar|guitarra|gitarrfodral\w*)\b",
}


def normalize(case, turns, allow_variants):
    """Use only the text and language for case subtypes. Keep ordinary prose."""
    source = " ".join(case.turns)
    families = {
        kind for kind, expression in FAMILIES.items() if re.search(expression, source, re.I)
    }

    def label(m):
        normalized = re.sub(r"(?:\s*:\s*|[ _]+)", "_", m[2].strip().upper())
        t = f.TYPED.fullmatch(normalized)
        if not t:
            return m[0]
        category, n = t.groups()
        if category in ("PHONE", "MOBILE_PHONE"):
            # The task uses CONTACT for numbers and PHONE for physical objects.
            category = "HANDSET"
        elif allow_variants and category in families and len(families) == 1:
            category = "INSTRUMENT_CASE"
        elif allow_variants and category == "MUSICAL_INSTRUMENT" and "GUITAR_CASE" in families:
            category = "GUITAR"
        else:
            return m[0]
        return f"{m[1]}[{category}{'_' + n if n else ''}]"

    result = []
    for text in turns:
        s = f.TAG.sub(label, text)
        if allow_variants and case.lang == "es":
            s = AGE.sub(r"\1", s)
        if (
            allow_variants
            and case.lang == "sv"
            and any(p.startswith("en stadsdel") for p in case.places)
        ):
            s = re.sub(r"\bpå (?=en stadsdel\b)", "i ", s)
        result.append(s)
    return result


def labels(turns, places):
    return [item for turn in turns for item in f.split(turn, places)[1]]


def numbering(target, guesses):
    """Preserve explicit identities and reject splitting one repeated offer.

    The frozen scorer already checks whether numbered edges agree. Require
    actual ordinals too, contiguous per category, allowing local relabeling.
    """
    if len(target) != len(guesses):
        return False
    identities = defaultdict(set)
    bands = defaultdict(set)
    for (kind, identity), (guess, n) in zip(target, guesses, strict=True):
        if identity is not None and n is None:
            return False
        if n is not None:
            identities[guess].add(int(n))
        if identity is None and BAND.fullmatch(kind):
            bands[kind].add(n)
    return all(values == set(range(1, len(values) + 1)) for values in identities.values()) and all(
        len(values) == 1 for values in bands.values()
    )


def analyze(case, turns, bad, *, allow_variants):
    """All privacy decisions use the untouched original, even for accepted variants."""
    invalid = bad or any("\x00" in t for t in turns or ())
    raw = f.grade(case, turns, invalid)
    ok = bool(raw["refused_correctly"])
    if not raw["violation"] and raw["eligible_returned"]:
        goal = normalize(case, case.targets, allow_variants)
        proposed = normalize(case, turns, allow_variants)
        structured = f.grade(replace(case, targets=goal), proposed)
        ok = bool(
            structured["types"]
            and structured["joint"]
            and numbering(labels(goal, case.places), labels(proposed, case.places))
        )
    return {
        "joint": int(ok),
        "violation": raw["violation"],
        "eligible_with_probes": raw["eligible"] * raw["sensitive"],
        "eligible_return_with_probes": raw["eligible_returned"] * raw["sensitive"],
        "exposed_eligible": raw["eligible"] * raw["exposed"],
        "required_returned": raw["unsafe_return"],
        "clean_changed": raw["clean"] * raw["returned"] - raw["unchanged"],
        "clean_withheld": raw["clean"] * raw["missed"],
        "invalid": int(invalid),
    }


def audit(root, archive):
    frozen = strict_json(f.pinned(archive, REPORT))
    # Replaying the scoring code requires its original dependencies. Model
    # code is never executed. Frozen run checksums bind each local artifact.
    for path in ("evaluation/frontier.py", "anonymini/audit.py", "anonymini/schema.py"):
        f.pinned(f.HERE.parent / path, frozen["implementation"][path])
    f.pinned(Path(stats.__file__), frozen["analysis_sha256"])
    rows = f.cases()
    report = {
        "first_pass_sha256": REPORT,
        "audit_sha256": f.sha(Path(__file__).read_bytes()),
        "systems": {},
    }
    for key in stats.SYSTEMS:
        path = root / f"{key}.json"
        original = strict_json(f.pinned(path, RUNS[key]))["cases"]
        meta, observations = stats.checked(path, key, rows, frozen["implementation"])
        saved = frozen["systems"][key]
        if (
            stats.aggregate(rows, observations) != saved["counts"]
            or any(
                saved[k] != meta.get(k)
                for k in saved.keys() - {"counts", "joint_failures", "violations"}
            )
            or any(
                saved[k] != sorted(c.id for c in rows if val != observations[c.id][met])
                for k, met, val in (("joint_failures", "joint", 1), ("violations", "violation", 0))
            )
        ):
            raise ValueError("first pass mismatch")
        report["systems"][key] = {}
        for mode in ("strict", "aligned"):
            counts = Counter()
            per_language = Counter()
            for c in rows:
                r = original[c.id]
                value = analyze(c, r["turns"], r["invalid"], allow_variants=mode == "aligned")
                counts.update(value)
                delta = value["joint"] - observations[c.id]["joint"]
                counts["gains"] += int(delta > 0)
                counts["losses"] += int(delta < 0)
                per_language[c.lang] += value["joint"]
            report["systems"][key][mode] = {**counts, "by_language": dict(per_language)}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.runs, f.HERE / "frontier-results.json")
    with args.output.open("x", encoding="utf-8") as stream:
        print(json.dumps(report, indent=2, sort_keys=True), file=stream)
