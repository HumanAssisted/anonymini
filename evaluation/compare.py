"""Paired comparisons from verified numeric blocks. No external input text is read."""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from anonymini.model import checksum
from anonymini.schema import LANGUAGES
from research.corpus import digest
from research.scale import SEEDS

from . import pairs, stress
from .experiment import BLOCK, provenance, read, save, verify_block
from .field import REASONS
from .hardware import python_version
from .score import SUITES
from .sources import CROSSWALK, SOURCES
from .validation import check_validation

SAMPLES = 2000
RNG = 7531
GOLD = (
    "positive",
    "targets",
    "keep",
    "ignored",
    "unmapped",
    "parsed",
    "paragraphs",
    "risk_label",
    "screen_passed",
    "split_targets",
)


CALLS = ("detector_calls", "supplementary_calls", "detector_failed", "supplementary_failed")
FIELDS = (
    set(GOLD)
    | set(CALLS)
    | set(
        "documents returned positive_returned full full_no_probe with_probe negative_untouched "
        "returned_targets covered partial returned_keep keep_changed unlabelled_characters "
        "extra_characters raw_complete raw_boundaries raw_predictions raw_matches raw_typed "
        "raw_typed_matches raw_targets raw_covered".split()
    )
)
KIND_FIELDS = {
    "targets",
    "returned",
    "covered",
    "raw_targets",
    "raw_covered",
    "raw_typed",
    "raw_typed_matches",
}


def groups(source, language, counts):
    n = counts["paragraphs"]
    form = "unparsed" if not n else "one_turn" if n == 1 else "multi_turn"
    density = (
        "unmarked"
        if not counts["targets"]
        else "one_target"
        if counts["targets"] == 1
        else "two_to_four_targets"
        if counts["targets"] <= 4
        else "five_plus_targets"
    )
    screen = "screen_passed" if counts["screen_passed"] else "preflight_withheld"
    risk = "risk_label" if counts["risk_label"] else "no_risk_label"
    strata = (
        ("unflagged_after_screen",) if counts["screen_passed"] and not counts["risk_label"] else ()
    )
    return ("all", source, language, source + "/" + language, screen, risk, *strata, form, density)


def rates(c, *, rules=False):
    """Success requires a returned positive. Rates with a zero denominator are undefined."""

    def fraction(n, d):
        return round(n / d, 6) if d else None

    return {
        "return_rate": fraction(c["returned"], c["documents"]),
        "screen_pass_rate": fraction(c["screen_passed"], c["documents"]),
        "raw_completion_after_screen": None
        if rules
        else fraction(c["raw_complete"], c["screen_passed"]),
        "keep_changed_per_returned_keep": fraction(c["keep_changed"], c["returned_keep"]),
        "negative_return_rate": fraction(
            c["returned"] - c["positive_returned"], c["documents"] - c["positive"]
        ),
        "unchanged_per_negative": fraction(c["negative_untouched"], c["documents"] - c["positive"]),
        "unchanged_per_returned_negative": fraction(
            c["negative_untouched"], c["returned"] - c["positive_returned"]
        ),
        # Unconditional on returning a draft. A refusal is neither an
        # exposure nor a successful rewrite.
        "incomplete_per_positive": fraction(c["positive_returned"] - c["full"], c["positive"]),
        "with_probe_per_positive": fraction(c["with_probe"], c["positive"]),
        "full_per_positive": fraction(c["full"], c["positive"]),
        "strict_per_positive": fraction(c["full_no_probe"], c["positive"]),
        "full_per_positive_returned": fraction(c["full"], c["positive_returned"]),
        "strict_per_positive_returned": fraction(c["full_no_probe"], c["positive_returned"]),
        "probe_hit_per_positive_returned": fraction(c["with_probe"], c["positive_returned"]),
        "incomplete_per_positive_returned": fraction(
            c["positive_returned"] - c["full"], c["positive_returned"]
        ),
        "covered_per_returned_target": fraction(c["covered"], c["returned_targets"]),
        "covered_per_target": fraction(c["covered"], c["targets"]),
        "extra_character_rate": fraction(c["extra_characters"], c["unlabelled_characters"]),
        "raw_covered_per_raw_target": None
        if rules
        else fraction(c["raw_covered"], c["raw_targets"]),
        "raw_covered_per_target": None if rules else fraction(c["raw_covered"], c["targets"]),
        "raw_boundary_f1": None
        if rules
        else fraction(2 * c["raw_matches"], c["raw_boundaries"] + c["raw_predictions"]),
        "raw_typed_recall": fraction(c["raw_typed_matches"], c["raw_typed"]),
    }


def check_row(row):
    source, language, group, fields, kinds, reason, us = row
    counts = Counter(fields)
    if (
        source not in SOURCES
        or language not in LANGUAGES
        or type(group) is not int
        or group < 0
        or not isinstance(reason, str)
        or (reason and reason not in REASONS)
        or type(us) is not int
        or us < 0
        or not set(fields) <= FIELDS
        or any(not set(item) <= KIND_FIELDS for item in kinds.values())
        or any(type(v) is not int or v < 0 for v in fields.values())
        or not set(kinds) <= set(CROSSWALK)
        or any(type(v) is not int or v < 0 for item in kinds.values() for v in item.values())
        or counts["documents"] != 1
        or counts["parsed"] != int(counts["paragraphs"] > 0)
        or counts["unmapped"] > counts["targets"]
        or counts["raw_covered"] > counts["raw_targets"]
        or counts["raw_typed"] > counts["raw_targets"]
        or counts["raw_boundaries"] > counts["raw_targets"]
        or counts["returned_keep"] != counts["keep"] * counts["returned"]
        or counts["with_probe"] > counts["positive_returned"]
        or counts["negative_untouched"] > counts["returned"] - counts["positive_returned"]
        or (counts["negative_untouched"] and (counts["keep_changed"] or counts["extra_characters"]))
        or counts["positive"] != int(counts["targets"] > 0)
        or counts["returned"] != int(not reason)
        or not 0 <= counts["returned"] <= counts["screen_passed"] <= counts["parsed"] <= 1
        or counts["risk_label"] > 1
        or counts["split_targets"] > counts["targets"]
        or counts["raw_complete"] > counts["screen_passed"]
        or counts["raw_targets"] != counts["targets"] * counts["raw_complete"]
        or counts["detector_failed"] + counts["supplementary_failed"] > 1
        or sum(counts[k] for k in CALLS) > counts["paragraphs"] * counts["screen_passed"]
        or counts["raw_complete"]
        and (
            counts["detector_failed"]
            or counts["supplementary_failed"]
            or counts["detector_calls"] + counts["supplementary_calls"] != counts["paragraphs"]
        )
        or not counts["raw_complete"]
        and counts["raw_predictions"]
        or not counts["returned"]
        and counts["unlabelled_characters"]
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


def checked_counts(values, allowed):
    if (
        not isinstance(values, dict)
        or not values.keys() <= allowed
        or any(type(v) is not int or v < 0 for v in values.values())
    ):
        raise ValueError("unrecognized earlier metric")
    return Counter(values)


def check_readings(readings):
    """Each language has four initial and four medial name/control pairs."""
    slots = {"all": 24, "initial": 12, "medial": 12, **dict.fromkeys(LANGUAGES, 8)}
    if not isinstance(readings, dict) or readings.keys() != slots.keys():
        raise ValueError("incomplete paired readings")
    counts = {}
    for k, n in slots.items():
        row = checked_counts(
            readings[k], {"pairs", "name_case_pass", "ordinary_unchanged", "both_pass"}
        )
        if (
            row["pairs"] != n
            or any(
                not row["both_pass"] <= row[key] <= n
                for key in ("name_case_pass", "ordinary_unchanged")
            )
            or row["name_case_pass"] + row["ordinary_unchanged"] - row["both_pass"] > n
        ):
            raise ValueError("inconsistent paired readings")
        counts[k] = row
    if counts["all"] != counts["initial"] + counts["medial"] or counts["all"] != sum(
        (counts[k] for k in LANGUAGES), Counter()
    ):
        raise ValueError("inconsistent paired readings")


def check_earlier_row(name, values):
    if name == "coreference":
        row = checked_counts(
            values, set("cases exact returned labels_exact ambiguous ambiguous_exact".split())
        )
        valid = (
            row["exact"] <= row["labels_exact"] <= row["returned"] <= row["cases"]
            and row["ambiguous_exact"] <= row["ambiguous"] <= row["cases"]
            and row["ambiguous_exact"] <= row["exact"]
        )
    elif name in {"utility", "generalization"}:
        row = checked_counts(
            values,
            set(
                "cases exact eligible eligible_exact returned_eligible "
                "required_abstentions correct_abstentions reference_cases reference_labels_exact".split()
            ),
        )
        valid = (
            row["eligible"] + row["required_abstentions"] == row["cases"]
            and row["correct_abstentions"] <= row["required_abstentions"]
            and row["exact"] == row["eligible_exact"] + row["correct_abstentions"]
            and row["eligible_exact"] <= row["returned_eligible"] <= row["eligible"]
            and row["reference_labels_exact"] <= row["reference_cases"] <= row["eligible"]
            and row["reference_labels_exact"] <= row["returned_eligible"]
        )
    else:
        fields = set(
            "abstained alias_cases alias_checks alias_error anchor_error consistent_aliases "
            "correct_reject eligible exposed_cases missed_eligible must_reject overredacted "
            "passed_probes_and_anchors probe_cases probe_count probe_hits returned_eligible "
            "returned_probe_cases returned_without_hits total unchanged unchanged_returned "
            "unchanged_verbatim unsafe_return".split()
        )
        if name == "validation":
            fields.add("exact_target")
        row = checked_counts(values, fields)
        valid = (
            row["eligible"] + row["must_reject"] == row["total"]
            and row["returned_eligible"] + row["unsafe_return"] + row["abstained"] == row["total"]
            and row["correct_reject"] + row["unsafe_return"] == row["must_reject"]
            and row["returned_eligible"] + row["missed_eligible"] == row["eligible"]
            and row["passed_probes_and_anchors"] <= row["returned_eligible"]
            and row["exposed_cases"] + row["returned_without_hits"] == row["returned_probe_cases"]
            and row["returned_probe_cases"] <= min(row["returned_eligible"], row["probe_cases"])
            and row["consistent_aliases"] + row["alias_error"] == row["alias_checks"]
            and row["alias_checks"] <= min(row["alias_cases"], row["returned_eligible"])
            and row["unchanged_verbatim"] + row["overredacted"] == row["unchanged_returned"]
            and row["unchanged_returned"] <= min(row["unchanged"], row["returned_eligible"])
            and row["anchor_error"] <= row["returned_eligible"]
            and row["exposed_cases"] <= row["probe_hits"] <= row["probe_count"]
            and row["exact_target"] <= row["returned_eligible"]
        )
    if not valid:
        raise ValueError("inconsistent earlier evaluation")
    return row


def check_previous(results):
    """Only export fixed numeric summaries of the pinned earlier suites."""
    pin = results.get("validation_sha256") if isinstance(results, dict) else None
    if not isinstance(pin, str) or not re.fullmatch("[a-f0-9]{64}", pin):
        raise ValueError("invalid earlier validation digest")
    expected = {
        # (cases, eligible) in English, Swedish and Spanish, respectively.
        "dev": ((26, 23), (14, 12), (14, 12)),
        "blind": ((8, 7),) * 3,
        "replication": ((10, 8),) * 3,
        "confirmation": ((12, 10),) * 3,
        "challenge": ((36, 30),) * 3,
        "transfer": ((30, 24),) * 3,
        "utility": ((24, 22),) * 3,
        "generalization": ((12, 11),) * 3,
        "validation": ((71, 71), (68, 68), (68, 68)),
        "coreference": ((8, None),) * 3,
    }
    tables = {
        "language": set(expected),
        "withheld": set(SUITES),
        "audits": set(SUITES),
        "paired_readings": {"transfer"},
    }
    if set(results) != set(expected) | set(tables) | {"validation_sha256"} or any(
        not isinstance(results[k], dict) or set(results[k]) != keys for k, keys in tables.items()
    ):
        raise ValueError("incomplete earlier evaluation")
    check_readings(results["paired_readings"]["transfer"])
    for name, denominators in expected.items():
        row = check_earlier_row(name, results[name])
        languages = results["language"][name]
        if not isinstance(languages, dict) or set(languages) != set(LANGUAGES):
            raise ValueError("incomplete earlier evaluation")
        per_language = {lang: check_earlier_row(name, v) for lang, v in languages.items()}
        total_key = "total" if name in SUITES or name == "validation" else "cases"
        if row != sum(per_language.values(), Counter()) or any(
            per_language[lang][total_key] != total
            or (eligible is not None and per_language[lang]["eligible"] != eligible)
            for lang, (total, eligible) in zip(LANGUAGES, denominators, strict=True)
        ):
            raise ValueError("inconsistent earlier evaluation")
        if name not in SUITES:
            continue
        reasons = checked_counts(results["withheld"][name], REASONS)
        audits = results["audits"][name]
        if (
            sum(reasons.values()) != row["abstained"]
            or not isinstance(audits, dict)
            or not audits.keys() <= set(LANGUAGES)
        ):
            raise ValueError("inconsistent earlier evaluation")
        for lang, metrics in per_language.items():
            audit = checked_counts(
                audits.get(lang, {}),
                set(
                    "submitted metadata residual recognition shared_phrase rare_profile reused_speaker".split()
                ),
            )
            if audit["submitted"] != metrics["returned_eligible"] + metrics["unsafe_return"] or any(
                n > audit["submitted"] for n in audit.values()
            ):
                raise ValueError("inconsistent earlier audit")


CASE_FIELDS = set(
    "cases eligible returned exact eligible_exact wording_exact label_cases labels_exact "
    "marked marked_returned covered unchanged untouched ambiguous ambiguity_preserved "
    "ambiguous_exact same same_aligned same_right distinct distinct_aligned distinct_right "
    "link_cases link_cases_right must_withhold withheld_as_expected unsafe_return "
    "pairs both_exact groups group_pass".split()
)


def check_denominators(part, rows, outcomes):
    """Recover the exact opportunities for linking and preservation from the fixtures."""
    counts = Counter(
        dict.fromkeys(
            (
                "same",
                "distinct",
                "link_cases",
                "marked",
                "unchanged",
                "untouched",
                "label_cases",
                "ambiguous",
                "ambiguous_exact",
            ),
            0,
        )
    )
    for r in rows:
        mentions = r["mentions"]
        links = pairs.link_scores(mentions, [])
        exact = outcomes[r["id"]]
        counts.update(
            same=links["same"],
            distinct=links["distinct"],
            link_cases=int(bool(links["same"] + links["distinct"])),
            marked=int(bool(mentions)),
            unchanged=int(not mentions),
            untouched=int(not mentions and exact),
            label_cases=int(bool(mentions) and r["task"] != "geography"),
            ambiguous=int("open_turn" in r),
            ambiguous_exact=int("open_turn" in r and exact),
        )
    if any(part[k] != v for k, v in counts.items()):
        raise ValueError("inconsistent dialogue denominators")


def check_cases(result, rows):
    if not isinstance(result, dict) or any(
        not isinstance(result.get(k), dict) for k in ("outcomes", "metrics", "withheld")
    ):
        raise ValueError("invalid dialogue tables")
    ids = {row["id"] for row in rows}
    outcomes = result["outcomes"]
    if (
        len(ids) != len(rows)
        or set(outcomes) != ids
        or any(type(v) is not int or v not in (0, 1) for v in outcomes.values())
    ):
        raise ValueError("inconsistent dialogue results")
    languages = {row["language"] for row in rows}
    groups = set(languages) | {"all"}
    tasks = set()
    field = None
    if all("task" in row for row in rows):
        field = "family" if "group" in rows[0] else "task"
        tasks = {row[field] for row in rows}
        groups.update(tasks)
        if field == "family":
            groups.update(f"{row['family']}/{row['language']}" for row in rows)
    if result["metrics"].keys() != groups or result["withheld"].keys() != groups:
        raise ValueError("unexpected dialogue subgroup")
    # Reconstruct group denominators and all-or-nothing successes from the
    # pinned cases. Swapped language counts can leave the overall sum intact.
    by_group = defaultdict(list)
    for row in rows:
        labels = ["all", row["language"]]
        if "group" in row:
            labels.extend([row["family"], f"{row['family']}/{row['language']}"])
        elif "task" in row:
            labels.append(row["task"])
        for label in labels:
            by_group[label].append(row)
    for group, item in result["metrics"].items():
        reasons = result["withheld"][group]
        if (
            not isinstance(item, dict)
            or not isinstance(reasons, dict)
            or not item.keys() <= CASE_FIELDS
            or not reasons.keys() <= REASONS
            or any(type(v) is not int or v < 0 for v in (*item.values(), *reasons.values()))
        ):
            raise ValueError("unexpected dialogue counter")
        part = Counter(item)
        cases = by_group[group]
        eligible = [r for r in cases if r["target"] is not None]
        check_denominators(part, eligible, outcomes)
        if (
            part["marked"] + part["unchanged"] != part["eligible"]
            or part["untouched"] > part["returned"] - part["marked_returned"]
            or part["cases"] != len(cases)
            or part["eligible"] != len(eligible)
            or part["must_withhold"] != len(cases) - len(eligible)
            or part["exact"] != sum(outcomes[r["id"]] for r in cases)
            or part["eligible_exact"] != sum(outcomes[r["id"]] for r in eligible)
            or part["withheld_as_expected"] + part["eligible_exact"] != part["exact"]
            or part["withheld_as_expected"] + part["unsafe_return"] > part["must_withhold"]
            or not part["eligible_exact"]
            <= part["wording_exact"]
            <= part["returned"]
            <= part["eligible"]
        ):
            raise ValueError("inconsistent dialogue results")
        bundles = defaultdict(list)
        for r in cases:
            if "task" in r:
                key = (r["family"], r["language"], r.get("group", r["task"]))
                bundles[key].append(outcomes[r["id"]])
        allowed = {}
        if bundles:
            total, passed = (
                ("groups", "group_pass") if "group" in cases[0] else ("pairs", "both_exact")
            )
            allowed = {total: len(bundles), passed: sum(map(all, bundles.values()))}
        if any(
            part[k] != allowed.get(k, 0) for k in ("groups", "group_pass", "pairs", "both_exact")
        ):
            raise ValueError("inconsistent dialogue group results")
        for sub, total in (
            ("both_exact", "pairs"),
            ("group_pass", "groups"),
            ("labels_exact", "label_cases"),
            ("covered", "marked_returned"),
            ("untouched", "unchanged"),
            ("ambiguity_preserved", "ambiguous"),
            ("ambiguous_exact", "ambiguous"),
            ("link_cases_right", "link_cases"),
            ("same_right", "same_aligned"),
            ("same_aligned", "same"),
            ("distinct_right", "distinct_aligned"),
            ("distinct_aligned", "distinct"),
            ("marked_returned", "marked"),
            ("marked_returned", "returned"),
            ("link_cases_right", "marked_returned"),
            ("labels_exact", "marked_returned"),
            ("untouched", "eligible_exact"),
            ("ambiguity_preserved", "returned"),
            ("ambiguous_exact", "ambiguity_preserved"),
            ("ambiguous_exact", "eligible_exact"),
        ):
            if part[sub] > part[total]:
                raise ValueError("inconsistent dialogue counter")
        if sum(reasons.values()) + part["returned"] + part["unsafe_return"] != part["cases"]:
            raise ValueError("inconsistent dialogue refusal counts")

    def check_sum(table, group, keys):
        if Counter(table[group]) != sum((Counter(table[k]) for k in keys), Counter()):
            raise ValueError("inconsistent dialogue subgroups")

    for table in (result["metrics"], result["withheld"]):
        check_sum(table, "all", languages)
        if tasks:
            check_sum(table, "all", tasks)
            if field == "family":
                for family in tasks:
                    check_sum(
                        table,
                        family,
                        [f"{family}/{lang}" for lang in languages if f"{family}/{lang}" in groups],
                    )
                for lang in languages:
                    check_sum(
                        table,
                        lang,
                        [f"{family}/{lang}" for family in tasks if f"{family}/{lang}" in groups],
                    )


def check_selection(audit):
    """Only export the fixed numeric selection ledger from the pinned sources."""
    decisions = {"selected", "not_sampled", "duplicate", "invalid_annotation", "out_of_scope"}
    fields = decisions | {
        "rows",
        "targets",
        "risk_label",
        "nested_removed",
        "with_overlaps",
        "multiline",
    }
    if not isinstance(audit, dict) or set(audit) != set(SOURCES):
        raise ValueError("incomplete inputs")
    for name, item in audit.items():
        if (
            not isinstance(item, dict)
            or not item.keys() <= fields
            or any(type(n) is not int or n < 0 for n in item.values())
            or item.get("rows") != SOURCES[name]["rows"]
            or sum(item.get(k, 0) for k in decisions) != item["rows"]
            or any(
                item.get(k, 0) > item.get("selected", 0)
                for k in ("risk_label", "with_overlaps", "multiline")
            )
        ):
            raise ValueError("incomplete inputs")


def check_header(header, *, sample=False):
    """Allow only the fixed local protocol in exported run metadata."""
    from anonymini.model import RANK, runtime
    from research.expanded import SIZES
    from research.pack import clean_limits, clean_recipe
    from research.train import BATCH, EPOCHS

    if not isinstance(header, dict) or set(header) != {
        "model",
        "implementation",
        "python",
        "pyarrow",
        "limits",
        "hardware",
    }:
        raise ValueError("unexpected header")
    cpu = header["hardware"]
    limits = clean_limits(header["limits"])
    if (
        not isinstance(cpu, dict)
        or set(cpu) != {"system", "machine", "cpu_sha256"}
        or not isinstance(cpu["system"], str)
        or not isinstance(cpu["machine"], str)
        or not isinstance(cpu["cpu_sha256"], str)
        or not isinstance(header["pyarrow"], str)
        or cpu["system"] not in {"darwin", "linux"}
        or cpu["machine"] not in {"arm64", "aarch64", "x86_64"}
        or limits["nice"] != (20 if cpu["system"] == "darwin" else 19)
        or not re.fullmatch("[0-9a-f]{64}", cpu["cpu_sha256"])
        or not isinstance(header["python"], list)
        or len(header["python"]) != 3
        or header["python"][:2] != [3, 11]
        or any(type(v) is not int or v < 0 for v in header["python"])
        or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", header["pyarrow"])
    ):
        raise ValueError("invalid evaluation environment")
    meta = header["model"]
    if meta == {"size": "rules"}:
        return
    size = meta.get("size") if isinstance(meta, dict) else None
    if not isinstance(size, str):
        raise ValueError("unexpected model")
    challenger = {}
    if sample and size in {"mbert", "qwen2b"}:
        from research import mbert, qwen

        impl, source = (mbert.Multilingual, mbert) if size == "mbert" else (qwen.Qwen, qwen)
        challenger["challenger_code"] = source.implementation()
    elif size in SIZES:
        impl = SIZES[size]
    else:
        raise ValueError("unexpected model")
    hashes = {
        "train_sha256",
        "validation_sha256",
        "review_sha256",
        "validation_review_sha256",
        "adapter_sha256",
    }
    fixed = {
        **challenger,
        "base": impl.base,
        "revision": impl.revision,
        "tap": impl.tap,
        "lora_targets": impl.targets,
        "threads": 1,
        "batch_size": BATCH,
        "rank": RANK,
        "runtime": runtime(),
        "limits": limits,
    }
    clean_limits(meta.get("limits"))
    recipe = clean_recipe({"base": impl.base, "experiment": meta})
    if (
        set(meta)
        != hashes | set(fixed) | set(recipe) | {"size", "epoch", "seed", "parameters", "validation"}
        or any(type(meta["recipe"][k]) is not type(v) for k, v in recipe["recipe"].items())
        or any(
            not isinstance(meta[k], str) or not re.fullmatch("[a-f0-9]{64}", meta[k])
            for k in hashes
        )
        or any(type(meta[k]) is not type(v) or meta[k] != v for k, v in fixed.items())
        or any(type(meta[k]) is not int or meta[k] < 1 for k in ("parameters", "seed", "epoch"))
        or meta["epoch"] > EPOCHS
        or meta["seed"] not in SEEDS
        or size in {"e2b", "mbert", "qwen2b"}
        and "supplement" not in recipe
        or "supplement" in recipe
        and (meta["training_rows"] != 12906 or meta["seed"] != SEEDS[0])
    ):
        raise ValueError("unexpected model metadata")
    check_validation(meta["validation"])


class Run:
    def __init__(self, root, key, implementation):
        self.key = key
        self.path = root / key
        self.header = read(self.path / "run.json")
        self.checks = read(self.path / "complete.json")
        check_header(self.header)
        check_selection(self.checks["audit"])
        if (
            not self.checks["files"]
            or set(self.checks["files"])
            != {f"{i:04d}.json.gz" for i in range(len(self.checks["files"]))}
            or type(self.checks.get("authored_texts_checked")) is not int
            or self.checks["authored_texts_checked"] <= 0
            or type(self.checks["groups"]) is not int
            or self.checks["groups"] <= 0
        ):
            raise ValueError("incomplete inputs")
        self.pair = read(root / "pairs" / (key + ".json"))
        self.stress = read(root / "stress" / (key + ".json"))
        check_previous(self.pair["earlier"])
        meta = self.header["model"]
        diagnostics = list(stress.cases())
        check_cases(self.pair["pairs"], list(pairs.cases()))
        check_cases(self.stress, diagnostics)
        if key != "rules" and (
            self.pair["earlier"]["validation_sha256"] != meta["validation_sha256"]
            or meta["limits"] != self.header["limits"]
        ):
            raise ValueError("mismatched evaluation settings")
        if (
            self.header["implementation"] != implementation
            or self.checks["run_sha256"] != checksum(self.path / "run.json")
            or self.pair.get("python") != self.header["python"]
            or self.stress.get("python") != self.header["python"]
            or self.pair["hardware"] != self.header["hardware"]
            or self.stress["hardware"] != self.header["hardware"]
            or self.pair["model"] != meta
            or self.pair["implementation"] != implementation["sha256"]
            or self.pair["dialogues"] != pairs.PIN
            or self.pair["pair_scorer"] != checksum(Path(pairs.__file__))
            or self.stress["pair_scorer"] != self.pair["pair_scorer"]
            or self.stress["stress_scorer"] != checksum(Path(stress.__file__))
            or self.stress["implementation"] != implementation["sha256"]
            or self.stress["model"] != meta
            or self.pair["limits"] != self.header["limits"]
            or self.stress["limits"] != self.header["limits"]
            or self.stress["dialogues"] != self.pair["dialogues"]
            or self.stress["inputs"] != digest(diagnostics)
            or key != ("rules" if meta["size"] == "rules" else f"{meta['size']}-{meta['seed']}")
        ):
            raise ValueError("mismatched provenance")
        self.groups = {}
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
        verify_block(block, self.header)
        self.peak = max(self.peak, block["budget"]["peak_mib"])
        return block["order"], block["rows"]

    def collect(self, row):
        source, language, _, _, kinds, reason, us = row
        counts = check_row(row)
        group = row[2]
        if group >= self.checks["groups"] or self.groups.setdefault(group, source) != source:
            raise ValueError("invalid document cluster")
        self.elapsed.append(us)
        if self.key == "rules":
            if counts["raw_complete"] or any(counts[k] for k in CALLS):
                raise ValueError("rules invoked detector")
            if counts["screen_passed"]:
                self.scored.append(us)
        elif counts["screen_passed"] != sum(
            counts[n] for n in ("raw_complete", "detector_failed", "supplementary_failed")
        ):
            raise ValueError("missing detector measurements")
        elif counts["raw_complete"] and counts["detector_calls"] == counts["paragraphs"]:
            self.scored.append(us)
        for group in groups(source, language, counts):
            self.counts[group].update(counts)
            if reason:
                self.reasons[group][reason] += 1
        for kind, data in kinds.items():
            self.kinds[kind].update(data)
        return counts

    def result(self):
        if (
            dict(self.counts["all"]) != self.checks["totals"]
            or len(self.groups) != self.checks["groups"]
            or sum(a["selected"] for a in self.checks["audit"].values())
            != self.counts["all"]["documents"]
        ):
            raise ValueError("incomplete inputs")
        for source, audit in self.checks["audit"].items():
            if self.counts[source]["risk_label"] != audit.get("risk_label", 0):
                raise ValueError("source risk totals changed")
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
            "overall": rates(self.counts["all"], rules=self.key == "rules"),
            "withheld": dict(self.reasons),
            "kinds": dict(self.kinds),
            "resource": {
                "peak_mib": self.peak,
                "all": timing(self.elapsed),
                "screen_passed" if self.key == "rules" else "all_turns_timed": timing(self.scored),
            },
            "dialogues": self.pair["pairs"]["metrics"],
            "dialogue_withheld": self.pair["pairs"]["withheld"],
            "stress_withheld": self.stress["withheld"],
            "stress": self.stress["metrics"],
            "previous_suites": self.pair["earlier"],
        }


def compare_row(left, right):
    c = Counter()
    if any(left[k] != right[k] for k in GOLD):
        raise ValueError("unpaired gold")
    if (
        left["returned"]
        and right["returned"]
        and (left["unlabelled_characters"] != right["unlabelled_characters"])
    ):
        raise ValueError("unpaired character counts")
    c.update(
        raw_complete_gains=int(left["raw_complete"] < right["raw_complete"]),
        raw_complete_losses=int(left["raw_complete"] > right["raw_complete"]),
        left_detector_failed=left["detector_failed"],
        right_detector_failed=right["detector_failed"],
        left_supplementary_failed=left["supplementary_failed"],
        right_supplementary_failed=right["supplementary_failed"],
    )
    if left["returned"] and right["returned"]:
        c.update(
            both_keep=left["returned_keep"],
            left_keep_changed=left["keep_changed"],
            right_keep_changed=right["keep_changed"],
        )
    if not left["positive"]:
        c["negative"] = 1
        if left["raw_complete"] and right["raw_complete"]:
            c.update(
                both_negative_raw=1,
                left_negative_predictions=left["raw_predictions"],
                right_negative_predictions=right["raw_predictions"],
            )
        for name, key in (
            ("negative_returned", "returned"),
            ("negative_untouched", "negative_untouched"),
        ):
            c[name + "_gains"] = int(left[key] < right[key])
            c[name + "_losses"] = int(left[key] > right[key])
        if left["returned"] and right["returned"]:
            c.update(
                both_negative_returned=1,
                negative_unlabelled=left["unlabelled_characters"],
                left_negative_extra=left["extra_characters"],
                right_negative_extra=right["extra_characters"],
            )
            a, b = left["negative_untouched"], right["negative_untouched"]
            c["negative_gains"] = int(a < b)
            c["negative_losses"] = int(a > b)
        return c
    c["positive"] = 1
    # Measure transitions even if only one policy returned the document.
    # A previously withheld document with a surviving clue is a new failure.
    a = left["returned"] - left["full"]
    b = right["returned"] - right["full"]
    c.update(
        left_incomplete=a,
        right_incomplete=b,
        new_incomplete=int(a < b),
        resolved_incomplete=int(a > b),
        abstain_to_incomplete=int(not left["returned"] and b),
        incomplete_to_abstain=int(a and not right["returned"]),
        left_probe_returns=left["with_probe"],
        right_probe_returns=right["with_probe"],
        new_probe_return=int(left["with_probe"] < right["with_probe"]),
        resolved_probe_return=int(left["with_probe"] > right["with_probe"]),
        abstain_to_probe_return=int(not left["returned"] and right["with_probe"]),
        probe_return_to_abstain=int(left["with_probe"] and not right["returned"]),
    )
    for key in ("full", "full_no_probe", "returned"):
        c[key + "_gains"] = int(right[key] > left[key])
        c[key + "_losses"] = int(right[key] < left[key])
    if left["returned"] and right["returned"]:
        c.update(
            both_returned=1,
            full_gains_on_both=int(left["full"] < right["full"]),
            full_losses_on_both=int(left["full"] > right["full"]),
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
        if any(left[k] != right[k] for k in ("raw_typed", "raw_targets", "raw_boundaries")):
            raise ValueError("unpaired raw annotations")
        c.update(
            both_raw=1,
            left_raw_full=int(left["raw_covered"] == left["targets"]),
            right_raw_full=int(right["raw_covered"] == right["targets"]),
            left_full_on_both_raw=left["full"],
            right_full_on_both_raw=right["full"],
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


def interval(clusters, metrics=("full", "full_no_probe")):
    """Stratify by corpus. Resample groups, carrying all seeds of a document together."""
    rng = np.random.default_rng(RNG)
    trials = np.zeros((SAMPLES, len(metrics) + 1), dtype=np.int64)
    observed = np.zeros(len(metrics) + 1, dtype=np.int64)
    for name in sorted(clusters):
        values = np.asarray([clusters[name][k] for k in sorted(clusters[name])], dtype=np.int64)
        observed += values.sum(axis=0)
        for i in range(0, SAMPLES, 32):
            take = rng.integers(0, len(values), size=(min(32, SAMPLES - i), len(values)))
            trials[i : i + len(take)] += values[take].sum(axis=1)
    if not observed[0] or not trials[:, 0].all():
        raise ValueError("no positives")
    sizes = [v[0] for group in clusters.values() for v in group.values()]
    result = {
        "groups": len(sizes),
        "max_group_share": round(max(sizes) / sum(sizes), 6),
        "few_or_dominant_groups": len(sizes) < 20 or max(sizes) > 0.25 * sum(sizes),
        "per_source": {key: len(group) for key, group in clusters.items()},
        "conditional_on_fitted_seeds": True,
    }
    for i, name in enumerate(metrics, 1):
        changes = trials[:, i] / trials[:, 0]
        result[name] = {
            "difference": round(float(observed[i] / observed[0]), 6),
            "percentile_95": [round(float(v), 6) for v in np.quantile(changes, [0.025, 0.975])],
        }
    return result


def net_counts(before, after):
    """Signed changes to verified totals. Aggregate inputs cannot recover transitions."""
    return {
        k: after.get(k, 0) - before.get(k, 0)
        for k in sorted(before.keys() | after.keys())
        if before.get(k, 0) != after.get(k, 0)
    }


def previous_deltas(left, right):
    a, b = (r.pair["earlier"] for r in (left, right))
    return {
        name: {
            "all": net_counts(a[name], b[name]),
            **{
                lang: net_counts(earlier, b["language"][name][lang])
                for lang, earlier in by_lang.items()
            },
        }
        for name, by_lang in a["language"].items()
    }


def dialogue_changes(left, right, *, diagnostic=False):
    first, second = (r.stress if diagnostic else r.pair["pairs"] for r in (left, right))
    outcomes = [r["outcomes"] for r in (first, second)]
    rows = list(stress.cases() if diagnostic else pairs.cases())
    if any(set(x) != {row["id"] for row in rows} for x in outcomes):
        raise ValueError("unpaired conversations")
    changes = defaultdict(Counter)
    for row in rows:
        a, b = (o[row["id"]] for o in outcomes)
        if a != b:
            transition = "gains" if b else "losses"
            kind = "eligible" if row["target"] is not None else "must_withhold"
            for group in ("all", row["language"]):
                changes[group][transition] += 1
                changes[group][kind + "_" + transition] += 1
    return {
        "gains": changes["all"]["gains"],
        "losses": changes["all"]["losses"],
        "paired_exact": dict(changes),
        "net_counts": {
            group: net_counts(first["metrics"][group], second["metrics"][group])
            for group in ["all", *sorted({r["language"] for r in rows})]
        },
    }


def common_latency(observations):
    if not observations:
        return None
    sample = np.array(observations, dtype=np.float64)
    result = {"n": len(observations)}
    for i, name in enumerate(("reference", "candidate")):
        column = sample[:, i]
        result[name + "_p50_ms"] = round(float(np.median(column)) / 1000, 4)
        result[name + "_p95_ms"] = round(
            float(np.sort(column)[math.ceil(0.95 * len(column)) - 1]) / 1000, 4
        )
        result[name + "_seconds"] = round(float(np.sum(column)) / 1e6, 6)
    return result


def comparisons(root, *, expanded=False, original=None):
    python_version()
    if original is not None and not expanded:
        raise ValueError("supply original runs only with the expanded experiment")
    impl = provenance()
    seeds = SEEDS[:1] if expanded else SEEDS
    sizes = ("270m", "1b", "e2b") if expanded else ("270m", "1b")
    rules = Run(root, "rules", impl)
    runs = {"rules": rules}
    systems = defaultdict(list)
    for seed in seeds:
        for size in sizes:
            key = f"{size}-{seed}"
            runs[key] = Run(root, key, impl)
            systems[f"{size}_vs_rules"].append(("rules", key))
            if size != "270m":
                systems[f"{size}_vs_270m"].append((f"270m-{seed}", key))
            if size == "e2b":
                systems["e2b_vs_1b"].append((f"1b-{seed}", key))
            elif original is not None:
                baseline = "original_" + key
                runs[baseline] = Run(original, key, impl)
                systems[f"{size}_vs_original"].append((baseline, key))
    common = [
        "train_sha256",
        "validation_sha256",
        "review_sha256",
        "validation_review_sha256",
        "batch_size",
        "threads",
        "runtime",
        "rank",
        "limits",
        "recipe",
        "fit_limits",
    ]
    for name, run in runs.items():
        added = expanded and not name.startswith("original_")
        if run is not rules and added != ("supplement" in run.header["model"]):
            raise ValueError("wrong training edition")
        if (
            run.checks["audit"] != rules.checks["audit"]
            or run.pair["earlier"]["validation_sha256"]
            != rules.pair["earlier"]["validation_sha256"]
            or run.checks["groups"] != rules.checks["groups"]
            or run.checks["authored_texts_checked"] != rules.checks["authored_texts_checked"]
            or set(run.checks["files"]) != set(rules.checks["files"])
            or any(
                run.header[k] != rules.header[k]
                for k in ("python", "pyarrow", "limits", "hardware")
            )
        ):
            raise ValueError("different experiment inputs")
        if run is rules:
            continue
        reference = runs[f"270m-{seeds[0]}"].header["model"]
        same = list(common)
        if added:
            same.extend(("training_rows", "supplement"))
        elif expanded:
            # Only the training split differs in this paired data comparison.
            reference = runs["original_270m-" + str(seeds[0])].header["model"]
            if run.header["model"]["train_sha256"] == runs[run.key].header["model"]["train_sha256"]:
                raise ValueError("reused expanded training split")
            if any(
                run.header["model"][k] != runs[run.key].header["model"][k]
                for k in [*common, "base", "revision", "tap", "lora_targets", "seed"]
                if k != "train_sha256"
            ):
                raise ValueError("mismatched original fit")
        if any(run.header["model"][k] != reference[k] for k in same):
            raise ValueError("different training recipe")
    adapters = [r.header["model"]["adapter_sha256"] for r in runs.values() if r is not rules]
    if len(set(adapters)) != len(adapters):
        raise ValueError("same adapter used twice")
    all_metrics = defaultdict(lambda: defaultdict(Counter))
    paired_times = defaultdict(list)
    # Collapse paired replicates before drawing clusters. Never treat six
    # predictions of the same document as six observations.
    clusters = {
        contrast: defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0, 0])))
        for contrast in systems
    }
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
            gold = counts["rules"]
            for key in counts:
                if any(counts[key][k] != gold[k] for k in GOLD):
                    raise ValueError("different annotations")
            strata = [
                "all",
                language,
                "risk_label" if gold["risk_label"] else "no_risk_label",
                "screen_passed" if gold["screen_passed"] else "preflight_withheld",
            ]
            if not gold["risk_label"] and gold["screen_passed"]:
                strata.append("unflagged_after_screen")
            times = {name: row[-1] for name, row in zip(runs, rows, strict=True)}
            for contrast, comparisons_for_size in systems.items():
                for a, b in comparisons_for_size:
                    c = compare_row(counts[a], counts[b])
                    if gold["positive"]:
                        for stratum in strata:
                            cl = clusters[contrast][stratum][source][group]
                            cl[0] += 1
                            cl[1] += c["full_gains"] - c["full_losses"]
                            cl[2] += c["full_no_probe_gains"] - c["full_no_probe_losses"]
                            cl[3] += c["new_incomplete"] - c["resolved_incomplete"]
                            cl[4] += c["new_probe_return"] - c["resolved_probe_return"]
                    for g in [*strata, source]:
                        all_metrics[a, b][g].update(c)
                    # Supplementary detector calls after an early refusal do
                    # not form part of end-to-end latency. Require both paths
                    # to have actually reached the final paragraph in time.
                    if gold["screen_passed"] and all(
                        (name == "rules" and counts[name]["returned"])
                        or (
                            counts[name]["raw_complete"]
                            and counts[name]["detector_calls"] == gold["paragraphs"]
                        )
                        for name in (a, b)
                    ):
                        paired_times[a, b].append((times[a], times[b]))

    by_size = {}
    for size in sizes:
        current = [runs[f"{size}-{seed}"] for seed in seeds]
        pooled = Counter()
        dialogue = Counter()
        variations = Counter()
        for run in current:
            pooled.update(run.counts["all"])
            dialogue.update(run.pair["pairs"]["metrics"]["all"])
            variations.update(run.stress["metrics"]["all"])
        by_size[size] = {
            "pooled": rates(pooled),
            "by_policy": {
                k: rates(sum((r.counts[k] for r in current), Counter()))
                for k in ("risk_label", "screen_passed", "unflagged_after_screen", *LANGUAGES)
            },
            "dialogue_passes": dialogue,
            "stress_passes": variations,
            "validation_macro_f2": [r.header["model"]["validation"]["macro_f2"] for r in current],
            "validation_exact": [
                r.pair["earlier"]["validation"].get("exact_target", 0) for r in current
            ],
        }
    contrasts = {}
    for contrast, values in clusters.items():
        if not values.get("all"):
            raise ValueError("missing positive examples")
        contrasts["paired_" + contrast] = {
            b: {
                "reference": a,
                "documents": dict(all_metrics[a, b]),
                "common_latency": common_latency(paired_times[a, b]),
                "dialogues": dialogue_changes(runs[a], runs[b]),
                "previous_net_counts": previous_deltas(runs[a], runs[b]),
                "stress": dialogue_changes(runs[a], runs[b], diagnostic=True),
            }
            for a, b in systems[contrast]
        }
        # Retain the original report keys for the pre-registered contrasts.
        key = "bootstrap_" + contrast
        if contrast.endswith("_vs_270m"):
            key = "bootstrap_" + contrast.split("_")[0] if expanded else "bootstrap"
        metrics = ("full", "full_no_probe", "incomplete_per_positive", "with_probe_per_positive")
        contrasts[key] = {
            "samples": SAMPLES,
            "seed": RNG,
            **{name: interval(cl, metrics) for name, cl in values.items()},
            "by_source": {
                name: interval({name: cl}, metrics) for name, cl in values["all"].items()
            },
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
            "hardware": rules.header["hardware"],
            "numpy": np.__version__,
            "limits": rules.header["limits"],
        },
        "sources": rules.checks["audit"],
        "authored_texts_checked": rules.checks["authored_texts_checked"],
        "seeds": list(seeds),
        "expanded": expanded,
        "groups": rules.checks["groups"],
        "runs": {k: r.result() for k, r in runs.items()},
        "size": by_size,
        **contrasts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument(
        "--original", type=Path, help="same-seed original runs for the data ablation"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise ValueError("choose a fresh output path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = comparisons(args.runs, expanded=args.expanded, original=args.original)
    save(args.output, report)
    print(
        json.dumps(
            {
                "size": report["size"],
                **{k: v["all"] for k, v in report.items() if k.startswith("bootstrap")},
            },
            indent=2,
        )
    )
