"""Compare complete CPU development runs. Export aggregate counts and digests only.

Use --suite bindings for two-value role reversals and their controls,
--suite roles to audit the matched meaning groups, or the default all
for earlier context studies. Use --parent once per unadapted run (including rules), then --fit RUN REPORT
for each continuation. Each REPORT is produced alongside the adapter. Inputs
are local experiment records. Binding fits require a roles_token control
from the same implementation. Every binding variant also requires the
bindings_token fit. Checks catch stale or mixed experiments but
cannot authenticate the operator or prove a self-reported run took place.
"""

import argparse
import hashlib
import os
import re
import stat
from collections import Counter
from pathlib import Path

from anonymini.schema import KINDS, LANGUAGES, strict_json
from research import binding_training, bindings, disputes, privacy, reasons, role_training, roles
from research.corpus import SEED, digest
from research.infer import CONTINUATIONS, MODELS

from . import (
    binding_overlap,
    binding_scores,
    challengers,
    dispute_overlap,
    dispute_scores,
    frontier,
    ownership,
)
from .decoding import CONTEXT_CONFIG
from .diagnostics import vacant, write_new
from .validation import check_validation

GROUPS = ("all", *LANGUAGES)
CONTRAST = (
    "pairs both_exact both_returned both_focus_right exact rows returned refused "
    "probed exposed incomplete non_mention_overwritten "
    "controls controls_returned untouched_controls overedited change change_right "
    "keep keep_right changed_keep marks returned_marks covered_marks links links_right "
    "change_returned keep_returned focus_right links_returned"
)
RAW = " raw_scored raw_refused raw_exact both_raw_exact raw_tp raw_fn raw_fp"
# Fixed labels in each topic of the 240-row development split.
# Columns are marks, links, retained focuses and clean controls.
TOPIC_TOTALS = {
    "age": (24, 0, 12, 6),
    "amount": (36, 0, 0, 0),
    "collection": (24, 0, 12, 6),
    "event": (24, 0, 12, 6),
    "item": (24, 0, 12, 6),
    "job": (24, 0, 12, 6),
    "joint": (60, 0, 0, 0),
    "name": (24, 0, 12, 6),
    "origin": (24, 0, 12, 6),
    "repeat": (48, 12, 12, 0),
}
DIALOGUE = (
    "cases exact returned refused exposed incomplete non_mention_overwritten "
    "ambiguous ambiguous_kept ambiguous_returned ambiguous_overwritten "
    "link_cases link_cases_right link_cases_returned probed_returns"
)
OWNERSHIP = (
    DIALOGUE + " pairs both_exact both_returned both_link_cases_right resolvable_pairs "
    "both_follow_right follow_cases follow_returned follow_link_right"
)
RETIRED = (
    "cases joint eligible eligible_joint required refused_correctly sensitive_returned "
    "exposed missed violation unsafe_return invalid links linked clean unchanged"
)


def require(condition):
    if not condition:
        raise ValueError("unmatched or inconsistent development evidence")


def pin(value):
    require(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value))
    return value


def section(record, *keys):
    """Only accept named objects on the path to a required result."""
    require(isinstance(record, dict))
    for key in keys:
        record = record.get(key)
        require(isinstance(record, dict))
    return record


def select(row, fields):
    require(isinstance(row, dict))
    counts = {k: row.get(k, 0) for k in fields.split()}
    require(all(type(n) is int and 0 <= n <= 240 * 4096 for n in counts.values()))
    return counts


def same_totals(total, parts):
    summed = Counter()
    for part in parts:
        summed.update(part)
    require(Counter(total) == summed)


def contrasts(raw, rules, n):
    p = select(raw, CONTRAST + ("" if rules else RAW))
    require(
        p["pairs"] == n
        and p["rows"] == 2 * n == p["returned"] + p["refused"] == p["keep"] + p["change"]
        and p["both_focus_right"] <= p["both_exact"] <= p["both_returned"] <= n
        and max(0, p["exact"] - n) <= p["both_exact"] <= p["exact"] // 2
        and max(0, p["returned"] - n) <= p["both_returned"] <= p["returned"] // 2
        and p["keep_returned"] + p["change_returned"] == p["returned"]
        and p["keep_right"] + p["change_right"] == p["focus_right"] <= p["exact"] <= p["returned"]
        and max(0, p["focus_right"] - n) <= p["both_focus_right"] <= p["focus_right"] // 2
        and p["keep_right"] + p["changed_keep"] <= p["keep_returned"] <= p["keep"]
        and p["change_right"] <= p["change_returned"] <= p["change"]
        and p["controls_returned"] <= p["keep_returned"]
        and p["untouched_controls"] <= p["keep_right"]
        and p["both_returned"] - p["both_exact"] <= p["returned"] - p["exact"]
        and p["both_exact"] - p["both_focus_right"] <= p["exact"] - p["focus_right"]
        and p["controls_returned"]
        == p["untouched_controls"] + p["overedited"]
        <= p["controls"]
        <= 2 * n
        and p["exposed"] <= p["probed"] <= p["returned"] - p["controls_returned"]
        and p["overedited"] + p["exposed"] + p["exact"] <= p["returned"]
        and p["focus_right"] + max(p["exposed"], p["incomplete"], p["non_mention_overwritten"])
        <= p["returned"]
        and p["covered_marks"] + p["incomplete"] <= p["returned_marks"] <= p["marks"]
        and p["links_right"] <= p["links_returned"] <= p["links"] <= p["marks"]
    )
    if not rules:
        require(
            p["raw_scored"] + p["raw_refused"] == 2 * n
            and p["raw_refused"] <= p["refused"]
            and p["raw_tp"] + p["raw_fn"] == p["marks"]
            and max(0, p["raw_exact"] - n) <= p["both_raw_exact"] <= p["raw_exact"] // 2
            and p["raw_exact"] <= min(p["raw_scored"], p["raw_tp"] + p["controls"])
        )
    return p


def results(r, rules):
    scores = {}
    old = section(r, "retired")
    require(
        old.get("scope") == "development-after-disclosure" and old.get("suite") == frontier.DATA_SHA
    )
    for lang in GROUPS:
        n = 3 if lang == "all" else 1
        p = contrasts(section(r, "pairs", lang), rules, 40 * n)
        require(
            (p["marks"], p["links"], p["keep"], p["controls"]) == (104 * n, 4 * n, 32 * n, 14 * n)
        )
        d = select(
            section(r, "dialogue_validation", lang, "rules" if rules else "greedy"), DIALOGUE
        )
        o = select(section(r, "ownership", lang, "rules" if rules else "learned"), OWNERSHIP)
        for item, cases, links, unclear in ((d, 8, 5, 2), (o, 24, 20, 4)):
            require(
                item["exact"] <= item["returned"]
                and item["returned"] + item["refused"] == item["cases"] == cases * n
                and item["link_cases_right"]
                <= item["link_cases_returned"]
                <= min(item["link_cases"], item["returned"])
                and item["link_cases"] == links * n
                and item["ambiguous_kept"] + item["ambiguous_overwritten"]
                == item["ambiguous_returned"]
                <= min(item["ambiguous"], item["returned"])
                and item["ambiguous"] == unclear * n
                and item["exposed"] <= item["probed_returns"] <= item["returned"]
                and item["link_cases_right"] + item["non_mention_overwritten"] <= item["returned"]
                and item["exact"]
                + max(item["exposed"], item["incomplete"], item["non_mention_overwritten"])
                <= item["returned"]
            )
        require(
            o["pairs"] == 12 * n
            and max(0, o["exact"] - o["pairs"]) <= o["both_exact"] <= o["exact"] // 2
            and max(0, o["returned"] - o["pairs"]) <= o["both_returned"] <= o["returned"] // 2
            and o["both_exact"] <= o["both_returned"]
            and o["both_returned"] - o["both_exact"] <= o["returned"] - o["exact"]
            and o["link_cases_right"] <= o["follow_link_right"] <= o["follow_returned"]
            and o["follow_returned"] == o["link_cases_returned"] <= o["follow_cases"]
            and o["follow_returned"] + o["ambiguous_returned"] == o["returned"]
            and o["follow_link_right"] + o["non_mention_overwritten"] <= o["returned"]
            and o["exact"] <= o["link_cases_right"] + o["ambiguous_kept"]
            and max(0, o["link_cases_right"] - o["resolvable_pairs"])
            <= o["both_link_cases_right"]
            <= o["link_cases_right"] // 2
            and o["both_link_cases_right"] <= o["both_follow_right"] <= o["both_returned"]
            and max(0, o["follow_link_right"] - o["resolvable_pairs"]) <= o["both_follow_right"]
            and o["both_follow_right"] <= o["resolvable_pairs"] == 10 * n
            and 2 * o["both_follow_right"] <= o["follow_link_right"] <= o["follow_cases"] == 20 * n
        )
        t = select(section(old, "counts", lang), RETIRED)
        require(
            t["cases"] == 80 * n
            and t["eligible"] == 74 * n
            and t["required"] == 6 * n
            and t["joint"] == t["eligible_joint"] + t["refused_correctly"]
            and t["eligible_joint"] + t["missed"] <= t["eligible"]
            and t["refused_correctly"] <= t["required"]
            and t["exposed"] <= t["sensitive_returned"] <= t["eligible"]
            and t["linked"] <= t["links"] <= t["eligible"]
            and t["unchanged"] <= t["clean"] <= t["eligible"]
            and max(t["unsafe_return"], t["exposed"]) + t["invalid"]
            <= t["violation"]
            <= t["exposed"] + t["unsafe_return"] + t["invalid"]
            and t["violation"] + t["joint"] <= t["cases"]
            and t["unsafe_return"] + t["refused_correctly"] <= t["required"]
        )
        scores[lang] = {"contrasts": p, "dialogues": d, "ownership": o, "retired": t}
    for name, total in scores["all"].items():
        same_totals(total, (scores[lang][name] for lang in LANGUAGES))
    topics = {k: contrasts(section(r, "pairs", k), rules, 12) for k in privacy.TOPICS}
    require(topics.keys() == TOPIC_TOTALS.keys())
    for k, v in topics.items():
        require((v["marks"], v["links"], v["keep"], v["controls"]) == TOPIC_TOTALS[k])
    same_totals(scores["all"]["contrasts"], topics.values())
    # Keep denominators and both sides of every reviewed contrast.
    scores["topics"] = topics
    return scores


ROLE_COUNTS = (
    "rows change change_returned change_right keep keep_returned keep_right "
    "controls controls_returned untouched_controls returned exact exposed probed "
    "incomplete non_mention_overwritten changed_keep overedited refused marks"
)
ROLE_GROUPS = " groups group_exact group_returned"


def role_counts(row, rules, *, n, keep, width=None):
    fields = ROLE_COUNTS
    if not rules:
        fields += " raw_scored raw_refused raw_exact raw_tp raw_fn raw_fp"
    if width:
        fields += ROLE_GROUPS + ("" if rules else " group_raw_exact")
    v = select(row, fields)
    require(
        v["rows"] == n == v["keep"] + v["change"] == v["returned"] + v["refused"]
        and v["marks"] == v["change"] == n - keep
        and v["keep"] == v["controls"] == keep
        and v["change_right"] <= v["change_returned"] <= v["change"]
        and v["change_returned"] + v["keep_returned"] == v["returned"]
        and v["keep_returned"] == v["controls_returned"] <= keep
        and v["untouched_controls"] + v["overedited"] == v["keep_returned"]
        and v["changed_keep"] <= v["overedited"]
        and v["keep_right"] <= v["untouched_controls"]
        and v["change_right"] + v["keep_right"] <= v["exact"] <= v["returned"]
        and v["exposed"] <= v["probed"] <= v["change_returned"]
        and v["incomplete"] <= v["change_returned"]
        and v["non_mention_overwritten"] <= v["returned"]
        and v["overedited"] + v["exposed"] + v["exact"] <= v["returned"]
    )
    if not rules:
        require(
            v["raw_tp"] + v["raw_fn"] == v["marks"]
            and v["raw_scored"] + v["raw_refused"] == n
            and v["raw_refused"] <= v["refused"]
            and v["raw_tp"] <= v["raw_scored"]
            and v["raw_exact"] <= min(v["raw_scored"], v["raw_tp"] + keep)
        )
    if width:
        require(v["group_exact"] <= v["group_returned"] <= v["groups"])
        # Width one denotes totals over mixed pairs and triples. The
        # per-topic bounds and all language margins are checked below.
        if width > 1:
            require(width * v["groups"] == n)
            for field in ("exact", "returned") + (() if rules else ("raw_exact",)):
                require(
                    max(0, v[field] - (width - 1) * v["groups"])
                    <= v["group_" + field]
                    <= v[field] // width
                )
    return v


def role_results(r, rules):
    """Check all intersections before releasing counts, never examples."""
    require(isinstance(r, dict) and r.get("role_edition") == roles.lineage())
    raw = r.get("roles")
    labels = {"PERSON": 48, "ID": 144, "AGE": 48, "MONEY": 48, "KEEP": 144}
    expected = set(GROUPS) | set(roles.KINDS)
    expected.update(f"{lang}/{topic}" for lang in LANGUAGES for topic in roles.KINDS)
    expected.update("role/" + name for name in labels)
    require(isinstance(raw, dict) and set(raw) == expected)
    totals = {}
    # 16 groups of each topic per language. A price vs. key has no control.
    for language in (*LANGUAGES, "all"):
        parts = {}
        n = 16 * (len(LANGUAGES) if language == "all" else 1)
        for topic, options in roles.KINDS.items():
            key = topic if language == "all" else language + "/" + topic
            part = parts[key] = role_counts(
                raw[key],
                rules,
                n=n * len(options),
                keep=n * options.count("KEEP"),
                width=len(options),
            )
            if language == "all":
                same_totals(part, (totals[lang + "/" + topic] for lang in LANGUAGES))
        totals[language] = role_counts(raw[language], rules, n=n * 9, keep=n * 3, width=1)
        same_totals(totals[language], parts.values())
        totals.update(parts)
    by_role = {}
    for role, n in labels.items():
        by_role[role] = role_counts(
            raw["role/" + role], rules, n=n, keep=n if role == "KEEP" else 0
        )
    same_totals({k: totals["all"][k] for k in by_role["ID"]}, by_role.values())
    # One Spanish control can trigger the age gate before detection.
    # Preserve the reason for each refusal and all model false labels.
    reasons = sorted("refused_" + cause for cause in challengers.REASONS)
    flags = ["raw_flagged_" + kind for kind in KINDS]
    fields = "cases returned refused unchanged overedited " + " ".join(reasons)
    if not rules:
        fields += " raw_any_flagged raw_number_flagged raw_refused " + " ".join(flags)
    controls = {}
    data = r.get("quantities")
    require(
        isinstance(data, dict)
        and isinstance(data.get("languages"), dict)
        and set(data["languages"]) == set(LANGUAGES)
    )
    allowed = set(fields.split())
    for lang in GROUPS:
        sub = data if lang == "all" else data["languages"][lang]
        # Counters omit zeros. Reject unexpected labels and parent-only
        # keys in a language or model-only metrics on the rules baseline.
        keys = allowed | {"languages"} if lang == "all" else allowed
        require(isinstance(sub, dict) and sub.keys() <= keys)
        item = controls[lang] = select(sub, fields)
        n = 36 if lang == "all" else 12
        require(
            item["cases"] == n == item["returned"] + item["refused"]
            and item["unchanged"] + item["overedited"] == item["returned"]
        )
        require(sum(item[k] for k in reasons) == item["refused"])
        if rules:
            require(item["overedited"] == 0)
        else:
            require(
                item["raw_refused"] <= item["refused"]
                and item["overedited"]
                <= item["raw_number_flagged"]
                <= item["raw_any_flagged"]
                <= n - item["raw_refused"]
                and max(item[k] for k in flags)
                <= item["raw_any_flagged"]
                <= sum(item[k] for k in flags)
            )
    same_totals(controls["all"], (controls[k] for k in LANGUAGES))
    return {"roles": totals, "by_role": by_role, "quantities": controls}


def expected_base(size):
    from anonymini import model
    from research import gemma4, mbert, qwen, scale

    if size == "1b":
        return scale.ONE_B, scale.REVISION
    module = {"mbert": mbert, "270m": model, "e2b": gemma4, "qwen2b": qwen}[size]
    return module.BASE, module.REVISION


def arms(suite):
    if suite == "disputes":
        return (*role_training.ARMS, *binding_training.ALL_ARMS)
    if suite == "bindings":
        return (*role_training.ARMS, *binding_training.ARMS)
    if suite == "roles":
        return role_training.ARMS
    return reasons.ARMS


def controls(size, arm):
    """Use the same matched parent and replay controls on each evaluation."""
    require(size in CONTINUATIONS)
    required = [size]
    if arm in (*role_training.ARMS, *binding_training.ALL_ARMS) and arm != "roles_token":
        required.append(size + "/roles_token")
    if arm in binding_training.ALL_ARMS and arm != "bindings_token":
        required.append(size + "/bindings_token")
    if arm in binding_training.DISPUTE_ARMS and arm != "disputes_token":
        required.append(size + "/disputes_token")
    return required


def matched_headers(parents, fits, suite):
    """Check controls and identical CPU settings before rebuilding even one batch."""
    systems = set()
    environments = {}
    required = {"rules"}
    fields = ("hardware", "runtime", "python", "limits")
    for r in parents:
        require(isinstance(r, dict))
        size = r.get("size")
        require(size in (*MODELS, "rules") and size not in systems and r.get("suite") == suite)
        systems.add(size)
        if size != "rules":
            require(
                all(k in r for k in fields)
                and isinstance(r["hardware"], dict)
                and isinstance(r["runtime"], dict)
            )
            environments[size] = digest([r[k] for k in fields])
    for r, fit in fits:
        require(isinstance(r, dict) and isinstance(fit, dict) and r.get("suite") == suite)
        size = r.get("size")
        choice = section(r, "selection")
        arm = choice.get("arm")
        require(size in CONTINUATIONS and size in environments and arm in arms(suite))
        name = size + "/" + arm
        require(name not in systems)
        systems.add(name)
        required.update(controls(size, arm))
        plan = section(fit, "plan")
        for report in (r, plan):
            require(all(k in report for k in fields))
            require(environments[size] == digest([report[k] for k in fields]))
    require(required <= systems)


def verified_fit(r, parent, fit, designs, check):
    from research import adaptation

    choice = section(r, "selection")
    size = r.get("size")
    arm = choice.get("arm")
    require(isinstance(size, str) and isinstance(arm, str))
    fit_plan = section(fit, "plan")
    selection = section(parent, "selection")
    required = {"base", "base_revision", "adapter_sha256", "validation", "dialogue_validation"}
    require(required <= fit.keys() and required <= r.keys() and "adapter_sha256" in parent)
    for key in ("adapter_sha256", "validation", "dialogue_validation"):
        require(fit[key] is not None and r[key] is not None)
    expected_arms = arms(r.get("suite"))
    require(arm in expected_arms and size in CONTINUATIONS)
    require(
        isinstance(fit, dict)
        and all(
            isinstance(fit.get(k), str) and fit[k] == r.get(k) == parent.get(k)
            for k in ("base", "base_revision")
        )
        and choice.get("parent") == parent["adapter_sha256"]
        and choice.get("plan_sha256") == fit.get("binding") == digest(fit_plan)
        and r["adapter_sha256"] == fit["adapter_sha256"]
        and r["validation"] == fit["validation"]
        and r["dialogue_validation"] == fit["dialogue_validation"]
    )
    # Rebuild the training order with the versioned data, once per arm.
    if arm not in designs:
        designs[arm] = adaptation.inputs(arm, selection, check)[3]
    args = argparse.Namespace(size=size, arm=arm, expected_sha256=choice["parent"])
    if arm in binding_training.DISPUTE_ARMS:
        require(
            digest(designs[arm]["dispute_overlap"])
            == r.get("dispute_audit_sha256")
            == parent.get("dispute_audit_sha256")
        )
    if arm in binding_training.ALL_ARMS:
        require(
            digest(designs[arm]["binding_overlap"])
            == r.get("binding_audit_sha256")
            == parent.get("binding_audit_sha256")
        )
    if arm in adaptation.CONTEXT_ARMS:
        objective = {
            "bindings_context": "bio_token_plus_context",
            "bindings_token": "bio_token",
            "bindings_rate": "bio_token",
            "bindings_focus": "bio_token_plus_focus",
            "disputes_token": "bio_token",
            "roles_token": "bio_token",
            "roles_row": "bio_row",
            "roles_context": "bio_token_plus_context",
        }[arm]
        require(
            digest(designs[arm]["overlap"])
            == r.get("input_audit_sha256")
            == parent.get("input_audit_sha256")
        )
    else:
        objective = "bio_plus_weighted_reason" if arm.endswith("_reason") else "bio"
    require(fit.get("loss_objective") == objective)
    plan = adaptation.recipe(args, selection, designs[arm])
    # Fit and comparison may happen on different machines. The fit and
    # reloaded score must agree. Do not export environment data.
    for k in ("limits", "python", "hardware", "runtime"):
        require(k in r and k in fit_plan and fit_plan[k] == r[k])
        plan[k] = r[k]
    require(digest(plan) == fit["binding"])
    require(
        choice
        == challengers.continuation_binding(
            {"experiment": {"adaptation": plan, "binding": fit["binding"]}}, fit["binding"], size
        )
    )


def selection_id(choice):
    require(
        isinstance(choice, dict)
        and choice.get("supplement") is True
        and choice.get("epochs") == 4
        and choice.get("seed") == SEED
        and type(choice.get("epoch")) is int
        and 1 <= choice["epoch"] <= 4
    )
    return {
        k: pin(choice.get(k))
        for k in ("validation_sha256", "train_sha256", "validation_review_sha256")
    }


def compare(parents, fits, check, *, suite="all"):
    from research.pack import clean_limits

    require(suite in {"all", "roles", "bindings", "disputes"})
    parents, fits = list(parents), list(fits)
    matched_headers(parents, fits, suite)
    with_roles = suite in {"roles", "bindings", "disputes"}
    added = bindings.reviewed() if suite in {"bindings", "disputes"} else None
    current = disputes.reviewed() if suite == "disputes" else None
    dispute_id = binding_id = None
    runs = {}
    designs = {}
    ids = None
    digest_by_kind = {}
    reference = {}
    audit_id = None
    for r, fit in [(p, None) for p in parents] + list(fits):
        check()
        require(isinstance(r, dict) and (fit is None or isinstance(fit, dict)))
        require(isinstance(r.get("python"), str) and re.fullmatch(r"3\.11\.[0-9]+", r["python"]))
        require(type(r.get("peak_mib")) is int and r["peak_mib"] > 0)
        size = r.get("size")
        rules = size == "rules"
        require(
            size in (*MODELS, "rules")
            and r.get("scope") == "development"
            and r.get("suite") == suite
        )
        require(
            r.get("edition") == privacy.lineage()
            and "decoder" in r
            and r["decoder"] == (None if rules else CONTEXT_CONFIG)
        )
        limits = clean_limits(r.get("limits"))
        if rules not in digest_by_kind:
            digest_by_kind[rules] = challengers.code(rules)
        require(r.get("implementation") == digest_by_kind[rules])
        record = {
            "evidence_sha256": digest(r),
            "implementation": r["implementation"],
            "python": r["python"],
            "peak_mib": r["peak_mib"],
            "limits": limits,
            **results(r, rules),
        }
        if with_roles:
            record.update(role_results(r, rules))
        if added is not None:
            require(r.get("binding_edition") == bindings.lineage())
            stats = r.get("bindings")
            require(isinstance(stats, dict) and isinstance(stats.get("groups"), dict))
            verified = binding_scores.summary(added["validation"], stats["groups"], rules)
            require(digest(verified) == digest(stats))
            record["bindings"] = verified
        if current is not None:
            require(r.get("dispute_edition") == disputes.lineage())
            stats = r.get("disputes")
            require(isinstance(stats, dict))
            verified = dispute_scores.summary(
                current["validation"], stats.get("observations"), rules
            )
            require(digest(verified) == digest(stats))
            record["disputes"] = verified
        key = size
        require("adapter_sha256" in r)
        if rules:
            require(fit is None and r["adapter_sha256"] is None)
        else:
            name, base = expected_base(size)
            require(r.get("base") == name and r.get("base_revision") == base)
            choice = section(r, "selection")
            source = selection_id(choice)
            if ids is None:
                train, val = challengers.validation(choice, check)
                if with_roles:
                    from research import edge

                    from .role_overlap import complete

                    split = roles.reviewed()
                    items = edge.reviewed_rows()
                    prior = privacy.reviewed()
                    audit_id = digest(complete(split, train, val, items, prior))
                    if added is not None:
                        earlier = {
                            "train": [*train, *items, *prior["train"]],
                            "validation": [*val, *prior["validation"]],
                        }
                        binding_id = digest(binding_overlap.audit(added, earlier, split))
                        if current is not None:
                            check()
                            dispute_id = digest(
                                dispute_overlap.audit(current, earlier, split, added)
                            )
                ids = source
            if with_roles:
                require(r.get("input_audit_sha256") == audit_id)
            if added is not None:
                require(r.get("binding_audit_sha256") == binding_id)
            if current is not None:
                require(r.get("dispute_audit_sha256") == dispute_id)
            require(source == ids)
            check_validation(section(r, "validation"))
            record.update(
                validation=r["validation"],
                adapter_sha256=pin(r["adapter_sha256"]),
                base=name,
                base_revision=base,
                parent_epoch=choice["epoch"],
            )
            if fit is None:
                require(set(choice) == set(source) | {"epoch", "epochs", "seed", "supplement"})
                reference[size] = r
            else:
                require(size in reference)
                verified_fit(r, reference[size], fit, designs, check)
                key += "/" + choice["arm"]
                record.update(plan_sha256=pin(choice["plan_sha256"]), parent=pin(choice["parent"]))
        require(key not in runs)
        runs[key] = record
    require("rules" in runs and ids is not None)
    for rules, initial in digest_by_kind.items():
        require(initial == challengers.code(rules))
    extra = {}
    if added is not None:
        paired = {}
        natural_pairs = {}
        for key, r in runs.items():
            if "/" not in key:
                continue
            size, arm = key.split("/")
            for baseline in controls(size, arm):
                check()
                if current is not None:
                    natural_pairs[key + " minus " + baseline] = dispute_scores.paired(
                        current["validation"],
                        r["disputes"]["observations"],
                        runs[baseline]["disputes"]["observations"],
                        check=check,
                    )
                paired[key + " minus " + baseline] = binding_scores.paired(
                    added["validation"],
                    r["bindings"]["groups"],
                    runs[baseline]["bindings"]["groups"],
                    check=check,
                )
        extra = {
            "binding_edition": bindings.lineage(),
            "binding_audit_sha256": binding_id,
            "paired_bindings": paired,
        }
        if current is not None:
            extra.update(
                dispute_edition=disputes.lineage(),
                dispute_audit_sha256=dispute_id,
                paired_disputes=natural_pairs,
            )
    return {
        **extra,
        "scope": "development-only",
        "seed": SEED,
        "comparison_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "contrasts": privacy.lineage(),
        "ownership_sha256": ownership.PIN,
        "retired_sha256": frontier.DATA_SHA,
        **(
            {"role_edition": roles.lineage(), "suite": suite, "input_audit_sha256": audit_id}
            if with_roles
            else {}
        ),
        "inputs": ids,
        "schedules": designs,
        "runs": runs,
    }


def read_payload(path, limit):
    """Read bounded local evidence without following links or waiting on a pipe."""

    def opener(name, flags):
        return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)

    try:
        require(not path.is_symlink() and path.is_file())
        with open(path, "rb", opener=opener) as handle:
            info = os.fstat(handle.fileno())
            require(stat.S_ISREG(info.st_mode) and info.st_size <= limit)
            raw = handle.read(limit + 1)
    except OSError:
        raise ValueError("unreadable evidence") from None
    require(len(raw) <= limit)
    return raw


def read(path):
    record = strict_json(read_payload(path, 2**21))
    require(isinstance(record, dict))
    return record


def main():
    from research.pack import offline
    from research.resources import check_pressure, single_job

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--suite", choices=("all", "roles", "bindings", "disputes"), default="all")
    parser.add_argument("--parent", action="append", type=Path, required=True)
    parser.add_argument(
        "--fit", action="append", nargs=2, metavar=("RUN", "REPORT"), type=Path, default=[]
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    vacant(args.output)
    if len(args.parent) > 1 + len(MODELS) or len(args.fit) > len(CONTINUATIONS) * len(
        arms(args.suite)
    ):
        parser.error("too many comparisons")
    with single_job():
        offline()
        check_pressure()

        report = compare(
            [read(p) for p in args.parent],
            [(read(p), read(q)) for p, q in args.fit],
            check_pressure,
            suite=args.suite,
        )
        write_new(args.output, report)


if __name__ == "__main__":
    main()
