"""Public development tables must not mix fits, validation records or scorer editions."""

import unittest
from contextlib import ExitStack
from unittest.mock import patch

from evaluation import privacy_compare as report
from research.corpus import digest


class ComparisonTests(unittest.TestCase):
    def test_pair_totals_keep_both_sides_and_false_edits_separate(self):
        row = {
            "pairs": 2,
            "rows": 4,
            "returned": 3,
            "refused": 1,
            "change": 2,
            "keep": 2,
            "change_right": 1,
            "change_returned": 1,
            "keep_returned": 2,
            "focus_right": 2,
            "keep_right": 1,
            "changed_keep": 1,
            "exact": 2,
            "both_exact": 1,
            "both_focus_right": 1,
            "both_returned": 1,
            "probed": 1,
            "exposed": 0,
            "controls": 2,
            "controls_returned": 2,
            "untouched_controls": 1,
            "overedited": 1,
            "marks": 2,
            "returned_marks": 1,
            "covered_marks": 1,
            "raw_scored": 4,
            "raw_tp": 1,
            "raw_fn": 1,
            "raw_exact": 2,
            "both_raw_exact": 0,
            "secret": "omit",
        }
        out = report.contrasts(row, False, 2)
        self.assertNotIn("secret", out)
        self.assertEqual(out["exposed"], 0)
        with self.assertRaises(ValueError):
            report.contrasts(dict(row, raw_refused=2, raw_scored=2), False, 2)
        for k, bad in (
            ("raw_scored", 3),
            ("raw_fn", 0),
            ("both_exact", 2),
            ("raw_exact", 3),
            ("returned", 4),
            ("refused", True),
            ("controls_returned", 3),
            ("changed_keep", 2),
            ("focus_right", 0),
            ("change_returned", 2),
            ("keep_returned", 1),
            ("links_right", 1),
            ("exposed", 2),
            ("exposed", 1),
            ("probed", 2),
            ("incomplete", 1),
            ("non_mention_overwritten", 2),
            ("exact", 1.0),
            ("both_returned", 0),
            ("keep_right", -1),
        ):
            with self.subTest(name=k), self.assertRaises(ValueError):
                report.contrasts(dict(row, **{k: bad}), False, 2)

    def test_pair_losses_cannot_exceed_the_failed_rows(self):
        # All twelve returns are in six complete pairs. Seven exact rows
        # force at least one entirely correct pair.
        record = {
            "pairs": 10,
            "rows": 20,
            "returned": 12,
            "refused": 8,
            "both_returned": 6,
            "change": 20,
            "change_returned": 12,
            "exact": 7,
        }
        report.contrasts(dict(record, both_exact=1), True, 10)
        raw = dict(record, both_exact=1, marks=20, raw_scored=20, raw_fn=20, raw_exact=1)
        with self.assertRaises(ValueError):
            report.contrasts(raw, False, 10)
        report.contrasts(dict(raw, raw_tp=1, raw_fn=19), False, 10)
        with self.assertRaises(ValueError):
            report.contrasts(record, True, 10)
        with self.assertRaises(ValueError):
            report.contrasts(dict(record, both_exact=1, focus_right=7, change_right=7), True, 10)
        role = {
            "rows": 1,
            "returned": 1,
            "change": 1,
            "change_returned": 1,
            "marks": 1,
            "raw_scored": 1,
            "raw_exact": 1,
            "raw_fn": 1,
        }
        with self.assertRaises(ValueError):
            report.role_counts(role, False, n=1, keep=0)

    def test_pairs_require_two_correct_focuses(self):
        base = {
            "rows": 2,
            "pairs": 1,
            "keep": 1,
            "change": 1,
            "keep_returned": 1,
            "change_returned": 1,
            "returned": 2,
            "exact": 2,
            "both_returned": 1,
            "both_exact": 1,
        }
        with self.assertRaises(ValueError):
            report.contrasts(dict(base, both_focus_right=1), True, 1)
        complete = dict(base, keep_right=1, change_right=1, focus_right=2)
        with self.assertRaises(ValueError):
            report.contrasts(complete, True, 1)
        report.contrasts(dict(complete, both_focus_right=1), True, 1)

    def test_topic_denominators_survive_and_owner_pairs_are_consistent(self):
        from research import privacy

        validation = [r for r, _ in privacy.proposals() if r["split"] == "validation"]
        pairs = report.challengers.context_scores(validation, None, lambda: None)
        data = {
            "pairs": pairs,
            "retired": {
                "suite": report.frontier.DATA_SHA,
                "scope": "development-after-disclosure",
                "counts": {},
            },
            "dialogue_validation": {},
            "ownership": {},
        }
        for lang in report.GROUPS:
            n = 3 if lang == "all" else 1
            data["retired"]["counts"][lang] = {
                "cases": 80 * n,
                "eligible": 74 * n,
                "required": 6 * n,
            }
        # Use the real case partitions and ambiguous spans, including
        # views for which ownership can only be inferred from the speakers.
        from evaluation import attribution, ownership

        data["dialogue_validation"] = attribution.compare(validation_only=True)
        data["ownership"] = ownership.compare()
        out = report.results(data, True)
        self.assertEqual(out["topics"]["repeat"]["links"], 12)
        for name in report.privacy.TOPICS:
            self.assertEqual(out["topics"][name], report.select(pairs[name], report.CONTRAST))
        for section in ("dialogues", "ownership"):
            counts = out["all"][section]
            self.assertEqual(
                counts["ambiguous_returned"],
                counts["ambiguous_kept"] + counts["ambiguous_overwritten"],
            )
            self.assertGreater(counts["link_cases_returned"], 0)
        # Also exercise the detector path and every per-topic RAW column.
        from unittest.mock import Mock

        model = Mock()
        model.detect.return_value = []
        scored = report.challengers.context_scores(validation, model, lambda: None)
        tagged = dict(data, pairs=scored)
        for name, arm in (("ownership", "learned"), ("dialogue_validation", "greedy")):
            tagged[name] = {lang: {arm: items["rules"]} for lang, items in data[name].items()}
        report_raw = report.results(tagged, False)
        for topic in report.privacy.TOPICS:
            for metric in report.RAW.split():
                self.assertEqual(report_raw["topics"][topic][metric], scored[topic][metric])
        # Swapping two topics preserves the overall counts.
        swapped = dict(pairs, age=pairs["amount"], amount=pairs["age"])
        with self.assertRaises(ValueError):
            report.results(dict(data, pairs=swapped), True)
        base = data["ownership"]["all"]["rules"]
        for bad in (
            {"exact": 37},
            {"follow_link_right": 31},
            {"ambiguous_returned": 0, "ambiguous_kept": 0},
            {"ambiguous_overwritten": 13},
            {"probed_returns": 0, "exposed": 1},
            {"link_cases_returned": 0},
            {"follow_returned": 0},
            {"both_returned": 0},
            {"both_link_cases_right": 31},
            {"both_follow_right": 0, "follow_link_right": 0},
            {"non_mention_overwritten": 72},
            {"returned": 0, "refused": 72, "link_cases_right": 1},
            {"returned": 0, "refused": 72, "ambiguous_kept": 1},
        ):
            # Check the inequalities without relying on cross-language sums.
            data["ownership"]["all"]["rules"] = dict(base, **bad)
            with patch.object(report, "same_totals"), self.assertRaises(ValueError):
                report.results(data, True)

    def test_evidence_files_have_a_bounded_regular_object(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "result"
            data.write_text('{"suite":"roles"}')
            self.assertEqual(report.read(data), {"suite": "roles"})
            link = root / "link"
            link.symlink_to(data)
            for bad in (root, link, root / "missing"):
                with self.assertRaises(ValueError):
                    report.read(bad)
            for raw in ("[]", "null", '{"bad":2,"bad":1}', " " * 2**21 + "{}"):
                data.write_text(raw)
                with self.assertRaises(ValueError):
                    report.read(data)

    def test_missing_results_and_incomplete_selections_fail_with_the_same_error(self):
        for r in (
            None,
            {},
            {"retired": []},
            {
                "retired": {
                    "scope": "development-after-disclosure",
                    "suite": report.frontier.DATA_SHA,
                },
                "pairs": None,
            },
        ):
            with self.assertRaises(ValueError):
                report.results(r, False)
        for selection in (
            None,
            {},
            [],
            {"supplement": True, "epochs": 4, "seed": 1729, "epoch": 3},
        ):
            with self.assertRaises(ValueError):
                report.selection_id(selection)

    def test_language_or_topic_discrepancies_reject_even_when_exact_counts_agree(self):
        report.same_totals({"exact": 1, "refused": 1}, [{"exact": 1}, {"refused": 1}])
        with self.assertRaises(ValueError):
            report.same_totals({"exact": 1}, [{"exact": 1}, {"refused": 1}])

    def test_rebuilt_training_schedule_and_reloaded_metrics_are_bound(self):
        # Mock only the costly generator. Keep the real continuation verifier.
        from research import adaptation, privacy

        pin = "a" * 64
        selection = {"seed": 1729, "epoch": 3}
        base = {"base": "name", "base_revision": "revision"}
        parent = {**base, "adapter_sha256": pin, "selection": selection}
        design = {"arm": "pairs_reason", "updates": 1440}
        plan = {
            "size": "mbert",
            "selection": selection,
            "scope": "development-continuation-v5",
            "schedule": design,
            "parent_sha256": pin,
            "decoder": report.CONTEXT_CONFIG,
            "seed": 1729,
            "context_edition": privacy.lineage(),
            "hardware": {},
            "runtime": {},
            "python": "3.11.9",
            "limits": {},
        }
        binding = digest(plan)
        fit = {
            **base,
            "loss_objective": "bio_plus_weighted_reason",
            "binding": binding,
            "plan": plan,
            "validation": {"exact": 18},
            "dialogue_validation": {"all": {}},
            "adapter_sha256": "b" * 64,
        }
        r = {
            k: v
            for k, v in plan.items()
            if k in ("hardware", "limits", "runtime", "python", "size")
        }
        r.update(base)
        r.update({k: fit[k] for k in ("validation", "dialogue_validation", "adapter_sha256")})
        r["selection"] = dict(selection, parent=pin, arm="pairs_reason", plan_sha256=binding)
        with (
            patch.object(adaptation, "inputs", return_value=(None, None, None, design)) as schedule,
            patch.object(adaptation, "recipe", return_value=dict(plan)) as recipe,
        ):
            designs = {}
            report.verified_fit(r, parent, fit, designs, lambda: None)
            schedule.assert_called_once()
            self.assertEqual(designs, {"pairs_reason": design})
            for changed in (
                dict(fit, validation={"exact": 19}),
                dict(fit, loss_objective="bio"),
                dict(fit, base_revision="different"),
                dict(fit, dialogue_validation={}),
                dict(fit, adapter_sha256="c" * 64),
            ):
                with self.assertRaises(ValueError):
                    report.verified_fit(r, parent, changed, designs, lambda: None)
            with self.assertRaises(ValueError):
                report.verified_fit(
                    r, dict(parent, adapter_sha256="0" * 64), fit, designs, lambda: None
                )
            recipe.return_value = dict(plan, schedule=dict(design, updates=1441))
            with self.assertRaises(ValueError):
                report.verified_fit(r, parent, fit, designs, lambda: None)

    def test_role_parent_and_three_fits_bind_schedule_training_and_output(self):
        self._check_context_runs("roles")

    def test_binding_comparison_requires_matched_controls_and_verified_outcomes(self):
        self._check_context_runs("bindings")

    def test_dispute_comparison_requires_verified_pairs_and_older_controls(self):
        self._check_context_runs("disputes")

    def _check_context_runs(self, suite):
        from evaluation import (
            binding_overlap,
            binding_scores,
            dispute_overlap,
            dispute_scores,
            role_overlap,
        )
        from research import (
            adaptation,
            binding_training,
            bindings,
            disputes,
            edge,
            privacy,
            role_training,
            roles,
        )
        from research.resources import THREADS

        audit = {"prior": 16425}
        selection = dict.fromkeys(
            ("train_sha256", "validation_sha256", "validation_review_sha256"), "c" * 64
        )
        selection.update(supplement=True, epoch=3, epochs=4, seed=1729)
        rules = {
            "size": "rules",
            "python": "3.11.9",
            "peak_mib": 18,
            "scope": "development",
            "suite": suite,
            "edition": privacy.lineage(),
            "implementation": "stable",
            "decoder": None,
            "adapter_sha256": None,
            "limits": {
                "device": "cpu",
                "threads": dict.fromkeys(THREADS, "1"),
                "monitor_swap": True,
                "nice": 19,
                "reserve_override_gib": None,
            },
        }
        parent = dict(
            rules,
            size="mbert",
            decoder=report.CONTEXT_CONFIG,
            selection=selection,
            base="name",
            base_revision="revision",
            input_audit_sha256=digest(audit),
            adapter_sha256="a" * 64,
            validation={"exact": 19},
            dialogue_validation={},
            hardware={},
            runtime={},
            python="3.11.9",
        )
        fits = []
        plans = {}
        binding_id = {"members": 19257}
        validation = []
        arms = role_training.ARMS
        objectives = ("bio_row", "bio_token", "bio_token_plus_context")
        disputed = {"train": [], "validation": []}
        audit_disputes = {"private": 468}
        if suite in {"bindings", "disputes"}:
            validation = [
                r for ex in bindings.proposals() for r, _ in ex if r["split"] == "validation"
            ]
            for result, baseline in ((rules, True), (parent, False)):
                counts = {}
                for g in bindings.siblings(validation):
                    r = g[0]
                    c = {
                        "rows": 4,
                        "marks": 4 * len(r["spans"]),
                        "returned": 4,
                        "exposed": 4,
                        "incomplete": 4,
                    }
                    if c["marks"] == 4:
                        c["keep"] = 4
                    if r["scope"] == "detector_only":
                        c["other_return"] = 4
                    if not baseline:
                        c["raw_scored"] = 4
                    counts[r["group"]] = c
                result.update(
                    binding_edition=bindings.lineage(),
                    bindings=binding_scores.summary(validation, counts, baseline),
                )
            parent["binding_audit_sha256"] = digest(binding_id)
            arms = ("roles_token", *binding_training.ARMS)
            objectives = (
                "bio_token",
                "bio_token",
                "bio_token_plus_context",
                "bio_token",
                "bio_token_plus_focus",
            )
        if suite == "disputes":
            disputed["validation"] = [
                r for ex in disputes.proposals() for r, _ in ex if r["split"] == "validation"
            ]
            for result, baseline in ((rules, True), (parent, False)):
                evidence = {}
                for row in disputed["validation"]:
                    marks = len(row["spans"])
                    c = {"rows": 1, "exact": 1, "returned": 1}
                    if marks:
                        c["marks"] = marks
                    if any(f["kind"] == "KEEP" for f in row["focuses"]):
                        c["keep"] = 1
                    if not baseline:
                        c.update(raw_exact=1, raw_boundaries=1, raw_scored=1)
                        if marks:
                            c["raw_marks_right"] = marks
                    evidence[row["id"]] = c
                result.update(
                    dispute_edition=disputes.lineage(),
                    disputes=dispute_scores.summary(disputed["validation"], evidence, baseline),
                )
            parent["dispute_audit_sha256"] = digest(audit_disputes)
            arms = ("roles_token", "bindings_token", "disputes_token")
            objectives = ("bio_token",) * 3
        for i, (arm, obj) in enumerate(zip(arms, objectives, strict=True)):
            paired = arm in binding_training.ALL_ARMS
            design = {
                "arm": arm,
                "objective": (binding_training if paired else role_training).objective(arm),
                "edition": roles.lineage(),
                "overlap": audit,
            }
            if paired:
                design.update(binding_edition=bindings.lineage(), binding_overlap=binding_id)
            if arm == "disputes_token":
                design.update(dispute_edition=disputes.lineage(), dispute_overlap=audit_disputes)
            plan = {
                k: parent[k]
                for k in ("size", "limits", "decoder", "selection", "runtime", "hardware", "python")
            }
            plan.update(
                seed=1729,
                schedule=design,
                scope="development-disputes-v1"
                if arm == "disputes_token"
                else "development-bindings-v1"
                if paired
                else "development-roles-v1",
                context_edition=privacy.lineage(),
                parent_sha256=parent["adapter_sha256"],
            )
            if arm == "bindings_rate":
                plan["adapter_lr"] = binding_training.PEAK_RATE
            plans[arm] = plan
            choice = dict(
                selection, arm=arm, parent=parent["adapter_sha256"], plan_sha256=digest(plan)
            )
            r = dict(parent, selection=choice, adapter_sha256=str(i) * 64)
            fit = {
                "plan": plan,
                "binding": digest(plan),
                "loss_objective": obj,
                "base": r["base"],
                "base_revision": r["base_revision"],
                "adapter_sha256": r["adapter_sha256"],
                "validation": r["validation"],
                "dialogue_validation": r["dialogue_validation"],
            }
            fits.append((r, fit))
        patches = (
            (report.challengers, "code", {"return_value": "stable"}),
            (report.challengers, "validation", {"return_value": ([], [])}),
            (report, "expected_base", {"return_value": ("name", "revision")}),
            (report, "results", {"return_value": {}}),
            (report, "role_results", {"return_value": {}}),
            (report, "check_validation", {}),
            (edge, "reviewed_rows", {}),
            (privacy, "reviewed", {"return_value": {"train": [], "validation": []}}),
            (roles, "reviewed", {}),
            (bindings, "reviewed", {"return_value": {"validation": validation}}),
            (binding_overlap, "audit", {"return_value": binding_id}),
            (dispute_overlap, "audit", {"return_value": audit_disputes}),
            (disputes, "reviewed", {"return_value": disputed}),
            (role_overlap, "complete", {"return_value": audit}),
            (
                adaptation,
                "inputs",
                {"side_effect": lambda arm, *args: (None, None, None, plans[arm]["schedule"])},
            ),
            (
                adaptation,
                "recipe",
                {"side_effect": lambda args, *rest: dict(plans[args.arm])},
            ),
        )
        with ExitStack() as stack:
            for target, attr, kwargs in patches:
                stack.enter_context(patch.object(target, attr, **kwargs))
            with (
                patch.object(report.challengers, "validation") as prepare,
                patch.object(adaptation, "inputs") as inputs,
            ):
                for field in ("hardware", "runtime", "python", "limits"):
                    changed = "3.11.1" if field == "python" else {"changed": True}
                    with self.subTest(field=field), self.assertRaises(ValueError):
                        report.compare(
                            [rules, dict(parent, **{field: changed})],
                            fits,
                            lambda: None,
                            suite=suite,
                        )
                    record, fit = fits[0]
                    forged = (
                        dict(record, **{field: changed}),
                        dict(fit, plan=dict(fit["plan"], **{field: changed})),
                    )
                    with self.assertRaises(ValueError):
                        report.compare(
                            [rules, parent], [forged, *fits[1:]], lambda: None, suite=suite
                        )
                missing = [(r, f) for r, f in fits if r["selection"]["arm"] != "roles_token"]
                with self.assertRaises(ValueError):
                    report.compare([rules, parent], missing, lambda: None, suite=suite)
                parent_no_env = {
                    k: v for k, v in parent.items() if k not in ("hardware", "runtime")
                }
                null_fits = [
                    (
                        dict(r, hardware=None, runtime=None),
                        dict(f, plan=dict(f["plan"], hardware=None, runtime=None)),
                    )
                    for r, f in fits
                ]
                with self.assertRaises(ValueError):
                    report.compare([rules, parent_no_env], null_fits, lambda: None, suite=suite)
                prepare.assert_not_called()
                inputs.assert_not_called()
            for trials in ([], fits, fits[::-1]):
                result = report.compare([rules, parent], trials, lambda: None, suite=suite)
                self.assertEqual(result["input_audit_sha256"], digest(audit))
                self.assertEqual(len(result["runs"]), 2 + len(trials))
                for key in ("peak_mib", "python", "limits"):
                    for run in result["runs"].values():
                        self.assertEqual(run[key], rules[key])
                for field in (
                    "base",
                    "base_revision",
                    "selection",
                    "validation",
                    "adapter_sha256",
                    "input_audit_sha256",
                    "binding_audit_sha256",
                    "dispute_audit_sha256",
                ):
                    if field not in parent:
                        continue
                    with self.assertRaises(ValueError):
                        report.compare(
                            [rules, {k: v for k, v in parent.items() if k != field}],
                            [],
                            lambda: None,
                            suite=suite,
                        )
                for field in (
                    "scope",
                    "suite",
                    "edition",
                    "decoder",
                    "implementation",
                    "adapter_sha256",
                ):
                    with self.assertRaises(ValueError):
                        report.compare(
                            [{k: v for k, v in rules.items() if k != field}, parent],
                            [],
                            lambda: None,
                            suite=suite,
                        )
            if suite == "disputes":
                self.assertEqual(result["dispute_audit_sha256"], digest(audit_disputes))
                self.assertEqual(len(result["paired_disputes"]), 6)
                delta = result["paired_disputes"]["mbert/disputes_token minus mbert/bindings_token"]
                self.assertEqual(delta["group_exact"]["interval95"], [0, 0])
                for incomplete in (fits[1:], fits[::2]):
                    with self.assertRaises(ValueError):
                        report.compare([rules, parent], incomplete, lambda: None, suite=suite)
                for bad in (
                    {"dispute_edition": {}},
                    {"dispute_audit_sha256": "c" * 64},
                    {"disputes": dict(parent["disputes"], counts={})},
                ):
                    with self.assertRaises(ValueError):
                        report.compare([rules, dict(parent, **bad)], [], lambda: None, suite=suite)
            if suite == "bindings":
                self.assertEqual(result["binding_audit_sha256"], digest(binding_id))
                paired = result["paired_bindings"]
                self.assertEqual(len(paired), 12)
                for pilot in ("bindings_rate", "bindings_focus"):
                    self.assertIn("mbert/" + pilot + " minus mbert/bindings_token", paired)
                delta = paired["mbert/bindings_context minus mbert/bindings_token"]
                self.assertEqual(delta["pipeline"]["group_exact"]["interval95"], [0, 0])
                for incomplete in (fits[1:], fits[::2], [fits[0], fits[-1]], [fits[0], fits[-2]]):
                    with self.assertRaises(ValueError):
                        report.compare([rules, parent], incomplete, lambda: None, suite=suite)
                for bad in (
                    {"binding_edition": {}},
                    {"binding_audit_sha256": "c" * 64},
                    {"bindings": dict(parent["bindings"], counts={})},
                ):
                    with self.assertRaises(ValueError):
                        report.compare([rules, dict(parent, **bad)], [], lambda: None, suite=suite)
            for r, fit in fits:
                for row, changed in (
                    (dict(r, suite="all"), fit),
                    (dict(r, input_audit_sha256="0" * 64), fit),
                    (r, dict(fit, loss_objective="other")),
                    (r, dict(fit, base="spliced")),
                    (r, dict(fit, base_revision="spliced")),
                ):
                    with self.assertRaises(ValueError):
                        report.verified_fit(row, parent, changed, {}, lambda: None)

    def test_one_triple_or_two_correct_rows_is_not_a_complete_group(self):
        # Six rows, two of each semantic role, only four exact.
        row = {
            "rows": 6,
            "groups": 2,
            "keep": 2,
            "change": 4,
            "change_returned": 4,
            "controls": 2,
            "controls_returned": 2,
            "keep_returned": 2,
            "untouched_controls": 2,
            "returned": 6,
            "probed": 4,
            "marks": 4,
            "exact": 4,
            "group_returned": 2,
            "raw_scored": 6,
            "raw_exact": 6,
            "raw_tp": 4,
            "group_raw_exact": 2,
        }
        refused_raw = dict(row, raw_refused=1, raw_scored=5, raw_exact=5, group_raw_exact=1)
        with self.assertRaises(ValueError):
            report.role_counts(refused_raw, False, n=6, keep=2, width=3)
        for group_exact in (0, 1):
            v = report.role_counts(dict(row, group_exact=group_exact), False, n=6, keep=2, width=3)
            self.assertEqual(v["group_exact"], group_exact)
        for k, value in (
            ("group_exact", 2),
            ("group_raw_exact", 1),
            ("groups", 3),
            ("change_returned", 3),
            ("exposed", 3),
            ("controls_returned", 1),
            ("raw_scored", False),
        ):
            with self.subTest(k=k), self.assertRaises(ValueError):
                report.role_counts(dict(row, **{k: value}), False, n=6, keep=2, width=3)

    def test_role_margins_and_quantities_bind_all_outputs(self):
        from copy import deepcopy

        from research import roles

        raw = {}
        for lang in report.GROUPS:
            n = 48 if lang == "all" else 16
            raw[lang] = {
                "rows": n * 9,
                "refused": n * 9,
                "keep": n * 3,
                "controls": n * 3,
                "change": n * 6,
                "marks": n * 6,
                "groups": n * 4,
            }
            for topic, labels in roles.KINDS.items():
                m = n * len(labels)
                k = n * labels.count("KEEP")
                name = topic if lang == "all" else lang + "/" + topic
                raw[name] = {
                    "rows": m,
                    "groups": n,
                    "refused": m,
                    "keep": k,
                    "controls": k,
                    "change": m - k,
                    "marks": m - k,
                }
        for label in ("KEEP", "AGE", "ID", "PERSON", "MONEY"):
            n = 144 if label in ("KEEP", "ID") else 48
            k = n if label == "KEEP" else 0
            raw["role/" + label] = {
                "rows": n,
                "refused": n,
                "keep": k,
                "change": n - k,
                "controls": k,
                "marks": n - k,
            }
        score = {
            "roles": raw,
            "role_edition": roles.lineage(),
            "quantities": {
                "cases": 36,
                "refused": 36,
                "refused_residual": 35,
                "refused_age": 1,
                "languages": {
                    k: {
                        "cases": 12,
                        "refused": 12,
                        "refused_residual": 12 - int(k == "es"),
                        "refused_age": int(k == "es"),
                    }
                    for k in report.LANGUAGES
                },
            },
        }
        summary = report.role_results(score, True)
        for field, value in (
            ("raw_refused", 0),
            ("raw_flagged_MONEY", 0),
            ("languages", None),
            ("languages", {**score["quantities"]["languages"], "x": {}}),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                report.role_results(
                    dict(score, quantities=dict(score["quantities"], **{field: value})), True
                )
        for section in ("en/age", "all", "role/ID"):
            bad = deepcopy(score)
            del bad["roles"][section]
            with self.assertRaises(ValueError):
                report.role_results(bad, True)
        self.assertEqual(summary["roles"]["all"]["refused"], 432)
        self.assertEqual(summary["quantities"]["es"]["refused_age"], 1)
        model = deepcopy(score)
        for counter in model["roles"].values():
            counter.update(raw_refused=counter["rows"], raw_fn=counter["marks"])
        q = model["quantities"]
        for item in [q, *q["languages"].values()]:
            n = item["cases"]
            item.update(
                raw_flagged_MONEY=n,
                raw_any_flagged=n,
                raw_number_flagged=n,
                returned=item["refused_residual"],
                overedited=item["refused_residual"],
                refused=item["refused_age"],
                refused_residual=0,
            )
        model_summary = report.role_results(model, False)["quantities"]
        with self.assertRaises(ValueError):
            report.role_results(dict(model, quantities=dict(q, raw_flagged_UNKNOWN=0)), False)
        impossible = deepcopy(model)
        data = impossible["quantities"]
        for item in (data, *data["languages"].values()):
            n = item["cases"]
            item.update(
                refused=0,
                refused_age=0,
                unchanged=n,
                overedited=0,
                returned=n,
                raw_refused=n,
                raw_any_flagged=0,
                raw_number_flagged=0,
                raw_flagged_MONEY=0,
            )
        with self.assertRaises(ValueError):
            report.role_results(impossible, False)
        self.assertEqual(model_summary["all"]["raw_flagged_MONEY"], 36)
        self.assertEqual(model_summary["all"]["overedited"], 35)
        self.assertEqual(model_summary["es"]["refused_age"], 1)
        for field, val in (
            ("raw_flagged_ID", 1),
            ("raw_flagged_MONEY", 0),
            ("refused_age", 0),
            ("raw_number_flagged", 33),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                report.role_results(dict(model, quantities=dict(q, **{field: val})), False)
        with self.assertRaises(ValueError):
            report.role_results(dict(score, quantities=q), True)
        for section in ("sv/surface", "en", "age", "role/ID"):
            bad = deepcopy(score)
            bad["roles"][section]["refused"] -= 1
            bad["roles"][section].update(returned=1, change_returned=1)
            with self.assertRaises(ValueError):
                report.role_results(bad, True)
        with self.assertRaises(ValueError):
            report.role_results(
                dict(score, quantities={"cases": 36, "returned": 36, "refused": 36}), True
            )
        with self.assertRaises(ValueError):
            report.role_results(dict(score, role_edition={}), True)
        with self.assertRaises(ValueError):
            report.compare(
                [
                    {
                        "size": "rules",
                        "scope": "development",
                        "suite": "all",
                        "python": "3.11.9",
                        "peak_mib": 32,
                    }
                ],
                [],
                lambda: None,
                suite="roles",
            )

    def test_input_digests_cannot_be_paths_or_free_text(self):
        with self.assertRaises(ValueError):
            report.pin("/private/data.json")
        with self.assertRaises(ValueError):
            report.pin("f" * 65)
        self.assertEqual(report.pin("b" * 64), "b" * 64)

    def test_duplicate_and_inconsistent_parent_runs_are_rejected(self):
        from research import privacy
        from research.resources import THREADS

        rules = {
            "size": "rules",
            "python": "3.11.9",
            "peak_mib": 18,
            "scope": "development",
            "suite": "all",
            "implementation": "stable",
            "edition": privacy.lineage(),
            "decoder": None,
            "adapter_sha256": None,
            "limits": {
                "device": "cpu",
                "threads": dict.fromkeys(THREADS, "1"),
                "monitor_swap": True,
                "nice": 19,
                "reserve_override_gib": None,
            },
        }
        with (
            patch.object(report.challengers, "code", return_value="stable"),
            patch.object(report, "results", return_value={}) as results,
        ):
            with self.assertRaises(ValueError):
                report.compare([rules, dict(rules, implementation="stale")], [], lambda: None)
            results.assert_not_called()
            with self.assertRaises(ValueError):
                report.compare([rules, rules], [], lambda: None)
            results.assert_not_called()
            for bad in (
                {"implementation": "stale"},
                {"python": "3.10.19"},
                {"python": "3.11.bad"},
                {"python": None},
                {"peak_mib": 0},
                {"peak_mib": True},
            ):
                with self.assertRaises(ValueError):
                    report.compare([dict(rules, **bad)], [], lambda: None)
            for change in (
                {"nice": True},
                {"nice": 19, "monitor_swap": False},
                {"reserve_override_gib": -1},
                {"extra": 1},
            ):
                with self.assertRaises(ValueError):
                    report.compare(
                        [dict(rules, limits=dict(rules["limits"], **change))], [], lambda: None
                    )
            results.assert_not_called()
