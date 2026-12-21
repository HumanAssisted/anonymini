"""Public development tables must not mix fits, validation records or scorer editions."""

import unittest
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
            "keep_right": 1,
            "changed_keep": 1,
            "exact": 2,
            "both_exact": 1,
            "both_focus_right": 1,
            "both_returned": 1,
            "probed": 1,
            "exposed": 1,
            "controls": 2,
            "controls_returned": 2,
            "untouched_controls": 1,
            "overedited": 1,
            "marks": 2,
            "returned_marks": 1,
            "raw_scored": 4,
            "raw_tp": 1,
            "raw_fn": 1,
            "raw_exact": 2,
            "both_raw_exact": 0,
            "secret": "omit",
        }
        out = report.contrasts(row, False, 2)
        self.assertNotIn("secret", out)
        self.assertEqual(out["exposed"], 1)
        for k, bad in (
            ("raw_scored", 3),
            ("raw_fn", 0),
            ("both_exact", 2),
            ("raw_exact", 3),
            ("returned", 4),
            ("refused", True),
            ("controls_returned", 3),
            ("changed_keep", 2),
            ("exposed", 2),
            ("exact", 1.0),
            ("both_returned", 0),
            ("keep_right", -1),
        ):
            with self.subTest(name=k), self.assertRaises(ValueError):
                report.contrasts(dict(row, **{k: bad}), False, 2)

    def test_language_or_topic_discrepancies_reject_even_when_exact_counts_agree(self):
        report.same_totals({"exact": 1, "refused": 1}, [{"exact": 1}, {"refused": 1}])
        with self.assertRaises(ValueError):
            report.same_totals({"exact": 1}, [{"exact": 1}, {"refused": 1}])

    def test_rebuilt_training_schedule_and_reloaded_metrics_are_bound(self):
        # Mock only the costly generator. Keep the real continuation verifier.
        from research import adaptation, privacy

        pin = "a" * 64
        selection = {"seed": 1729, "epoch": 3}
        parent = {"adapter_sha256": pin, "selection": selection}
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
                "languages": {k: {"cases": 12, "refused": 12} for k in report.LANGUAGES},
            },
        }
        self.assertEqual(report.role_results(score, True)["roles"]["all"]["refused"], 432)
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
                [{"size": "rules", "scope": "development", "suite": "all"}],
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
            "scope": "development",
            "suite": "all",
            "implementation": "stable",
            "edition": privacy.lineage(),
            "decoder": None,
            "adapter_sha256": None,
            "limits": {"device": "cpu", "threads": dict.fromkeys(THREADS, "1")},
        }
        with (
            patch.object(report.challengers, "code", return_value="stable"),
            patch.object(report, "results", return_value={}) as results,
        ):
            with self.assertRaises(ValueError):
                report.compare([rules, dict(rules, implementation="stale")], [], lambda: None)
            self.assertEqual(results.call_count, 1)
            with self.assertRaises(ValueError):
                report.compare([rules, rules], [], lambda: None)
            self.assertEqual(results.call_count, 3)
