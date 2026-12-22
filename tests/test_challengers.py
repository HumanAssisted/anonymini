"""Development results keep abstention, exposure, type, pair accuracy and provenance separate."""

import dataclasses
import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from anonymini.schema import Reject, Span
from evaluation import challengers as bench
from research import privacy
from research.corpus import SEED, annotations, digest
from research.review import render_with_replacements


class Development(unittest.TestCase):
    def setUp(self):
        self.inventory = privacy.inventory()

    def rows(self, topic="collection", lang="en", frame=0, split="validation"):
        return [
            privacy.generate(self.inventory, (topic, lang, split), frame, 0, side)[0]
            for side in (True, False)
        ]

    def test_all_topics_with_gold_spans_and_no_identities(self):
        for topic in privacy.TOPICS:
            for lang in ("en", "sv", "es"):
                rows = self.rows(topic, lang, 1)
                known = {r["text"]: annotations(r) for r in rows}
                model = unittest.mock.Mock()
                model.detect.side_effect = known.__getitem__
                stats = bench.context_scores(rows, model, lambda: None)["all"]
                self.assertEqual(
                    [stats[k] for k in ("both_focus_right", "both_exact", "both_raw_exact")],
                    [1] * 3,
                    (topic, lang),
                )
                self.assertEqual(stats["exposed"], 0)
                self.assertEqual(stats["incomplete"], 0)
                self.assertEqual(
                    [c.args for c in model.detect.call_args_list], [(r["text"],) for r in rows]
                )
                raw = json.dumps(stats)
                self.assertNotIn(rows[0]["text"], raw)
                self.assertNotIn("example.org", raw)
        with self.assertRaisesRegex(ValueError, "training"):
            bench.context_scores(self.rows(split="train"), None, lambda: None)

    def test_an_untouched_control_does_not_pass_a_pair_if_the_code_escapes(self):
        rows = self.rows()
        stats = bench.context_scores(rows, None, lambda: None)["all"]
        self.assertEqual(stats["both_exact"], 0)
        self.assertEqual(stats["both_focus_right"], 0)
        self.assertEqual(stats["exposed"], 1)
        self.assertEqual(stats["incomplete"], 1)
        self.assertEqual(stats["untouched_controls"], 1)
        self.assertEqual(stats["keep_right"], 1)
        self.assertEqual(stats["returned"], 2)

    def test_wrong_type_is_not_credited_for_hiding_a_literal(self):
        row = self.rows()[0]
        model = unittest.mock.Mock()
        model.detect.return_value = [dataclasses.replace(annotations(row)[0], kind="PERSON")]
        stats = bench.context_row(row, model)
        self.assertEqual(stats["focus_right"], 0)
        self.assertEqual(stats["raw_fn"], 1)
        self.assertEqual(stats["raw_fp"], 1)
        self.assertEqual(stats["exposed"], 0)
        self.assertEqual(stats["returned"], 1)

    def test_policy_refusals_and_model_errors_are_never_equivalent(self):
        model = unittest.mock.Mock()
        model.detect.side_effect = Reject("size")
        stats = bench.context_scores(self.rows(), model, lambda: None)["all"]
        self.assertEqual(stats["raw_refused"], 2)
        self.assertEqual(stats["refused"], 2)
        self.assertEqual(stats["raw_fn"], 1)
        self.assertEqual(stats["both_exact"], 0)
        model.detect.side_effect = Reject("model")
        with self.assertRaisesRegex(Reject, "model"):
            bench.context_row(self.rows()[0], model)

    def test_continuation_plan_pinned_separately(self):
        with patch.object(privacy, "lineage", return_value={"edition": "A"}):
            plan = {
                "size": "270m",
                "seed": SEED,
                "selection": {"epoch": 4},
                "parent_sha256": "d" * 64,
                "schedule": {"arm": "pairs_reason"},
                "scope": "development-continuation-v5",
                "decoder": bench.CONTEXT_CONFIG,
                "context_edition": privacy.lineage(),
            }
            bound = digest(plan)
            meta = {"experiment": {"binding": bound, "adaptation": plan}}
            self.assertEqual(bench.continuation_binding(meta, bound, "270m")["epoch"], 4)
            for incorrect, size in [("0" * 64, "270m"), (bound, "1b")]:
                with self.assertRaises(ValueError):
                    bench.continuation_binding(meta, incorrect, size)
            plan["schedule"]["arm"] = "replay"
            with self.assertRaises(ValueError):
                bench.continuation_binding(meta, bound, "270m")

    def test_partial_success_never_hides_other_leaks_or_reassigned_links(self):
        for topic, omit in [("repeat", "DETAIL"), ("joint", "JOB"), ("joint", "AGE")]:
            row = self.rows(topic, frame=1)[0]
            spans = list(annotations(row))
            _, values = render_with_replacements(row)
            values = list(values)
            omit_index = next(i for i, s in enumerate(spans) if s.kind == omit)
            spans.pop(omit_index)
            values.pop(omit_index)
            observed = self.partial_trace(row, spans, values)
            self.assertEqual(observed["focus_only_right"], 1)
            self.assertEqual(observed["focus_right"], 0)
            self.assertEqual(observed["incomplete"], 1)
        row = self.rows("repeat")[0]
        _, values = render_with_replacements(row)
        values = list(values)
        values[0] = values[0].replace("_1]", "_2]")
        result = self.partial_trace(row, annotations(row), values)
        self.assertEqual((result["focus_only_right"], result["focus_right"]), (1, 0))
        self.assertEqual((result["links"], result["links_right"]), (1, 0))

    @staticmethod
    def partial_trace(row, spans, values):
        text = row["text"]
        for s, tag in reversed(list(zip(spans, values, strict=True))):
            text = text[: s.start] + tag + text[s.end :]
        trace = ({"turns": [{"text": text}]}, [spans], [values])
        with patch.object(bench, "_trace_draft", return_value=trace):
            return bench.context_row(row, None)

    def test_a_copied_possessive_is_outside_the_focus_edit(self):
        for suffix in ["'s", " 's", "’s"]:
            row = {
                "language": "en",
                "text": "I saw Morgan" + suffix + " bag.",
                "spans": [{"start": 6, "end": 12, "kind": "PERSON"}],
                "focus": {"start": 6, "end": 12, "reason": "IDENTITY", "expected": "[PERSON_1]"},
            }
            result = self.partial_trace(
                row, [Span(6, 12 + len(suffix), "PERSON")], ["[PERSON_1]" + suffix]
            )
            self.assertEqual(result["focus_right"], 1)
            self.assertEqual(result["extra_edits"], 0)
            self.assertEqual(result["exact"], 1)

    def test_non_focus_edit_invalidates_both_kinds_of_focus(self):
        for row in self.rows("collection", frame=1):
            _, values = render_with_replacements(row)
            result = self.partial_trace(
                row, [Span(0, 1, "PERSON"), *annotations(row)], ["[PERSON_1]", *values]
            )
            self.assertEqual(result["focus_only_right"], 1)
            self.assertEqual(result["extra_edits"], 1)
            self.assertEqual(result["focus_right"], 0)

    def test_raw_and_merged_metrics_and_refusal_denominators_are_separate(self):
        for topic in ["repeat", "joint"]:
            rows = self.rows(topic, frame=1)
            model = unittest.mock.Mock()
            model.detect.return_value = []
            stats = bench.context_scores(rows, model, lambda: None)["all"]
            self.assertEqual(stats["raw_scored"], 2)
            self.assertEqual(stats["both_raw_focus_right"], 0)
            self.assertEqual(stats["raw_covered_marks"], 0)
            self.assertEqual(stats["raw_untouched_marks"], stats["marks"])
            self.assertGreater(stats["covered_marks"], 0)
        model.detect.side_effect = lambda text: annotations(
            next(r for r in rows if r["text"] == text)
        )
        with patch.object(bench, "_trace_draft", side_effect=Reject("recognition")):
            stats = bench.context_scores(rows, model, lambda: None)["all"]
        self.assertEqual(stats["both_raw_focus_right"], 1)
        self.assertEqual(stats["both_returned"], 0)
        self.assertEqual(stats["both_exact"], 0)
        self.assertEqual(stats["refused_recognition"], 2)
        self.assertEqual(stats["controls_returned"], 0)

    def test_joint_focus_needs_the_other_clues_and_their_correct_replacements(self):
        rows = self.rows("joint")
        model = unittest.mock.Mock()
        model.detect.side_effect = lambda text: [
            s for row in rows if row["text"] == text for s in annotations(row) if s.kind == "PLACE"
        ]
        stats = bench.context_scores(rows, model, lambda: None)["all"]
        self.assertEqual(stats["both_raw_focus_only_right"], 1)
        self.assertEqual(stats["both_raw_focus_right"], 0)
        self.assertEqual(stats["both_raw_exact"], 0)
        for row, kind in [(rows[0], "JOB"), (rows[0], "AGE"), (self.rows("repeat")[1], "DETAIL")]:
            spans = list(annotations(row))
            _, values = render_with_replacements(row)
            values = list(values)
            index = next(i for i, s in enumerate(spans) if s.kind == kind)
            spans[index] = dataclasses.replace(spans[index], kind="PERSON")
            values[index] = "[PERSON_1]"
            stats = self.partial_trace(row, spans, values)
            self.assertEqual(stats["focus_only_right"], 1)
            self.assertEqual(stats["focus_right"], 0)
            self.assertEqual(stats["incomplete"], 0)
            self.assertEqual(stats["keep_right"] + stats["change_right"], 0)
            self.assertEqual(stats["keep_returned"] + stats["change_returned"], 1)

    def test_refusal_does_not_erase_expected_link_or_control_counts(self):
        rows = self.rows("repeat")
        with patch.object(bench, "_trace_draft", side_effect=Reject("recognition")):
            stats = bench.context_scores(rows, None, lambda: None)["all"]
        self.assertEqual([stats[k] for k in ("links", "keep", "change")], [1, 1, 1])
        self.assertEqual(
            [stats[k] for k in ("links_returned", "keep_returned", "change_returned")], [0, 0, 0]
        )
        row = rows[1]
        _, values = render_with_replacements(row)
        stats = self.partial_trace(
            row, [Span(0, 1, "PERSON"), *annotations(row)], ["[PERSON_1]", *values]
        )
        self.assertEqual(
            (stats["keep_returned"], stats["keep_right"], stats["changed_keep"]), (1, 0, 0)
        )

    def test_plan_binds_version_parent_decoder_and_lineage(self):
        with patch.object(privacy, "lineage", return_value={"edition": "test"}):
            plan = {
                "scope": "development-continuation-v5",
                "size": "270m",
                "seed": SEED,
                "parent_sha256": "a" * 64,
                "schedule": {"arm": "pairs"},
                "decoder": bench.CONTEXT_CONFIG,
                "context_edition": privacy.lineage(),
                "selection": {},
            }
            for key, value in [
                ("scope", "old"),
                ("size", "1b"),
                ("schedule", None),
                ("selection", None),
                ("decoder", {}),
                ("parent_sha256", "a" * 63),
                ("context_edition", {"edition": "old"}),
            ]:
                wrong = {**plan, key: value}
                bound = digest(wrong)
                with (
                    self.subTest(key=key),
                    self.assertRaisesRegex(ValueError, "development continuation"),
                ):
                    bench.continuation_binding(
                        {"experiment": {"adaptation": wrong, "binding": bound}}, bound, "270m"
                    )
            for meta in [None, {}, {"experiment": None}, {"experiment": {"seed": SEED}}]:
                with self.assertRaisesRegex(ValueError, "development continuation"):
                    bench.continuation_binding(meta, "b" * 64, "270m")

    def test_conversation_replay_preflights_without_a_development_suite(self):
        args = Namespace(
            size="mbert", plan_sha256="a" * 64, output=Path("result"), adapter=Path("fake")
        )
        choice = {"arm": "disputes_token"}
        with (
            patch.object(bench, "single_job"),
            patch.object(bench, "budget"),
            patch("research.pack.offline"),
            patch("evaluation.report.pin_replay"),
            patch("research.infer.adapter_files", return_value=nullcontext(args.adapter)),
            patch.object(bench, "preflight_binding_fit", return_value=choice) as first,
            patch.object(bench, "continuation_binding", return_value=choice),
            patch("research.infer.load_pinned", return_value=("example", {})) as load,
        ):
            with bench.participant(args) as (m, selection, _):
                self.assertEqual((m, selection), ("example", choice))
            first.assert_called_once_with(args, replay=True)
            first.side_effect = ValueError("stale")
            with self.assertRaisesRegex(ValueError, "stale"), bench.participant(args):
                self.fail("stale training plan reached the scorer")
            load.assert_called_once()

    def test_development_preflight_is_not_skipped_by_any_suite(self):
        for suite in ("standard", "pairs", "retired", "all", "roles", "bindings", "disputes"):
            args = Namespace(
                size="mbert",
                plan_sha256="a" * 64,
                output=Path("result"),
                suite=suite,
                adapter=Path("fake"),
            )
            with (
                self.subTest(suite=suite),
                patch.object(bench, "single_job"),
                patch.object(bench, "budget"),
                patch("research.pack.offline"),
                patch("evaluation.report.pin_replay"),
                patch("research.infer.adapter_files", return_value=nullcontext(args.adapter)),
                patch.object(
                    bench, "preflight_binding_fit", side_effect=ValueError("stale")
                ) as first,
                patch("research.infer.load_pinned") as load,
            ):
                with self.assertRaisesRegex(ValueError, "stale"), bench.participant(args):
                    self.fail("stale training plan reached the scorer")
                first.assert_called_once_with(args, replay=False)
                load.assert_not_called()

    def test_continuation_rejects_special_files_before_preflight_or_model(self):
        import os

        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(bench, "budget"),
            patch.object(bench, "single_job"),
            patch("research.pack.offline"),
            patch("evaluation.report.pin_replay"),
            patch("research.infer._load") as load,
            patch.object(bench, "preflight_binding_fit") as check,
        ):
            args = Namespace(
                size="mbert",
                adapter=Path(root),
                plan_sha256="f" * 64,
                output=Path("out"),
                suite="disputes",
            )
            path = args.adapter / "adapter.json"
            os.mkfifo(path)
            with self.assertRaises(Reject), bench.participant(args):
                self.fail()
            path.unlink()
            path.symlink_to("missing")
            with self.assertRaises(Reject), bench.participant(args):
                self.fail()
            load.assert_not_called()
            check.assert_not_called()

    def test_rules_offline_before_scoring_and_bounded_on_exit(self):
        with (
            patch("evaluation.diagnostics.single_job"),
            patch("evaluation.diagnostics.budget", return_value=21) as check,
            patch("evaluation.hardware.python_version") as version,
            patch("research.pack.offline") as offline,
        ):
            with bench.participant(Namespace(size=None, output=Path("result"))) as (
                model,
                selection,
                limit,
            ):
                version.assert_called_once()
                offline.assert_called_once()
                check.assert_called_once_with(Path("."), "rules")
                self.assertIsNone(model)
                self.assertIsNone(selection)
                self.assertEqual(limit(), 21)
            self.assertEqual(check.call_count, 3)

    def test_new_results_never_override_the_completed_first_pass(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "results"
            output.write_text("original")
            args = Namespace(
                output=output,
                size=None,
                adapter=None,
                expected_sha256=None,
                suite="retired",
                plan_sha256=None,
            )
            with self.assertRaises(FileExistsError):
                bench.run(args)
            self.assertEqual(output.read_text(), "original")
            args.output = Path(folder) / "fresh"
            args.plan_sha256 = "1" * 64
            with self.assertRaisesRegex(ValueError, "development plan"):
                bench.run(args)
            self.assertFalse(args.output.exists())
