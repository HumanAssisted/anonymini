"""Development results keep abstention, exposure, type, pair accuracy and provenance separate."""

import dataclasses
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from anonymini.schema import Reject
from evaluation import challengers as bench
from research import privacy
from research.corpus import SEED, annotations, digest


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
