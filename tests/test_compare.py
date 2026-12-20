"""Protect denominators, paired comparisons and local adapter isolation."""

import importlib.util
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch

from anonymini.schema import Reject, Span
from evaluation.field import measure
from evaluation.sources import Document, Mark

HAS_MODEL = all(
    importlib.util.find_spec(name) for name in ("torch", "peft", "transformers", "numpy")
)


@unittest.skipUnless(HAS_MODEL, "optional model dependencies")
class ComparisonTests(unittest.TestCase):
    def test_score_rejects_overcount_and_cannot_award_refusal(self):
        from evaluation.compare import check_row, compare_row, rates

        doc = Document("presidio", "en", "Mira waits.", "group", (Mark(0, 4, "PERSON"),))
        model = Mock()
        model.detect.return_value = [Span(0, 4, "PERSON")]
        c, k, r, t = measure(doc, model)
        row = ["presidio", "en", 0, c, k, r, t]
        self.assertEqual(check_row(row)["full"], 1)
        self.assertEqual(c["raw_typed_matches"], 1)
        self.assertEqual(k["PERSON"]["raw_covered"], 1)
        model.detect.side_effect = Reject("size")
        d, j, s, u = measure(doc, model)
        rejected = check_row(["presidio", "en", 0, d, j, s, u])
        self.assertEqual(rates(rejected)["full_per_positive"], 0)
        self.assertIsNone(rates(rejected)["full_per_positive_returned"])
        self.assertEqual(compare_row(c, d)["full_losses"], 1)
        self.assertEqual(compare_row(d, c)["full_gains"], 1)
        self.assertEqual(compare_row(d, c)["both_returned"], 0)
        c["covered"] += 1
        with self.assertRaisesRegex(ValueError, "accounting"):
            check_row(row)

    def test_stratified_intervals_condition_on_clusters(self):
        from evaluation.compare import interval

        old = {"set-a": {1: [6, 3, 3], 2: [6, 3, 0]}, "set-b": {3: [3, 0, 0]}}
        more = {
            name: {k: [3 * x for x in row] for k, row in data.items()} for name, data in old.items()
        }
        result = interval(old)
        self.assertEqual(result, interval(more))
        self.assertEqual(result["groups"], 3)
        self.assertEqual(result["full"], {"difference": 0.4, "percentile_95": [0.4, 0.4]})
        self.assertEqual(result["full_no_probe"]["difference"], 0.2)

    def test_common_returned_and_raw_denominators(self):
        from evaluation.compare import compare_row

        gold = Counter(
            positive=1,
            targets=4,
            returned=1,
            raw_complete=1,
            raw_targets=4,
            raw_typed=3,
            unlabelled_characters=24,
        )
        left = gold + Counter(covered=2, raw_covered=1, raw_typed_matches=1)
        right = gold + Counter(covered=4, raw_covered=3, raw_typed_matches=2, full=1)
        result = compare_row(left, right)
        self.assertEqual(result["both_targets"], 4)
        self.assertEqual(result["raw_typed"], 3)
        self.assertEqual(result["right_matches"], 2)
        left["targets"] += 1
        with self.assertRaisesRegex(ValueError, "unpaired"):
            compare_row(left, right)

    def test_experiment_does_not_relax_resource_limits(self):
        from research.scale import budget

        with (
            patch("research.scale.shutil.disk_usage", return_value=Mock(free=19 * 2**30)),
            self.assertRaisesRegex(SystemExit, "resource limit"),
        ):
            budget(Path("."), "1b")
        with (
            patch("research.scale.resource.getrusage", return_value=Mock(ru_maxrss=9 * 2**30)),
            self.assertRaisesRegex(SystemExit, "resource limit"),
        ):
            budget(Path("."), "1b")

    def test_mismatched_or_missing_1b_digest_stops_before_model_load(self):
        from research.scale import load_experiment

        with self.assertRaisesRegex(Reject, "incompatible_adapter"):
            load_experiment("1b", Path("."), None)

    def test_incomplete_block_cannot_enter_report(self):
        from evaluation.compare import Run
        from evaluation.experiment import read, save

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "0000.json.gz"
            save(p, {"n": 1})
            self.assertEqual(read(p), {"n": 1})
            with self.assertRaisesRegex(ValueError, "block changed"):
                Run.block(Mock(path=p.parent, checks={"files": {p.name: "0" * 64}}), 0)


@unittest.skipUnless(os.environ.get("ANONYMINI_TEST_1B"), "provide the offline 1B adapter")
class IsolationTests(unittest.TestCase):
    def test_1b_is_not_a_cli_checkpoint(self):
        from anonymini.model import checksum, load
        from research.scale import load_experiment

        directory = Path(os.environ["ANONYMINI_TEST_1B"])
        sha = checksum(directory / "adapter.safetensors")
        with self.assertRaisesRegex(Reject, "incompatible_adapter"):
            load(directory, expected_sha256=sha)
        with self.assertRaisesRegex(Reject, "incompatible_adapter"):
            load_experiment("1b", directory, "0" * 64)
