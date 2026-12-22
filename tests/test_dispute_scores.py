"""Whole-pair checks on original fictional disputes. A refusal never counts as a rewrite."""

import copy
import unittest
from unittest.mock import Mock, patch

from anonymini.schema import Reject, Span
from evaluation import binding_scores
from evaluation import dispute_scores as score
from research import disputes
from research.corpus import annotations


class DisputeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [r for ex in disputes.proposals() for r, _ in ex if r["split"] == "validation"]
        gold = {r["text"]: annotations(r) for r in cls.rows}
        model = Mock()
        model.detect.side_effect = gold.__getitem__
        cls.oracle = score.score(cls.rows, model, lambda: None)
        cls.calls = model.detect.call_count

    def test_oracle_returns_every_dispute_with_only_text_sent_to_detector(self):
        self.assertEqual(self.calls, 576)
        totals = self.oracle["counts"]
        self.assertEqual(totals["all"]["group_raw_exact"], 288)
        self.assertEqual(totals["all"]["group_exact"], 288)
        self.assertEqual(totals["private"]["exact"], 456)
        self.assertEqual(totals["ordinary"]["exact"], 120)
        self.assertEqual(
            [totals["seed/" + k]["exact"] for k in ("none", "partial", "all")], [328, 78, 50]
        )
        self.assertEqual(totals["correction"]["group_exact"], 36)
        self.assertEqual(totals["all"]["changed_keep"], 0)
        self.assertEqual(totals["all"]["exposed"], 0)
        for lang in ("en", "sv", "es"):
            for topic in disputes.TOPICS:
                self.assertEqual(totals[lang + "/" + topic]["groups"], 12)
        raw = self.oracle["observations"]
        self.assertEqual(len(raw), 576)
        self.assertEqual(score.summary(self.rows, raw, False), self.oracle)
        self.assertTrue(all(type(v) is int for c in raw.values() for v in c.values()))

    def test_preserved_possessive_counts_for_raw_boundaries_but_is_not_a_leak(self):
        for lang, owner in (("en", "my"), ("sv", "min"), ("es", "mi")):
            with self.subTest(lang=lang):
                row = next(
                    r
                    for r in self.rows
                    if r["topic"] == "feature"
                    and r["language"] == lang
                    and r["spans"]
                    and r["text"][r["spans"][0]["start"] :].startswith(owner + " ")
                )
                s = row["spans"][0]
                raw = self.oracle["observations"][row["id"]]
                self.assertEqual((raw["raw_exact"], raw["exact"]), (1, 1))
                m = Mock()
                m.detect.return_value = [Span(s["start"] + len(owner) + 1, s["end"], "DETAIL")]
                measured = binding_scores.measure(row, m)
                self.assertEqual(
                    (measured["raw_exact"], measured["exact"], measured["incomplete"]), (0, 1, 0)
                )
                m.detect.return_value = []
                measured = binding_scores.measure(row, m)
                self.assertEqual(
                    (measured["exact"], measured["exposed"], measured["incomplete"]), (0, 1, 1)
                )

    def test_rule_conflict_on_ordinary_source_invalidates_summary_and_pairing(self):
        row = next(r for r in self.rows if not r["spans"])
        good = self.oracle["observations"]
        baseline = score.deterministic

        def conflict(text, lang):
            return [Span(0, 1, "PERSON")] if text == row["text"] else baseline(text, lang)

        with patch.object(score, "deterministic", side_effect=conflict):
            with self.assertRaisesRegex(ValueError, "rule conflict"):
                score.summary(self.rows, good, False)
            with self.assertRaisesRegex(ValueError, "rule conflict"):
                score.paired(self.rows, good, good)

    def test_paired_unseeded_rows_and_language_counts(self):
        good = self.oracle["observations"]
        other = dict(good)
        m = Mock()
        m.detect.side_effect = Reject("ambiguous")
        for lang in ("en", "sv", "es"):
            r = next(
                x for x in self.rows if x["language"] == lang and score.seed_status(x) == "none"
            )
            other[r["id"]] = {k: v for k, v in binding_scores.measure(r, m).items() if v}
        with patch.object(binding_scores, "DRAWS", 400):
            result = score.paired(self.rows, good, other)
        self.assertEqual(result["seed_none_rows"], self.oracle["counts"]["seed/none"]["rows"])
        self.assertEqual(result["seed/none/exact"]["delta"], 3)
        self.assertEqual(result["seed/none/refused"]["delta"], -3)
        self.assertEqual(result["seed/none/raw_exact"]["delta"], 3)
        self.assertEqual(result["families_in_smallest_stratum"], 2)
        self.assertEqual(result["language_rows"], {"en": 192, "sv": 192, "es": 192})
        for lang in result["language_rows"]:
            self.assertEqual(result[lang + "/group_exact"]["delta"], 1)
            self.assertEqual(result[lang + "/refused"]["delta"], -1)
        for side in ("ordinary", "private"):
            self.assertEqual(result[side + "/changed_keep"]["interval95"], [0, 0])

    def test_control_both_ordinary_values_count_as_one_damaged_row(self):
        row = next(r for r in self.rows if r["topic"] == "linkage" and not r["spans"])
        m = Mock()
        self.assertEqual(len(row["focuses"]), 2)
        for subset in (row["focuses"][:1], row["focuses"][1:], row["focuses"]):
            m.detect.return_value = [Span(f["start"], f["end"], "PERSON") for f in subset]
            c = binding_scores.measure(row, m)
            self.assertEqual((c["keep"], c["raw_changed_keep"], c["raw_reversed"]), (1, 1, 0))
            self.assertFalse(c["raw_exact"])
            self.assertFalse(c["exposed"])

    def test_corrections_with_same_tag_are_not_swapped(self):
        rows = [
            r
            for r in self.rows
            if r["topic"] == "correction"
            and len(r["spans"]) == 2
            and r["spans"][0]["kind"] == r["spans"][1]["kind"]
        ]
        self.assertTrue(rows)
        for row in rows:
            raw = self.oracle["observations"][row["id"]]
            self.assertNotIn("raw_exchanged", raw)
            self.assertEqual(raw["raw_marks_right"], 2)

    def test_exact_pairs_disappear_on_one_refusal_and_bootstrap_resamples_families(self):
        row = next(r for r in self.rows if r["topic"] == "feature" and not r["spans"])
        m = Mock()
        m.detect.side_effect = Reject("ambiguous")
        fail = binding_scores.measure(row, m)
        self.assertEqual(fail["refused"], 1)
        self.assertFalse(fail["exact"])
        self.assertNotIn("changed_keep", fail)
        good = self.oracle["observations"]
        other = dict(good)
        other[row["id"]] = {k: v for k, v in fail.items() if v}
        changed = score.summary(self.rows, other, False)["counts"]
        self.assertEqual(changed["ordinary"]["exact"], 119)
        self.assertEqual(changed["all"]["group_exact"], 287)
        self.assertEqual(changed["ordinary"]["raw_refused"], 1)
        with patch.object(binding_scores, "DRAWS", 400):
            result = score.paired(self.rows, good, other)
        self.assertEqual((result["families"], result["groups"], result["rows"]), (48, 288, 576))
        self.assertEqual(result["group_raw_exact"]["delta"], 1)
        self.assertEqual(result["group_exact"]["delta"], 1)
        self.assertEqual(result["ordinary/refused"]["delta"], -1)
        self.assertEqual(result["private/exact"]["interval95"], [0, 0])
        self.assertLessEqual(result["group_exact"]["interval95"][0], 1)

    def test_reject_missing_substitutions_or_changed_annotations_before_scoring(self):
        model = Mock()
        new = copy.deepcopy(self.rows)
        new[0]["text"] += " changed"
        for rows in (new, self.rows[1:], self.rows[1:] + self.rows[1:2]):
            with self.assertRaisesRegex(ValueError, "validation"):
                score.score(rows, model, lambda: None)
        model.detect.assert_not_called()

    def test_fixed_denominators_with_ordinary_controls_in_some_families_only(self):
        good = self.oracle["observations"]
        other = dict(good)
        m = Mock()
        m.detect.side_effect = Reject("ambiguous")
        for row in self.rows:
            if not row["spans"]:
                result = binding_scores.measure(row, m)
                other[row["id"]] = {k: v for k, v in result.items() if v}
        with patch.object(binding_scores, "DRAWS", 400):
            delta = score.paired(self.rows, good, other)
        self.assertEqual((delta["draws"], delta["seed"]), (400, binding_scores.SEED))
        self.assertEqual((delta["private_rows"], delta["ordinary_rows"]), (456, 120))
        self.assertEqual(delta["ordinary/exact"]["interval95"], [120, 120])
        self.assertEqual(delta["group_exact"]["interval95"], [120, 120])
        self.assertEqual(delta["private/refused"]["interval95"], [0, 0])
        for kind in ("raw_exchanged", "raw_reversed"):
            self.assertEqual(delta[kind]["delta"], 0)

    def test_impossible_raw_and_privacy_outcomes_fail_verification(self):
        good = self.oracle["observations"]
        item = next(r for r in self.rows if not r["spans"])
        key = item["id"]
        for changes in (
            {"marks": 1},
            {"exposed": 1, "exact": 0},
            {"raw_reversed": 1},
            {"raw_exchanged": 1},
            {"raw_exact": False},
            {"refused": 1},
            {"other": 1},
            {"raw_marks_right": 1},
        ):
            altered = dict(good)
            altered[key] = good[key] | changes
            with self.assertRaises(ValueError):
                score.summary(self.rows, altered, False)
        with self.assertRaisesRegex(ValueError, "missing"):
            score.summary(self.rows, {}, False)
        with self.assertRaises(ValueError):
            score.summary(self.rows, good, True)

    def test_rules_have_no_raw_scores_and_misses_stay_in_denominator(self):
        results = score.score(self.rows, None, lambda: None)
        all_rows = results["counts"]["all"]
        self.assertNotIn("group_raw_exact", all_rows)
        self.assertEqual(all_rows["returned"] + all_rows["refused"], 576)
        self.assertGreater(all_rows["exposed"], 0)
        self.assertGreater(all_rows["incomplete"], 0)
        self.assertLess(all_rows["group_exact"], 288)
        self.assertEqual(results, score.summary(self.rows, results["observations"], True))
