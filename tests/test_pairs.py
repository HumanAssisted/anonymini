import unittest
from collections import Counter
from unittest.mock import patch

from anonymini.schema import Reject, Span
from evaluation.pairs import assess, cases, link_scores
from evaluation.score import request


class ContrastTests(unittest.TestCase):
    def test_frozen_answers_and_contrast_balance(self):
        by_family = Counter()
        labels = Counter()
        cases_seen = set()
        for row in cases():
            request(row)
            key = tuple(row["turns"])
            self.assertNotIn(key, cases_seen)
            cases_seen.add(key)
            by_family[row["family"], row["language"]] += 1
            if row["target"] is None:
                labels["withhold"] += 1
            else:
                labels.update(link_scores(row["mentions"], row["mentions"]))
                if "open_turn" in row:
                    i = row["open_turn"]
                    labels["open"] += 1
                    self.assertEqual(row["turns"][i], row["target"][i])
        self.assertEqual(len(by_family), 90)
        self.assertEqual(set(by_family.values()), {2})
        self.assertEqual((labels["same"], labels["distinct"]), (99, 84))
        self.assertEqual((labels["withhold"], labels["open"]), (9, 9))

    def test_dialogues_are_separate_from_authored_fit_and_existing_evaluations(self):
        from evaluation.score import SUITES, fixtures
        from evaluation.utility import examples
        from research.corpus import paragraphs

        def normalized(turns):
            return tuple(" ".join(t.casefold().split()) for t in turns)

        authored = {
            normalized([row["text"]])[0]
            for split in ("train", "validation")
            for row in paragraphs(split)
        }
        known = {normalized(item["turns"]) for suite in SUITES for item, _ in fixtures(suite)} | {
            normalized(item["turns"])
            for suite in ("utility", "generalization")
            for item in examples(suite)
        }
        for row in cases():
            turns = normalized(row["turns"])
            self.assertNotIn(turns, known)
            self.assertTrue(authored.isdisjoint(turns))

    def test_relation_is_independent_of_numbering(self):
        gold = [(0, 0, 4, "[PERSON_1]"), (0, 9, 13, "[PERSON_2]"), (1, 3, 7, "[PERSON_2]")]
        swapped = [(0, 0, 4, "[PERSON_2]"), (0, 9, 13, "[PERSON_1]"), (1, 3, 7, "[PERSON_1]")]
        right = link_scores(gold, swapped)
        self.assertEqual((right["same_right"], right["distinct_right"]), (1, 1))
        merged = link_scores(gold, [(0, 0, 13, "[PERSON_2]"), gold[-1]])
        self.assertEqual((merged["same_right"], merged["distinct_right"]), (0, 0))
        confused = link_scores(gold, [*gold[:2], (1, 3, 7, "[PERSON_1]")])
        self.assertEqual((confused["same_right"], confused["distinct_right"]), (0, 0))
        wrong_type = link_scores(gold, [*gold[:2], (1, 3, 7, "[PLACE_2]")])
        self.assertEqual(wrong_type["same_aligned"], 0)

    def test_every_link_needs_two_exact_and_numbered_edits(self):
        gold = [(0, 2, 6, "[MONEY_TENS_1]"), (1, 3, 7, "[MONEY_TENS_1]")]
        for guess in (
            [(0, 0, 16, "[MONEY_TENS_1]"), gold[1]],
            [(0, 2, 4, "[MONEY_TENS_1]"), gold[1]],
            [(0, 2, 6, "[MONEY_TENS]"), (1, 3, 7, "[MONEY_TENS]")],
            [gold[0], (0, 4, 6, "[MONEY_TENS_1]"), gold[1]],
        ):
            result = link_scores(gold, guess)
            self.assertEqual(
                (result["same"], result["same_aligned"], result["same_right"]), (1, 0, 0)
            )
        unnumbered = [(0, 2, 6, "[MONEY_TENS]"), (1, 3, 7, "[MONEY_TENS]")]
        self.assertFalse(link_scores(unnumbered, unnumbered))
        self.assertFalse(link_scores([gold[0], (0, 8, 12, "[MONEY_TENS_1]")], gold))

    def test_a_merged_edit_gets_no_credit_when_a_second_edit_also_overlaps(self):
        gold = [(0, 0, 4, "[PERSON_1]"), (0, 8, 12, "[PERSON_2]"), (1, 0, 4, "[PERSON_1]")]
        guess = [(0, 0, 10, "[PERSON_1]"), (0, 10, 12, "[PERSON_2]"), gold[2]]
        result = link_scores(gold, guess)
        self.assertEqual((result["same_aligned"], result["distinct_aligned"]), (0, 0))

    def test_tag_order_does_not_forgive_wrong_source_mention(self):
        row = next(cases())
        groups = [[Span(0, 4, "PERSON"), Span(20, 22, "PERSON")], [Span(0, 3, "PERSON")], []]
        result = {"turns": [{"text": x} for x in row["target"]]}
        with patch("evaluation.pairs._trace_draft", return_value=(result, groups)):
            counts = assess(row, None)
        self.assertEqual((counts["labels_exact"], counts["link_cases_right"]), (1, 0))

    def test_ineligible_safety_and_ambiguity_are_different(self):
        stop = next(r for r in cases() if r["task"] == "safety")
        with patch("evaluation.pairs._trace_draft", side_effect=Reject("ambiguous")):
            self.assertFalse(assess(stop, None)["withheld_as_expected"])
        with patch("evaluation.pairs._trace_draft", side_effect=Reject("instruction")):
            self.assertTrue(assess(stop, None)["withheld_as_expected"])
            rejected = assess(next(cases()), None)
            self.assertEqual(
                (rejected["same"], rejected["same_right"], rejected["exact"]), (1, 0, 0)
            )
