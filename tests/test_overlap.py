"""Keep test phrases out of training and allow ordinary repeated nouns."""

import unittest

from evaluation.overlap import screen


class Overlap(unittest.TestCase):
    def test_focus_and_probes_are_checked_independently_of_labels(self):
        test = {
            "topic": "name",
            "text": "Wren was a typography example.",
            "focus": {"start": 0, "end": 4},
            "spans": [],
        }
        for examples, probes, vocabulary, issue in (
            (["Wren was a typography example!"], [], set(), "wording"),
            ([], ["TYPOGRAPHY"], set(), "clue"),
            ([], [], {"wren"}, "keyword"),
        ):
            with self.subTest(issue=issue), self.assertRaisesRegex(ValueError, issue):
                screen([test], examples, probes, vocabulary)

    def test_generic_four_word_match_is_counted(self):
        row = {"topic": "item", "text": "The suitcase with a striped handle."}
        evidence = screen([row], ["The suitcase with a broken latch."], ["red wheel"], set())
        self.assertEqual(evidence, {"four_word_fragments_shared": 1, "distinct_keywords": 0})
        with self.assertRaisesRegex(ValueError, "wording"):
            screen([row], ["The suitcase with a striped clasp."], [], set())

    def test_probe_cannot_span_split_boundaries(self):
        rows = [{"topic": "item", "text": t} for t in ("A dark green", "clasp will work.")]
        self.assertEqual(screen(rows, [], ["green clasp"], set())["four_word_fragments_shared"], 0)
