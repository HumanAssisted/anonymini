import unittest
from collections import Counter
from unittest.mock import patch

from anonymini.audit import LABEL
from anonymini.schema import Span
from evaluation.pairs import assess
from evaluation.pairs import cases as dialogues
from evaluation.score import request
from evaluation.stress import boundaries, cases, format_value
from research.corpus import digest, paragraphs


class DiagnosticCases(unittest.TestCase):
    def test_diagnostic_inputs_and_alignment(self):
        rows = list(cases())
        self.assertEqual(
            digest(rows), "0c4e54b6ba99230d5c413d883a5a27dae7e5adc5c536c894a208ce7248086fb2"
        )
        self.assertEqual(len({r["id"] for r in rows}), 1059)
        self.assertEqual(len({tuple(r["turns"]) for r in rows}), 1059)
        self.assertEqual(Counter(r["language"] for r in rows), {"en": 353, "sv": 353, "es": 353})
        prior = {tuple(r["turns"]) for r in dialogues()}
        fit = {r["text"] for split in ("train", "validation") for r in paragraphs(split)}
        for row in rows:
            self.assertNotIn(tuple(row["turns"]), prior)
            self.assertTrue(fit.isdisjoint(row["turns"]))
            request(row)
            if row["target"] is None:
                self.assertEqual(row["expected_reason"], "ambiguous")
                continue
            original = row["turns"].copy()
            groups = [[] for _ in original]
            values = [[] for _ in original]
            for i, a, b, label in reversed(row["mentions"]):
                self.assertTrue(LABEL.fullmatch(label.lstrip("-")))
                self.assertTrue(original[i][a:b].strip())
                original[i] = original[i][:a] + label + original[i][b:]
                groups[i].insert(0, Span(a, b, "PERSON"))
                values[i].insert(0, label)
            self.assertEqual(original, row["target"])
            answer = {"turns": [{"text": s} for s in original]}
            with patch("evaluation.pairs._trace_draft", return_value=(answer, groups, values)):
                scores = assess(row, None)
                self.assertEqual(scores["exact"], 1)
                self.assertEqual(scores["same"], scores["same_right"])
                self.assertEqual(scores["distinct"], scores["distinct_right"])

    def test_real_possessive_rendering_keeps_mention_boundaries(self):
        linked = 0
        for row in cases():
            if row["family"] != "object":
                continue
            # Supply known object spans so the actual renderer has resolved
            # cases to score, without depending on model availability.
            groups = [[] for _ in row["turns"]]
            for i, a, b, _ in row["mentions"]:
                groups[i].append(Span(a, b, "DETAIL"))

            class MarkedObjects:
                def __init__(self, spans):
                    self.groups = iter(spans)

                def detect(self, _):
                    return next(self.groups)

            result = assess(row, MarkedObjects(groups))
            if result["exact"] and result["link_cases"]:
                self.assertEqual(result["link_cases_right"], 1, row["id"])
                linked += 1
        self.assertGreater(linked, 0)

    def test_swapping_speaker_changes_owner_not_colour(self):
        indexed = {r["id"]: r for r in cases()}
        for lang in ("en", "sv", "es"):

            def claim(swap, cue, lang=lang):
                return indexed[f"{lang}-object-SUITCASE-1{swap}-0-{cue}"]["mentions"][-1][3]

            self.assertEqual(claim(0, "mine"), claim(1, "yours"))
            self.assertNotEqual(claim(0, "mine"), claim(1, "mine"))
            self.assertEqual(claim(0, "red"), claim(1, "red"))
            self.assertNotEqual(claim(0, "blue"), claim(1, "red"))

    def test_independent_integer_boundaries_and_currency_formatting(self):
        ref = dict(boundaries())
        self.assertEqual(ref[99], "SUBUNIT")
        self.assertEqual(ref[99_999], "HUNDREDS")
        self.assertEqual(ref[100_000], "THOUSANDS")
        self.assertEqual(ref[100_000_000_000], "BILLIONS_OR_MORE")
        self.assertEqual(format_value("sv", 100_000, "local"), "1 000,00 kr")
        self.assertEqual(format_value("en", 100_000, "negative"), "-£1,000.00")
        self.assertEqual(format_value("es", 100_000, "plain"), "1000,00 euros")
