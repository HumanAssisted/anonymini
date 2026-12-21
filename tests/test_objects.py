"""Post-selection probes use the real merger and supply no gold links to it."""

import json
import unittest

from anonymini.schema import Span
from evaluation import objects as suite


class ObjectTests(unittest.TestCase):
    def test_full_inventory_and_claim_retention(self):
        records = list(suite.cases())
        self.assertEqual(len(records), 72)
        self.assertEqual(sum("open_turn" in row for row, _ in records), 6)
        self.assertEqual(sum(len(row["probes"]) for row, _ in records), 60)
        for row, groups in records:
            self.assertEqual(len(row["probes"]), sum(map(len, groups)))
            self.assertTrue(all(not group for group in groups[1:]))
            if row["task"] == "control":
                self.assertEqual(row["turns"], row["target"])
            else:
                self.assertTrue(groups[0])
                if "open_turn" not in row:
                    self.assertGreater(len(row["mentions"]), len(row["probes"]))

    def test_bad_reference_or_claim(self):
        first = json.loads(suite.PATH.read_text().splitlines()[0])
        for old, new in (
            ("|pearl compass", ""),
            ("|pearl compass", "|not a phrase"),
            ("one|CHAIR_1", "one|CHAIR_2"),
            ("CHAIR_1", "DETAIL_1"),
            ("there too", "elsewhere"),
        ):
            with self.assertRaises(ValueError):
                suite.decode(dict(first, turns=[s.replace(old, new) for s in first["turns"]]))
        with self.assertRaises(ValueError):
            suite.decode(dict(first, open_turn=1))

    def test_anchor_diagnostics_are_mutually_exclusive(self):
        a = Span(2, 7, "DETAIL")
        for group, expected in (
            ([], "no_span"),
            ([a], "complete"),
            ([Span(2, 7, "ORG")], "wrong_type"),
            ([Span(1, 7, "DETAIL")], "overextended"),
            ([Span(2, 6, "DETAIL")], "fragment"),
        ):
            self.assertEqual(suite.boundaries([[a]], [group]), {"anchors": 1, "raw_" + expected: 1})

    def test_claim_loss_is_separate_from_abstention(self):
        for clause, claim, returned in (
            ("the small wooden chair", "small wooden", 1),
            ("the chair without permission", "without permission", 0),
        ):
            row, _ = suite.decode(
                {
                    "id": "synthetic",
                    "language": "en",
                    "task": "control",
                    "turns": ["We found " + clause + ".", "It needs mending."],
                    "claim": [0, claim],
                }
            )
            self.assertEqual(suite.assess(row, None)["claim_preserved"], 1)
            spans = [[Span(9, 9 + len(clause), "DETAIL")], []]
            result = suite.assess(row, suite.Replay(row, spans))
            self.assertEqual(result["claim_preserved"], 0)
            self.assertEqual(result["returned"], returned)
            self.assertEqual(result["claim_lost_on_return"], returned)
