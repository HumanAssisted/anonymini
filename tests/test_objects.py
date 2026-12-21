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

    def test_overlong_object_prediction_cannot_erase_a_decision(self):
        from anonymini.pipeline import _trace_draft
        from anonymini.schema import Reject

        # The detector incorrectly includes the speaker's whole clause.
        for language, subject, verbs in (
            ("en", "For that chair I", "propose accept promise withdrew approved rejected paid"),
            (
                "sv",
                "För stolen",
                "föreslår accepterar lovar återkallar godkände bestrider betalade",
            ),
            ("es", "Por la silla", "propongo acepto prometo retiré aprobé impugno pagué"),
        ):
            for verb in verbs.split():
                with self.subTest(language=language, verb=verb):
                    ending = {"en": " the deposit", "sv": " jag depositionen", "es": " el depósito"}
                    text = f"{subject} {verb}{ending[language]}"
                    row = {"language": language, "turns": [text + ".", "OK."]}
                    bad = suite.Replay(row, [[Span(0, len(text), "DETAIL")], []])
                    with self.assertRaisesRegex(Reject, "^meaning$"):
                        _trace_draft(suite.request(row), bad)

    def test_gold_anchors_do_not_supply_a_single_follow_up_link(self):
        totals = suite.compare()
        self.assertEqual(totals["oracle"]["all"]["exact"], 72)
        self.assertEqual(totals["oracle"]["all"]["link_cases_right"], 42)
        self.assertEqual(totals["oracle"]["all"]["ambiguity_preserved"], 6)
        for name in ("oracle", "rules"):
            self.assertEqual(totals[name]["control"]["untouched"], 24)
            self.assertEqual(totals[name]["all"]["claim_lost_on_return"], 0)

    def test_reviewed_seed_changes_only_add_a_gold_object_to_the_date(self):
        from research import review, supplement
        from research.corpus import digest

        receipts = review.decisions(supplement.LEDGER)
        seen = set()
        for row, _ in supplement.proposals():
            key = row["id"]
            if key not in review._SEED_REVIEWS:
                continue
            original, updated = review._SEED_REVIEWS[key]
            current = review.ticket(row)
            self.assertEqual(receipts[key]["binding"], updated)
            self.assertEqual(current["binding"], updated)
            self.assertEqual(current["seed"], row["spans"])
            self.assertEqual([s["kind"] for s in current["seed"]], ["DETAIL", "DATE"])
            self.assertEqual(digest([row, current["seed"][1:], current["target"]]), original)
            self.assertNotEqual(digest([row, current["seed"], current["target"] + "!"]), updated)
            seen.add(key)
        self.assertEqual(seen, set(review._SEED_REVIEWS))
