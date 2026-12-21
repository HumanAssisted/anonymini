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
        self.assertEqual(sum(len(row["initial_probes"]) for row, _ in records), 60)
        for row, groups in records:
            self.assertEqual(len(row["initial_probes"]), sum(map(len, groups)))
            self.assertTrue(set(row["initial_probes"]) <= set(row["probes"]))
            self.assertTrue(all(not group for group in groups[1:]))
            if row["task"] == "control":
                self.assertEqual(row["turns"], row["target"])
            else:
                self.assertTrue(groups[0])
                if "open_turn" not in row:
                    self.assertGreater(len(row["mentions"]), len(row["initial_probes"]))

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

    def test_possessive_boundary_includes_reflexive_and_plural_swedish(self):
        for owner in ("sin", "sitt", "sina", "Er", "ert", "era"):
            text = owner + " gröna väska"
            anchor = Span(len(owner) + 1, len(text), "DETAIL")
            hit = Span(0, len(text), "DETAIL")
            self.assertEqual(
                suite.boundaries([[anchor]], [[hit]], [text]), {"anchors": 1, "raw_possessive": 1}
            )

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
            (
                "es",
                "Por la silla",
                "propongo acepto prometo retiré aprobé impugno pagué rechacé rechace rechacen rechacemos consentí consentimos",
            ),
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

    def test_exhibition_corrections_keep_the_fitted_labels_and_verify_every_edit(self):
        from research import review
        from research.corpus import digest

        ledger = review.decisions(review.TRAIN_REVIEW)
        self.assertFalse(review._rechecks().keys() & review._EXHIBITS.keys())
        seen = {}
        for row in review.paragraphs("train"):
            if "que monté para la muestra." not in row["text"]:
                continue
            key = row["id"]
            self.assertEqual(row["language"], "es")
            before, after = review._EXHIBITS[key]
            current = review.ticket(row)
            self.assertEqual(ledger[key]["binding"], before)
            self.assertEqual(current["binding"], after)
            self.assertEqual(current["proposed"], current["seed"])
            self.assertEqual(row["spans"], current["proposed"][:1])
            self.assertEqual([s["kind"] for s in current["proposed"]], ["DETAIL", "EVENT"])
            event = current["proposed"][1]
            self.assertEqual(row["text"][event["start"] : event["end"]], "la muestra")
            detail = row["spans"][0]
            noun = row["text"][detail["start"] : detail["end"]]
            kind = "MUSICAL_INSTRUMENT" if noun in {"aerófono", "clavicordio"} else "DEVICE"
            label = f"[{kind}_1]"
            prior = row["text"].replace(noun, label)
            self.assertEqual(digest([row, [], prior]), before)
            self.assertEqual(current["target"], prior.replace("la muestra", "[EVENT_1]"))
            self.assertEqual(current["replacements"], [label, "[EVENT_1]"])
            review.validate_policy(row, current["target"])
            seen[key] = noun
        self.assertEqual(set(seen), set(review._EXHIBITS))
        self.assertEqual(len(set(seen.values())), 6)

    def test_reapproved_locations_bind_both_exact_receipts(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from anonymini.rules import CONTEXT_CITIES
        from anonymini.schema import Reject
        from research import review
        from research.corpus import digest

        by_id = review._rechecks()
        changed_target = changed_seed_only = validation = 0
        self.assertEqual(len(by_id), 78)
        spanish_cities = 0
        checked = set()
        for split, ledger in (
            ("train", review.TRAIN_REVIEW),
            ("validation", review.VALIDATION_REVIEW),
        ):
            approvals = review.decisions(ledger)
            for row in review.paragraphs(split):
                key = row["id"]
                if key in by_id:
                    old, new = by_id[key]
                    self.assertEqual(approvals[key]["binding"], old)
                    self.assertNotEqual(old, new)
                    current = review.ticket(row)
                    self.assertEqual(current["binding"], new)
                    if key in review._CITY_SEEDS:
                        self.assertEqual(current["seed"], row["spans"])
                        self.assertEqual([s["kind"] for s in current["seed"]], ["PLACE"])
                        prior = [dict(current["seed"][0], kind="PERSON")]
                        self.assertEqual(
                            (digest([row, prior, current["target"]]), new),
                            review._CITY_SEEDS[key],
                        )
                    validation += split == "validation"
                    names = {
                        row["text"][s["start"] : s["end"]]
                        for s in row["spans"]
                        if s["kind"] == "PLACE"
                    }
                    if names.intersection(CONTEXT_CITIES):
                        self.assertNotIn("[PLACE_1]", current["target"])
                        changed_target += 1
                    elif "Zaragoza" in names:
                        self.assertEqual(split, "train")
                        self.assertNotIn("Zaragoza", current["target"])
                        self.assertNotIn("[PLACE_", current["target"])
                        self.assertRegex(
                            current["target"],
                            r"\b(?:a (?:larger )?city|en (?:större )?stad|una ciudad)\b",
                        )
                        spanish_cities += 1
                    else:
                        self.assertEqual(row["language"], "sv")
                        if key == "41bed64e29f156f1e1abd388":
                            self.assertIn(" träffade ", row["text"])
                            self.assertEqual(current["seed"], row["spans"][:1])
                            self.assertEqual(current["replacements"], ["[PERSON_1]", "[PERSON_1]"])
                        else:
                            self.assertIn(" lovade ", row["text"])
                            self.assertEqual(current["seed"], row["spans"])
                        self.assertEqual(digest([row, [], current["target"]]), old)
                        changed_seed_only += 1
                    checked.add(key)
        self.assertEqual((changed_target, changed_seed_only, validation), (57, 7, 4))
        self.assertEqual(spanish_cities, 14)
        self.assertEqual(checked, set(by_id))
        self.assertEqual(len(checked & review._CITY_SEEDS.keys()), 3)
        row = next(r for r in review.paragraphs("train") if r["id"] in by_id)
        original = review.decisions(review.TRAIN_REVIEW)[row["id"]]
        expected = review.ticket(row)
        with patch.object(review, "paragraphs", return_value=[row]):
            with patch.object(review, "decisions", side_effect=lambda _: {row["id"]: original}):
                self.assertEqual(review.reviewed("train"), [row])
                for bad in ("0" * 64, original["binding"]):
                    with patch.object(review, "ticket", return_value=dict(expected, binding=bad)):
                        with self.assertRaisesRegex(Reject, "^review_stale$"):
                            review.reviewed("train")
            for field, value in (
                ("binding", "0" * 64),
                ("decision", "exclude"),
                ("reviewer", "human"),
            ):
                with patch.object(
                    review, "decisions", return_value={row["id"]: {**original, field: value}}
                ):
                    with self.assertRaisesRegex(Reject, "^review_stale$"):
                        review.reviewed("train")
        with TemporaryDirectory() as folder:
            changed = Path(folder) / "rechecks.jsonl"
            changed.write_bytes(review._RECHECKS.read_bytes().replace(b"approve", b"exclude", 1))
            with self.assertRaisesRegex(Reject, "^review_stale$"):
                review._rechecks(changed)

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
            current = review.ticket(row, live=True)
            initial = review.ticket(row)
            self.assertEqual(receipts[key]["binding"], original)
            self.assertEqual(initial["binding"], original)
            self.assertEqual(initial["seed"], current["seed"][1:])
            self.assertTrue(initial["disagreement"])
            self.assertFalse(current["disagreement"])
            self.assertEqual(current["binding"], updated)
            self.assertEqual(current["seed"], row["spans"])
            self.assertEqual([s["kind"] for s in current["seed"]], ["DETAIL", "DATE"])
            self.assertEqual(digest([row, current["seed"][1:], current["target"]]), original)
            self.assertNotEqual(digest([row, current["seed"], current["target"] + "!"]), updated)
            seen.add(key)
        self.assertEqual(seen, set(review._SEED_REVIEWS))

    def test_receipts_are_portable_and_never_rebound(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from anonymini.schema import Reject
        from research import review, supplement

        original = review.decisions(supplement.LEDGER)
        with TemporaryDirectory() as temp:
            copy = Path(temp) / "receipts.jsonl"
            copy.write_bytes(supplement.LEDGER.read_bytes())
            self.assertEqual(review.decisions(copy), original)
        row = next(r for r, _ in supplement.proposals() if r["id"] in review._SEED_REVIEWS)
        with (
            patch.object(review, "deterministic", return_value=[]),
            self.assertRaisesRegex(Reject, "review_stale"),
        ):
            review.ticket(row)

    def test_no_case_turn_or_distinguishing_phrase_is_a_training_example(self):
        import re

        from anonymini.schema import clean
        from research.corpus import paragraphs
        from research.dialogues import conversations
        from research.edge import DATA, pair
        from research.supplement import proposals

        def words(t):
            return tuple(re.findall(r"[^\W_]+", clean(t)))

        def grams(text):
            ids = words(text)
            return {ids[i : i + 8] for i in range(len(ids) - 7)}

        passages = [r["text"] for split in ("train", "validation") for r in paragraphs(split)]
        passages.extend(
            t["text"]
            for split in ("train", "validation")
            for r in conversations(split)
            for t in r["turns"]
        )
        passages.extend(r["text"] for r, _ in proposals())
        extra = [
            r["text"] for line in DATA.read_text().splitlines() for r, _ in pair(json.loads(line))
        ]
        passages.extend(extra)
        # Require a contiguous phrase check even for short anchors. Four
        # single material or object words recur in the original corpus.
        joined = "\n".join(" " + " ".join(words(t)) + " " for t in passages)
        shared_words = set()
        exact = {words(t) for t in passages}
        phrases = set().union(*(grams(t) for t in passages))
        for row, anchors in suite.cases():
            for probe in row["initial_probes"]:
                if " " + " ".join(words(probe)) + " " in joined:
                    self.assertEqual(len(words(probe)), 1)
                    shared_words.add(probe)
            for text, group in zip(row["turns"], anchors, strict=True):
                self.assertNotIn(words(text), exact)
                self.assertFalse(grams(text) & phrases)
                for anchor in group:
                    self.assertNotIn(words(anchor.source(text)), exact)
                    self.assertNotIn(" " + " ".join(words(anchor.source(text))) + " ", joined)
        self.assertEqual(shared_words, {"nácar", "latón", "cometas", "ekollon"})
