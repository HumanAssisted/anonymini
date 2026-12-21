"""Context changes the transformation even with identical words in the focus."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from anonymini.schema import LANGUAGES, Reject
from research import privacy as data


class PrivacyExamples(unittest.TestCase):
    def setUp(self):
        self.table = data.inventory()

    def test_same_phrase_with_different_decisions(self):
        for topic, marker, rewrite, control in (
            ("amount", "4082", "[MONEY_THOUSANDS]", "[ID_1]"),
            ("collection", "pebble", "[ID_1]", "pebble"),
            ("age", "thirty-two", "[AGE_30-49]", "thirty-two"),
            ("name", "Rose", "[PERSON_1]", "Rose"),
            ("origin", "Breton", "[ETHNICITY_1]", "Breton"),
            ("joint", "Stockholm", "a city", "a larger city in Sweden"),
        ):
            for primary, answer in ((True, rewrite), (False, control)):
                row, expected = data.generate(self.table, (topic, "en", "train"), 0, 0, primary)
                decision = row["focus"]
                self.assertEqual(row["text"][decision["start"] : decision["end"]], marker)
                self.assertEqual(decision["expected"], answer)
                data.review(row, expected)
                if topic == "joint" and primary:
                    self.assertIn("[ADULT]", expected)
                    self.assertIn("[JOB_1]", expected)
                    self.assertNotIn("Sweden", expected)

    def test_checked_edition_binds_every_approval_and_both_splits(self):
        from research.review import decisions

        approved = decisions(data.LEDGER)
        self.assertEqual(
            Counter(d["reviewer"] for d in approved.values()), {"frontier": 3100, "codex": 20}
        )
        self.assertEqual(
            data.lineage()["files"][data.LEDGER.name],
            "9f681caa3ce68ee9e2ac261e363927978208b17b728886920070c8532e759851",
        )
        records = data.reviewed()
        self.assertEqual(
            {s: data.digest(rows) for s, rows in records.items()},
            {
                "train": "dc71926ebf8d6e9525df63b9c396fe5fca05c81dc8af99439689b5b1948b14aa",
                "validation": "39cec48d763e7f59b09f17d787a7ea37edb26490282f247627aacfb77d199899",
            },
        )

    def test_missing_numeric_decision_never_falls_back_to_copying_digits(self):
        from anonymini.pipeline import draft
        from anonymini.schema import parse

        class Miss:
            def detect(self, text):
                return []

        for lang, text in (
            ("en", "I received 37 boxes."),
            ("sv", "Jag fick 37 lådor."),
            ("es", "Recibí 37 cajas."),
        ):
            view = parse(
                {"view": "private", "language": lang, "turns": [{"speaker": "A", "text": text}]}
            )
            with self.subTest(language=lang), self.assertRaisesRegex(Reject, "residual"):
                draft(view, Miss())

    def test_repeated_item_gets_the_original_placeholder(self):
        for lang in LANGUAGES:
            for primary in (True, False):
                row, target = data.generate(self.table, ("repeat", lang, "train"), 1, 0, primary)
                self.assertEqual(target.count("[SUITCASE_1]"), 1 + primary)
                self.assertEqual(row["focus"]["reason"], "REPEATED_CLUE" if primary else "KEEP")
                self.assertIn("[CONTACT_1]", target)
                data.review(row, target)

    def test_every_contrast_has_one_family_and_two_actions(self):
        by = {split: [] for split in data.SPLITS}
        for row, _ in data.proposals():
            by[row["split"]].append(row)
        for split, total in (("train", 2880), ("validation", 240)):
            rows = by[split]
            self.assertEqual(
                Counter(r["language"] for r in rows), dict.fromkeys(LANGUAGES, total // 3)
            )
            self.assertEqual(len({r["pair"] for r in rows}), total // 2)
            for r, s in zip(rows[::2], rows[1::2], strict=True):
                data.require_pair(r, s)
                self.assertEqual(len(r["reasons"]), len(r["spans"]))
            with self.assertRaisesRegex(Reject, "contrast_pair"):
                data.require_pair(rows[0], rows[3])
        data.separate(by["train"], by["validation"])

    def test_leakage_screen_on_existing_rows_and_previous_eval(self):
        def row(text, end):
            return {"family": text, "text": text, "spans": [{"start": 0, "end": end}]}

        a = row("Daisy and a small collection of blue stones", 5)
        b = row("Rose likes blue", 4)
        for held in (
            a,
            row("DAISY was away.", 5),
            row("New small collection of blue stones.", 3),
            row("New and a small collection of blue stones!", 3),
        ):
            if held["text"].startswith("New small"):
                data.separate([a], [held])
                continue
            with self.assertRaisesRegex(Reject, "contrast_leakage"):
                data.separate([a], [held])
            with self.assertRaisesRegex(Reject, "contrast_leakage"):
                data.separate([b], [held], base=[a])
            with self.assertRaisesRegex(Reject, "contrast_leakage"):
                data.separate([a], [b], original_validation=[held])

    def test_changed_reason_or_expected_target_cannot_reuse_review(self):
        row, target = data.generate(self.table, ("collection", "en", "train"), 0, 0, True)
        old = data.review(row, target)
        with self.assertRaisesRegex(Reject, "contrast_target"):
            data.review(row, target + " extra")
        altered = {**row, "reasons": ["PERSONAL_TRAIT"]}
        new = data.review(altered, target)
        self.assertNotEqual(old["binding"], new["binding"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "reviews.jsonl"
            receipt = {
                "id": row["id"],
                "binding": old["binding"],
                "decision": "approve",
                "reviewer": "codex",
                "spans": [],
            }
            path.write_text(json.dumps(receipt) + "\n", encoding="utf-8")
            with (
                patch.object(data, "queue", return_value=[(altered, new)]),
                self.assertRaisesRegex(Reject, "contrast_review"),
            ):
                data.reviewed(path)

    def test_incomplete_or_malformed_inventory_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input"
            record = self.table["item", "sv", "train"]
            for value in (
                None,
                {},
                record,
                {**record, "frames": []},
                {**record, "values": [False] * 6},
                {**record, "topic": []},
                [1],
            ):
                path.write_text(json.dumps(value) + "\n", encoding="utf-8")
                with self.assertRaises(Reject):
                    data.inventory(path)
