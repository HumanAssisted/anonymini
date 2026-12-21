"""Context changes the transformation even with identical words in the focus."""

import hashlib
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
            ("name", "Dahlia", "[PERSON_1]", "Dahlia"),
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
            Counter(d["reviewer"] for d in approved.values()), {"frontier": 2928, "codex": 192}
        )
        self.assertEqual(
            data.lineage()["files"][data.LEDGER.name],
            "782a111cf5384e3ae91409df05edbfe0b5fd1b83b635f8cd65370b24a80860e8",
        )
        records = data.reviewed()
        self.assertEqual(
            {s: data.digest(rows) for s, rows in records.items()},
            {
                "train": "33e4caf3551f77868c7e4466a0e4ed27c13c3bfbec11a1d4259fe1776b601bc9",
                "validation": "dcf0c3dc48a3041f567c2b2feff1b0dffbdef8a352d6e8c2ad9825b002e27c76",
            },
        )

    def test_ledger_integrity_and_structure(self):
        from research.review import decisions

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ledger.jsonl"
            original = data.LEDGER.read_bytes()
            path.write_bytes(original.replace(b'"frontier"', b'"codex"', 1))
            with self.assertRaisesRegex(Reject, "review_digest"):
                decisions(path, expected_sha256=data.LEDGER_SHA256)
            with self.assertRaisesRegex(Reject, "review_digest"):
                data.reviewed(path)
            with self.assertRaisesRegex(Reject, "review_digest"):
                decisions(None, expected_sha256=data.LEDGER_SHA256)
            with self.assertRaisesRegex(Reject, "review_digest"):
                data.reviewed(None)
            alias = path.with_suffix(".alias")
            alias.symlink_to(path)
            with (
                patch.object(data, "LEDGER", path),
                self.assertRaisesRegex(Reject, "review_digest"),
            ):
                data.reviewed(alias)
            first = json.loads(original.splitlines()[0])
            span = {"start": 0, "end": 2, "kind": "PERSON"}
            for bad in (
                None,
                [],
                {},
                dict(span, kind="other"),
                dict(span, start=True),
                dict(span, end=0),
                dict(span, kind=["PERSON"]),
                dict(span, extra=0),
            ):
                path.write_text(
                    json.dumps(dict(first, decision="correct", spans=[bad])), encoding="utf-8"
                )
                with self.subTest(bad=bad), self.assertRaisesRegex(Reject, "review_schema"):
                    decisions(path)
            path.write_text(
                json.dumps(dict(first, decision="correct", spans=[span, span])), encoding="utf-8"
            )
            with self.assertRaisesRegex(Reject, "review_schema"):
                decisions(path)
            path.write_bytes(b'{"id":"other",' + original.splitlines()[0][1:])
            with self.assertRaises(Reject):
                decisions(path)
            extra = dict(first, id="a" * 24)
            self.assertNotEqual(first["id"], extra["id"])
            path.write_bytes(original.splitlines()[0] + b"\n" + json.dumps(extra).encode())
            with (
                patch.object(
                    data, "queue", return_value=[({"id": first["id"], "split": "train"}, first)]
                ),
                patch.object(data, "LEDGER_SHA256", hashlib.sha256(path.read_bytes()).hexdigest()),
                self.assertRaisesRegex(Reject, "review_unmatched"),
            ):
                data.reviewed(path)
            for change in (
                {"binding": ""},
                {"binding": "g" * 64},
                {"id": ""},
                {"id": "F" * 24},
                {"binding": "A" * 64},
                {"reviewer": "unlisted"},
                {"id": "1" * 23},
                {"reviewer": False},
                {"decision": "correct"},
                {"decision": ["approve"]},
                {"spans": [{}]},
            ):
                path.write_text(json.dumps({**first, **change}) + "\n", encoding="utf-8")
                with self.subTest(change=change), self.assertRaisesRegex(Reject, "review_schema"):
                    decisions(path)
            path.write_bytes(original + original.splitlines()[0] + b"\n")
            with self.assertRaisesRegex(Reject, "review_schema"):
                decisions(path)
            for content in (
                b"",
                json.dumps(dict(first, decision="exclude")).encode(),
                json.dumps(dict(first, decision="correct", spans=[span])).encode(),
            ):
                path.write_bytes(content)
                with (
                    patch.object(data, "LEDGER_SHA256", hashlib.sha256(content).hexdigest()),
                    patch.object(
                        data, "queue", return_value=[({"id": first["id"], "split": "train"}, first)]
                    ),
                    self.assertRaisesRegex(Reject, "contrast_review"),
                ):
                    data.reviewed(path)

    def test_clue_outside_focus_cannot_survive(self):
        row, target = data.generate(self.table, ("joint", "en", "train"), 0, 0, True)
        # Isolate the final leak check. The normal target and renderer checks run first.
        secondary = next(s for s in row["spans"] if s["kind"] == "JOB")
        unsafe = target + " " + row["text"][secondary["start"] : secondary["end"]]
        with (
            patch.object(data, "ticket", return_value={"target": unsafe}),
            patch.object(data, "validate_policy"),
            self.assertRaisesRegex(Reject, "contrast_clue"),
        ):
            data.review(row, unsafe)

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
        data.separate([a], [row("New collection of blue shells.", 3)])
        control = dict(row("Daisy blooms.", 5), spans=[], focus={"start": 0, "end": 5})
        with self.assertRaisesRegex(Reject, "contrast_leakage"):
            data.separate([a], [control])
        # Keep four-word fragments out of both validation sets. Legacy
        # training may share generic four-word phrasing with new controls.
        four_words = row("New collection of blue stones.", 3)
        with self.assertRaisesRegex(Reject, "contrast_leakage"):
            data.separate([a], [four_words])
        data.separate([b], [four_words], base=[a])
        with self.assertRaisesRegex(Reject, "contrast_leakage"):
            data.separate(iter([a]), [b], original_validation=iter([four_words]))
        word = dict(a, topic="name", focus={"start": 0, "end": 5})
        for prior in [row("A. Dáisy went home.", 8), row("The award went to Daisy Smith.", 3)]:
            with self.assertRaisesRegex(Reject, "contrast_leakage"):
                data.separate([word], [b], original_validation=iter([prior]))
            with self.assertRaisesRegex(Reject, "contrast_leakage"):
                data.separate([b], [word], base=iter([prior]))
        with self.assertRaisesRegex(Reject, "contrast_leakage"):
            data.separate([b], [dict(row("Rose, likes blue!", 5), spans=[])])
        for held in (
            a,
            row("DAISY was away.", 5),
            row("New small collection of blue stones.", 3),
            row("New and a small collection of blue stones!", 3),
        ):
            with self.assertRaisesRegex(Reject, "contrast_leakage"):
                data.separate([a], [held])
            with self.assertRaisesRegex(Reject, "contrast_leakage"):
                data.separate([b], [held], base=[a])
            with self.assertRaisesRegex(Reject, "contrast_leakage"):
                data.separate([a], [b], original_validation=[held])

    def test_brand_and_original_entities_are_reserved_across_boundaries(self):
        def sample(word, kind):
            return {
                "family": word,
                "text": word + " joined a meeting.",
                "spans": [{"start": 0, "end": len(word), "kind": kind}],
            }

        for kind in ("PERSON", "ID", "ETHNICITY"):
            with self.subTest(kind=kind), self.assertRaisesRegex(Reject, "contrast_leakage"):
                data.separate(
                    [sample("Daisy Smith", "PERSON")],
                    [],
                    original_validation=[sample("Dáisy", kind)],
                )
        for lang in ("en", "sv", "es"):
            row, _ = data.generate(self.table, ("repeat", lang, "validation"), 1, 0, True)
            self.assertEqual(list(data.keywords([row])), ["teraluno"])
            with self.assertRaisesRegex(Reject, "contrast_leakage"):
                data.separate([sample("Téraluno Moto", "ORG")], [row])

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
                patch.object(data, "LEDGER_SHA256", hashlib.sha256(path.read_bytes()).hexdigest()),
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
