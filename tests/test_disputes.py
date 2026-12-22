"""Text and expected edits are authored together, before any prediction is examined."""

import copy
import hashlib
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from anonymini.schema import LANGUAGES, Reject
from evaluation import dispute_overlap as checks
from evaluation import role_overlap
from research import bindings
from research import disputes as d
from research.corpus import serialized


class DisputeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = d.inventory()
        cls.split, cls.approved = d.reviewed_by_frame()

    def test_all_reviewed_families(self):
        self.assertEqual(len(self.frames), 432)
        self.assertEqual(len(self.approved), 2880)
        self.assertEqual(len({r["binding"] for r in self.approved.values()}), 432)
        self.assertEqual({r["reviewer"] for r in self.approved.values()}, {"codex"})
        for s, per, clusters in (("train", 96, 96), ("validation", 24, 48)):
            rows = self.split[s]
            self.assertEqual(role_overlap.records(rows), checks.DISPUTES[s])
            self.assertEqual(
                Counter((r["language"], r["topic"]) for r in rows),
                {(lang, t): per for t in d.TOPICS for lang in LANGUAGES},
            )
            self.assertEqual(len({r["family"] for r in rows}), clusters)
            self.assertEqual(len(list(d.siblings(rows))), len(rows) // 2)
            self.assertEqual(sum(not r["spans"] for r in rows), len(rows) * 3 // 16)
            for left, right in d.siblings(rows):
                for row in (left, right):
                    self.assertEqual(row["scope"], "pipeline")
                    self.assertEqual(
                        row["spans"],
                        [
                            {k: f[k] for k in ("start", "end", "kind")}
                            for f in row["focuses"]
                            if f["kind"] != "KEEP"
                        ],
                    )
                    self.assertEqual(
                        row["reasons"], [f["reason"] for f in row["focuses"] if f["kind"] != "KEEP"]
                    )
                self.assertEqual(self.approved[left["id"]], self.approved[right["id"]])
                if left["topic"] == "feature":
                    self.assertEqual(left["spans"][0]["kind"], "DETAIL")
                    self.assertFalse(right["spans"])
                else:
                    self.assertEqual(
                        sorted(bindings.value(left, f) for f in left["focuses"]),
                        sorted(bindings.value(right, f) for f in right["focuses"]),
                    )
                if left["topic"] in d.REVERSALS:

                    def roles(row):
                        return {bindings.value(row, f): f["kind"] for f in row["focuses"]}

                    a, b = roles(left), roles(right)
                    self.assertTrue(all(a[w] != b[w] for w in a))

    def test_target_evidence(self):
        def pair(topic, index=0, lang="en"):
            return d.fill(self.frames[topic, index, lang])[:2]

        (_, title), (plain, kept) = pair("sense")
        self.assertEqual(title, "[PERSON_1] wants the lining replaced at our expense.")
        self.assertEqual(plain["text"], kept)
        self.assertTrue(kept.startswith("Cotton "))
        for lang in LANGUAGES:
            (marked, target), (ordinary, unchanged) = pair("feature", lang=lang)
            self.assertIn("[SUITCASE_1]", target)
            self.assertNotIn("DETAIL", target)
            self.assertEqual(ordinary["text"], unchanged)
            self.assertNotIn(bindings.value(marked, marked["focuses"][0]), target)
            (personal, target), (request, kept) = pair("linkage", lang=lang)
            self.assertEqual(set(personal["reasons"]), {"COMBINATION_CLUE"})
            self.assertIn("[ADULT]", target)
            self.assertIn("[JOB_1]", target)
            self.assertEqual(kept, request["text"])
        (_, both), (_, code) = pair("correction", 1)
        self.assertIn("[MONEY_THOUSANDS_1]", both)
        self.assertIn("[MONEY_THOUSANDS_2]", both)
        self.assertIn("[ID_1]", code)
        self.assertIn("[MONEY_THOUSANDS]", code)
        (_, both), (_, code) = pair("correction", 2)
        self.assertIn("[PERSON_2]", both)
        self.assertIn("[ID_1]", code)
        self.assertIn("[PERSON_1]", code)
        (_, first), (_, second) = pair("age", lang="es")
        self.assertIn("[AGE_30-49]", first)
        self.assertIn("[AGE_30-49]", second)

    def test_reject_malformed_or_shifted_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad"
            frames = list(self.frames.values())
            suffix = "\n".join(map(serialized, frames[1:])) + "\n"
            for changed in (
                {"choices": []},
                {"index": False},
                {"topic": "other"},
                {"subject": "age"},
                {"split": "validation"},
                {"pair": [1, 2]},
                {"pair": ["@ %", "@ %"]},
                {"pair": ["This is @@@ for the order.", "This is @ for the order with %."]},
                {"choices": [[True, "four"]] * 4},
                {"choices": [["eighteen", "eighteen"]] * 4},
                {"choices": [frames[0]["choices"][0]] * 4},
                {"unreviewed": True},
            ):
                with self.subTest(changed=changed), self.assertRaises(Reject):
                    path.write_text(serialized({**frames[0], **changed}) + "\n" + suffix)
                    d.inventory(path)
            for invalid in (
                suffix,
                serialized(frames[0]) + "\n" + serialized(frames[0]) + "\n" + suffix,
            ):
                with self.assertRaises(Reject):
                    path.write_text(invalid)
                    d.inventory(path)
            for topic, changes in (
                ("feature", {"category": "DETAIL"}),
                ("correction", {"subject": "money"}),
            ):
                with self.assertRaises(Reject):
                    path.write_text(serialized({**self.frames[topic, 0, "en"], **changes}) + "\n")
                    d.inventory(path)
        bad = copy.deepcopy(self.frames["feature", 0, "en"])
        bad["choices"][0][1] = "coat with torn pockets"
        with self.assertRaisesRegex(Reject, "dispute_noun"):
            d.check_choices(bad)

    def test_roster_targets_and_inputs_are_bound(self):
        sample = next(d.proposals())
        original = d.review_frame(sample)
        altered = copy.deepcopy(sample)
        altered[0][0]["focuses"][0]["reason"] = "KEEP"
        self.assertNotEqual(d.review_frame(altered)["binding"], original["binding"])
        with self.assertRaises(Reject):
            d.review_frame([(sample[0][0], "changed")])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ledger"
            path.write_bytes(d.LEDGER.read_bytes().replace(b'"codex"', b'"human"', 1))
            with self.assertRaisesRegex(Reject, "review_digest"):
                d.reviewed(path)
            path.write_bytes(d.LEDGER.read_bytes().replace(b'"approve"', b'"exclude"', 1))
            with (
                patch.object(d, "LEDGER_SHA256", hashlib.sha256(path.read_bytes()).hexdigest()),
                self.assertRaisesRegex(Reject, "dispute_review"),
            ):
                d.reviewed(path)

    def test_controls_and_multiword_values_are_excluded(self):
        for topic in d.TOPICS:
            pair = d.fill(self.frames[topic, 0, "en"])[:2]
            rows = [r for r, _ in pair]
            with self.assertRaises(Reject):
                list(d.siblings(rows[:1]))
            with self.assertRaises(Reject):
                list(d.siblings(rows[:1] * 2))
            for row in rows:
                for focus in row["focuses"]:
                    w = bindings.value(row, focus)
                    with self.assertRaises(ValueError):
                        checks.separate([row], ["Unexpected " + w.upper() + "!"])
        bad = copy.deepcopy(self.split)
        bad["validation"][0]["family"] = bad["train"][0]["family"]
        with self.assertRaises(Reject):
            checks.check_separation(bad)
        with self.assertRaises(ValueError):
            checks.audit({"train": self.split["train"]}, {}, {}, {})
        with self.assertRaises(ValueError):
            checks.audit(bad, {}, {}, {})
