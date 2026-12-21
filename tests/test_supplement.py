"""Guard the one-way path from fictional paragraphs to an optional larger fit."""

import importlib.util
import json
import re
import tempfile
import unicodedata
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from anonymini.schema import Reject, clean
from research import supplement
from research.corpus import annotations, digest, paragraphs, serialized
from research.review import ticket

EXTRA_DIGEST = "bad23cd3061d049d3b88ad78f5acb698d42f8e4f79f31b29ec2530b6e491c17b"


class SupplementTests(unittest.TestCase):
    def test_approved_rows_and_noninterference(self):
        from evaluation.validation import comparison_views, overlap

        extra = supplement.reviewed_rows()
        self.assertEqual(len(extra), 6480)
        self.assertEqual(digest(extra), EXTRA_DIGEST)
        self.assertEqual(
            Counter(r["language"] for r in extra), dict.fromkeys(("en", "sv", "es"), 2160)
        )
        self.assertEqual(len({r["family"] for r in extra}), 240)
        self.assertEqual(sum(not r["spans"] for r in extra), 720)
        training = [*paragraphs("train"), *extra]
        self.assertEqual(len(training), 12906)
        for r in extra:
            if r["language"] == "es":
                self.assertNotRegex(r["text"], r"(?i)\b(?:de|a)\s+el\b")
                if r["text"].startswith("El recibo del "):
                    self.assertTrue(ticket(r)["target"].startswith("El recibo del ["))
        turns = comparison_views()
        self.assertEqual(len(turns["dialogue_pairs"]), 180)
        self.assertEqual(len(turns["stress"]), 1059)
        for suite in ("utility", "generalization", "coreference"):
            self.assertTrue(any(row["probes"] for row in turns[suite]), suite)
        for suite, counts in overlap(training, list(paragraphs("validation")), turns).items():
            self.assertEqual(counts["duplicate_text"], 0, suite)
            self.assertEqual(counts["duplicate_word_sequence"], 0, suite)
        # Hard checks on the new families only. Earlier materials share
        # common expressions. Closed place and demographic vocabularies recur.
        training_phrases = overlap(extra, list(paragraphs("validation")), turns)
        self.assertFalse(any(c["shared_six_words"] for c in training_phrases.values()))
        heldout = " ".join(t for group in turns.values() for case in group for t in case["turns"])
        heldout += " " + " ".join(r["text"] for r in paragraphs("validation"))

        def accent_free(text):
            return "".join(
                c
                for c in unicodedata.normalize("NFKD", clean(text))
                if not unicodedata.combining(c)
            )

        f = supplement.frames
        for normalize in (clean, accent_free):
            vocabulary = set(re.findall(r"[^\W_]+", normalize(heldout)))
            self.assertTrue(
                vocabulary.isdisjoint(normalize(x) for x in f.FIRST + f.LAST + f.BRANDS)
            )
        self.assertEqual(len({r["id"] for r in training}), len(training))
        self.assertEqual(len({clean(r["text"]) for r in training}), len(training))
        marked = {clean(s.source(r["text"])) for r in training for s in annotations(r)}
        self.assertFalse(
            marked
            & {clean(s.source(r["text"])) for r in paragraphs("validation") for s in annotations(r)}
        )

    def test_reviewed_values_cover_bands_durations_and_counteroffers(self):
        categories = Counter()
        offers = Counter()
        for record, ordered in supplement.proposals():
            prices = {
                key: slot.category for key, slot in ordered if key in {"price", "second_price"}
            }
            if len(prices) == 2:
                offers[len(set(prices.values()))] += 1
            for key, slot in ordered:
                if key in {"wait", "percent", "date"}:
                    categories[slot.category] += 1
                if key == "age":
                    target = ticket(record)["target"]
                    categories[re.search(r"\[(AGE_.*?|ADULT)\]", target)[1]] += 1
        self.assertEqual(offers, {1: 216, 2: 72})
        for unit in ("HOURS", "DAYS", "WEEKS", "MONTHS"):
            self.assertEqual(categories["DURATION_" + unit], 72)
        for band in ("AGE_18-29", "AGE_30-49", "AGE_50-69", "AGE_70+"):
            self.assertEqual(categories[band], 24)
        self.assertEqual(categories["ADULT"], 96)
        for kind in (
            "PERCENT_SUBUNIT",
            "PERCENT_UNITS",
            "PERCENT_TENS",
            "DATE_JAN_APR",
            "DATE_MAY_AUG",
            "DATE_SEP_DEC",
        ):
            self.assertGreater(categories[kind], 0)

    def test_unlabeled_turns_and_apostrophes_are_in_overlap_audit(self):
        from evaluation.validation import overlap

        source = {"text": "Lio’s bag.", "spans": [{"start": 0, "end": 5, "kind": "PERSON"}]}
        checks = [
            {"turns": ["Lio's bag."], "probes": ["Lio's"]},
            {"turns": ["I have Lio's key."], "probes": []},
        ]
        result = overlap([source], [], {"test": checks})["test"]
        self.assertEqual(result["probes_matching_training_values"], 1)
        self.assertEqual(result["duplicate_text"], 1)
        self.assertEqual(result["contains_training_value_words"], 2)
        self.assertNotIn("Lio", str(result))

    def test_stale_or_excluded_approval_is_a_hard_stop(self):
        record, check = next(supplement.queue())
        approval = {
            "id": record["id"],
            "reviewer": "codex",
            "binding": check["binding"],
            "spans": [],
            "decision": "approve",
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(supplement, "queue", return_value=[(record, check)]),
        ):
            path = Path(tmp) / "ledger.jsonl"
            stale = dict(approval, binding="0" * 64)
            excluded = dict(approval, decision="exclude")
            path.write_text(serialized(dict(approval, id="unrelated")) + "\n")
            with self.assertRaisesRegex(Reject, "review_schema"):
                supplement.reviewed_rows(path)
            extra = dict(approval, id="0" * 24)
            for items in ([], [stale], [excluded], [approval, extra]):
                path.write_text("".join(serialized(x) + "\n" for x in items))
                with self.assertRaisesRegex(Reject, "supplement_review"):
                    supplement.reviewed_rows(path)

    def test_categories_are_exact_and_preserve_the_referent(self):
        for kind, bad in (
            ("price", "[MONEY_1]"),
            ("second_price", "[MONEY_THOUSANDS_1]"),
            ("first", "[PERSON_2]"),
            ("city", "[PLACE_1]"),
            ("short_object", "[DETAIL_1]"),
            ("age", "[AGE_70+]"),
            ("item_again", "[SUITCASE_2]"),
        ):
            row, slots = next(
                (r, slots)
                for r, slots in supplement.proposals()
                if any(k == kind for k, _ in slots)
            )
            index = next(i for i, (k, _) in enumerate(slots) if k == kind)
            review = ticket(row)
            supplement.validate_targets(row, slots, review)
            review["replacements"][index] = bad
            with self.subTest(kind=kind), self.assertRaisesRegex(Reject, "category|label"):
                supplement.validate_targets(row, slots, review)

    def test_row_without_sensitive_data_cannot_be_rewritten(self):
        row = supplement.row("en", "neg", "I did not offer to pay.", [])
        wrong = dict(ticket(row), target="I offered to pay.")
        with self.assertRaisesRegex(Reject, "literal"):
            supplement.validate_targets(row, [], wrong)

    def test_staged_data_contains_baseline_then_exact_addition(self):
        from research.pack import stage

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "draft"
            stage(root, supplement=True)
            data = root / "dataset" / "data"
            rows = [json.loads(line) for line in (data / "train.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 12906)
            self.assertEqual([r["id"] for r in rows[:6426]], [r["id"] for r in paragraphs("train")])
            self.assertEqual({r["source"] for r in rows[6426:]}, {supplement.EDITION})
            stripped = [
                {k: row[k] for k in ("family", "id", "language", "text", "spans")}
                for row in rows[6426:]
            ]
            self.assertEqual(digest(stripped), EXTRA_DIGEST)
            self.assertEqual(sum(row["spans"] != row["seed_spans"] for row in rows[6426:]), 2819)
            self.assertEqual(len((data / "validation.jsonl").read_text().splitlines()), 207)
            self.assertFalse((root / "model").exists())

    @unittest.skipUnless(
        all(importlib.util.find_spec(name) for name in ("torch", "transformers", "peft")),
        "optional training dependencies",
    )
    def test_training_and_distribution_cannot_mix_editions(self):
        from research.pack import clean_recipe
        from research.resources import THREADS
        from research.train import expanded_code, prepare, recipe

        for split in ("train", "validation"):
            with self.assertRaisesRegex(ValueError, "fully reviewed"):
                prepare(split, supplement=True)
        limits = {
            "threads": dict.fromkeys(THREADS, "1"),
            "nice": 20,
            "monitor_swap": True,
            "reserve_override_gib": 16,
            "device": "cpu",
        }
        safe = {
            "recipe": recipe(),
            "fit_limits": limits,
            "supplement": supplement.lineage(),
            "training_rows": 12906,
            "expanded_code": expanded_code("google/gemma-3-270m"),
        }

        def encode(metadata):
            return clean_recipe(
                {"sha256": "a" * 64, "experiment": metadata, "base": "google/gemma-3-270m"}
            )

        self.assertEqual(encode(dict(safe, notes="omit")), safe)
        with self.assertRaises(Reject):
            clean_recipe(
                {
                    "experiment": {},
                    "sha256": "43dd5361639c5868c1d90a938cb4b9421a2c21836e045944738d41c07660d2e9",
                }
            )
        for bad in (
            {},
            dict(safe, fit_limits=dict(limits, notes="omit")),
            dict(safe, fit_limits=dict(limits, nice=1)),
            dict(safe, fit_limits=dict(limits, device="cuda")),
            dict(safe, recipe={}),
            dict(safe, expanded_code={}),
            dict(safe, fit_limits=dict(limits, reserve_override_gib=1)),
            dict(safe, supplement={}),
            dict(safe, training_rows=True),
        ):
            with self.assertRaises(Reject):
                encode(bad)
