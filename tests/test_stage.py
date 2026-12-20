import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from anonymini.audit import residual
from evaluation.score import anchored, blind_prompt, fixtures, request
from research.corpus import paragraphs
from research.pack import stage
from research.review import TRAIN_REVIEW, VALIDATION_REVIEW, decisions, reviewed


class DistributionTests(unittest.TestCase):
    def test_reviews_bind_every_paragraph_and_template(self):
        for split, ledger, count, families in (
            ("train", TRAIN_REVIEW, 5034, 768),
            ("validation", VALIDATION_REVIEW, 207, 132),
        ):
            rows = reviewed(split, ledger, require_all=True)
            self.assertEqual(len(rows), count)
            self.assertEqual(len({r["family"] for r in rows}), families)
            self.assertEqual({r["id"] for r in rows}, set(decisions(ledger)))

    def test_no_holdout_or_extra_content_is_staged(self):
        with tempfile.TemporaryDirectory() as base:
            target = Path(base) / "bundle"
            (Path(base) / "private.txt").write_text("canary")
            stage(target)
            with self.assertRaises(FileExistsError):
                stage(target)
            files = {str(p.relative_to(target)) for p in target.rglob("*") if p.is_file()}
            self.assertEqual(
                files,
                {
                    "dataset/README.md",
                    "dataset/LICENSE",
                    "dataset/SHA256SUMS",
                    "dataset/data/train.jsonl",
                    "dataset/data/validation.jsonl",
                },
            )
            ds = target / "dataset"
            for line in (ds / "SHA256SUMS").read_text().splitlines():
                expected, name = line.split("  ")
                self.assertEqual(hashlib.sha256((ds / name).read_bytes()).hexdigest(), expected)
            holdouts = {
                t
                for suite in ("blind", "dev", "replication", "confirmation")
                for case, _ in fixtures(suite)
                for t in case["turns"]
            }
            for split in ("train", "validation"):
                lines = (ds / "data" / (split + ".jsonl")).read_text().splitlines()
                for line, source in zip(lines, paragraphs(split), strict=True):
                    item = json.loads(line)
                    self.assertEqual(item["text"], source["text"])
                    self.assertEqual(item["spans"], source["spans"])
                    self.assertFalse(residual([item["target"]]))
                    self.assertEqual(item["review"], "codex")
                    self.assertTrue(
                        all(
                            any(
                                a["start"] <= b["start"] < b["end"] <= a["end"]
                                for a in item["spans"]
                            )
                            for b in item["seed_spans"]
                        )
                    )
                    self.assertNotIn(item["text"], holdouts)
                    self.assertNotIn("canary", line)

    def test_independent_suite_has_coverage_in_each_language(self):
        rows = list(fixtures("blind"))
        self.assertEqual(len(rows), 24)
        self.assertEqual(len(blind_prompt("blind").splitlines()), 25)
        for lang in ("en", "sv", "es"):
            part = [case for case, _ in rows if case["language"] == lang]
            self.assertEqual(len(part), 8)
            self.assertEqual({r["expect"] for r in part}, {"same", "reject", "rewrite"})
            for r in part:
                if r["expect"] != "reject":
                    self.assertEqual(len(r["anchors"]), len(r["turns"]))

    def test_fresh_challenge_is_disjoint_and_reference_has_no_answer_key(self):
        for suite, rewrites in (("replication", 6), ("confirmation", 8)):
            with self.subTest(suite=suite):
                self.check_new_suite(suite, rewrites)

    def check_new_suite(self, suite, rewrites):
        data = list(fixtures(suite))
        prompt = blind_prompt(suite).splitlines()[1:]
        self.assertEqual(len(data), (rewrites + 4) * 3)
        old = {
            t.casefold()
            for name in ("dev", "blind", "replication", "confirmation")
            if name != suite
            for row, _ in fixtures(name)
            for t in row["turns"]
        }
        old.update(r["text"].casefold() for s in ("train", "validation") for r in paragraphs(s))
        for language in ("en", "sv", "es"):
            part = [case for case, _ in data if case["language"] == language]
            self.assertEqual(
                Counter(r["expect"] for r in part), {"same": 2, "rewrite": rewrites, "reject": 2}
            )
        seen = set()
        for (case, _), line in zip(data, prompt, strict=True):
            self.assertEqual(case["source"], suite)
            self.assertEqual(json.loads(line), [case["id"], case["language"], case["turns"]])
            request(case)
            for text in case["turns"]:
                self.assertTrue(text.casefold() not in old and text.casefold() not in seen)
                seen.add(text.casefold())
            if case["expect"] == "reject":
                self.assertFalse(case["anchors"])
                self.assertFalse(case["probes"])
                continue
            self.assertEqual(bool(case["probes"]), case["expect"] == "rewrite")
            for p in case["probes"]:
                self.assertTrue(any(p.casefold() in t.casefold() for t in case["turns"]))
            for turn, phrases in zip(case["turns"], case["anchors"], strict=True):
                self.assertTrue(phrases and anchored(turn, phrases))

    def test_packed_cards_parse_locally_when_hub_tools_are_available(self):
        try:
            from huggingface_hub import DatasetCard, ModelCard
        except ImportError:
            self.skipTest("optional Hugging Face Hub library is not installed")

        from research.pack import card

        data = DatasetCard(
            card("dataset", edition="test", train=2, validation=1, reviewed=3, disagreements=1)
        )
        self.assertEqual(data.data.license, "mit")
        self.assertEqual(set(data.data.language), {"en", "sv", "es"})
        files = data.data.configs[0]["data_files"]
        self.assertEqual({f["path"] for f in files}, {"data/train.jsonl", "data/validation.jsonl"})
        model = ModelCard(
            card(
                "model",
                parameters=10,
                epochs=1,
                selected=1,
                threads=1,
                artifact="0" * 64,
                total=4,
                returned_eligible=2,
                eligible=3,
                abstained=2,
                returned_probe_cases=1,
                exposed_cases=0,
                anchor_error=0,
                must_reject=1,
                correct_reject=1,
                unsafe_return=0,
            )
        )
        self.assertEqual(model.data.license, "gemma")
        self.assertEqual(model.data.base_model, "google/gemma-3-270m")
