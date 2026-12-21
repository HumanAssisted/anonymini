"""Synthetic replays for paired sampling, uncertainty and public output limits."""

import importlib.util
import io
import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from evaluation.sources import Document, Mark
from tests.test_stratified import HAS_MODEL, NoSpans, check, doc


def item(group="g", language="en"):
    return Document("maskera", language, "Does this work?", group, (Mark(5, 9, "UNTYPED"),))


@unittest.skipUnless(HAS_MODEL, "requires model extras")
class SampleComparisons(unittest.TestCase):
    def test_clustered_changes_across_languages_and_undefined_controls(self):
        from evaluation.sample_compare import compare_rows, unpack

        docs = [item(g, lang) for g in ("one", "two") for lang in ("sv", "en")]
        good = unpack([1, 1, 1, 0, 1, 1, 1, 0, 0], docs[0], True)
        exposed = unpack([1, 1, 1, 0, 1, 0, 0, 1, 0], docs[0], True)
        refused = unpack([1, 1, 1, 0, 0, 0, 0, 0, 0], docs[0], True)
        before = [refused, good, refused, good]
        after = [good, exposed, good, exposed]
        result = compare_rows(docs, before, after)
        self.assertEqual(result, compare_rows(docs, before, after))
        changes = result["transitions"]["all"]
        self.assertEqual(changes["full_gains"], 2)
        self.assertEqual(changes["full_losses"], 2)
        self.assertEqual(changes["new_probe_return"], 2)
        self.assertEqual(result["transitions"]["sv"]["both_returned"], 0)
        # If translations had been resampled separately, the interval would widen.
        self.assertEqual(result["effects"]["full"]["ci95_pp"], [0, 0])
        self.assertEqual(result["effects"]["incomplete"]["change_pp"], 50)
        self.assertEqual(result["slices"]["sv"]["effects"]["full"]["ci95_pp"], [100, 100])
        self.assertEqual(result["slices"]["en"]["effects"]["full"]["ci95_pp"], [-100, -100])
        self.assertEqual(result["slices"]["maskera"]["support"]["positive"]["groups"], 2)
        self.assertTrue(result["support"]["positive"]["few_or_dominant_groups"])
        self.assertEqual(result["support"]["positive"]["max_group_share"], 0.5)
        self.assertEqual(result["slices"]["screen_passed"]["effects"], result["effects"])
        self.assertIsNone(result["effects"]["negative_untouched"]["ci95_pp"])
        varied = compare_rows(docs, [refused] * 4, [good, good, exposed, exposed])
        self.assertEqual(varied["transitions"]["all"]["abstain_to_probe_return"], 2)
        self.assertEqual(varied["effects"]["full"]["ci95_pp"], [0, 100])

    def test_negative_controls_and_runtime_contract(self):
        from evaluation.sample_compare import compare_rows, report, unpack

        with (
            patch("unicodedata.unidata_version", "15.0.0"),
            self.assertRaisesRegex(ValueError, "Unicode"),
        ):
            report(None, [], {})
        row = doc("Can we talk?", source="maskera")
        changed, same, rejected = [
            unpack([0, 0, 1, 0, returned, 0, 0, 0, kept], row, True)
            for returned, kept in ((1, 0), (1, 1), (0, 0))
        ]
        result = compare_rows([row] * 3, [changed, same, rejected], [same, changed, same])
        transitions = result["transitions"]["all"]
        self.assertEqual(transitions["both_negative_returned"], 2)
        self.assertEqual(transitions["negative_gains"], 1)
        self.assertEqual(transitions["negative_losses"], 1)
        self.assertEqual(transitions["negative_untouched_gains"], 2)
        self.assertEqual(result["singleton_strata"], 1)
        self.assertIsNone(result["effects"]["incomplete"]["change_pp"])

    def test_outcomes_are_bound_to_docs_and_group_totals(self):
        from evaluation.sample_compare import checked_rows, unpack
        from evaluation.stratified import block_results

        docs = [item()]
        part = block_results(docs, None, "sample", check)
        checked_rows(part, docs, [True])
        with self.assertRaises(ValueError):
            checked_rows(part, docs, [False])
        for col in range(9):
            row = part["rows"][0].copy()
            row[col] = 2
            with self.subTest(col=col), self.assertRaises(ValueError):
                unpack(row, docs[0], True)
        with patch.dict(part["by_kind"], private={"targets": 0}), self.assertRaises(ValueError):
            checked_rows(part, docs, [True])
        with (
            patch.dict(part["by_kind"]["UNTYPED"], targets=2),
            self.assertRaisesRegex(ValueError, "entity totals"),
        ):
            checked_rows(part, docs, [True])
        with (
            patch.dict(part["by_kind"]["UNTYPED"], covered=2),
            self.assertRaisesRegex(ValueError, "entity counts"),
        ):
            checked_rows(part, docs, [True])
        for key in ("rows", "scores", "by_kind", "by_language", "parity", "timing"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "sample block"):
                checked_rows(part | {key: None}, docs, [True])
        part["scores"]["all"]["full"] += 1
        with self.assertRaisesRegex(ValueError, "sample totals"):
            checked_rows(part, docs, [True])

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "needs pyarrow for run metadata")
    def test_compare_all_systems_without_releasing_internals(self):
        from evaluation import sample_compare, stratified
        from research.resources import runtime_limits

        docs = [item(), doc("Can we talk?", group="private_key", source="maskera")]
        shape = (2, 1, 1, 2, 2)
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(stratified.SHAPES, paired=shape, sample=shape),
            patch("evaluation.experiment.authored_keys", return_value=set()),
            patch("evaluation.experiment.dialogue_keys", return_value=set()),
            patch("evaluation.compare.check_header"),
            patch("evaluation.compare.check_selection"),
            redirect_stdout(io.StringIO()),
        ):
            version = stratified.implementation()
            root = Path(temp)
            for i, name in enumerate(sample_compare.SYSTEMS + sample_compare.CHALLENGERS):
                mode = "paired" if name == "e2b-expanded" else "sample"
                args = Namespace(mode=mode, output=root / f"{name}-{mode}", resume=False)
                meta = {"size": name.split("-")[0]}
                if i:
                    meta.update(
                        dict.fromkeys(
                            (
                                "validation_sha256",
                                "review_sha256",
                                "validation_review_sha256",
                                "runtime",
                                "batch_size",
                                "threads",
                                "recipe",
                                "rank",
                                "fit_limits",
                            ),
                            1,
                        )
                    )
                    meta.update(
                        seed=1729,
                        epoch=3,
                        adapter_sha256=str(i) * 64,
                        limits=runtime_limits(),
                        fit_limits=dict(
                            runtime_limits(),
                            reserve_override_gib=48 if name in sample_compare.CHALLENGERS else 12,
                        ),
                        train_sha256="a" * 64,
                    )
                    if name.endswith("-expanded"):
                        meta.update(supplement={}, train_sha256="b" * 64)
                stratified.trial(args, NoSpans() if i else None, meta, check, version, docs, {})
            result = sample_compare.report(root, docs, {})
            self.assertEqual(len(result["paired"]), len(sample_compare.PAIRS))
            extended = sample_compare.report(root, docs, {}, challengers=True)
            self.assertEqual(len(extended["systems"]), 8)
            self.assertIn("qwen2b-expanded_minus_mbert-expanded", extended["paired"])
            for name in sample_compare.CHALLENGERS:
                self.assertNotIn(name, result["systems"])
                self.assertEqual(extended["systems"][name]["fit_reserve_gib"], 48)
                self.assertEqual(extended["systems"][name]["mode"], "sample")
            self.assertEqual(extended["systems"]["e2b-expanded"]["fit_reserve_gib"], 12)
            self.assertEqual(result["groups"], 2)
            info = result["systems"]["e2b-expanded"]
            self.assertTrue(info["supplement"])
            self.assertEqual(info["parity"]["compared"], 2)
            self.assertEqual(info["mode"], "paired")
            self.assertIn("refusals_by_language", info)
            self.assertEqual(len(result["sample_compare_sha256"]), 64)
            for bad in (docs[0].text, docs[1].text, "private_key", '"rows"', '"provenance"'):
                self.assertNotIn(bad, json.dumps(result))
            headers = {
                name: json.loads((root / f"{name}-sample/run.json").read_text())["provenance"]
                for name in sample_compare.SYSTEMS[:-1]
            }
            challenger = json.loads((root / "mbert-expanded-sample/run.json").read_bytes())[
                "provenance"
            ]
            challenger["model"]["fit_limits"]["threads"] = {}
            with self.assertRaisesRegex(ValueError, "mixed fit settings"):
                sample_compare.check_models({**headers, "mbert-expanded": challenger})
            headers["1b-expanded"]["model"]["adapter_sha256"] = "1" * 64
            with self.assertRaisesRegex(ValueError, "repeated adapter"):
                sample_compare.check_models(headers)
            head = root / "e2b-expanded-paired" / "run.json"
            original = head.read_text()
            for k, v in (("scope", "batch"), ("sample_design", []), ("paired_digest", "x")):
                head.write_text(json.dumps(json.loads(original) | {k: v}))
                with self.assertRaisesRegex(ValueError, "wrong sample"):
                    sample_compare.report(root, docs, {})
            info = json.loads(original)
            del info["provenance"]["model"]["supplement"]
            head.write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError, "wrong sample"):
                sample_compare.report(root, docs, {})
            head.write_text(original)
            block = head.parent / "0000.json"
            data = json.loads(block.read_text())
            data["result"]["rows"][0][0] = 0
            block.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "damaged sample block"):
                sample_compare.report(root, docs, {})
