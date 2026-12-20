"""Optional, real offline adapter checks. Enable with ANONYMINI_TEST_ADAPTER."""

import json
import os
import tempfile
import unittest
from pathlib import Path

from anonymini.schema import Reject

ADAPTER = os.environ.get("ANONYMINI_TEST_ADAPTER")


@unittest.skipUnless(ADAPTER, "set ANONYMINI_TEST_ADAPTER to a local staged checkpoint")
class LocalGemmaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from anonymini.model import load

        cls.meta = json.loads((Path(ADAPTER) / "adapter.json").read_text())
        cls.model = load(ADAPTER, expected_sha256=cls.meta["sha256"])

    def test_weights_and_validation_replay(self):
        from anonymini.model import checksum
        from research.review import TRAIN_REVIEW, VALIDATION_REVIEW
        from research.train import prepare, validate

        experiment = self.meta["experiment"]
        self.assertEqual(experiment["review_sha256"], checksum(TRAIN_REVIEW))
        self.assertEqual(experiment["validation_review_sha256"], checksum(VALIDATION_REVIEW))
        rows, sha = prepare("validation")
        self.assertEqual(sha, experiment["validation_sha256"])
        actual = validate(self.model, rows)
        selected = experiment["history"][experiment["selected_epoch"] - 1]
        for key in ("macro_f2", "tp", "fp", "fn", "overredacted", "exact", "languages"):
            self.assertEqual(actual[key], selected[key])
        self.assertEqual(sum(p.numel() for p in self.model.adapter().values()), 421791)
        self.assertFalse(self.model.training)

    def test_token_alignment_and_bad_offsets(self):
        from anonymini.model import decode_labels, encode_labels
        from research.corpus import annotations, paragraphs

        for row in paragraphs("train"):
            labels = encode_labels(row["text"], annotations(row))
            self.assertEqual(decode_labels(row["text"], labels), annotations(row))

    def test_real_inference(self):
        from anonymini.pipeline import draft
        from anonymini.schema import parse

        from .test_pipeline import request

        result = draft(
            parse(request("I can meet in Stockholm if we keep the rent as it is.")), self.model
        )
        self.assertEqual(
            result["turns"][0]["text"],
            "I can meet in a larger city in Sweden if we keep the rent as it is.",
        )
        with self.assertRaisesRegex(Reject, "size"):
            self.model.detect("word " * 300)

    def test_invalid_checkpoint_is_not_a_rules_fallback(self):
        from anonymini.model import load

        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            for content in ("[]", "{}", "0" * 66000, json.dumps(self.meta)):
                (root / "adapter.json").write_text(content)
                (root / "adapter.safetensors").write_bytes(b"invalid")
                with self.assertRaisesRegex(Reject, "incompatible_adapter"):
                    load(root)

    def test_adapter_pin_is_external_to_the_manifest(self):
        from anonymini.model import load

        for pin in ("", "a" * 64, "garbage"):
            with self.subTest(pin=pin), self.assertRaisesRegex(Reject, "incompatible_adapter"):
                load(ADAPTER, expected_sha256=pin)
