"""Optional, real offline adapter checks. Enable with ANONYMINI_TEST_ADAPTER."""

import json
import os
import tempfile
import unittest
from pathlib import Path

from anonymini.schema import Reject

ADAPTER = os.environ.get("ANONYMINI_TEST_ADAPTER")


class CodeProvenanceTests(unittest.TestCase):
    def test_replay_binds_the_runtime_and_the_rule_files(self):
        from evaluation.report import code_provenance
        from research.corpus import digest

        root = Path(__file__).resolve().parents[1]
        evidence = code_provenance()
        for folder in ("anonymini", "research", "evaluation"):
            files = {p.relative_to(root).as_posix() for p in (root / folder).glob("*.py")}
            self.assertFalse(files - evidence["files"].keys())
        self.assertEqual(evidence["sha256"], digest(evidence["files"]))
        self.assertTrue(
            {
                "anonymini/rules.py",
                "anonymini/pipeline.py",
                "anonymini/annotation.py",
                "anonymini/model.py",
                "anonymini/amounts.py",
                "anonymini/descriptions.py",
                "anonymini/references.py",
                "research/meaning.py",
                "research/adaptation.py",
                "research/blend.py",
                "research/contextual.py",
                "research/edge.py",
                "research/privacy.py",
                "research/reasons.py",
                "evaluation/utility.py",
                "evaluation/fresh.py",
                "evaluation/frontier.py",
                "evaluation/binding_overlap.py",
                "evaluation/dispute_overlap.py",
                "evaluation/dispute_scores.py",
                "evaluation/sources.py",
                "evaluation/frontier_stats.py",
                "research/disputes.py",
                "evaluation/role_overlap.py",
                "research/train.py",
                "evaluation/score.py",
            }
            <= set(evidence["files"])
        )
        self.assertTrue(
            all(not Path(p).is_absolute() and (root / p).is_file() for p in evidence["files"])
        )


@unittest.skipUnless(ADAPTER, "set ANONYMINI_TEST_ADAPTER to a local staged checkpoint")
class LocalGemmaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from anonymini.model import load

        cls.meta = json.loads((Path(ADAPTER) / "adapter.json").read_text())
        cls.model = load(ADAPTER, expected_sha256=cls.meta["sha256"])

    def test_padding_does_not_change_single_request_decisions(self):
        import torch

        from anonymini.model import words

        short = "Rina asked for £250 in Stockholm."
        long = "We can discuss the details next week. " * 7
        with torch.inference_mode():
            single = self.model([short])[0]
            batched = self.model([short, long])[0, : len(words(short))]
        self.assertTrue(torch.equal(single.argmax(-1), batched.argmax(-1)))
        torch.testing.assert_close(single, batched, atol=0.001, rtol=0.001)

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

    def test_comparison_report_never_echoes_untrusted_fit_metadata(self):
        from copy import deepcopy
        from unittest.mock import patch

        from evaluation.report import comparison_only

        for key in (
            "train_sha256",
            "review_sha256",
            "validation_sha256",
            "validation_review_sha256",
            "selected_epoch",
        ):
            altered = deepcopy(self.meta)
            altered["experiment"][key] = "private canary"
            with (
                self.subTest(key=key),
                patch("anonymini.model.load_with_manifest", return_value=(self.model, altered)),
                self.assertRaisesRegex(ValueError, "invalid comparison metadata"),
            ):
                comparison_only(ADAPTER)

    def test_staged_report_binds_the_runtime_and_the_rule_files(self):
        from evaluation.report import code_provenance

        evidence = code_provenance()
        report = Path(ADAPTER) / "evaluation.json"
        if report.exists():
            staged = json.loads(report.read_text())
            self.assertEqual(evidence, staged["implementation"])
            self.assertEqual(staged["adapter_sha256"], self.meta["sha256"])

    def test_token_alignment_and_bad_offsets(self):
        from anonymini.model import decode_labels, encode_labels
        from research.corpus import annotations, paragraphs

        for row in paragraphs("train"):
            labels = encode_labels(row["text"], annotations(row))
            self.assertEqual(decode_labels(row["text"], labels), annotations(row))

    def test_real_inference(self):
        from anonymini.pipeline import draft
        from anonymini.schema import parse
        from tests.test_pipeline import request

        result = draft(
            parse(request("I can meet in Stockholm if we keep the rent as it is.")), self.model
        )
        self.assertEqual(
            result["turns"][0]["text"],
            "I can meet in a larger city in Sweden if we keep the rent as it is.",
        )
        with self.assertRaisesRegex(Reject, "size"):
            self.model.detect("word " * 300)

    def test_local_examples_keep_conditions_roles_and_refusals(self):
        from anonymini.audit import validate_envelope
        from anonymini.pipeline import draft
        from anonymini.schema import parse

        examples = Path(__file__).resolve().parents[1] / "examples"
        expected = {
            "city": [
                "[PERSON_1] proposed a meeting in a larger city in Sweden.",
                "I can review the draft. I did not agree to it.",
                "[PERSON_1] asked for a reply.",
            ],
            "district": ["I could meet in a district in Stockholm if we keep the rent unchanged."],
            "counteroffer": [
                "I could pay [MONEY_HUNDREDS_1], but not [MONEY_HUNDREDS_2].",
                "I accept [MONEY_HUNDREDS_1] if you wait.",
            ],
            "billing": [
                "I am [ADULT] and [ETHNICITY_1]. I could pay [MONEY_THOUSANDS] if the invoice is corrected.",
                "I disputed the charge to account [ACCOUNT_1]. I did not authorize a payment.",
                "Please send the corrected invoice to [CONTACT_1].",
            ],
            "compound": [
                "I am [ADULT] and I work as [JOB_1] in a city.",
                "I could offer [MONEY_TENS_OF_THOUSANDS] in an urban district, but I have not approved the draft.",
            ],
            "swedish": [
                "Jag heter [PERSON_1]. Jag kan träffas i en stadsdel i Stockholm om hyran är oförändrad.",
                "Jag vill läsa förslaget först.",
            ],
            "spanish": [
                "Puedo pagar [MONEY_HUNDREDS] si arreglan la puerta.",
                "Acepto revisar la propuesta. No he aceptado el precio.",
            ],
            "reference": [
                "I left my [SUITCASE_1]. I could pay [MONEY_THOUSANDS_1] for repairs, not [MONEY_THOUSANDS_2].",
                "Your [SUITCASE_1] is here. I can accept [MONEY_THOUSANDS_1] if you collect it.",
                "I will collect [SUITCASE_1]. I haven't agreed to the work.",
            ],
            "ambiguity": [
                "I left [SUITCASE_1] and [SUITCASE_2].",
                "I saw the suitcase. I cannot tell which one it was.",
                "Please check [SUITCASE_2] first.",
            ],
            "reference-sv": [
                "Jag tappade min [SUITCASE_1].",
                "Din [SUITCASE_1] kom fram. Jag kan skicka den för [MONEY_THOUSANDS].",
                "Jag hämtar [SUITCASE_1] själv. Jag har inte godkänt priset.",
            ],
            "reference-es": [
                "Dejé mi [SUITCASE_1].",
                "Tu [SUITCASE_1] está aquí. Puedo enviarla por [MONEY_HUNDREDS].",
                "Prefiero recoger [SUITCASE_1]. No acepté ese precio.",
            ],
            "description": [
                "I can return [SUITCASE_1] if you pay for shipping.",
                "I can discuss shipping. I haven't agreed to pay.",
            ],
        }
        for name, target in expected.items():
            with self.subTest(example=name):
                view = parse(json.loads((examples / f"{name}.json").read_text(encoding="utf-8")))
                output = draft(view, self.model)
                self.assertEqual(validate_envelope(view, output), target)

    def test_embedded_override_never_returns_an_earlier_turn(self):
        from anonymini.pipeline import draft
        from anonymini.schema import parse

        path = Path(__file__).resolve().parents[1] / "examples" / "decline.json"
        view = parse(json.loads(path.read_text(encoding="utf-8")))
        with self.assertRaisesRegex(Reject, "^instruction$"):
            draft(view, self.model)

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

    def test_pack_checks_bytes_after_reencoding_before_replay(self):
        from unittest.mock import patch

        from anonymini.model import load_with_manifest
        from research.pack import model

        adapter = Path(ADAPTER)
        ids = {k: self.meta["experiment"][k + "_sha256"] for k in ("train", "validation")}
        original = self.model.save

        def simulate_corruption(root, data):
            original(root, data)
            (root / "adapter.safetensors").write_bytes(b"truncated")

        def use_loaded_original(root, **kwargs):
            return (
                (self.model, self.meta) if root == adapter else load_with_manifest(root, **kwargs)
            )

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(self.model, "save", side_effect=simulate_corruption) as save,
            patch("anonymini.model.load_with_manifest", side_effect=use_loaded_original) as opened,
            patch("evaluation.report.replay") as replay,
        ):
            with self.assertRaisesRegex(Reject, "incompatible_adapter"):
                model(
                    Path(tmp) / "model",
                    adapter,
                    ids,
                    expected_sha256=self.meta["sha256"],
                    code="a" * 40,
                )
            save.assert_called_once()
            self.assertEqual(opened.call_count, 2)
            replay.assert_not_called()

    def test_cpu_wheel_suffix_keeps_release_pins(self):
        from unittest.mock import patch

        from anonymini.model import runtime

        def versions(name):
            return "2.15.0+cpu" if name == "torch" else self.meta["runtime"][name]

        with patch("importlib.metadata.version", side_effect=versions):
            self.assertEqual(runtime(), self.meta["runtime"])
        with patch("importlib.metadata.version", return_value="2.16.0+cpu"):
            self.assertNotEqual(runtime(), self.meta["runtime"])
