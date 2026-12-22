"""Offline mBERT regressions. Tiny random tensors, no network or external weights."""

import importlib.util
import json
import os
import tempfile
import unittest
from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

from anonymini.schema import Reject


@unittest.skipUnless(
    all(importlib.util.find_spec(k) for k in ("torch", "transformers", "safetensors", "peft")),
    "optional research dependencies",
)
class EncoderTests(unittest.TestCase):
    def test_closed_inputs_and_resume_identity(self):
        from research import mbert

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, ANONYMINI_BASE_MBERT=tmp):
            for value in (None, b"{}", b" " * 625, b"x" * 626):
                if value is not None:
                    Path(tmp, "config.json").write_bytes(value)
                with self.assertRaisesRegex(Reject, "base_checkpoint"):
                    mbert.read("config.json")
        with (
            patch.object(mbert.sys, "platform", "darwin"),
            patch.object(mbert, "monitoring", return_value=False),
            patch.object(mbert, "_fit") as train,
        ):
            with self.assertRaisesRegex(SystemExit, "MONITOR_SWAP"):
                mbert.fit(Path("unused"))
            train.assert_not_called()

        trial = mbert.Trial()
        with patch.object(mbert, "implementation", return_value={}):
            self.assertNotEqual(trial.revision, mbert.Trial().revision)
        self.assertEqual(trial.revision, mbert.Trial().revision)

    def test_adapter_requires_an_explicit_pin_and_training_implementation(self):
        from research import infer, mbert

        model = Mock(code=mbert.implementation())
        args = Namespace(size="mbert", adapter=Path("unused"), expected_sha256="a" * 64)
        with (
            patch.object(mbert, "_load_checked") as load,
            patch("anonymini.model._read") as read,
            patch.object(infer, "adapter_files", side_effect=lambda path: nullcontext(path)),
        ):
            with self.assertRaisesRegex(Reject, "incompatible_adapter"):
                mbert.load(args.adapter, "")
            load.assert_not_called()
            for blob in (b"bad", b"{}", b"[]", b'{"experiment":{"challenger_code":{}}}'):
                read.return_value = blob
                with self.assertRaisesRegex(Reject, "incompatible_adapter"):
                    infer.load_pinned(args)
                load.assert_not_called()
            read.assert_called_with(args.adapter / "adapter.json", 65536)
            read.return_value = json.dumps({"experiment": {"challenger_code": model.code}}).encode()
            for exp in (None, [], {}, {"challenger_code": {}}):
                load.return_value = model, {"experiment": exp}
                with self.assertRaisesRegex(Reject, "incompatible_adapter"):
                    infer.load_pinned(args)
            load.return_value = model, {"experiment": {"challenger_code": model.code}}
            self.assertIs(infer.load_pinned(args)[0], model)
            load.assert_called_with(args.adapter, args.expected_sha256, mbert.Multilingual)

    def test_real_layers_legacy_names_and_absolute_positions(self):
        import torch
        from tokenizers import Tokenizer, models, pre_tokenizers, processors

        from research import mbert

        torch.set_num_threads(1)
        config = mbert.BertConfig(
            vocab_size=11,
            num_hidden_layers=12,
            hidden_size=12,
            intermediate_size=17,
            num_attention_heads=3,
            max_position_embeddings=32,
            layer_norm_eps=1e-6,
        )
        original = mbert.BertModel(config, add_pooling_layer=False).eval()
        state = {
            "bert."
            + k.replace(".LayerNorm.weight", ".LayerNorm.gamma").replace(
                ".LayerNorm.bias", ".LayerNorm.beta"
            ): v
            for k, v in original.state_dict().items()
        }
        key = "bert.embeddings.LayerNorm.gamma"
        for bad in (
            {},
            {**state, key: state[key].half()},
            {**state, "bert.embeddings.LayerNorm.weight": state[key]},
        ):
            with self.assertRaisesRegex(Reject, "base_checkpoint"):
                mbert.encoder(config, bad)

        tok = mbert.Pieces.__new__(mbert.Pieces)
        tok.tokenizer = Tokenizer(
            models.WordPiece(
                {
                    w: i
                    for i, w in enumerate(
                        [
                            "[PAD]",
                            "[UNK]",
                            "[CLS]",
                            "[SEP]",
                            "la",
                            "casa",
                            "roja",
                            "är",
                            "min",
                            "väska",
                            ".",
                        ]
                    )
                },
                unk_token="[UNK]",
            )
        )
        tok.tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
        tok.tokenizer.post_processor = processors.TemplateProcessing(
            single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
        )
        tok.tokenizer.enable_padding(direction="left", pad_id=0, pad_token="[PAD]")
        model = mbert.Multilingual.__new__(mbert.Multilingual)
        torch.nn.Module.__init__(model)
        model.tokenizer = tok
        model.width = 12
        model._attach(mbert.encoder(config, state))
        texts = ["min väska", "la casa roja."]
        batch = tok(
            texts, padding=True, truncation=False, return_offsets_mapping=True, return_tensors="pt"
        )
        self.assertEqual(batch["position_ids"][0].tolist(), [0, 0, 0, 1, 2, 3])
        self.assertEqual(batch.pop("offset_mapping")[0, 3].tolist(), [0, 3])
        model.eval()
        with torch.inference_mode():
            reference = original(input_ids=torch.tensor([[2, 8, 9, 3]])).last_hidden_state
            actual = model.encoder(**batch).last_hidden_state
            torch.testing.assert_close(actual[0:1, 2:], reference, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(
                model(texts)[0, :2], model(texts[:1])[0], rtol=1e-5, atol=1e-5
            )
        model.train()
        model(texts).square().mean().backward()
        gradients = [p.grad for n, p in model.encoder.named_parameters() if "lora_B" in n]
        self.assertEqual(len(gradients), 6)
        self.assertTrue(
            all(t is not None and torch.isfinite(t).all() and t.abs().max() > 0 for t in gradients)
        )
