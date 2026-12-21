"""Offline unit checks for the two frozen row lookups and shared Gemma 4 layers."""

import hashlib
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from anonymini.schema import Reject

AVAILABLE = all(
    importlib.util.find_spec(k) for k in ("torch", "transformers", "safetensors", "peft")
)


@unittest.skipUnless(AVAILABLE, "optional Gemma dependencies")
class LoaderTests(unittest.TestCase):
    def test_only_requested_rows_and_scale_on_the_same_verified_descriptor(self):
        import torch

        from research.gemma4 import RowLookup, Tensor, verify_stream

        monitor = patch("research.gemma4.check_pressure")
        monitor.start()
        self.addCleanup(monitor.stop)

        src = torch.arange(32, dtype=torch.bfloat16).view(8, 4)
        with tempfile.TemporaryFile() as stream:
            data = b"prefix" + src.view(torch.uint8).numpy().tobytes()
            stream.write(data)
            stream.flush()
            with self.assertRaisesRegex(Reject, "base_checkpoint"):
                verify_stream(stream, "0" * 64)
            identity = verify_stream(stream, hashlib.sha256(data).hexdigest())
            layer = RowLookup(stream, identity, Tensor(6, (8, 4)), 4**0.5)
            inputs = torch.tensor([[0, 7, 3], [3, 0, 0]])
            with patch("os.pread", wraps=os.pread) as read:
                self.assertTrue(torch.equal(layer(inputs), src.float()[inputs] * 2))
                self.assertEqual(read.call_count, 3)
            original = os.pread
            with patch("os.pread", side_effect=lambda f, n, pos: original(f, min(n, 3), pos)):
                self.assertTrue(torch.equal(layer(inputs), src.float()[inputs] * 2))
            with (
                patch("os.pread", return_value=b""),
                self.assertRaisesRegex(Reject, "base_checkpoint"),
            ):
                layer(inputs)
            for i in (-1, 8):
                with self.assertRaisesRegex(Reject, "base_checkpoint"):
                    layer(torch.tensor([[i]]))
            with self.assertRaisesRegex(Reject, "size"):
                layer(torch.zeros((1, 257), dtype=torch.long))
            stream.truncate(12)
            with self.assertRaisesRegex(Reject, "base_checkpoint"):
                layer(inputs)

    def test_streamed_frozen_projection_uses_only_verified_descriptor(self):
        import torch

        from research import gemma4

        data = torch.randn(50, 100).bfloat16()
        field = gemma4.Tensor(6, data.shape)
        x = torch.randn(8, 100)
        with tempfile.TemporaryFile() as stream:
            stream.write(b"prefix" + data.view(torch.uint8).numpy().tobytes())
            stream.flush()
            projection = gemma4.FrozenProjection(stream, gemma4.fingerprint(stream), field)
            self.assertFalse(list(projection.parameters()))
            for _ in range(2):
                torch.testing.assert_close(
                    projection(x), torch.nn.functional.linear(x, data.float()), rtol=0, atol=0
                )
            stream.truncate(42)
            with self.assertRaisesRegex(Reject, "base_checkpoint"):
                projection(x)
            invalid = gemma4.FrozenProjection(stream, gemma4.fingerprint(stream), field)
            with self.assertRaisesRegex(Reject, "base_checkpoint"):
                invalid(x)
        with self.assertRaisesRegex(Reject, "base_checkpoint"):
            projection(x)

    def test_stream_errors_and_unexpected_gradients_are_closed(self):
        import torch

        from research import gemma4

        with tempfile.TemporaryFile() as stream, patch.object(gemma4, "check_pressure"):
            stream.write(b"0" * 24)
            stream.flush()
            field = gemma4.Tensor(0, (4, 3))
            layer = gemma4.FrozenProjection(stream, gemma4.fingerprint(stream), field)
            for x in (
                torch.randn(8, 3, requires_grad=True),
                torch.randn(8, 3).double(),
                torch.empty(8, 3, device="meta"),
                torch.empty(3),
                torch.empty(8, 2),
            ):
                with self.assertRaisesRegex(Reject, "model"):
                    layer(x)
            original = stream.readinto
            with patch.object(stream, "readinto", side_effect=lambda b: original(b[:3])):
                gemma4.verify_stream(stream, hashlib.sha256(b"0" * 24).hexdigest())
                self.assertTrue(torch.isfinite(layer(torch.ones(2, 3))).all())
            with patch.object(stream, "readinto", side_effect=OSError("private")):
                with self.assertRaisesRegex(Reject, "^base_checkpoint$"):
                    gemma4.verify_stream(stream, "0" * 64)
            lookup = gemma4.RowLookup(stream, gemma4.fingerprint(stream), field, 1.0)
        with self.assertRaisesRegex(Reject, "base_checkpoint"):
            lookup(torch.tensor([[1, 2]]))

    def test_missing_base_has_a_closed_error(self):
        from research import gemma4

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(gemma4, "check_pressure"),
            patch.object(gemma4.E2B, "resolve", return_value=Path(temp)),
            self.assertRaisesRegex(Reject, "^base_checkpoint$"),
        ):
            gemma4.E2B()

    def test_header_rejects_untrusted_layouts(self):
        from research import gemma4

        def parse(header, data=b"\0\0"):
            raw = header.encode()
            raw += b" " * (-len(raw) % 8)
            with tempfile.TemporaryFile() as stream:
                stream.write(len(raw).to_bytes(8, "little") + raw + data)
                stream.flush()
                return gemma4.text_header(stream)

        field = {"shape": [1], "dtype": "BF16", "data_offsets": [0, 2]}
        key = gemma4.PREFIX + "test"
        packed = json.dumps({key: field})
        with patch.object(gemma4, "GROUPS", {"model.language_model": 1}):
            self.assertEqual(parse(packed)["test"].shape, (1,))
            for header in (
                "{}",
                packed[:-1] + "," + packed[1:],
                json.dumps({"model.language_model": field}),
                json.dumps({gemma4.PREFIX: field}),
                json.dumps({key: dict(field, dtype="F32")}),
                json.dumps({key: dict(field, data_offsets=[1, 3])}),
                json.dumps({key: dict(field, data_offsets=[0, True])}),
                json.dumps({key: dict(field, shape=[-1])}),
                json.dumps({key: dict(field, shape=[1] * 9)}),
            ):
                with self.assertRaisesRegex(Reject, "base_checkpoint"):
                    parse(header)
            with self.assertRaisesRegex(Reject, "base_checkpoint"):
                parse(packed, data=b"")
            for length in (0, 7, 9, 2**21):
                with tempfile.TemporaryFile() as stream:
                    stream.write(length.to_bytes(8, "little"))
                    stream.flush()
                    with self.assertRaisesRegex(Reject, "base_checkpoint"):
                        gemma4.text_header(stream)

    def test_offline_padding_special_ids_and_character_offsets(self):
        from tokenizers import Tokenizer, models, pre_tokenizers

        from research import gemma4

        vocab = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "café": 3, "£": 4, "Sí": 5}
        variants = {
            "padding": True,
            "truncation": False,
            "return_offsets_mapping": True,
            "return_tensors": "pt",
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(gemma4.TABLES, {"embed_tokens": (len(vocab), 3)}),
        ):
            path = Path(tmp)
            for bos in (False, True):
                tokens = vocab if bos else {**vocab, "<bos>": 1, "<unk>": 2}
                toy = Tokenizer(models.WordLevel(tokens, unk_token="<unk>"))
                toy.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
                toy.save(str(path / "tokenizer.json"))
                if not bos:
                    with self.assertRaisesRegex(Reject, "base_checkpoint"):
                        gemma4.TextTokenizer(path)
            tokenizer = gemma4.TextTokenizer(path)
            batch = tokenizer(["café £", "Sí"], **variants)
            self.assertEqual(batch["input_ids"].tolist(), [[2, 3, 4], [0, 2, 5]])
            self.assertEqual(batch["attention_mask"].tolist(), [[1, 1, 1], [0, 1, 1]])
            self.assertEqual(batch["offset_mapping"][0].tolist(), [[0, 0], [0, 4], [5, 6]])
            with self.assertRaisesRegex(Reject, "size"):
                tokenizer(["Sí " * 256], **variants)
            with self.assertRaisesRegex(Reject, "model"):
                tokenizer(["Sí"], **dict(variants, truncation=True))

    def test_reject_cross_backbone_before_weights_load(self):
        from anonymini import model
        from research import expanded

        digest = hashlib.sha256(b"abc").hexdigest()
        with tempfile.TemporaryDirectory() as tmp, patch.object(model, "read_tensors") as read:
            root = Path(tmp)
            (root / "adapter.safetensors").write_bytes(b"abc")
            for saved, other in (("270m", "e2b"), ("e2b", "270m"), ("1b", "e2b")):
                source = expanded.SIZES[saved]
                (root / "adapter.json").write_text(
                    json.dumps(
                        {
                            "labels": model.LABELS,
                            "format": source.adapter_format,
                            "revision": source.revision,
                            "base": source.base,
                            "sha256": digest,
                            "runtime": model.runtime(),
                        }
                    )
                )
                with self.assertRaisesRegex(Reject, "incompatible_adapter"):
                    expanded.load_experiment(other, root, digest)
            read.assert_not_called()

    def test_decoder_matches_regular_transformers_with_ple_and_mixed_shared_kv(self):
        import torch
        from safetensors.torch import save_file
        from transformers import Gemma4TextConfig, Gemma4TextModel

        from research import gemma4

        torch.manual_seed(42)
        config = Gemma4TextConfig(
            vocab_size=64,
            vocab_size_per_layer_input=64,
            hidden_size=32,
            hidden_size_per_layer_input=8,
            num_hidden_layers=6,
            layer_types=["sliding_attention", "full_attention"] * 3,
            intermediate_size=64,
            num_attention_heads=2,
            head_dim=16,
            global_head_dim=16,
            num_key_value_heads=1,
            num_kv_shared_layers=4,
            use_double_wide_mlp=True,
            use_cache=False,
        )
        config._attn_implementation = "sdpa"
        source = Gemma4TextModel(config).eval()
        original = {k: v.detach().bfloat16() for k, v in source.state_dict().items()}
        source.load_state_dict(original)
        data = {gemma4.PREFIX + k: v for k, v in original.items()}
        shared = set()
        for i in (2, 3, 4, 5):
            for key in ("k_proj", "v_proj", "k_norm"):
                name = f"layers.{i}.self_attn.{key}.weight"
                shared.add(name)
                data[gemma4.PREFIX + name] = torch.zeros_like(
                    original[name.replace(f".{i}.", f".{i % 2}.")]
                )
        dense = sum(v.numel() for k, v in original.items() if not k.startswith("embed_tokens"))
        inputs = torch.tensor([[0, 2, 4], [2, 9, 9]])
        args = {
            "input_ids": inputs,
            "attention_mask": inputs.ne(0).long(),
            "output_hidden_states": True,
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(gemma4, "GROUPS", {"model.language_model": len(data)}),
            patch.object(gemma4, "SHARED", shared),
            patch.object(
                gemma4, "TABLES", {"embed_tokens": (64, 32), "embed_tokens_per_layer": (64, 48)}
            ),
            patch.object(gemma4, "DENSE_ELEMENTS", dense),
            patch.object(gemma4, "check_pressure"),
            torch.no_grad(),
        ):
            path = Path(tmp) / "tiny.safetensors"
            save_file(data, path)
            with path.open("rb") as stream:
                identity = gemma4.verify_stream(
                    stream, hashlib.sha256(path.read_bytes()).hexdigest()
                )
                fields = gemma4.text_header(stream)
                with self.assertRaisesRegex(Reject, "base_checkpoint"):
                    gemma4.decoder(
                        config, stream, identity, {**fields, "extra": fields["norm.weight"]}
                    )
                with self.assertRaisesRegex(Reject, "base_checkpoint"):
                    gemma4.decoder(
                        config,
                        stream,
                        identity,
                        {k: v for k, v in fields.items() if k != "embed_tokens.weight"},
                    )
                clone = gemma4.decoder(config, stream, identity, fields, stream_prefix=False).eval()
                self.assertFalse(any(p.requires_grad for p in clone.parameters()))
                self.assertFalse(any(p.is_meta for p in clone.buffers()))
                expected = source(**args)
                actual = clone(**args)
                compact = gemma4.decoder(config, stream, identity, fields).eval()
                self.assertFalse(
                    any(isinstance(m, torch.nn.Linear) for m in compact.layers[:-3].modules())
                )
                removed = sum(
                    m.weight.numel()
                    for m in clone.layers[:-3].modules()
                    if type(m) is torch.nn.Linear
                )
                self.assertEqual(
                    sum(p.numel() for p in compact.state_dict().values()), dense - removed
                )
                self.assertFalse(any(p.requires_grad for p in compact.parameters()))
                self.assertIsInstance(compact.layers[0].self_attn.q_proj, gemma4.FrozenProjection)
                for layer in compact.layers[-3:]:
                    self.assertIsInstance(layer.self_attn.q_proj, torch.nn.Linear)
                streamed = compact(**args)
                for x, y in zip(actual.hidden_states, streamed.hidden_states, strict=True):
                    torch.testing.assert_close(x, y, atol=0, rtol=0)
                torch.testing.assert_close(
                    actual.last_hidden_state, streamed.last_hidden_state, atol=0, rtol=0
                )
                self.check_training_parity(clone, compact, args)
                self.assertEqual(len(actual.hidden_states), 7)
                for x, y in zip(expected.hidden_states, actual.hidden_states, strict=True):
                    torch.testing.assert_close(x, y, atol=0, rtol=0)
                torch.testing.assert_close(
                    expected.last_hidden_state, actual.last_hidden_state, atol=0, rtol=0
                )

    @staticmethod
    def check_training_parity(clone, compact, args):
        import torch

        from anonymini.model import Tagger

        class Tiny(Tagger):
            width = 32
            tap = 2
            targets = r"layers\.(3|4|5)\.self_attn\.[qo]_proj"

            @staticmethod
            def tokenizer(texts, **kwargs):
                return {
                    "input_ids": args["input_ids"],
                    "attention_mask": args["attention_mask"],
                    "offset_mapping": torch.tensor(
                        [[[0, 0], [0, 0], [0, 3]], [[0, 0], [0, 3], [4, 7]]]
                    ),
                }

            def __init__(self, backbone):
                torch.nn.Module.__init__(self)
                self._attach(backbone)

        def step(backbone):
            torch.manual_seed(123)
            model = Tiny(backbone).train()
            params = model.adapter()
            opt = torch.optim.AdamW(params.values())
            # LoRA B starts at zero. Only a second backward pass exercises A.
            snapshots = []
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                out = model(["one", "two six"])
                out.square().mean().backward()
                opt.step()
                snapshots.append({k: (p.detach().clone(), p.grad) for k, p in params.items()})
            return snapshots

        with torch.enable_grad():
            left, right = step(clone), step(compact)
        torch.testing.assert_close(left, right, rtol=0, atol=0)
        for step_number, weights in enumerate(left, 1):
            if sum(k.startswith("encoder.") for k in weights) != 12 or any(
                g is None or not torch.isfinite(g).all() or not g.abs().max() > 0
                for k, (_, g) in weights.items()
                if "lora_B" in k or (step_number == 2 and "lora_A" in k) or k.startswith("head.")
            ):
                raise AssertionError("expected nonzero finite LoRA gradients")

    @unittest.skipUnless(
        os.getenv("ANONYMINI_TEST_E2B"), "opt in to the real, cached Gemma 4 E2B checkpoint"
    )
    def test_real_model_gradients_and_padded_token_alignment(self):
        import torch

        from anonymini.model import LABELS, words
        from research.gemma4 import E2B

        torch.set_num_threads(1)
        torch.manual_seed(1729)
        m = E2B()
        self.addCleanup(m.close)
        short = "Mar preguntó por la maleta."
        examples = [short, "I paid £1,250 for the red suitcase in Stockholm.", "Jag kom hem igår."]
        with torch.inference_mode():
            m.eval()
            single = m([short])[0]
            batch = m(examples)
            self.assertEqual(batch.shape, (3, max(len(words(s)) for s in examples), len(LABELS)))
            torch.testing.assert_close(single, batch[0, : len(single)], atol=0.001, rtol=0.001)
            self.assertTrue(torch.isfinite(batch).all())
        m.train()
        prediction = m(examples)
        prediction.square().mean().backward()
        changed = [p for k, p in m.adapter().items() if "lora_B" in k]
        self.assertEqual(len(changed), 6)
        self.assertTrue(
            all(
                p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0
                for p in changed
            )
        )
        self.assertTrue(all(p.grad is None for p in m.parameters() if not p.requires_grad))
