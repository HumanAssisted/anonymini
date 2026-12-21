"""Exercise the hybrid text path with random weights and no model downloads."""

import importlib.util
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from anonymini.schema import Reject


@unittest.skipUnless(
    all(importlib.util.find_spec(k) for k in ("torch", "transformers", "safetensors", "peft")),
    "optional research dependencies",
)
class ChallengerTests(unittest.TestCase):
    def test_bad_header_local_paths_and_missing_pin(self):
        from research import qwen

        for prefix in (b"", b"\xff" * 8, (76648).to_bytes(8, "little") + b"{}"):
            with self.assertRaisesRegex(Reject, "base_checkpoint"):
                qwen.fields(io.BytesIO(prefix))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, ANONYMINI_BASE_QWEN=tmp):
            with self.assertRaisesRegex(Reject, "base_checkpoint"):
                qwen.settings()
            Path(tmp, "config.json").write_bytes(b" " * 2908)
            with self.assertRaisesRegex(Reject, "base_checkpoint"):
                qwen.settings()
            with self.assertRaisesRegex(Reject, "incompatible_adapter"):
                qwen.load(Path(tmp), "")

    def test_fp32_vectors_keep_precision_and_short_reads_fail(self):
        import torch

        from research import qwen

        expected = torch.linspace(-0.13, 0.92, 16)
        with tempfile.TemporaryFile() as stream:
            stream.write(b"prefix" + expected.numpy().tobytes())
            stream.flush()
            field = qwen.Tensor(6, (16,))
            self.assertTrue(torch.equal(qwen.read_tensor(stream, field, "F32"), expected))
            stream.truncate(12)
            for dtype in ("F32", "BF16", "U8"):
                with self.assertRaisesRegex(Reject, "base_checkpoint"):
                    qwen.read_tensor(stream, field, dtype)

    def test_recovery_binding_includes_challenger_source(self):
        from research import qwen

        first = qwen.Trial()
        with patch.object(qwen, "implementation", return_value={"qwen.py": "0" * 64}):
            self.assertNotEqual(first.revision, qwen.Trial().revision)
        self.assertEqual(first.base, qwen.BASE)
        self.assertEqual(first.revision, qwen.Trial().revision)

    def test_dense_oracle_left_padding_and_actual_lora_gradients(self):
        import torch

        from research import qwen

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            cfg = qwen.Qwen3_5TextConfig(
                vocab_size=32,
                hidden_size=32,
                intermediate_size=48,
                num_hidden_layers=24,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=16,
                linear_key_head_dim=8,
                linear_value_head_dim=8,
                linear_num_key_heads=2,
                linear_num_value_heads=2,
                rope_parameters={
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "mrope_section": [1, 1, 2],
                    "partial_rotary_factor": 0.5,
                },
                use_cache=False,
            )
            cfg._attn_implementation = "sdpa"
            oracle = qwen.Qwen3_5TextModel(cfg).eval()
            records = {}
            with tempfile.TemporaryFile() as stream, patch.object(qwen, "check_pressure"):
                with torch.no_grad():
                    for name, t in oracle.state_dict().items():
                        data = t.bfloat16()
                        t.copy_(data.float())
                        records[name] = (qwen.Tensor(stream.tell(), tuple(t.shape)), "BF16")
                        stream.write(data.view(torch.uint8).numpy().tobytes())
                stream.flush()
                identity = qwen.fingerprint(stream)
                with self.assertRaisesRegex(Reject, "base_checkpoint"):
                    qwen.decoder(cfg, stream, identity, {})
                model = qwen.decoder(cfg, stream, identity, records).eval()
                self.assertFalse(any(p.requires_grad for p in model.parameters()))
                self.assertIsInstance(model.embed_tokens, qwen.RowLookup)
                ids = torch.tensor([[0, 0, 4, 3], [2, 3, 2, 8]])
                inputs = {
                    "input_ids": ids,
                    "attention_mask": ids.ne(0).long(),
                    "use_cache": False,
                    "output_hidden_states": True,
                }
                with torch.no_grad():
                    ref = oracle(**inputs)
                    pred = model(**inputs)
                    for layer in (qwen.Qwen.tap, -1):
                        torch.testing.assert_close(
                            pred.hidden_states[layer], ref.hidden_states[layer]
                        )
                    solo = model(
                        input_ids=ids[:1, 2:], attention_mask=torch.ones((1, 2), dtype=torch.long)
                    )
                    torch.testing.assert_close(
                        pred.last_hidden_state[0, 2:],
                        solo.last_hidden_state[0],
                        rtol=2e-4,
                        atol=2e-5,
                    )
                tagger = qwen.Qwen.__new__(qwen.Qwen)
                torch.nn.Module.__init__(tagger)
                tagger.width = 32
                tagger._attach(model)
                tagger.train()
                result = tagger.encoder(**inputs).last_hidden_state
                result[1, -1, 0].backward()
                updates = [p.grad for k, p in tagger.encoder.named_parameters() if "lora_B" in k]
                self.assertEqual(len(updates), 6)
                for grad in updates:
                    self.assertIsNotNone(grad)
                    self.assertTrue(torch.isfinite(grad).all() and grad.abs().max() > 0)
