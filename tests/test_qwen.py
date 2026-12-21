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

    def test_invalid_experiment_is_rejected_before_and_after_model_load(self):
        import json
        from unittest.mock import Mock

        from research import qwen

        with tempfile.TemporaryDirectory() as tmp, patch.object(qwen, "_load_checked") as loader:
            path = Path(tmp, "adapter.json")
            for obj in (
                [],
                {},
                {"experiment": None},
                {"experiment": "text"},
                {"experiment": {"challenger_code": {}}},
            ):
                path.write_text(json.dumps(obj))
                with self.assertRaisesRegex(Reject, "incompatible_adapter"):
                    qwen.load(tmp, "0" * 64)
            loader.assert_not_called()
            model = Mock(code=qwen.implementation())
            path.write_text(json.dumps({"experiment": {"challenger_code": model.code}}))
            loader.return_value = (model, {"experiment": []})
            with self.assertRaisesRegex(Reject, "incompatible_adapter"):
                qwen.load(tmp, "0" * 64)
            model.close.assert_called_once()

    def test_byte_token_ends_wait_for_the_whole_scalar(self):
        import torch

        from research import qwen

        tok = qwen.QwenTokenizer.__new__(qwen.QwenTokenizer)
        raw = torch.tensor([[[0, 0], [0, 1], [1, 2], [1, 2], [1, 2], [2, 3]]])
        with patch.object(qwen.TextTokenizer, "__call__", return_value={"offset_mapping": raw}):
            ends = tok(["a🪲!"])["offset_mapping"][0, :, 1].tolist()
        self.assertEqual(ends, [0, 1, 1, 1, 2, 3])
        self.assertEqual(ends.index(2), 4)

    def test_swap_guard_and_cache_restoration_on_pressure(self):
        from research import qwen

        with (
            patch.object(qwen.sys, "platform", "darwin"),
            patch.object(qwen, "monitoring", return_value=False),
            patch.object(qwen, "_fit") as train,
        ):
            with self.assertRaisesRegex(SystemExit, "MONITOR_SWAP"):
                qwen.fit(Path("unused"))
            train.assert_not_called()
        with (
            tempfile.TemporaryFile() as f,
            patch.object(qwen.sys, "platform", "darwin"),
            patch.object(qwen.fcntl, "F_NOCACHE", 1, create=True),
            patch.object(qwen.fcntl, "fcntl") as ctl,
        ):
            with self.assertRaisesRegex(RuntimeError, "stop"), qwen.one_pass(f):
                raise RuntimeError("stop")
            self.assertEqual([call.args[-1] for call in ctl.call_args_list], [1, 0])

    def test_fp32_vectors_keep_precision_and_short_reads_fail(self):
        import torch

        from research import qwen

        expected = torch.linspace(-0.13, 0.92, 16)
        with tempfile.TemporaryFile() as stream:
            stream.write(b"prefix" + expected.numpy().tobytes())
            stream.flush()
            field = qwen.Tensor(6, (16,))
            self.assertTrue(torch.equal(qwen.read_tensor(stream, field, "F32"), expected))
            pread = os.pread
            with patch("os.pread", side_effect=lambda fd, n, pos: pread(fd, min(n, 5), pos)):
                self.assertTrue(torch.equal(qwen.read_tensor(stream, field, "F32"), expected))
            with (
                patch("os.pread", side_effect=OSError),
                self.assertRaisesRegex(Reject, "base_checkpoint"),
            ):
                qwen.read_tensor(stream, field, "F32")
            stream.truncate(12)
            for dtype in ("F32", "BF16", "U8"):
                with self.assertRaisesRegex(Reject, "base_checkpoint"):
                    qwen.read_tensor(stream, field, dtype)

    def test_recovery_binding_includes_challenger_source(self):
        import torch

        from research import qwen, recovery

        first = qwen.Trial()
        with patch.object(qwen, "implementation", return_value={"qwen.py": "0" * 64}):
            changed = qwen.Trial().revision
            self.assertNotEqual(first.revision, changed)
        self.assertEqual(first.base, qwen.BASE)
        self.assertEqual(first.revision, qwen.Trial().revision)
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            target = Path(tmp) / "progress.safetensors"
            progress = recovery.Progress(next_batch=1, loss_sum=0.5)
            value = torch.nn.Parameter(torch.tensor([1.0]))
            params = {"encoder.example": value}
            opt = torch.optim.AdamW([value], lr=0.001)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=4)
            value.square().sum().backward()
            opt.step()
            expected = value.detach().clone()
            pin = recovery.write(target, first.revision, progress, params, opt, scheduler)
            with self.assertRaisesRegex(ValueError, "training inputs changed"):
                recovery.read(target, pin, changed)
            with torch.no_grad():
                value.zero_()
            snapshot = recovery.read(target, pin, first.revision)
            restored = recovery.restore(snapshot, params, opt, scheduler)
            self.assertTrue(torch.equal(value, expected))
            self.assertEqual(restored.next_batch, 1)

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
            with tempfile.TemporaryFile() as stream, patch.object(qwen, "budget"):
                with torch.no_grad():
                    for name, t in oracle.state_dict().items():
                        fp32 = name.endswith(("linear_attn.A_log", "linear_attn.norm.weight"))
                        data = t.float() if fp32 else t.bfloat16()
                        t.copy_(data.float())
                        records[name] = (
                            qwen.Tensor(stream.tell(), tuple(t.shape)),
                            "F32" if fp32 else "BF16",
                        )
                        stream.write(data.view(torch.uint8).numpy().tobytes())
                stream.flush()
                identity = qwen.fingerprint(stream)
                with self.assertRaisesRegex(Reject, "base_checkpoint"):
                    qwen.decoder(cfg, stream, identity, {})
                model = qwen.decoder(cfg, stream, identity, records).eval()
                self.assertFalse(any(p.requires_grad for p in model.parameters()))
                self.assertIsInstance(model.embed_tokens, qwen.RowLookup)
                # The real set reaches 68 tokens, crossing a 64-token chunk.
                ids = torch.tensor([[0] * 66 + [4, 3], [2, 3, 2, 8] * 17])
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
                        input_ids=ids[:1, -2:], attention_mask=torch.ones((1, 2), dtype=torch.long)
                    )
                    torch.testing.assert_close(
                        pred.last_hidden_state[0, -2:],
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
                result[0, -1, 0].backward()
                updates = [p.grad for k, p in tagger.encoder.named_parameters() if "lora_B" in k]
                self.assertEqual(len(updates), 6)
                for grad in updates:
                    self.assertIsNotNone(grad)
                    self.assertTrue(torch.isfinite(grad).all() and grad.abs().max() > 0)
