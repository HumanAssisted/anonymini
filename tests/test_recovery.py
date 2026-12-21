"""Verify interruption and exact continuation without a Gemma checkpoint."""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

MODEL = all(importlib.util.find_spec(p) for p in ("torch", "transformers", "peft", "safetensors"))


@unittest.skipUnless(MODEL, "optional CPU training dependencies")
class RecoveryTests(unittest.TestCase):
    def test_resume_reproduces_moments_scheduler_shuffle_and_dropout(self):
        import torch
        from torch import nn

        from anonymini.model import LABELS
        from research import train
        from research.resources import MemoryPressure

        complete = {}
        steps = validation_steps = 0

        class Tiny(nn.Module):
            base = "fixture"
            revision = "v1"

            def __init__(self):
                super().__init__()
                self.encoder = nn.Module()
                self.encoder.lora_B = nn.Parameter(torch.randn(4))
                self.drop = nn.Dropout(0.2)
                self.head = nn.Linear(4, len(LABELS))

            def adapter(self):
                return dict(self.named_parameters())

            def forward(self, texts):
                nonlocal steps, validation_steps
                if self.training:
                    steps += 1
                else:
                    validation_steps += 1
                    # Tie all epochs. Final replay must recover the first winner.
                    return torch.zeros((len(texts), 1, len(LABELS)))
                x = torch.tensor([float(len(text)) / 10 for text in texts])
                return self.head(self.drop(x[:, None] * self.encoder.lora_B)).unsqueeze(1)

            def save(self, output, experiment):
                complete[output.name] = (experiment, self.state_dict())

        def corpus(split, *unused, **kwargs):
            rows = [
                {
                    "text": split + "x" * n,
                    "family": split,
                    "spans": [],
                    "labels": [0 if n % 3 else 1],
                    "language": "en",
                }
                for n in range(37 if split == "train" else 11)
            ]
            return rows, split

        def run(name, *, stop=None, boundary=None, **kwargs):
            nonlocal steps, validation_steps
            steps = validation_steps = 0

            def limit(_):
                if (stop is not None and steps >= stop) or boundary == (steps, validation_steps):
                    raise MemoryPressure()
                return {}

            train._fit(root / name, 3, None, True, 1, Tiny, 7123, limit, **kwargs)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(train, "BATCH", 1),
            patch.object(train, "prepare", corpus),
            warnings.catch_warnings(),
            torch.random.fork_rng(devices=[]),
            contextlib.redirect_stdout(io.StringIO()) as log,
        ):
            warnings.filterwarnings("error", message=r"Detected call of .*lr_scheduler.step")
            root = Path(tmp)
            checkpoint = root / "progress.safetensors"
            run("straight")
            self.assertEqual(steps, 111)
            with self.assertRaises(MemoryPressure):
                run("stopped", stop=69, on_pressure=checkpoint)
            event = json.loads(log.getvalue().splitlines()[-1])
            self.assertEqual((event["epochs"], event["next_batch"]), (1, 32))
            self.assertNotIn("stopped", complete)
            self.assertFalse((root / "stopped").exists())
            pin = event["resume_sha256"]
            with self.assertRaisesRegex(ValueError, "wrong fit checkpoint"):
                run("bad", resume_from=checkpoint, resume_sha256="0" * 64)
            with (
                patch.object(train, "HEAD_LR", 0.01),
                self.assertRaisesRegex(ValueError, "inputs changed"),
            ):
                run("drift", resume_from=checkpoint, resume_sha256=pin)
            with self.assertRaisesRegex(ValueError, "fresh recovery"):
                run("reuse", on_pressure=checkpoint)
            run("resumed", resume_from=checkpoint, resume_sha256=pin)
            self.assertEqual(steps, 42)
            self.assertEqual(complete["straight"][0], complete["resumed"][0])
            for name, value in complete["straight"][1].items():
                self.assertTrue(torch.equal(complete["resumed"][1][name], value))

            # Repeat a checkpoint after a complete epoch, including an
            # interruption inside inference-mode validation and a second stop.
            for starting in (8, 37, 111):
                first, second = (root / f"{starting}-{i}" for i in (1, 2))
                with self.assertRaises(MemoryPressure):
                    run("first", stop=starting, on_pressure=first)
                pin = json.loads(log.getvalue().splitlines()[-1])["resume_sha256"]
                args = {"resume_from": first, "resume_sha256": pin}
                if starting < 111:
                    with self.assertRaises(MemoryPressure):
                        run("again", stop=8, on_pressure=second, **args)
                    pin = json.loads(log.getvalue().splitlines()[-1])["resume_sha256"]
                    args = {"resume_from": second, "resume_sha256": pin}
                run("last", **args)
                self.assertEqual(complete["straight"][0], complete["last"][0])
                for name, value in complete["straight"][1].items():
                    self.assertTrue(torch.equal(complete["last"][1][name], value))

            self.assertEqual(complete["straight"][0]["selected_epoch"], 1)
            # Mid-validation, after finishing epoch one, and before, during
            # and after replay of the original best epoch.
            for boundary, expected in (
                ((37, 8), (0, 37)),
                ((37, 11), (1, 0)),
                ((111, 33), (3, 0)),
                ((111, 41), (3, 0)),
                ((111, 44), (3, 0)),
            ):
                path = root / f"validation-{boundary[1]}"
                with self.assertRaises(MemoryPressure):
                    run("validation", boundary=boundary, on_pressure=path)
                saved = json.loads(log.getvalue().splitlines()[-1])
                self.assertEqual((saved["epochs"], saved["next_batch"]), expected)
                run("restart", resume_from=path, resume_sha256=saved["resume_sha256"])
                self.assertEqual(complete["restart"][0], complete["straight"][0])
                for key, value in complete["straight"][1].items():
                    self.assertTrue(torch.equal(complete["restart"][1][key], value))

            with self.assertRaises(MemoryPressure):
                run("before", stop=0, on_pressure=root / "before.safetensors")
            self.assertFalse((root / "before.safetensors").exists())

    def test_decoder_rejects_malformed_or_unbounded_metadata(self):
        import hashlib

        import torch
        from safetensors.torch import save

        from research import recovery

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "snapshot"
            for bad in (
                b"not a checkpoint",
                save({"missing": torch.ones(1)}),
                save({"meta": torch.ones(2, dtype=torch.float32)}),
                save({"meta": torch.tensor([123, 125], dtype=torch.uint8)}),
            ):
                path.write_bytes(bad)
                with self.assertRaisesRegex(ValueError, "invalid fit checkpoint"):
                    recovery.read(path, hashlib.sha256(bad).hexdigest(), "binding")
