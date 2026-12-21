"""Continuation schedules, supervised-word normalization and pressure recovery."""

import importlib.util
import tempfile
import unittest
from argparse import Namespace
from collections import Counter
from pathlib import Path

from anonymini.schema import LANGUAGES
from research.blend import ARMS, schedule, stratum, validate_splits
from research.resources import MemoryPressure


def example(lang, index):
    key = f"{lang}-{index}"
    return {
        "id": key,
        "language": lang,
        "text": key,
        "family": "shared" if index < 4 else key,
        "labels": [index % 2],
        "spans": [] if index % 2 == 0 else [{"kind": "DETAIL", "start": 0, "end": len(key)}],
    }


class Matching(unittest.TestCase):
    def test_same_language_length_and_positive_positions_in_all_arms(self):
        base = [example(lang, i) for lang in LANGUAGES for i in range(6)]
        extra = [example(lang, i) for lang in LANGUAGES for i in (6, 7)]
        validate_splits(base, extra, [])
        control = None
        for arm in ARMS:
            batches, weights, meta = schedule(base, extra, arm, per_language=4, batch_size=3)
            selected = [r for b in batches for r in b]
            self.assertEqual({r["id"] for r in selected}, weights.keys())
            self.assertEqual(len(weights), 18)
            self.assertEqual(len(set(weights.values())) > 1, arm.endswith("balanced"))
            self.assertEqual(
                {r["id"] for r in selected if r in extra},
                {r["id"] for r in extra} if arm.startswith("diverse") else set(),
            )
            order = [[stratum(r) for r in b] for b in batches]
            if control is None:
                control = order
            self.assertEqual(order, control)
            self.assertEqual(Counter(r["language"] for r in selected), meta["languages"])
            for lang in LANGUAGES:
                self.assertAlmostEqual(
                    sum(weights[r["id"]] for r in selected if r["language"] == lang), 6
                )
        with self.assertRaises(ValueError):
            schedule(
                base,
                extra + [dict(example("en", 9), labels=[1, 2])],
                "matched",
                per_language=4,
                batch_size=3,
            )

    def test_no_validation_families_or_fragments(self):
        a = example("en", 5)
        b = example("es", 7)
        for update in (
            {"id": a["id"]},
            {"text": "EN-5"},
            {"family": a["family"]},
            {"text": "en-5 drawn"},
        ):
            with self.subTest(update=update), self.assertRaises(ValueError):
                validate_splits([a], [dict(b, **update)], [])


@unittest.skipUnless(
    all(importlib.util.find_spec(n) for n in ("torch", "safetensors")), "requires model extras"
)
class Adaptation(unittest.TestCase):
    def test_loss_excludes_padding_and_weights_by_supervised_word(self):
        import torch
        from torch.nn.functional import cross_entropy

        from research.adaptation import weighted_loss

        logits = torch.tensor(
            [[[0.0, 3.0], [0.0, 1.0]], [[0.0, 0.0], [3.0, -8.0]]], requires_grad=True
        )
        labels = [[0, 1], [1]]
        original = cross_entropy(
            logits.transpose(1, 2),
            torch.tensor([[0, 1], [1, -100]]),
            weight=torch.tensor([0.45, 1.0]),
        )
        uniform = weighted_loss(logits, labels, [1.0, 1.0], 0.45)
        torch.testing.assert_close(uniform, original)
        balanced = weighted_loss(logits, labels, [1.0, 2.0], 0.45)
        # The original loss contains the second row once (weight 2.45 overall).
        # Doubling that row adds one more log(2) with weight one.
        expected = (original * 2.45 + torch.log(torch.tensor(2.0))) / 3.45
        torch.testing.assert_close(balanced, expected)
        balanced.backward()
        self.assertEqual(logits.grad[1, 1].abs().sum(), 0)
        for weights in ([0, 1], [-1, 2], [float("nan"), 1]):
            with self.assertRaises(ValueError):
                weighted_loss(logits, labels, weights, 0.45)

    def test_mid_batch_boundary_and_validation_stop_resume_exactly(self):
        import torch
        from torch import nn

        from anonymini.model import checksum
        from research.adaptation import continuation

        class Tagger(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = nn.Linear(1, 3)
                self.dropout = nn.Dropout(0.1)
                self.head = nn.Linear(3, 2)

            def adapter(self):
                return dict(self.named_parameters())

            def forward(self, texts):
                return self.head(self.dropout(self.encoder(torch.ones(len(texts), 1, 1))))

        args = Namespace(on_pressure=None, resume_from=None, resume_sha256=None)
        plan = {
            "seed": 1729,
            "adapter_lr": 0.005,
            "head_lr": 0.02,
            "ordinary_weight": 0.45,
            "max_grad_norm": 1.0,
        }
        batches = [[example("en", i)] for i in range(10)]
        weights = {b[0]["id"]: 1.0 for b in batches}

        def run(check, plan=plan):
            torch.manual_seed(42)
            model = Tagger()
            result = continuation(
                model, batches, weights, plan, check, args, lambda: {"eval": not model.training}
            )
            self.assertTrue(result["eval"])
            return result, model.state_dict()

        def ok():
            return 0

        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        expected, state = run(ok)
        for point in (3, 4, 5):
            with self.subTest(point=point), tempfile.TemporaryDirectory() as folder:
                counter = 0

                def pressured(point=point):
                    nonlocal counter
                    counter += 1
                    if counter == point:
                        raise MemoryPressure("test stop")
                    return 0

                args.on_pressure = Path(folder) / "recovery.safetensors"
                args.resume_from = args.resume_sha256 = None
                with self.assertRaises(MemoryPressure):
                    run(pressured)
                args.resume_from = args.on_pressure
                args.resume_sha256 = checksum(args.resume_from)
                args.on_pressure = None
                with self.assertRaisesRegex(ValueError, "inputs changed"):
                    run(ok, dict(plan, seed=3))
                actual, resumed = run(ok)
                self.assertEqual(actual, expected)
                for key in state:
                    self.assertTrue(torch.equal(state[key], resumed[key]))
