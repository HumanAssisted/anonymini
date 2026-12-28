"""Continuation schedules, supervised-word normalization and pressure recovery."""

import importlib.util
import tempfile
import unittest
from argparse import Namespace
from collections import Counter
from pathlib import Path
from unittest.mock import patch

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

    def test_control_cannot_fall_back_to_person_or_shorter_entity(self):
        import random

        from research.blend import control_pairs

        base = example("en", 1)
        extra = example("en", 7)
        for wrong in (
            dict(base, spans=[{"kind": "PERSON", "start": 0, "end": 4}]),
            dict(base, labels=[0]),
        ):
            with self.assertRaisesRegex(ValueError, "no exact"):
                control_pairs([wrong], [extra], random.Random(1))

    def test_contiguous_dev_probe_and_sequence_checks(self):
        from anonymini.schema import Span
        from research.blend import validate_development

        extra = [{"text": "A violet horn beside a wooden box."}]
        for validation, dialogs, objects in (
            ([{"text": "violet horn beside a"}], [], []),
            ([], ["horn beside a wooden box"], []),
            ([], [], [({"turns": ["a violet horn beside"], "initial_probes": []}, [[]])]),
            (
                [],
                [],
                [({"turns": ["x violet horn"], "initial_probes": []}, [[Span(2, 13, "DETAIL")]])],
            ),
            ([], [], [({"turns": ["x"], "initial_probes": ["VIOLET horn"]}, [[]])]),
            ([], [], [({"turns": ["x"], "initial_probes": [], "probes": ["violet horn"]}, [[]])]),
        ):
            with self.assertRaisesRegex(ValueError, "reused"):
                validate_development(extra, validation, dialogs, objects)
        with self.assertRaisesRegex(ValueError, "reused dialogue clue"):
            validate_development(extra, [], [], [], held_out_clues=["Violet horn"])
        self.assertEqual(validate_development(extra, [], ["a violet horn beside"], []), 1)

    def test_publish_does_not_replace_existing_empty_directory(self):
        from research.adaptation import publish

        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            ready, target = root / "ready", root / "output"
            ready.mkdir()
            target.mkdir()
            with self.assertRaises(FileExistsError):
                publish(ready, target)
            self.assertEqual(list(target.iterdir()), [])
            for key in ["adapter.safetensors", "adapter.json", "report.json"]:
                (ready / key).write_text("ok")
            publish(ready, root / "ok")
            self.assertEqual((root / "ok" / "adapter.json").read_text(), "ok")
            with patch("research.adaptation.os.link", side_effect=OSError):
                with self.assertRaises(OSError):
                    publish(ready, root / "bad")
            self.assertFalse((root / "bad").exists())
            import os

            real_link = os.link
            for failed_name in ("report.json", "adapter.json"):

                def partial(source, target, failed=failed_name):
                    if source.name == failed:
                        raise OSError("interrupted publish")
                    real_link(source, target)

                with (
                    patch("research.adaptation.os.link", side_effect=partial),
                    self.assertRaisesRegex(OSError, "interrupted publish"),
                ):
                    publish(ready, root / "partial")
                self.assertFalse((root / "partial").exists())
                self.assertEqual((ready / "adapter.safetensors").read_text(), "ok")

    def test_no_write_inside_parent_and_no_repeated_flag(self):
        from anonymini.schema import Reject
        from research.adaptation import destinations, main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / "parent"
            parent.mkdir()
            ns = Namespace(
                adapter=parent,
                output=root / "new",
                arm="matched",
                size="270m",
                expected_sha256="0" * 64,
                score_only=False,
                resume_from=None,
                resume_sha256=None,
                on_pressure=None,
            )
            destinations(ns)
            destinations(Namespace(**{**vars(ns), "size": "mbert", "arm": "pairs_reason"}))
            with self.assertRaisesRegex(ValueError, "separate evaluation"):
                destinations(Namespace(**{**vars(ns), "size": "qwen2b", "arm": "pairs_reason"}))
            with self.assertRaisesRegex(ValueError, "exploration"):
                destinations(Namespace(**{**vars(ns), "exploratory": True}))
            snapshot = root / "snapshot"
            snapshot.touch()
            link = root / "symlink"
            link.symlink_to(snapshot)
            for p, h in ((link, "0" * 64), (root / "missing", "0" * 64), (snapshot, "q" * 64)):
                with self.assertRaisesRegex(ValueError, "resume"):
                    destinations(Namespace(**{**vars(ns), "resume_from": p, "resume_sha256": h}))
            for key in ("output", "on_pressure"):
                with self.assertRaisesRegex(ValueError, "outside"):
                    destinations(Namespace(**{**vars(ns), key: parent / "result"}))
            for key, value in (
                ("--output", "x"),
                ("--on-pressure", "x"),
                ("--arm", "matched"),
                ("--resume-from", "x"),
                ("--resume-sha256", "x"),
            ):
                with (
                    self.subTest(key=key),
                    patch("sys.argv", ["run", key, value, key, value]),
                    self.assertRaisesRegex(Reject, "arguments"),
                ):
                    main()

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

    def test_empty_batches_and_wrong_word_or_label_dimensions_fail(self):
        import torch

        from anonymini.model import LABELS
        from research.adaptation import score, weighted_loss

        with self.assertRaisesRegex(ValueError, "batch shape"):
            weighted_loss(torch.empty(0, 0, 2), [], [], 0.5)
        row = {"text": "two words", "id": "a"}
        for shape in [(1, 1, len(LABELS)), (1, 2, len(LABELS) - 1), (2, 2, len(LABELS))]:

            def validate(model, *_, **unused):
                model([row["text"]])

            with (
                self.subTest(shape=shape),
                patch("research.train.validate", side_effect=validate),
                self.assertRaisesRegex(ValueError, "invalid validation"),
            ):
                score(lambda texts, shape=shape: torch.zeros(shape), [row], lambda: None)

    def test_global_row_mass_is_not_cancelled_in_short_batches(self):
        import torch

        from research.adaptation import weighted_loss

        logits = torch.tensor([[[2.0, 0.0], [1.0, 1.0]], [[0.2, 1.0], [1.0, 7.0]]])
        a = weighted_loss(logits[:1], [[1, 0]], [0.5], 0.45, by_row=True)
        b = weighted_loss(logits[1:, :1], [[0]], [1.5], 0.45, by_row=True)
        # With no positive labels, all ordinary words share the whole row weight.
        torch.testing.assert_close(b, weighted_loss(logits[1:, :1], [[0]], [1.5], 1.0, by_row=True))
        both = weighted_loss(logits, [[1, 0], [0]], [0.5, 1.5], 0.45, by_row=True)
        torch.testing.assert_close((a + b) / 2, both)
        torch.testing.assert_close(
            2 * a, weighted_loss(logits[:1], [[1, 0]], [1.0], 0.45, by_row=True)
        )

    def test_real_ledgers_and_matched_control_mass(self):
        from anonymini.model import encode_labels
        from research.adaptation import inputs
        from research.blend import schedule
        from research.corpus import annotations
        from research.edge import reviewed_rows
        from research.review import TRAIN_REVIEW
        from research.train import prepare

        train, train_id = prepare("train", TRAIN_REVIEW, True, supplement=True)
        val, val_id = prepare("validation")
        plan = {"supplement": True, "train_sha256": train_id, "validation_sha256": val_id}
        with patch("research.train.prepare", side_effect=[(train, train_id), (val, val_id)]):
            batches, weights, valid, design = inputs("matched", plan, lambda: None)
        self.assertEqual(
            (len(train), len(valid), len(batches), len(weights)), (12906, 207, 216, 1728)
        )
        extra = reviewed_rows()
        for row in extra:
            row["labels"] = encode_labels(row["text"], annotations(row))
        keys = {}
        for arm in ARMS:
            _, _, meta = schedule(train, extra, arm)
            self.assertEqual(meta["match_sha256"], design["match_sha256"])
            self.assertEqual(meta["replay"] + meta["controls"] + meta["new"], 1728)
            self.assertEqual(design["dialogue_four_word_overlaps"], 2)
            self.assertEqual(meta["detail_control_matches"], 96)
            self.assertEqual(meta["swap_entity_words"], design["swap_entity_words"])
            self.assertEqual((meta["replay_weight_sum"], meta["swap_weight_sum"]), (1536, 192))
            group = arm.endswith("balanced")
            self.assertEqual(
                keys.setdefault(group, meta["replay_weights_sha256"]), meta["replay_weights_sha256"]
            )
        self.assertNotEqual(keys[True], keys[False])

    def test_scoring_budget_applies_before_load_and_through_final_check(self):
        import json
        from contextlib import nullcontext
        from unittest.mock import Mock

        from research.adaptation import score_only

        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "result"
            args = Namespace(size="e2b", expected_sha256="3" * 64, output=output, exploratory=False)
            model = Mock(base="base", revision="r")
            with (
                patch("research.resources.single_job", return_value=nullcontext()),
                patch("evaluation.report.pin_replay"),
                patch("research.train.prepare", return_value=([], "v")),
                patch("research.adaptation.hardware", return_value={"os": "test"}),
                patch("research.adaptation.score", return_value={"validation": {}}) as measure,
                patch("research.adaptation.budget", return_value=111) as budget,
                patch("research.infer.load_pinned", return_value=(model, {})) as load,
            ):
                budget.side_effect = MemoryPressure("before")
                with self.assertRaisesRegex(MemoryPressure, "before"):
                    score_only(args)
                load.assert_not_called()
                budget.side_effect = [111, 111, 111, 111, MemoryPressure("end")]
                with self.assertRaisesRegex(MemoryPressure, "end"):
                    score_only(args)
                self.assertFalse(output.exists())
                model.close.assert_called_once()
                budget.side_effect = None
                score_only(args)
                report = json.loads(output.read_text())
                self.assertEqual(report["scope"], "development-validation")
                self.assertEqual(report["peak_mib"], 111)
                self.assertEqual(report["hardware"], {"os": "test"})
                self.assertEqual(report["base_revision"], "r")
                self.assertFalse(measure.call_args.kwargs["exploratory"])
                self.assertEqual(model.close.call_count, 2)

    def test_resume_checks_digest_and_plan_before_model_allocation(self):
        import hashlib
        import json
        import os

        from research import adaptation
        from tests.test_release import IDS, manifest

        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict(os.environ, {"ANONYMINI_MONITOR_SWAP": "1"}),
            patch("evaluation.diagnostics.single_job"),
            patch("evaluation.diagnostics.check_pressure"),
            patch("research.scale.budget", return_value={"peak_mib": 10}),
            patch("evaluation.report.pin_replay"),
            patch("research.train.prepare", return_value=([], IDS["validation"])),
            patch("research.infer.load_pinned") as load,
            patch.object(
                adaptation, "inputs", return_value=([], {}, [], {"arm": "replay"})
            ) as inputs,
            patch.object(adaptation, "recipe", return_value={"test": True}),
        ):
            path = Path(root)
            parent = path / "adapter"
            parent.mkdir()
            (parent / "adapter.json").write_text(json.dumps(manifest()))
            (parent / "adapter.safetensors").write_bytes(b"fixture")
            recovery = path / "previous.safetensors"
            recovery.write_bytes(b"truncated")
            args = Namespace(
                adapter=parent,
                size="e2b",
                expected_sha256="a" * 64,
                score_only=False,
                arm="replay",
                resume_from=recovery,
                resume_sha256="0" * 64,
                output=path / "output",
                on_pressure=None,
            )
            with self.assertRaisesRegex(ValueError, "wrong fit checkpoint"):
                adaptation.run(args)
            inputs.assert_not_called()
            load.assert_not_called()
            args.resume_sha256 = hashlib.sha256(recovery.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "invalid fit checkpoint"):
                adaptation.run(args)
            inputs.assert_called_once()
            load.assert_not_called()
            with (
                patch(
                    "research.recovery.read",
                    side_effect=ValueError("checkpoint training inputs changed"),
                ) as read,
                self.assertRaisesRegex(ValueError, "training inputs changed"),
            ):
                adaptation.run(args)
            self.assertEqual(read.call_args.args[2], adaptation.digest({"test": True}))
            self.assertNotEqual(read.call_args.args[0], recovery)
            load.assert_not_called()
            base_meta = {
                "binding": adaptation.digest({"test": True}),
                "history": [],
                "shuffle": [],
                "next_batch": 1,
                "loss_sum": 0.0,
                "schedule": {"last_epoch": 1, "T_max": 2},
                "rates": [0.001],
            }
            with patch.object(
                adaptation, "inputs", return_value=([1, 2], {}, [], {"arm": "replay"})
            ):
                for bad_meta in (
                    {**base_meta, "next_batch": 0, "schedule": {"last_epoch": 0, "T_max": 2}},
                    {**base_meta, "next_batch": 3, "schedule": {"last_epoch": 3, "T_max": 2}},
                    {**base_meta, "history": [{"epoch": 1}]},
                    {**base_meta, "schedule": {"last_epoch": 0, "T_max": 2}},
                    {**base_meta, "schedule": {"last_epoch": 1}},
                    {**base_meta, "schedule": {"last_epoch": 1, "T_max": 3}},
                    {**base_meta, "schedule": {"last_epoch": True, "T_max": 2}},
                ):
                    with (
                        patch("research.recovery.read", return_value=(bad_meta, {})),
                        self.assertRaisesRegex(ValueError, "inconsistent continuation position"),
                    ):
                        adaptation.run(args)
            load.assert_not_called()
            self.assertEqual(recovery.read_bytes(), b"truncated")
            self.assertFalse(args.output.exists())

    def test_mid_batch_boundary_and_validation_stop_resume_exactly(self):
        import torch
        from torch import nn

        from anonymini.model import LABELS, checksum
        from research.adaptation import continuation

        class Tagger(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = nn.Linear(1, 3)
                self.dropout = nn.Dropout(0.1)
                self.head = nn.Linear(3, len(LABELS))

            def adapter(self):
                return dict(self.named_parameters())

            def forward(self, texts):
                return self.head(self.dropout(self.encoder(torch.ones(len(texts), 2, 1))))

        args = Namespace(on_pressure=None, resume_from=None, resume_sha256=None)
        plan = {
            "seed": 1729,
            "adapter_lr": 0.005,
            "head_lr": 0.02,
            "ordinary_weight": 0.45,
            "max_grad_norm": 1.0,
        }
        batches = [[example("en", i), dict(example("es", i), labels=[1, 0])] for i in range(10)]
        weights = {
            row["id"]: w for batch in batches for row, w in zip(batch, (0.7, 1.3), strict=True)
        }

        def run(check, plan=plan, finalize=None):
            torch.manual_seed(42)
            model = Tagger()

            def evaluate():
                from research.adaptation import score

                val = [dict(example("en", 0), text="hi all", labels=[0, 0])]
                with patch("evaluation.attribution.compare", return_value={}):
                    metrics = score(model, val, check)
                return {"eval": not model.training, **metrics}

            result = continuation(
                model,
                batches,
                weights,
                plan,
                check,
                args,
                evaluate,
                finalize,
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

        # Two stops inside actual inference-mode validation. Neither replay
        # gets to repeat the last optimizer step or advance the RNG.
        with tempfile.TemporaryDirectory() as folder:
            args.resume_from = args.resume_sha256 = None

            def validation_stop():
                if torch.is_inference_mode_enabled():
                    raise MemoryPressure("validation")
                return 0

            for i in range(2):
                args.on_pressure = Path(folder) / f"stopped-{i}"
                with self.assertRaisesRegex(MemoryPressure, "validation"):
                    run(validation_stop)
                args.resume_from = args.on_pressure
                args.resume_sha256 = checksum(args.resume_from)
            args.on_pressure = None
            actual, resumed = run(ok)
            self.assertEqual(actual, expected)
            for key in state:
                self.assertTrue(torch.equal(state[key], resumed[key]))

        # A pressure change while staging a completed run is recoverable too.
        with tempfile.TemporaryDirectory() as folder:
            args.on_pressure = Path(folder) / "recovery.safetensors"
            args.resume_from = args.resume_sha256 = None

            def interrupted(_):
                raise MemoryPressure("staging")

            with self.assertRaises(MemoryPressure):
                run(ok, finalize=interrupted)
            args.resume_from = args.on_pressure
            args.resume_sha256 = checksum(args.resume_from)
            args.on_pressure = None
            actual, resumed = run(ok)
            self.assertEqual(actual, expected)
            for key in state:
                self.assertTrue(torch.equal(state[key], resumed[key]))
