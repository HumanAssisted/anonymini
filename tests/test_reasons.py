"""A training-only loss must not alter the runner or contaminate validation."""

import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from anonymini.schema import LANGUAGES
from research import privacy, reasons
from research.adaptation import continuation, weighted_loss


class Matched(unittest.TestCase):
    def test_same_swaps_and_replay_except_for_intervention(self):
        table = privacy.inventory()
        pairs = [
            dict(
                privacy.generate(table, ("collection", lang, "train"), 0, 0, t)[0], labels=[int(t)]
            )
            for lang in LANGUAGES
            for t in (True, False)
        ]
        base = [
            {
                "id": lang + str(i),
                "language": lang,
                "labels": [i % 2],
                "spans": [{"kind": "ID"}] if i % 2 else [],
            }
            for lang in LANGUAGES
            for i in range(8)
        ]
        comparison = {}
        for arm in reasons.ARMS:
            batches, weights, plan = reasons.schedule(base, pairs, arm)
            self.assertEqual(set(weights.values()), {1.0})
            self.assertEqual(len(weights), 24)
            self.assertEqual(plan["updates"], 3)
            self.assertEqual(plan["new_paragraphs"], 6 if arm.startswith("pairs") else 0)
            self.assertEqual(plan["auxiliary_weight"], 0.2 if arm.endswith("_reason") else 0.0)
            comparison[arm] = plan
            for b in batches:
                self.assertEqual(b[0]["language"], b[1]["language"])
                self.assertEqual([bool(r["spans"]) for r in b[:2]], [True, False])
                self.assertEqual(
                    [r["language"] for r in b[2:]], [lang for lang in LANGUAGES for _ in range(2)]
                )
        self.assertEqual(len({p["replay_sha256"] for p in comparison.values()}), 1)
        for a in ("replay", "pairs"):
            self.assertEqual(
                comparison[a]["order_sha256"], comparison[a + "_reason"]["order_sha256"]
            )
        self.assertNotEqual(
            comparison["replay"]["order_sha256"], comparison["pairs"]["order_sha256"]
        )
        for invalid in (pairs[:-1], pairs + pairs, [dict(r, split="validation") for r in pairs]):
            with self.assertRaises(ValueError):
                reasons.schedule(base, invalid, "pairs")
        with self.assertRaisesRegex(ValueError, "insufficient controls"):
            reasons.schedule([r for r in base if not r["spans"]], pairs, "replay")

    def test_exact_multisets_reserved_before_length_matching(self):
        table = privacy.inventory()
        contrasts = []
        base = []
        for lang in LANGUAGES:
            for side in (True, False):
                row = privacy.generate(table, ("repeat", lang, "train"), 0, 0, side)[0]
                contrasts.append(dict(row, labels=[1, 0, 1]))
            for i, kinds in enumerate(
                [("DETAIL", "DETAIL"), ("DETAIL",), ("PERSON",), ("DETAIL", "JOB"), (), (), (), ()]
            ):
                base.append(
                    {
                        "id": lang + str(i),
                        "language": lang,
                        "labels": [1] * len(kinds) + [0] * (30 if i == 0 else 2),
                        "spans": [{"kind": k} for k in kinds],
                    }
                )
        batches, _, design = reasons.schedule(base, contrasts, "replay")
        self.assertEqual(design["matched_kinds"], 6)
        self.assertEqual(design["available_exact_kind_matches"], 6)
        self.assertTrue(all([len(x["spans"]) for x in b[:2]] == [2, 1] for b in batches))
        # Missing double DETAIL analogues must not consume the only exact
        # single DETAIL in the matched negative-reference slot.
        for row in base:
            if len(row["spans"]) == 2:
                row["spans"][1] = {"kind": "JOB"}
        batches, _, design = reasons.schedule(base, contrasts, "replay")
        self.assertEqual(design["matched_kinds"], 3)
        self.assertTrue(all(b[1]["spans"] == [{"kind": "DETAIL"}] for b in batches))

    def test_supervision_reports_multilabel_paragraph_and_word_counts(self):
        rows = [
            {"why": [0, 0], "spans": []},
            {"why": [0, 4, 4, 3], "spans": [{"kind": "PLACE"}, {"kind": "JOB"}]},
        ]
        result = reasons.supervision(iter(rows))
        self.assertEqual(result["rows"], 2)
        self.assertEqual(result["spans_by_kind"], {"PLACE": 1, "JOB": 1})
        self.assertEqual(list(result["reason_words"].values()), [3, 0, 0, 1, 2, 0])
        self.assertEqual(list(result["reason_paragraphs"].values()), [1, 0, 0, 1, 1, 0])
        self.assertEqual(
            reasons.paragraph_targets([0, 1, 5, 5]), [False, True, False, False, False, True]
        )

    def test_legacy_projection_and_reviewed_spans(self):
        table = privacy.inventory()
        for topic in privacy.TOPICS:
            for lang in LANGUAGES:
                for first in (True, False):
                    row, _ = privacy.generate(table, (topic, lang, "train"), 1, 2, first)
                    self.assertEqual(reasons.project(row), row["reasons"])
                    self.assertEqual(
                        reasons.align(row, authored=True), reasons.align(row, authored=False)
                    )
        with self.assertRaises(ValueError):
            reasons.align(dict(row, reasons=[]), authored=True)
        with self.assertRaises(ValueError):
            reasons.align(dict(row, labels=[-1]), authored=True)

    def test_strict_targets_and_auxiliary_shape(self):
        import torch
        from torch import nn

        for target in (-100, -1, 1.25, False, 2):
            with self.assertRaisesRegex(ValueError, "loss target"):
                weighted_loss(torch.zeros(1, 1, 2), [[target]], [1.0], 0.45, by_row=True)
        state = torch.get_rng_state()
        objective = reasons.ReasonLoss(100)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

        class Demo(nn.Module):
            def __init__(self):
                super().__init__()
                self.head = nn.Linear(192, 2)
                self.hidden = nn.Parameter(torch.ones(3, 4, 192))

            def forward(self, texts):
                self.seen = texts
                return self.head(self.hidden)

        model = Demo()
        b = [
            {"labels": [0, 1], "why": [0, 5]},
            {"labels": [1], "why": [2]},
            {"labels": [0] * 4, "why": [0] * 4},
        ]
        texts = ["the case", "payment", "it is due soon"]
        logits, loss = objective.forward(model, texts, b, 0.45, weighted_loss)
        self.assertEqual(model.seen, texts)
        self.assertEqual(logits.shape, (3, 4, 2))
        loss.backward()
        self.assertTrue(model.hidden.grad[0, 1].abs().max() > 0)
        self.assertEqual(model.hidden.grad[0, 2:].abs().max(), 0)
        self.assertEqual(model.hidden.grad[1, 1:].abs().max(), 0)
        self.assertGreater(model.hidden.grad[2].abs().max(), 0)
        self.assertTrue(all(x.abs().max() > 0 for x in model.hidden.grad[2]))
        self.assertFalse(model.head._forward_pre_hooks)
        self.assertTrue(all(p.grad is not None for p in objective.parameters().values()))
        self.assertTrue(all(p.grad is None for p in model.head.parameters()))

        model.zero_grad(set_to_none=True)
        objective.head.zero_grad(set_to_none=True)
        objective.paragraph.zero_grad(set_to_none=True)
        _, warm = objective.forward(model, texts, b, 0.45, weighted_loss, warmup=True)
        warm.backward()
        self.assertIsNone(model.hidden.grad)
        self.assertTrue(all(p.grad is not None for p in objective.parameters().values()))

    def test_swedish_possessive_does_not_double_count_one_city(self):
        row = {
            "language": "sv",
            "text": "Stockholms hamn ligger i Stockholm.",
            "spans": [
                {"start": 0, "end": 10, "kind": "PLACE"},
                {"start": 25, "end": 34, "kind": "PLACE"},
            ],
        }
        for city in ("Stockholm", "Köpenhamn", "Estocolmo"):
            row["text"] = f"{city}s hamn ligger i {city}."
            self.assertEqual(row["text"][25:34], city)
            self.assertEqual(reasons.project(row), ["DISTINCTIVE_CLUE"] * 2)

    def test_short_references_match_reviewer_assigned_object_identities(self):
        from research.review import render_with_replacements

        table = privacy.inventory()
        for lang in LANGUAGES:
            table["repeat", lang, "train"]["values"][0][1] = {
                "en": "the suitcase",
                "sv": "min resväska",
                "es": "la maleta",
            }[lang]
            r, _ = privacy.generate(table, ("repeat", lang, "train"), 0, 0, True)
            _, labels = render_with_replacements(r)
            self.assertEqual(labels[0], labels[1])
            spans = [r["text"][s["start"] : s["end"]] for s in r["spans"]]
            self.assertNotEqual(*spans)
            self.assertEqual(reasons.project(r), ["DISTINCTIVE_CLUE", "REPEATED_CLUE"])

    def test_bitwise_resume_including_reason_weights_but_excluding_them_from_release(self):
        from unittest.mock import patch

        import torch
        from torch import nn

        from anonymini.model import LABELS, checksum
        from research.adaptation import score
        from research.resources import MemoryPressure

        class Tiny(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = nn.Linear(1, 192)
                self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(192, len(LABELS)))

            def forward(self, texts):
                return self.head(self.encoder(torch.ones(len(texts), 2, 1)))

            def adapter(self):
                return dict(self.named_parameters())

        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        plan = {
            "seed": 111,
            "adapter_lr": 0.001,
            "head_lr": 0.001,
            "ordinary_weight": 0.45,
            "max_grad_norm": 1.0,
            "schedule": {"arm": "pairs_reason", "auxiliary_weight": 0.2, "warmup_batches": 3},
        }
        args = Namespace(on_pressure=None, resume_from=None, resume_sha256=None)
        batch = [
            {"text": "small box", "labels": [0, 1], "why": [0, 3], "id": str(i)} for i in range(2)
        ]

        def run(check):
            torch.manual_seed(987)
            model = Tiny()

            def evaluate():
                row = dict(batch[0], language="en", labels=[0, 0], spans=[])
                with patch("evaluation.attribution.compare", return_value={}):
                    return score(model, [row], check)

            metrics = continuation(
                model, [batch] * 10, {"0": 1.0, "1": 1.0}, plan, check, args, evaluate
            )
            self.assertEqual(metrics["validation"]["paragraphs"], 1)
            self.assertFalse(any("reason" in k for k in model.adapter()))
            return metrics, model.state_dict()

        settings = plan["schedule"]
        for k, bad in (
            ("warmup_batches", 10),
            ("warmup_batches", True),
            ("warmup_batches", -1),
            ("auxiliary_weight", 0.0),
            ("auxiliary_weight", True),
            ("auxiliary_weight", 1.1),
        ):
            saved = settings[k]
            settings[k] = bad
            with self.assertRaisesRegex(ValueError, "reason schedule"):
                run(lambda: None)
            settings[k] = saved

        control = None
        for arm, warmup, point in (
            ("pairs", 0, 3),
            ("pairs_reason", 3, 3),
            ("pairs_reason", 9, 3),
            ("pairs_reason", 9, 4),
            ("pairs_reason", 9, 5),
        ):
            settings.update(arm=arm, warmup_batches=warmup)
            args = Namespace(on_pressure=None, resume_from=None, resume_sha256=None)
            expected, state = run(lambda: None)
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "stop"
                args.on_pressure = path
                checks = 0

                def stop(point=point):
                    nonlocal checks
                    checks += 1
                    if checks == point:
                        raise MemoryPressure("test")

                with self.assertRaises(MemoryPressure):
                    run(stop)
                args.on_pressure = None
                args.resume_from = path
                args.resume_sha256 = checksum(path)
                from research import recovery
                from research.corpus import digest

                saved, snap = recovery.read(path, args.resume_sha256, digest(plan))
                self.assertEqual(saved["next_batch"], 8 if point == 3 else 10)
                if point == 3:
                    params = {
                        k: v
                        for k, v in snap.items()
                        if k.startswith("p.") and not k.startswith("p.reason.")
                    }
                    self.assertEqual(len(params), len(state))
                    if arm == "pairs":
                        control = params
                    elif warmup == 9:
                        self.assertIsNotNone(control)
                        self.assertEqual(params.keys(), control.keys())
                        for k in control:
                            self.assertTrue(torch.equal(control[k], params[k]))
                actual, recovered = run(lambda: None)
                self.assertEqual(expected, actual)
                for k in state:
                    self.assertTrue(torch.equal(state[k], recovered[k]))
