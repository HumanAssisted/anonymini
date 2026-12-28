"""Contrastive roles, replay allocation and separate context metrics."""

import importlib.util
import re
import tempfile
import unittest
from argparse import Namespace
from collections import Counter
from pathlib import Path
from unittest.mock import Mock

from anonymini.schema import Span
from evaluation import challengers
from research import binding_training, bindings, edge, privacy, role_training, roles
from research.corpus import SEED, annotations, digest


class RoleMetrics(unittest.TestCase):
    def test_all_variants_required_including_control(self):
        # Replay a perfect detector then lose exactly one sensitive variant.
        groups = [
            x
            for x in roles.proposals()
            if x[0][0]["topic"] == "surface" and x[0][0]["split"] == "validation"
        ]
        rows = [r for r, _ in groups[0][:3]]
        answers = {r["text"]: annotations(r) for r in rows}
        model = Mock()
        model.detect.side_effect = answers.__getitem__
        full = challengers.role_scores(rows, model, lambda: None)
        self.assertEqual(full["surface"]["group_exact"], 1)
        self.assertEqual(full["role/KEEP"]["keep_right"], 1)
        self.assertEqual(full["all"]["group_raw_exact"], 1)
        answers[rows[1]["text"]] = []
        partial = challengers.role_scores(rows, model, lambda: None)
        self.assertEqual(partial["all"]["group_exact"], 0)
        self.assertEqual(partial["all"]["exact"], 2)
        self.assertEqual(partial["role/ID"]["exposed"], 1)
        self.assertEqual(partial["all"]["group_raw_exact"], 0)
        with self.assertRaisesRegex(ValueError, "training examples"):
            challengers.role_scores([dict(r, split="train") for r in rows], model, lambda: None)

    def test_quantities_count_unchanged_and_refusal_separately(self):
        rows = [r for g in roles.proposals() for r, _ in g if r["split"] == "validation"]
        m = Mock()
        m.detect.return_value = []
        clean = challengers.quantities(rows, m, lambda: None)
        self.assertEqual(clean["cases"], 36)
        self.assertEqual(clean["returned"] + clean["refused"], 36)
        self.assertEqual(clean["raw_number_flagged"], 0)
        self.assertGreater(clean["refused"], 0)
        self.assertEqual(m.detect.call_count, 36)
        rules = challengers.quantities(rows, None, lambda: None)
        # A separate age heuristic also abstains on one ordinary quantity.
        self.assertEqual(
            (rules["refused"], rules["refused_residual"], rules["refused_age"]), (36, 35, 1)
        )
        self.assertEqual(set(rules["languages"]), {"en", "sv", "es"})
        with self.assertRaisesRegex(ValueError, "training examples"):
            challengers.quantities([dict(rows[0], split="train"), *rows], None, lambda: None)

        def number(text):
            m = re.search(r"[0-9]+", text)
            return [Span(m.start(), m.end(), "ID")]

        m.detect.side_effect = number
        bad = challengers.quantities(rows, m, lambda: None)
        self.assertEqual(
            (bad["raw_number_flagged"], bad["raw_flagged_ID"], bad["returned"], bad["overedited"]),
            (36, 36, 35, 35),
        )
        self.assertEqual((bad["unchanged"], bad["refused"], bad["refused_age"]), (0, 1, 1))
        for language, group in bad["languages"].items():
            self.assertEqual(group["overedited"], 11 if language == "es" else 12)
        m.detect.side_effect = lambda text: (
            [Span(text.index("pages"), text.index("pages") + 5, "PERSON")]
            if "pages" in text
            else []
        )
        other = challengers.quantities(rows, m, lambda: None)
        self.assertEqual(other["raw_any_flagged"], 4)
        self.assertEqual(other["raw_number_flagged"], 0)
        self.assertEqual(other["languages"]["en"]["raw_flagged_PERSON"], 4)
        self.assertEqual(other["refused"], 36)

    def test_parent_and_objective_are_bound(self):
        if not importlib.util.find_spec("torch"):
            self.skipTest("requires model extras")
        arm = "roles_context"
        plan = {
            "seed": SEED,
            "schedule": {
                "arm": arm,
                "objective": role_training.objective(arm),
                "edition": roles.lineage(),
            },
            "size": "mbert",
            "selection": {},
            "parent_sha256": "a" * 64,
            "scope": "development-roles-v1",
            "decoder": challengers.CONTEXT_CONFIG,
            "context_edition": privacy.lineage(),
        }

        def select(pin):
            meta = {"experiment": {"binding": digest(plan), "adaptation": plan}}
            return challengers.continuation_binding(meta, pin, "mbert")

        pin = digest(plan)
        self.assertEqual(select(pin)["arm"], arm)
        plan["parent_sha256"] = "c" * 64
        with self.assertRaises(ValueError):
            select(pin)
        plan["schedule"]["objective"]["context_weight"] = 0
        with self.assertRaises(ValueError):
            select(digest(plan))

        plan["scope"] = "development-bindings-v1"
        plan["schedule"].update(
            arm="bindings_context",
            objective=binding_training.objective("bindings_context"),
            binding_edition=bindings.lineage(),
        )
        self.assertEqual(select(digest(plan))["arm"], "bindings_context")
        plan["schedule"]["binding_edition"] = {}
        with self.assertRaises(ValueError):
            select(digest(plan))


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires model extras")
class RoleTraining(unittest.TestCase):
    def test_context_scores_the_competing_sentence_not_the_other_words(self):
        import torch

        group = [
            {
                "group": "term",
                "role": kind,
                "labels": [0] * i + [k],
                "focus_word": i,
                "focus_stop": i + 1,
            }
            for i, (kind, k) in enumerate(zip(("PERSON", "ID", "KEEP"), (2, 1, 0), strict=True))
        ]
        x = torch.zeros(4, 4, 4, requires_grad=True)
        batch = [*group, {"labels": [1, 0]}]
        with torch.no_grad():
            for i, r in enumerate(group):
                x[i, i, r["labels"][i]] = 5
        loss = role_training.context_loss(x, batch)
        self.assertLess(loss.item(), 0.03)
        inverted = x.detach().clone()
        inverted[0, 0], inverted[1, 1] = x[1, 1].detach(), x[0, 0].detach()
        self.assertGreater(role_training.context_loss(inverted, batch).item(), 2)
        self.assertAlmostEqual(
            role_training.context_loss(x.flip(0), batch[::-1]).item(), loss.item()
        )
        loss.backward()
        self.assertEqual(torch.count_nonzero(x.grad[3]).item(), 0)
        self.assertEqual(torch.count_nonzero(x.grad[1, 2:]).item(), 0)
        self.assertLess(x.grad[1, 1, 1].item(), 0)
        with self.assertRaisesRegex(ValueError, "mixed role"):
            role_training.context_loss(x, [dict(group[0], group="other"), *batch[1:]])
        self.assertEqual(role_training.context_loss(x, [{}] * 4).item(), 0)

    def test_contrast_covers_all_age_tokens_and_normalizes_by_width(self):
        import torch

        batch = [
            {"role": "AGE", "group": "a", "labels": [0, 1, 2, 2], "focus_word": 1, "focus_stop": 4},
            {"role": "KEEP", "group": "a", "labels": [0, 0, 0], "focus_word": 0, "focus_stop": 3},
        ]
        x = torch.zeros(2, 5, 4, requires_grad=True)
        loss = role_training.context_loss(x, batch)
        self.assertAlmostEqual(loss.item(), 0.69314718, places=6)
        loss.backward()
        for offset in range(3):
            self.assertLess(x.grad[0, 1 + offset, 1 if not offset else 2].item(), 0)
            self.assertLess(x.grad[1, offset, 0].item(), 0)
        self.assertEqual(torch.count_nonzero(x.grad[:, 4]).item(), 0)
        self.assertEqual(torch.count_nonzero(x.grad[0, 0]).item(), 0)
        with self.assertRaisesRegex(ValueError, "word count"):
            role_training.context_loss(x, [batch[0], dict(batch[1], focus_stop=2)])
        row = next(
            r
            for g in roles.proposals()
            for r, _ in g
            if r["topic"] == "age" and r["role"] == "KEEP" and r["language"] == "en"
        )
        bad = dict(row, focus=dict(row["focus"], end=row["focus"]["end"] - 1))
        with self.assertRaises(ValueError):
            role_training.tag(bad)

    def test_recipe_binds_real_role_data_and_code_and_full_schedule(self):
        from unittest.mock import patch

        from evaluation import role_overlap
        from research import adaptation

        base = "a" * 64
        selection = {"epoch": 2}
        arm = "roles_context"
        args = Namespace(expected_sha256=base, size="mbert", arm=arm)
        schedule = {
            "arm": arm,
            "edition": roles.lineage(),
            "objective": role_training.objective(arm),
            "overlap": {"prior_splits_sha256": role_overlap.PRIOR},
        }
        plan = adaptation.recipe(args, selection, schedule)
        self.assertEqual(plan["scope"], "development-roles-v1")
        self.assertEqual(plan["parent_sha256"], base)
        self.assertEqual(plan["selection"], selection)
        self.assertEqual(plan["schedule"], schedule)
        self.assertEqual(plan["context_edition"], privacy.lineage())
        self.assertEqual(digest(adaptation.recipe(args, selection, schedule)), digest(plan))
        # Substitute the contents of a different input at each path.
        # Keep real file hashing and recipe construction.
        from anonymini import model

        checksum = model.checksum
        for source in (
            roles.LEDGER,
            roles.DATA,
            Path(role_overlap.__file__),
            Path(role_training.__file__),
        ):
            with patch.object(
                model,
                "checksum",
                side_effect=lambda p, source=source: checksum(edge.DATA if p == source else p),
            ):
                changed = adaptation.recipe(args, selection, schedule)
            self.assertNotEqual(changed["implementation_sha256"], plan["implementation_sha256"])
        self.assertNotEqual(
            digest(adaptation.recipe(args, selection, dict(schedule, overlap={}))), digest(plan)
        )

    def test_role_arms_resume_bit_for_bit_and_record_each_objective(self):
        import torch
        from torch import nn

        from anonymini.model import LABELS, checksum
        from research import recovery
        from research.adaptation import continuation
        from research.resources import MemoryPressure

        class Tiny(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = nn.Linear(1, 8)
                self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(8, len(LABELS)))

            def forward(self, texts):
                return self.head(self.encoder(torch.ones(len(texts), 2, 1)))

            def adapter(self):
                return dict(self.named_parameters())

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        role_batch = [
            {
                "text": "Word here",
                "labels": [1, 0],
                "role": "ID",
                "id": "i",
                "group": "g",
                "focus_word": 0,
                "focus_stop": 1,
            },
            {
                "text": "Word only",
                "labels": [0, 0],
                "role": "KEEP",
                "id": "k",
                "group": "g",
                "focus_word": 0,
                "focus_stop": 1,
            },
        ]

        def run(check, evaluate=lambda: {"evaluated": True}):
            torch.manual_seed(42)
            model = Tiny()
            report = continuation(
                model,
                [batch] * steps,
                {"i": 1.0, "k": 1.0},
                plan,
                check,
                args,
                evaluate,
            )
            return report, model.state_dict()

        outcomes = {}
        for arm, objective in zip(
            (*role_training.ARMS, *binding_training.ALL_ARMS),
            (
                "bio_row",
                "bio_token",
                "bio_token_plus_context",
                "bio_token",
                "bio_token_plus_context",
                "bio_token",
                "bio_token_plus_focus",
                "bio_token",
            ),
            strict=True,
        ):
            steps = 200 if arm == "bindings_rate" else 10
            if arm in binding_training.DISPUTE_ARMS:
                # The natural pairs use ordinary BIO updates without
                # auxiliary per-focus word ranges.
                batch = [
                    {
                        "id": "i",
                        "text": "Soy xilógrafo",
                        "labels": [0, LABELS.index("B-JOB")],
                        "pair": "same",
                        "focuses": [
                            {"start": 0, "end": 3, "kind": "KEEP"},
                            {"start": 4, "end": 13, "kind": "JOB"},
                        ],
                    },
                    {
                        "id": "k",
                        "text": "Buscamos xilógrafo",
                        "labels": [0, 0],
                        "pair": "same",
                        "focuses": [
                            {"start": 0, "end": 8, "kind": "KEEP"},
                            {"start": 9, "end": 18, "kind": "KEEP"},
                        ],
                    },
                ]
                settings = {"arm": arm, "objective": binding_training.objective(arm)}
            elif arm in binding_training.ARMS:
                identifier = LABELS.index("B-ID")
                batch = [
                    {
                        "id": key,
                        "text": text,
                        "labels": labels,
                        "binding_words": [[0, 1], [1, 2]],
                        "pair": "same",
                        "focuses": [
                            {"start": 0, "end": 4, "kind": first},
                            {"start": 5, "end": 9, "kind": second},
                        ],
                    }
                    for key, text, labels, first, second in (
                        (
                            "i",
                            "Word here for collection and as a colour",
                            [identifier, 0],
                            "ID",
                            "KEEP",
                        ),
                        (
                            "k",
                            "Word here as a colour and for collection",
                            [0, identifier],
                            "KEEP",
                            "ID",
                        ),
                    )
                ]
                settings = {"arm": arm, "objective": binding_training.objective(arm)}
            else:
                batch = role_batch
                settings = {"arm": arm, "objective": role_training.objective(arm)}
            plan = {
                "seed": 1729,
                "adapter_lr": binding_training.PEAK_RATE if arm == "bindings_rate" else 0.001,
                "head_lr": 0.001,
                "ordinary_weight": 0.45,
                "max_grad_norm": 1.0,
                "schedule": settings,
            }
            args = Namespace(on_pressure=None, resume_from=None, resume_sha256=None)
            import json
            from contextlib import redirect_stdout
            from io import StringIO

            out = StringIO()
            with redirect_stdout(out):
                original, weights = run(lambda: None)
            event = json.loads(out.getvalue().splitlines()[-1])
            self.assertEqual((event["batches"], event["of"]), (steps, steps))
            if arm == "bindings_rate":
                # Keep both peaks fixed to isolate the warmup schedule.
                plan["schedule"] = {
                    "arm": "bindings_token",
                    "objective": binding_training.objective("bindings_token"),
                }
                with redirect_stdout(StringIO()):
                    _, plain = run(lambda: None)
                self.assertTrue(any(not torch.equal(weights[k], plain[k]) for k in weights))
                plan["schedule"] = settings
                plan["adapter_lr"] = 6e-5
                with self.assertRaisesRegex(ValueError, "inconsistent warmup"):
                    run(lambda: None)
                plan["adapter_lr"] = binding_training.PEAK_RATE
            if arm == "bindings_focus":
                from unittest.mock import patch

                saved = settings["objective"]
                settings["objective"] = dict(saved, context_weight=0.1)
                with (
                    patch.object(binding_training, "objective", return_value=settings["objective"]),
                    self.assertRaisesRegex(ValueError, "conflicting"),
                ):
                    run(lambda: None)
                settings["objective"] = saved
                # Role-only batches occur during a genuine fit. They must
                # report zero extra loss, and their AdamW updates must agree.
                source = batch
                batch = [
                    {k: v for k, v in row.items() if k not in ("binding_words", "focuses", "pair")}
                    for row in source
                ]
                zero = StringIO()
                with redirect_stdout(zero):
                    _, no_focus = run(lambda: None)
                self.assertEqual(json.loads(zero.getvalue())["weighted_focus_loss"], 0.0)
                plan["schedule"] = {
                    "arm": "bindings_token",
                    "objective": binding_training.objective("bindings_token"),
                }
                with redirect_stdout(StringIO()):
                    _, control_weights = run(lambda: None)
                self.assertTrue(all(torch.equal(no_focus[k], control_weights[k]) for k in no_focus))
                batch = source
                plan["schedule"] = settings
            self.assertIn("bio_loss", event)
            self.assertNotIn("weighted_reason_loss", event)
            if arm == "bindings_focus":
                self.assertGreater(event["weighted_focus_loss"], 0.0)
            elif arm in ("roles_context", "bindings_context"):
                self.assertGreater(event["weighted_context_loss"], 0.0)
            else:
                self.assertEqual(event["weighted_context_loss"], 0.0)
            self.assertEqual(original["loss_objective"], objective)
            self.assertTrue(original["evaluated"])
            outcomes[arm] = (original["mean_batch_loss"], weights)
            with tempfile.TemporaryDirectory() as tmp:
                checks = 0

                def pause():
                    nonlocal checks
                    checks += 1
                    if checks == 3:
                        raise MemoryPressure("test")

                def stop_in_validation():
                    raise MemoryPressure("validation")

                with redirect_stdout(StringIO()):
                    for position in [8, 16, 200] if arm == "bindings_rate" else [8]:
                        checks = 0
                        path = Path(tmp) / f"resume-{position}.safetensors"
                        args.on_pressure = path
                        with self.assertRaises(MemoryPressure):
                            if position == steps:
                                run(lambda: None, stop_in_validation)
                            else:
                                run(pause)
                        pin = checksum(path)
                        state, _ = recovery.read(path, pin, digest(plan))
                        self.assertEqual(state["next_batch"], position)
                        if arm == "bindings_rate":
                            self.assertEqual(state["schedule"]["last_epoch"], position)
                            if position == 8:
                                self.assertEqual(
                                    state["rates"],
                                    [0.9 * binding_training.PEAK_RATE, 0.9 * plan["head_lr"]],
                                )
                            elif position == 16:
                                self.assertTrue(0 < state["rates"][0] < binding_training.PEAK_RATE)
                            else:
                                self.assertEqual(state["rates"], [0.0, 0.0])
                        args = Namespace(on_pressure=None, resume_from=path, resume_sha256=pin)
                    resumed, final = run(lambda: None)
                self.assertEqual(resumed, original)
                for key in weights:
                    self.assertTrue(torch.equal(weights[key], final[key]))
                settings["objective"] = {}
                with self.assertRaisesRegex(ValueError, "inconsistent role"):
                    run(lambda: None)

        from itertools import combinations

        for (loss_a, a), (loss_b, b) in combinations(outcomes.values(), 2):
            self.assertNotEqual(loss_a, loss_b)
            self.assertTrue(any(not torch.equal(a[k], b[k]) for k in a))

    def test_training_budgets_and_order_are_fixed(self):
        import math

        import torch

        from anonymini.model import LABELS
        from research.review import TRAIN_REVIEW
        from research.train import prepare

        base, _ = prepare("train", TRAIN_REVIEW, True, supplement=True)
        split = roles.reviewed()
        prior = privacy.reviewed()["train"]
        items = edge.reviewed_rows()
        expected = Counter({"en": 3840, "sv": 3840, "es": 3840})
        val, _ = prepare("validation")
        a, weights, held, full = role_training.inputs(base, val, "roles_context", lambda: None)
        self.assertIs(held, val)
        self.assertEqual(full["objective"], role_training.objective("roles_context"))
        self.assertEqual(
            {k: v["folded_four_shared"] for k, v in full["overlap"]["earlier_reserved"].items()},
            {"objects": 3, "prior": 6, "prior_validation": 1},
        )
        self.assertEqual(
            {
                k: (v["four_shared"], v["shared_phrases"], v["shared_words"])
                for k, v in full["overlap"]["all_earlier_labels"].items()
            },
            {
                "base": (13, 26, 254),
                "validation": (2, 1, 57),
                "objects": (3, 0, 76),
                "prior": (6, 3, 71),
                "prior_validation": (1, 0, 37),
            },
        )
        plan = {
            k: v for k, v in full.items() if k not in ("arm", "objective", "overlap", "edition")
        }
        self.assertEqual(len(a), 1440)
        self.assertEqual(plan["replay"], 8352)
        self.assertEqual(plan["role_batches"], 1056)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        sizes = Counter()
        for batch in a:
            widths = [r["focus_stop"] - r["focus_word"] for r in batch if "role" in r]
            self.assertLessEqual(len(set(widths)), 1)
            sizes[max(widths, default=0)] += 1
            scores = torch.zeros(
                (len(batch), max(len(row["labels"]) for row in batch), len(LABELS))
            )
            self.assertAlmostEqual(
                role_training.context_loss(scores, batch).item(),
                math.log(len(widths) or 1),
                places=6,
            )
        self.assertEqual(sizes[0], 384)
        self.assertGreater(sizes[3], 0)
        self.assertEqual(len(weights), 11520)
        self.assertEqual(Counter(r["language"] for b in a for r in b), expected)
        self.assertTrue(set(weights).isdisjoint(r["id"] for r in split["validation"]))
        self.assertEqual(len({r["id"] for b in a for r in b if "role" in r}), 2400)
        for arm in role_training.ARMS:
            self.assertEqual(
                role_training.objective(arm)["normalization"],
                "row" if arm == "roles_row" else "token",
            )
        self.assertEqual(role_training.schedule(base, split["train"], items, prior)[2], plan)
        with self.assertRaisesRegex(ValueError, "role split"):
            role_training.schedule(base, split["validation"][:1] + split["train"][1:], items, prior)
