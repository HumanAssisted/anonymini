"""Contrastive roles, replay allocation and separate context metrics."""

import importlib.util
import unittest
from collections import Counter
from unittest.mock import Mock

from evaluation import challengers
from research import edge, privacy, role_training, roles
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


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires model extras")
class RoleTraining(unittest.TestCase):
    def test_context_scores_the_competing_sentence_not_the_other_words(self):
        import torch

        group = [
            {"group": "term", "role": kind, "labels": [0] * i + [k], "focus_word": i}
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

    def test_training_budgets_and_order_are_fixed(self):
        from research.review import TRAIN_REVIEW
        from research.train import prepare

        base, _ = prepare("train", TRAIN_REVIEW, True, supplement=True)
        split = roles.reviewed()
        prior = privacy.reviewed()["train"]
        items = edge.reviewed_rows()
        expected = Counter({"en": 3840, "sv": 3840, "es": 3840})
        a, weights, plan = role_training.schedule(base, split["train"], items, prior)
        self.assertEqual(len(a), 1440)
        self.assertEqual(plan["replay"], 8352)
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
