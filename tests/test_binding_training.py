"""Observable checks for paired scoring, gradient isolation and matched planning."""

import copy
import importlib.util
import math
import unittest
from collections import Counter
from unittest.mock import Mock

from anonymini.schema import LANGUAGES, Reject, Span
from evaluation import binding_scores as score
from research import binding_training as study
from research import bindings, edge, privacy, role_training, roles
from research.corpus import annotations, digest


def rows_for(name):
    return [r for group in bindings.proposals() for r, _ in group if r["split"] == name]


class Scores(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = rows_for("validation")

    def test_perfect_labels_and_production_outputs_are_distinct(self):
        model = Mock()
        gold = {r["text"]: annotations(r) for r in self.rows}
        model.detect.side_effect = gold.__getitem__
        res = score.score(self.rows, model, lambda: None)
        self.assertEqual(model.detect.call_count, 576)
        self.assertEqual(res["counts"]["all"]["group_raw_exact"], 144)
        self.assertEqual(res["counts"]["pipeline"]["group_exact"], 120)
        self.assertEqual(res["counts"]["detector_only"]["marks"], 96)
        # Representability is a policy decision. Any change needs explicit review.
        self.assertEqual(res["counts"]["detector_only"]["exact"], 0)
        self.assertGreater(res["counts"]["detector_only"]["refused"], 0)
        bounds = res["shortcut_groups"]
        for lang in LANGUAGES:
            self.assertEqual(bounds[lang]["surface"], 0)
            self.assertEqual(bounds[lang]["ordinal"], 0)
            self.assertEqual(bounds[lang]["cue_order"], 24)
            self.assertLess(bounds[lang]["window2"], 24)
            self.assertLessEqual(bounds[lang]["window2"], bounds[lang]["absolute_window2"])
        base = copy.deepcopy(res["groups"])
        for counts in base.values():
            counts["raw_exact"] = 3
        paired = score.paired(self.rows, res["groups"], base)
        self.assertEqual(paired["families"], 48)
        self.assertEqual(paired["raw_group_delta"], 144)
        self.assertEqual(paired["interval95_groups"], [144, 144])
        with self.assertRaises(ValueError):
            score.score(self.rows[:-1], model, lambda: None)
        invalid = dict(self.rows[0], split="train")
        with self.assertRaises(ValueError):
            score.score([invalid, *self.rows[1:]], model, lambda: None)
        with self.assertRaises(ValueError):
            score.summary(self.rows, {}, False)
        one = next(iter(base))
        base[one]["raw_exchanged"] = 3
        with self.assertRaises(ValueError):
            score.summary(self.rows, base, False)

    def test_right_boundaries_and_swapped_types(self):
        row = next(r for r in self.rows if r["topic"] == "price")
        model = Mock()
        a, b = annotations(row)
        model.detect.return_value = [Span(a.start, a.end, b.kind), Span(b.start, b.end, a.kind)]
        counts = score.measure(row, model)
        self.assertEqual(counts["raw_exchanged"], 1)
        self.assertEqual(counts["raw_boundaries"], 1)
        self.assertEqual(counts["raw_exact"], 0)
        self.assertEqual(counts["exact"], 0)
        model.detect.assert_called_once_with(row["text"])

    def test_abstentions_and_damage_to_the_ordinary_value(self):
        r = next(r for r in self.rows if r["topic"] == "material" and r["language"] == "en")
        ordinary = next(f for f in r["focuses"] if f["kind"] == "KEEP")
        model = Mock()
        model.detect.return_value = [Span(ordinary["start"], ordinary["end"], "PERSON")]
        counts = score.measure(r, model)
        self.assertEqual(counts["raw_changed_keep"], 1)
        self.assertEqual(counts["changed_keep"], 1)
        self.assertEqual(counts["exposed"], 1)
        model.detect.side_effect = Reject("size")
        counts = score.measure(r, model)
        self.assertEqual(counts["raw_refused"], 1)
        self.assertEqual(counts["refused"], 1)
        self.assertFalse(counts["exposed"] or counts["raw_exact"] or counts["exact"])
        model.detect.side_effect = Reject("unexpected")
        with self.assertRaisesRegex(Reject, "unexpected"):
            score.measure(r, model)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires model extras")
class Training(unittest.TestCase):
    def test_both_values_contribute_and_background_has_no_auxiliary_gradient(self):
        import torch

        from anonymini.model import LABELS

        quartet = next(
            q
            for q in bindings.siblings(rows_for("train"))
            if q[0]["topic"] == "age" and q[0]["language"] == "en"
        )
        pair = next(study.pairs(quartet))
        batch = [{"text": "ordinary"}, *pair]
        n = max(len(r["labels"]) for r in pair)
        logits = torch.zeros(len(batch), n + 2, len(LABELS), requires_grad=True)
        loss = study.context_loss(logits, batch)
        self.assertAlmostEqual(loss.item(), math.log(2), places=5)
        loss.backward()
        self.assertEqual(logits.grad[0].count_nonzero().item(), 0)
        for i, r in enumerate(pair, 1):
            locations = set()
            for first, last in r["binding_words"]:
                self.assertEqual(last - first, 3)
                for j in range(first, last):
                    self.assertLess(logits.grad[i, j, r["labels"][j]].item(), 0)
                    locations.add(j)
            self.assertEqual(
                set(logits.grad[i].abs().sum(-1).nonzero().flatten().tolist()), locations
            )
        self.assertEqual(study.context_loss(logits[:1], batch[:1]).item(), 0.0)
        with self.assertRaisesRegex(ValueError, "pair"):
            study.context_loss(logits[:2], batch[:2])
        with self.assertRaisesRegex(ValueError, "pair"):
            study.context_loss(logits, [*batch[:2], dict(pair[1], pair="bad")])
        with self.assertRaisesRegex(ValueError, "value"):
            study.context_loss(logits, [*batch[:2], dict(pair[1], text="x" * 1000)])

    def test_budget_identical_except_two_replay_slots_and_no_unseen_examples(self):
        from research.review import TRAIN_REVIEW
        from research.train import prepare

        base, _ = prepare("train", TRAIN_REVIEW, True, supplement=True)
        older = [r for g in roles.proposals() for r, _ in g if r["split"] == "train"]
        old_pairs = [r for r, _ in privacy.proposals() if r["split"] == "train"]
        previous = (base, older, edge.reviewed_rows(), old_pairs)
        added = rows_for("train")
        before, _, parent = role_training.schedule(*previous)
        after, weights, design = study.schedule(*previous, added)
        self.assertEqual(len(weights), 11520)
        self.assertEqual(design["control_sha256"], digest(parent))
        self.assertEqual(design["replay"], 6048)
        self.assertEqual(design["bindings"], 2304)
        self.assertEqual(len(after), 1440)
        base_ids = {r["id"] for r in base}
        seen = set()
        counts = Counter()
        for old, new in zip(before, after, strict=True):
            changed = [(a, b) for a, b in zip(old, new, strict=True) if a["id"] != b["id"]]
            self.assertIn(len(changed), (0, 2))
            if changed:
                self.assertEqual(len({b["pair"] for _, b in changed}), 1)
                for a, b in changed:
                    self.assertEqual(a["language"], b["language"])
                    self.assertIn(a["id"], base_ids)
                    self.assertNotIn(b["id"], seen)
                    seen.add(b["id"])
                    counts[b["language"]] += 1
        self.assertEqual(seen, {r["id"] for r in added})
        self.assertEqual(counts, dict.fromkeys(LANGUAGES, 768))
        self.assertEqual(design, study.schedule(*previous, added)[2])
        with self.assertRaises(ValueError):
            study.schedule(*previous, [*added[1:], dict(added[0], split="validation")])
