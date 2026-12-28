"""Observable checks for paired scoring, gradient isolation and matched planning."""

import copy
import importlib.util
import math
import unittest
from collections import Counter
from unittest.mock import Mock, patch

from anonymini.schema import LANGUAGES, Reject, Span
from evaluation import binding_scores as score
from research import binding_training as study
from research import bindings, disputes, edge, privacy, role_training, roles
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
        for name in ("detector_only", "detector_only/en", "identity", "en/identity"):
            for key in ("exact", "group_exact", "raw_exchanged", "group_returned"):
                self.assertNotIn(key, res["counts"][name])
        self.assertEqual(res["counts"]["detector_only"]["refused"], 64)
        self.assertEqual(res["counts"]["detector_only"]["origin_generalized"], 32)
        self.assertEqual(res["counts"]["detector_only"]["wrong_type_return"], 0)
        for key in ("all", "en", "sv", "es", "same", "reverse"):
            for name in (
                "exact",
                "returned",
                "group_exact",
                "exposed",
                "incomplete",
                "refused",
                "changed_keep",
            ):
                self.assertNotIn(name, res["counts"][key])
        for lang in LANGUAGES:
            self.assertEqual(res["counts"]["pipeline/" + lang]["exact"], 160)
            self.assertEqual(res["counts"]["detector_only/" + lang]["rows"], 32)
        for order in ("same", "reverse"):
            self.assertEqual(res["counts"]["pipeline/" + order]["groups"], 60)
            self.assertEqual(res["counts"]["detector_only/" + order]["groups"], 12)
        identity = next(r for r in self.rows if r["scope"] == "detector_only")
        with self.assertRaisesRegex(ValueError, "unverified demographic label"):
            score.validate(dict(res["groups"][identity["group"]], exact=1), identity, False)
        with (
            patch.object(
                score, "_trace_draft", return_value=({"turns": [{"text": "[ETHNICITY_1]"}]}, [], [])
            ),
            self.assertRaisesRegex(ValueError, "unverified demographic label"),
        ):
            score.measure(identity, None)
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
            counts["raw_marks_right"] -= 1
        paired = score.paired(self.rows, res["groups"], base)
        self.assertEqual(paired["families"], 48)
        self.assertEqual(paired["raw_group_delta"], 144)
        self.assertEqual(paired["interval95_groups"], [144, 144])
        self.assertEqual(paired["pipeline"]["group_raw_exact"]["interval95"], [120, 120])
        self.assertEqual(paired["pipeline"]["group_exact"]["delta"], 0)
        self.assertEqual(paired["detector_only"]["group_raw_exact"]["delta"], 24)
        self.assertNotIn("group_exact", paired["detector_only"])
        self.assertNotIn("raw_exchanged", paired["detector_only"])
        for metric in (
            "refused",
            "exposed",
            "incomplete",
            "changed_keep",
            "origin_generalized",
            "wrong_type_return",
            "other_return",
        ):
            self.assertEqual(paired["detector_only"][metric]["delta"], 0)
        for metric in ("raw_marks_right", "raw_exact"):
            self.assertEqual(paired["all"][metric]["delta"], 144)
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

    def test_refusal_counts_and_exact_boundaries_constrain_marks(self):
        r = next(row for row in self.rows if row["topic"] == "age")
        merged = {"rows": 4, "marks": 4, "keep": 4, "returned": 4, "exact": 4}
        for extra in (
            {"raw_refused": 4, "raw_refusal/size": 4},
            {"raw_scored": 4, "raw_boundaries": 4, "raw_marks_right": 4},
            dict(
                raw_scored=4,
                raw_exact=4,
                raw_marks_right=4,
                raw_boundaries=4,
                **{"refusal/size": 1},
            ),
            {"refusal/arbitrary": 1, "raw_scored": 4},
        ):
            with self.assertRaises(ValueError):
                score.validate({**merged, **extra}, r, False)
        two = next(row for row in self.rows if row["topic"] == "price")
        valid = {
            "rows": 4,
            "marks": 8,
            "returned": 4,
            "exact": 4,
            "raw_scored": 4,
            "raw_boundaries": 4,
            "raw_marks_right": 4,
        }
        self.assertEqual(score.validate(valid, two, False)["raw_exact"], 0)
        with self.assertRaises(ValueError):
            score.validate(dict(valid, raw_marks_right=5), two, False)

    def test_cluster_deltas_and_invalid_pairs(self):
        rules = score.score(self.rows, None, lambda: None)
        self.assertEqual(rules["counts"]["pipeline"]["groups"], 120)
        self.assertNotIn("group_raw_exact", rules["counts"]["all"])
        left = {}
        right = {}
        for group in bindings.siblings(self.rows):
            r = group[0]
            key = r["group"]
            valid = {
                "rows": 4,
                "marks": len(r["spans"]) * 4,
                "returned": 4,
                "exact": 4,
                "raw_scored": 4,
            }
            if len(r["spans"]) == 1:
                valid["keep"] = 4
            if r["scope"] == "detector_only":
                # A legal returned generalization cannot match a detector label.
                valid.pop("exact")
                valid["origin_generalized"] = 4
            left[key], right[key] = dict(valid), dict(valid)
            if r["topic"] in {"age", "price"}:
                loss = (left if r["topic"] == "price" else right)[key]
                loss.update(returned=3, exact=3, refused=1, **{"refusal/size": 1})
        check = Mock()
        with patch.object(score, "DRAWS", 600):
            compared = score.paired(self.rows, left, right, check)
        check.assert_called()
        self.assertEqual(compared["pipeline"]["families"], 40)
        self.assertEqual(compared["pipeline"]["group_exact"]["delta"], 0)
        lo, hi = compared["pipeline"]["group_exact"]["interval95"]
        self.assertLess(lo, 0)
        self.assertGreater(hi, 0)
        self.assertEqual([lo % 3, hi % 3], [0, 0])
        first = next(iter(left))
        for bad in (
            rules["groups"],
            {**left, "unseen": {}},
            {},
            {**left, first: {**left[first], "raw_scored": True}},
            {**left, first: {**left[first], "raw_exact": 5}},
        ):
            with self.assertRaises(ValueError):
                score.paired(self.rows, bad, right)

    def test_two_origin_edits_in_either_order_are_the_same_utility_error(self):
        model = Mock()
        seen = Counter()
        for row in self.rows:
            if row["topic"] != "identity" or row["language"] != "en":
                continue
            values = {row["text"][f["start"] : f["end"]] for f in row["focuses"]}
            if values != {"Slovak", "Romanian"}:
                continue
            model.detect.return_value = [
                Span(f["start"], f["end"], "ETHNICITY") for f in row["focuses"]
            ]
            c = score.measure(row, model)
            self.assertEqual((c["changed_keep"], c["other_return"], c["returned"]), (1, 1, 1))
            self.assertEqual((c["wrong_type_return"], c["origin_generalized"]), (0, 0))
            seen[row["focuses"][0]["kind"]] += 1
        self.assertEqual(seen, {"KEEP": 8, "ETHNICITY": 8})

    def test_wrong_demographic_replacement_does_not_pass_by_hiding_the_term(self):
        example = next(row for row in self.rows if row["topic"] == "identity")
        model = Mock()
        (span,) = annotations(example)
        model.detect.return_value = [Span(span.start, span.end, "PERSON")]
        outcome = score.measure(example, model)
        self.assertEqual(outcome["returned"], 1)
        self.assertEqual(outcome["exposed"], 0)
        self.assertEqual(outcome["origin_generalized"], 0)
        self.assertEqual(outcome["wrong_type_return"], 1)
        self.assertEqual(outcome["other_return"], 0)
        counts = {
            "rows": 4,
            "marks": 4,
            "keep": 4,
            "returned": 3,
            "refused": 1,
            "refusal/size": 1,
            "raw_scored": 3,
            "raw_refused": 1,
            "raw_refusal/size": 1,
            "wrong_type_return": 1,
            "origin_generalized": 1,
            "other_return": 1,
        }
        score.validate(counts, example, False)
        for changed in (
            {"origin_generalized": 2},
            {"wrong_type_return": 3},
            {"exposed": 3},
            {"raw_reversed": 1},
        ):
            with self.assertRaises(ValueError):
                score.validate({**counts, **changed}, example, False)
        counts["refusal/residual"] = counts.pop("refusal/size")
        with self.assertRaisesRegex(ValueError, "detector"):
            score.validate(counts, example, False)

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
        self.assertEqual(counts["raw_reversed"], 1)
        self.assertEqual(counts["changed_keep"], 1)
        self.assertEqual(counts["exposed"], 1)
        model.detect.side_effect = Reject("size")
        counts = score.measure(r, model)
        self.assertEqual(counts["raw_refused"], 1)
        self.assertEqual(counts["raw_refusal/size"], 1)
        self.assertEqual(counts["refusal/size"], 1)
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

    def test_two_private_spans_have_supervision_separate_from_role_rows(self):
        import torch

        from anonymini.model import LABELS

        group = next(g for g in bindings.siblings(rows_for("train")) if g[0]["topic"] == "price")
        pair = next(study.pairs(group))
        batch = [*pair, {"role": "ID", "focus_word": 0}]
        logits = torch.zeros(
            len(batch), max(len(r["labels"]) for r in pair), len(LABELS), requires_grad=True
        )
        loss = study.context_loss(logits, batch)
        self.assertAlmostEqual(loss.item(), math.log(2), places=5)
        loss.backward()
        self.assertEqual(logits.grad[-1].count_nonzero().item(), 0)
        for i, r in enumerate(pair):
            for start, stop in r["binding_words"]:
                self.assertLess(logits.grad[i, start, r["labels"][start]].item(), 0)
                self.assertEqual(stop, start + 1)

    def test_focus_loss_protects_ordinary_and_private_values_equally_at_every_width(self):
        import torch

        from anonymini.model import LABELS

        rows = rows_for("train")
        for topic in ("age", "price", "pickup", "identity"):
            quartet = next(
                q
                for q in bindings.siblings(rows)
                if q[0]["topic"] == topic and q[0]["language"] == "en"
            )
            pair = next(study.pairs(quartet))
            batch = [*pair, {"role": "PERSON"}]
            n = max(len(r["labels"]) for r in pair)
            logits = torch.zeros(3, n + 3, len(LABELS), requires_grad=True)
            loss = study.focus_loss(logits, batch)
            self.assertAlmostEqual(loss.item(), math.log(len(LABELS)), places=5)
            loss.backward()
            self.assertEqual(logits.grad[-1].count_nonzero().item(), 0)
            for i, row in enumerate(pair):
                touched = set()
                for start, stop in row["binding_words"]:
                    touched.update(range(start, stop))
                    mass = 0
                    for j in range(start, stop):
                        v = logits.grad[i, j]
                        self.assertEqual((v > 0).sum().item(), len(LABELS) - 1)
                        self.assertLess(v[row["labels"][j]].item(), 0)
                        mass -= v[row["labels"][j]].item()
                    self.assertAlmostEqual(mass, (1 - 1 / len(LABELS)) / 4, places=6)
                self.assertEqual(
                    set(logits.grad[i].abs().sum(-1).nonzero().flatten().tolist()), touched
                )
            self.assertEqual(study.focus_loss(logits[-1:], batch[-1:]).item(), 0)
            with self.assertRaisesRegex(ValueError, "pair"):
                study.focus_loss(logits[1:], batch[1:])
            for key, value, reason in (
                ("binding_words", [[0, 1], [1, n + 1]], "word|labels|value"),
                ("pair", "other", "pair"),
                ("focuses", [], "focuses"),
                ("labels", [-1] * n, "labels"),
                ("text", "x" * 500, "value"),
            ):
                with self.assertRaisesRegex(ValueError, reason):
                    study.focus_loss(logits, [batch[0], dict(batch[1], **{key: value}), batch[2]])

    def test_focus_loss_checks_all_tag_boundaries_and_widths(self):
        import torch

        from anonymini.model import LABELS

        # Preserve an age as a count in the second sentence. A bad continuation
        # tag still has a nonzero class index and must be rejected.
        pair = next(
            p
            for p in study.pairs(rows_for("train"))
            if any(
                end - start > 1 and focus["kind"] == "AGE"
                for (start, end), focus in zip(p[0]["binding_words"], p[0]["focuses"], strict=True)
            )
        )
        a, b = pair
        i = next(j for j, f in enumerate(a["focuses"]) if f["kind"] == "AGE")
        start, end = a["binding_words"][i]
        n = max(len(row["labels"]) for row in pair)
        logits = torch.zeros(2, n, len(LABELS))
        for j, tag in (
            (start, "B-ID"),
            (start, "I-AGE"),
            (start + 1, "B-AGE"),
            (start + 1, "I-ID"),
        ):
            bad = list(a["labels"])
            bad[j] = LABELS.index(tag)
            with self.assertRaisesRegex(ValueError, "labels"):
                study.focus_loss(logits, [dict(a, labels=bad), b])
        words = list(b["binding_words"])
        words[i] = [words[i][0], words[i][1] - 1]
        with self.assertRaisesRegex(ValueError, "value"):
            study.focus_loss(logits, [a, dict(b, binding_words=words)])

    def test_single_pass_rate_pilot_peaks_at_five_percent_then_decays(self):
        import torch

        a, b = torch.nn.Parameter(torch.ones(1)), torch.nn.Parameter(torch.ones(1))
        optimizer = torch.optim.AdamW(
            [{"params": [a], "lr": study.PEAK_RATE}, {"params": [b], "lr": 4e-4}]
        )
        for steps in (False, 1, 2, 20, 21.0):
            with self.assertRaisesRegex(ValueError, "warmup"):
                study.rate_schedule(optimizer, steps)
        scheduler = study.rate_schedule(optimizer, 1440)
        rates = [scheduler.get_last_lr()]
        for _ in range(1440):
            optimizer.step()
            scheduler.step()
            rates.append(scheduler.get_last_lr())
        self.assertEqual(scheduler.last_epoch, 1440)
        for group, peak in enumerate((1.5e-4, 4e-4)):
            series = [r[group] for r in rates]
            self.assertAlmostEqual(series[0], peak / 72)
            self.assertEqual(series.index(max(series)), 71)
            self.assertEqual(series[71], peak)
            self.assertTrue(all(a < b for a, b in zip(series[:71], series[1:72], strict=True)))
            self.assertTrue(all(a > b for a, b in zip(series[71:-1], series[72:], strict=True)))
            self.assertEqual(series[-1], 0.0)
        optimizer.step()
        scheduler.step()
        self.assertEqual(scheduler.get_last_lr(), [0.0, 0.0])

    def test_controls_match_current_sources_before_allocating_weights(self):
        import argparse
        import json
        import tempfile
        from pathlib import Path

        from anonymini import model
        from evaluation import challengers
        from research import adaptation
        from research.resources import THREADS

        valid_limits = {
            "threads": dict.fromkeys(THREADS, "1"),
            "device": "cpu",
            "nice": 19,
            "monitor_swap": True,
            "reserve_override_gib": None,
        }

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(adaptation, "runtime_limits", return_value=valid_limits),
        ):
            root = Path(tmp)
            (root / "adapter.safetensors").write_bytes(b"fixture")
            selection = {
                "supplement": True,
                "epochs": 4,
                "epoch": 1,
                "seed": 1729,
                "train_sha256": "a" * 64,
                "validation_sha256": "b" * 64,
                "validation_review_sha256": "c" * 64,
            }
            for arm in ("roles_token", *study.ALL_ARMS):
                args = argparse.Namespace(
                    adapter=root, size="mbert", arm=arm, expected_sha256="a" * 64
                )
                paired = arm in study.ALL_ARMS
                design = {
                    "arm": arm,
                    "edition": roles.lineage(),
                    "objective": (study if paired else role_training).objective(arm),
                }
                if paired:
                    design["binding_edition"] = bindings.lineage()
                if arm in study.DISPUTE_ARMS:
                    args.suite = "disputes"
                    design["dispute_edition"] = disputes.lineage()
                with patch.object(model, "checksum", wraps=model.checksum) as checksum:
                    plan = adaptation.recipe(args, selection, design)
                files = {
                    call.args[0].name
                    for call in checksum.call_args_list
                    if hasattr(call.args[0], "name")
                }
                self.assertTrue({"roles.py", "role_training.py", "role_overlap.py"} <= files)
                additions = {
                    "binding_training.py",
                    "bindings.py",
                    "binding_overlap.py",
                    bindings.DATA.name,
                    bindings.LEDGER.name,
                }
                if arm in study.DISPUTE_ARMS:
                    additions.update(
                        (
                            "disputes.py",
                            "dispute_overlap.py",
                            disputes.LEDGER.name,
                            disputes.DATA.name,
                        )
                    )
                if paired:
                    self.assertTrue(additions <= files)
                else:
                    self.assertFalse(additions & files)

                def manifest(args, plan):
                    args.plan_sha256 = digest(plan)
                    data = {"experiment": {"adaptation": plan, "binding": args.plan_sha256}}
                    (root / "adapter.json").write_text(json.dumps(data))

                manifest(args, plan)
                self.assertEqual(challengers.preflight_binding_fit(args)["arm"], arm)
                args.output = root / "score"

                def must_stop(suite, reason, args=args):
                    args.suite = suite
                    with (
                        patch.object(challengers, "single_job"),
                        patch.object(challengers, "budget"),
                        patch("research.pack.offline"),
                        patch("evaluation.report.pin_replay"),
                        patch("research.infer.load_pinned") as load,
                        self.assertRaisesRegex(ValueError, reason),
                        challengers.participant(args),
                    ):
                        self.fail("incompatible continuation reached scoring")
                    load.assert_not_called()

                for single in ("all", "standard", "pairs", "retired"):
                    must_stop(single, "suite")
                for bad in (
                    dict(selection, epoch=5),
                    dict(selection, epoch=True),
                    dict(selection, seed=0),
                    dict(selection, extra=1),
                    {"supplement": True},
                ):
                    manifest(args, dict(plan, selection=bad))
                    must_stop("disputes", ".")
                manifest(args, dict(plan, extra=1))
                must_stop("disputes", "plan")
                manifest(args, plan)
                if paired:
                    must_stop("roles", "suite")
                for field in ("limits", "runtime", "hardware", "python"):
                    manifest(args, plan | {field: {"changed": True}})
                    must_stop("disputes", "environment")
                    if field in ("limits", "python"):
                        with self.assertRaises((ValueError, Reject)):
                            challengers.preflight_binding_fit(args, replay=True)
                    else:
                        self.assertEqual(
                            challengers.preflight_binding_fit(args, replay=True)["arm"], arm
                        )
                manifest(args, plan)
                args.suite = "disputes"
                if arm in study.DISPUTE_ARMS:
                    args.suite = "bindings"
                    with self.assertRaisesRegex(ValueError, "disputes suite"):
                        challengers.preflight_binding_fit(args)
                    args.suite = "disputes"
                self.assertAlmostEqual(
                    plan["adapter_lr"], 1.5e-4 if arm == "bindings_rate" else 6e-5
                )
                if arm == "bindings_rate":
                    manifest(args, dict(plan, adapter_lr=6e-5))
                    with self.assertRaisesRegex(ValueError, "unrecognized"):
                        challengers.preflight_binding_fit(args)
                for key in ("adapter_lr", "head_lr", "ordinary_weight", "max_grad_norm"):
                    for bad in (None, 2 * plan[key]):
                        manifest(args, plan | {key: bad})
                        with self.assertRaisesRegex(ValueError, "unrecognized"):
                            challengers.preflight_binding_fit(args)
                plan["implementation_sha256"] = "0" * 64
                manifest(args, plan)
                with self.assertRaisesRegex(ValueError, "retrain matched controls"):
                    challengers.preflight_binding_fit(args)
                if arm == "roles_token":
                    must_stop("roles", "retrain matched controls")

    def test_inputs_use_only_training_splits_and_bind_both_audits(self):
        from evaluation import binding_overlap, dispute_overlap, role_overlap
        from research.train import BATCH

        for arm in study.ALL_ARMS:
            natural = arm in study.DISPUTE_ARMS
            current = {"train": [10], "validation": [11]}
            older = {"train": [1], "validation": [2]}
            roleset = {"train": [3], "validation": [4]}
            added = {"train": [5], "validation": [6]}
            with (
                patch.object(edge, "reviewed_rows", return_value=[7]),
                patch.object(privacy, "reviewed", return_value=older),
                patch.object(roles, "reviewed", return_value=roleset),
                patch.object(bindings, "reviewed", return_value=added),
                patch.object(role_overlap, "complete", return_value="roles_splits"),
                patch.object(binding_overlap, "audit", return_value="binding_splits") as audit,
                patch.object(disputes, "reviewed", return_value=current),
                patch.object(dispute_overlap, "audit", return_value="dispute_splits") as third,
                patch.object(
                    study, "schedule", return_value=([], [], {"batch_size": BATCH})
                ) as schedule,
            ):
                _, _, validation, design = study.inputs([8], [9], arm, lambda: None)
            self.assertEqual(validation, [9])
            schedule.assert_called_once_with(
                [8], [3], [7], [1], [10] if natural else [5], natural=natural
            )
            if natural:
                third.assert_called_once_with(
                    current, {"train": [8, 7, 1], "validation": [9, 2]}, roleset, added
                )
                self.assertEqual(design["dispute_edition"], disputes.lineage())
                self.assertEqual(design["dispute_overlap"], "dispute_splits")
            else:
                third.assert_not_called()
            audit.assert_called_once_with(
                added, {"train": [8, 7, 1], "validation": [9, 2]}, roleset
            )
            self.assertEqual(design["binding_edition"], bindings.lineage())
            self.assertEqual(design["binding_overlap"], "binding_splits")
            self.assertEqual(design["overlap"], "roles_splits")
            self.assertEqual(design["objective"], study.objective(arm))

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
        current = [r for ex in disputes.proposals() for r, _ in ex if r["split"] == "train"]
        natural, w, plan = study.schedule(*previous, current, natural=True)
        self.assertEqual(plan["replay_sha256"], design["replay_sha256"])
        self.assertEqual(plan["control_sha256"], design["control_sha256"])
        self.assertEqual((plan["disputes"], plan["dispute_pairs"]), (2304, 1152))
        self.assertNotIn("bindings", plan)
        ids = {r["id"] for r in current}
        self.assertEqual(set(w) - set(weights), ids)
        for a, b in zip(after, natural, strict=True):
            changed = []
            for x, y in zip(a, b, strict=True):
                if y["id"] in ids:
                    self.assertIn(x["id"], seen)
                    self.assertEqual(x["language"], y["language"])
                    changed.append(y["pair"])
                else:
                    self.assertEqual(x, y)
            if changed:
                self.assertEqual(len(changed), 2)
                self.assertEqual(changed[0], changed[1])
        with self.assertRaises(ValueError):
            study.schedule(*previous, [*added[1:], dict(added[0], split="validation")])
