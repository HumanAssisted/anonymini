"""Counterfactual data has to be balanced before we score or train any detector."""

import copy
import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from anonymini.schema import LANGUAGES, Reject
from evaluation import binding_overlap
from research import bindings as b
from research import edge, privacy, roles
from research.corpus import paragraphs, serialized
from research.supplement import proposals as supplement


class BindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.split, cls.approved = b.reviewed_by_frame()
        cls.groups = list(b.siblings(cls.split["validation"]))

    def test_checks_and_coverage(self):
        self.assertEqual(len(self.approved), 2880)
        self.assertEqual(len({r["binding"] for r in self.approved.values()}), 432)
        for split, count in (("train", 2304), ("validation", 576)):
            rows = self.split[split]
            self.assertEqual(len(rows), count)
            self.assertEqual(len({r["family"] for r in rows}), 96 if split == "train" else 48)
            self.assertEqual(len(list(b.siblings(rows))), count // 4)
            self.assertEqual(len({r["pair"] for r in rows}), count // 2)
            self.assertEqual(
                Counter(r["language"] for r in rows), dict.fromkeys(LANGUAGES, count // 3)
            )
            self.assertEqual(sum(r["scope"] == "detector_only" for r in rows), count // 6)
            for r in rows:
                self.assertEqual(r["scope"] == "detector_only", r["topic"] == "identity")
                self.assertEqual(self.approved[r["id"]]["decision"], "approve")
                for f in r["focuses"]:
                    key = {"PERSON": 1, "ID": 1, "AGE": 2, "MONEY": 2, "ETHNICITY": 2, "KEEP": 0}[
                        f["kind"]
                    ]
                    self.assertEqual(f["reason"], privacy.REASONS[key])
        self.assertEqual(
            Counter(r["order"] for r in self.split["train"]), {"same": 1152, "reverse": 1152}
        )

    def test_same_words_including_punctuation_and_length(self):
        for group in self.groups:
            row = group[0]
            self.assertEqual(len(group), 4)
            signatures = set()
            for r in group:
                self.assertEqual(
                    Counter(b.WORDS.findall(r["text"])), Counter(b.WORDS.findall(row["text"]))
                )
                self.assertEqual(len(r["text"]), len(row["text"]))
                signatures.add(tuple((b.value(r, f), f["kind"]) for f in r["focuses"]))
            self.assertEqual(len(signatures), 4)

    def test_examples_bind_both_directions_without_demographic_inference(self):
        def find(topic, text):
            return next(
                g
                for g in self.groups
                if g[0]["topic"] == topic and g[0]["language"] == "en" and text in g[0]["text"]
            )

        a, z, _, _ = find("identity", "lower field")
        self.assertIn("audio language", a["text"])
        self.assertEqual(a["order"], "reverse")
        self.assertEqual(a["focuses"][0]["expected"], "[ETHNICITY_1]")
        self.assertEqual(z["focuses"][0]["kind"], "KEEP")
        self.assertEqual(b.value(a, a["focuses"][0]), z["focuses"][0]["expected"])
        money, ref, _, _ = find("price", "second gives")
        self.assertIn("second gives the transfer number", money["text"])
        self.assertIn("second gives the amount sent", ref["text"])
        self.assertEqual([f["expected"] for f in money["focuses"]], ["[MONEY_HUNDREDS]", "[ID_1]"])
        self.assertEqual([f["expected"] for f in ref["focuses"]], ["[ID_1]", "[MONEY_THOUSANDS]"])
        self.assertEqual(b.label("es", "AGE", "setenta y tres"), "[AGE_70+]")

    def test_bad_frames_values_and_ledger_are_rejected(self):
        for frame in (
            "@ %",
            "@ {x|y} % {x|y}",
            "@ {x|y} @ {y|x}",
            "% {x|y} @ {y|x}",
            "@ {x|x} % {x|x}",
        ):
            with self.assertRaises(Reject):
                b.variants(frame)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            data = b.DATA.read_text().splitlines()

            def reject(edit):
                row = json.loads(data[0])
                edit(row)
                path.write_text("\n".join([serialized(row), *data[1:]]) + "\n")
                with self.assertRaises(Reject):
                    b.inventory(path)

            reject(lambda g: g.update(pairs=[1] * 6))
            reject(lambda g: g.update(reverse=[True] + g["reverse"][1:]))
            reject(lambda g: g.update(topic=[]))
            reject(lambda g: g["pairs"].pop())
            reject(lambda g: g["pairs"][0].__setitem__(0, g["pairs"][0][1]))
            reject(lambda g: g["frames"].__setitem__(0, "@ and %"))
            path.write_bytes(b.LEDGER.read_bytes() + b"\n")
            with self.assertRaisesRegex(Reject, "review_digest"):
                b.reviewed(path)
            first = b.LEDGER.read_text().splitlines()
            first[0] = serialized(dict(json.loads(first[0]), binding="f" * 64))
            path.write_text("\n".join(first) + "\n")
            with (
                patch.object(b, "LEDGER_SHA256", hashlib.sha256(path.read_bytes()).hexdigest()),
                self.assertRaisesRegex(Reject, "binding_review"),
            ):
                b.reviewed(path)

    def test_corrupt_group_or_second_focus_never_passes(self):
        group = copy.deepcopy(self.groups[0])
        with self.assertRaises(Reject):
            b.check_quartet(group[:3])
        with self.assertRaises(Reject):
            b.check_quartet(group[:3] + group[:1])
        group[0]["focuses"][1]["expected"] = "[ID_1]"
        with self.assertRaisesRegex(Reject, "binding_focus"):
            b.check_quartet(group)
        r = self.groups[0][0]
        value = b.value(r, r["focuses"][1])
        with self.assertRaisesRegex(ValueError, "role focus"):
            binding_overlap.separation([r], [value.upper()])
        with self.assertRaises(ValueError):
            binding_overlap.separation([r], [""])
        with self.assertRaises(ValueError):
            binding_overlap.separation([r], [])

    def test_prior_membership_and_input_exclusions(self):
        earlier = {s: list(paragraphs(s)) for s in b.COUNTS}
        earlier["train"].extend(r for r, _ in supplement())
        earlier["train"].extend(
            r
            for line in edge.DATA.read_bytes().splitlines()
            for r, _ in edge.pair(json.loads(line))
        )
        for row, _ in privacy.proposals():
            earlier[row["split"]].append(row)
        prior = {s: [] for s in b.COUNTS}
        for items in roles.proposals():
            for row, _ in items:
                prior[row["split"]].append(row)
        report = binding_overlap.audit(self.split, earlier, prior)
        self.assertEqual(report["shared_training"]["shared"], 40)
        self.assertEqual(report["shared_training"]["four"], 51)
        self.assertEqual(report["reserved_turns"], 255)
        for name in b.COUNTS:
            for index in (0, 1):
                self.assertEqual(
                    report["public"][f"{name}_{index}"]["four_word_fragments_shared"], 0
                )
        for source in (self.split, prior, earlier):
            rows = source["validation"]
            source["validation"] = rows[:-1] + rows[:1]
            try:
                with self.assertRaisesRegex(ValueError, "changed binding split"):
                    binding_overlap.audit(self.split, earlier, prior)
            finally:
                source["validation"] = rows
