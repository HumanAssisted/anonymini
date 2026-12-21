"""Synthetic ownership contrasts test the effect of switching speakers."""

import json
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evaluation import ownership
from evaluation.attribution import measure, proposals
from evaluation.objects import Replay


class OwnershipTests(unittest.TestCase):
    def test_final_speaker_is_the_only_intervention(self):
        labels = Counter()
        for language, role, (a, b) in ownership.cases():
            self.assertEqual(a.source.turns[:-1], b.source.turns[:-1])
            self.assertEqual(a.source.turns[-1].text, b.source.turns[-1].text)
            self.assertEqual([p.source.turns[-1].speaker for p in (a, b)], ["A", "B"])
            self.assertEqual(a.target[:-1], b.target[:-1])
            self.assertEqual(a.target[-1] != b.target[-1], role in {"own", "other"})
            labels[language, role] += 1
            for probe in (a, b):
                self.assertEqual(probe.source.turns[2].text, probe.target[2])
                if role == "unclear":
                    self.assertEqual(len(probe.mentions), 2)
                    self.assertEqual(probe.target[-1], probe.source.turns[-1].text)
                    continue
                self.assertEqual(len(probe.mentions), 3)
                tag = probe.mentions[-1][-1]
                owner = next(
                    t.speaker
                    for t, target in zip(probe.source.turns, probe.target, strict=True)
                    if tag in target
                )
                if role in {"own", "other"}:
                    self.assertEqual(owner == probe.source.turns[-1].speaker, role == "own")
                    possessive = {"own": r"my|min|mitt|mi", "other": r"your|din|ditt|tu"}[role]
                    self.assertRegex(probe.target[-1], rf"(?i)\b(?:{possessive}) \[")
                else:
                    self.assertIn(tag, probe.target[int(role == "second")])
        self.assertEqual(sum(labels.values()), 36)
        self.assertEqual(len(labels), 15)

    def test_coarse_anchors_carry_no_owner_labels(self):
        _, _, pair = next(ownership.cases())
        for probe in pair:
            groups, _ = proposals(probe)
            self.assertEqual([len(group) for group in groups], [1, 1, 0, 0])
            self.assertEqual({s.kind for group in groups for s in group}, {"DETAIL"})
            detector = Replay({"turns": [t.text for t in probe.source.turns]}, groups)
            actual = measure(probe, detector)
            self.assertEqual((actual["same_right"], actual["distinct_right"]), (1, 2))
            self.assertEqual(actual["exact"], 1)

    def test_pair_requires_both_directions(self):
        case = next(ownership.cases())
        yes = Counter(cases=1, exact=1, link_cases_right=1)
        no = Counter(cases=1, refused=1)
        with (
            patch.object(ownership, "cases", return_value=[case]),
            patch.object(ownership, "measure", side_effect=[yes, no, yes, yes]),
        ):
            metrics = ownership.compare()["all"]
        self.assertEqual(metrics["rules"]["pairs"], 1)
        self.assertEqual(metrics["rules"]["both_exact"], 0)
        self.assertEqual(metrics["rules"]["both_link_cases_right"], 0)
        self.assertEqual(metrics["first"]["both_exact"], 1)

    def test_follow_ignores_ambiguous_turns_and_needs_the_right_owner(self):
        examples = list(ownership.cases())
        resolved = examples[0]
        unclear = next(x for x in examples if x[1] == "unclear")
        first = resolved[2][0]
        self.assertTrue(any(turn == 3 and tag == "claim" for turn, _, _, tag in first.preserve))
        groups, _ = proposals(first)
        with patch.object(ownership, "cases", return_value=[resolved, unclear]):
            metrics = ownership.compare()
        counts = metrics["all"]["first"]
        self.assertEqual(counts["cases"], 4)
        self.assertEqual(counts["follow_cases"], 2)
        self.assertEqual(counts["both_follow_right"], 1)
        self.assertEqual(counts["ambiguous_kept"], 2)
        self.assertEqual(metrics["en/own"]["first"]["pairs"], 1)
        with (
            patch.object(ownership, "cases", return_value=[resolved]),
            patch.object(
                ownership,
                "observed_strategies",
                return_value={"greedy": groups, "contextual": groups},
            ) as predict,
        ):
            learned = ownership.compare(object())["all"]
        predict.assert_called_once()
        for key in ["learned", "contextual"]:
            self.assertEqual(learned[key]["follow_link_right"], 2)
            self.assertEqual(learned[key]["anchors"], 2)
            self.assertEqual(learned[key]["raw_complete"], 2)

    def test_corrupt_roles_probes_and_unpinned_inputs(self):
        row = json.loads(ownership.PATH.read_text().splitlines()[0])
        for change in (
            {"role": "unclear"},
            {"role": []},
            {"follow": True},
            {"probes": [False, {}]},
            {"probes": None},
            {"context": [["A", 0]]},
            {"probes": ["lost", "lost"]},
            {"follow": "missing"},
            {"role": "unknown"},
            {"kind": "DETAIL"},
            {"prediction": "x"},
        ):
            with self.assertRaises(ValueError):
                list(ownership.paired(row | change))
        bad = deepcopy(row)
        bad["context"][1][0] = bad["context"][0][0]
        with self.assertRaises(ValueError):
            list(ownership.paired(bad))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "data"
            path.write_bytes(b"{}")
            with (
                patch.object(ownership, "PATH", path),
                self.assertRaisesRegex(ValueError, "unexpected ownership"),
            ):
                list(ownership.cases())
