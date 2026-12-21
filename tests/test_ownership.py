"""Synthetic ownership contrasts test the effect of switching speakers."""

import json
import unittest
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from anonymini.schema import Reject, Span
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

    def test_overwriting_a_possessive_cannot_receive_link_credit(self):
        other = next(x for x in ownership.cases() if x[1] == "other")[2][0]
        _, groups = proposals(other)
        labels = [[], [], [], []]
        for i, _, _, tag in other.mentions:
            labels[i].append(tag)
        intro = other.source.turns[3].text.index("your")
        groups[3].insert(0, Span(intro, intro + 4, "PERSON"))
        labels[3].insert(0, "[PERSON_1]")
        output = [{"text": s} for s in other.target]
        output[-1]["text"] = output[-1]["text"].replace("your", "[PERSON_1]")
        with patch(
            "evaluation.attribution._trace_draft", return_value=({"turns": output}, groups, labels)
        ):
            stats = measure(other, None, follow_turn=3)
        self.assertEqual(stats["follow_labels_right"], 1)
        self.assertEqual(stats["link_labels_right"], 1)
        self.assertEqual(stats["follow_link_right"], 0)
        self.assertEqual(stats["link_cases_right"], 0)
        self.assertEqual(stats["claim_overwritten"], 1)
        self.assertEqual(stats["claim"], 2)

    def test_final_relation_requires_one_owner_and_two_distinct_anchors(self):
        probe = next(ownership.cases())[2][0]
        a, b, f = probe.mentions
        for invalid in (
            [a, b, f, f],
            [a, b, (*f[:3], "[SUITCASE_3]")],
            [a, (*b[:3], a[3]), f],
            [a, (0, *b[1:]), f],
        ):
            with self.assertRaises(ValueError):
                measure(replace(probe, mentions=invalid), None, follow_turn=3)
        with self.assertRaisesRegex(ValueError, "final"):
            measure(probe, None, follow_turn=1)

    def test_unmarked_turns_count_before_the_linker_and_directions_are_not_doubled(self):
        case = next(x for x in ownership.cases() if x[1] == "unclear")
        probe = case[2][0]
        groups, _ = proposals(probe)
        texts = [t.text for t in probe.source.turns]
        for i in [2, 3]:
            groups[i].append(Span(0, len(texts[i].split()[0]), "PERSON"))
        with (
            patch.object(ownership, "cases", return_value=[case]),
            patch.object(ownership, "observed_strategies", return_value={"greedy": groups}),
        ):
            stats = ownership.compare(object())["all"]["learned"]
        self.assertEqual(stats["raw_fp"], 2)
        self.assertEqual(stats["raw_extra_spans"], 2)
        self.assertEqual(stats["raw_clean_turns_changed"], 2)
        self.assertEqual((stats["raw_turn_2_fp"], stats["raw_turn_3_fp"]), (1, 1))
        self.assertEqual(stats["raw_pairs_scored"], 1)
        self.assertEqual(stats["anchor_only_link_cases"], 2)
        self.assertEqual(stats["link_cases"], 0)
        self.assertEqual(stats["follow_cases"], 0)
        self.assertEqual(
            ownership.raw_turns(groups, [Reject("size")] * 4, texts), {"raw_pairs_unscored": 1}
        )

    def test_an_unrelated_edit_is_not_a_detected_reference(self):
        texts = ["A.", "B.", "C.", "My suitcase needs a repair."]
        truth = [[], [], [], [Span(3, 11, "DETAIL")]]
        for mark, matched in [(Span(0, 2, "PERSON"), 0), (Span(3, 9, "ORG"), 1)]:
            stats = ownership.raw_turns(truth, [[], [], [], [mark]], texts)
            self.assertEqual(stats["raw_follow_tagged"], matched)
            self.assertEqual(stats["raw_follow_aligned"], 0)
            self.assertEqual(stats["raw_follow_extra_spans"], 1 - matched)

    def test_only_anchors_are_required_before_the_linker(self):
        case = next(x for x in ownership.cases() if x[1] == "own")
        anchors, full = proposals(case[2][0])
        for groups, expected in [(anchors, 0), (full, 1)]:
            with (
                patch.object(ownership, "cases", return_value=[case]),
                patch.object(ownership, "observed_strategies", return_value={"greedy": groups}),
            ):
                stats = ownership.compare(object())["all"]["learned"]
            self.assertEqual((stats["raw_tp"], stats["raw_fn"], stats["raw_fp"]), (2, 0, 0))
            self.assertEqual((stats["raw_turn_0_tp"], stats["raw_turn_1_tp"]), (1, 1))
            self.assertEqual(stats["raw_clean_turns"], 1)
            self.assertEqual(stats["raw_follow_turns"], 1)
            self.assertEqual(stats["raw_follow_tagged"], expected)
            self.assertEqual(stats["raw_follow_aligned"], expected)
            self.assertNotIn("raw_turn_3_exact", stats)

    def test_claim_entries_never_count_punctuation_or_duplicate_turns(self):
        for _, _, pair in ownership.cases():
            for probe in pair:
                for i, a, b, _ in probe.preserve:
                    self.assertTrue(any(c.isalnum() for c in probe.source.turns[i].text[a:b]))
        stats = ownership.compare()["all"]["first"]
        self.assertEqual(stats["claim"], 72 + 60)
        self.assertEqual(stats["context"], 144)
        self.assertEqual(stats["link_cases"], 60)
        self.assertEqual(stats["anchor_only_link_cases"], 12)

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
