"""Annotation integrity and paired scoring on short and long fictional passages."""

import json
import unittest
from collections import Counter
from unittest.mock import patch

from evaluation import narratives as suite
from evaluation.contextual import counts


class NarrativeTests(unittest.TestCase):
    def test_gold_and_negative_densities(self):
        counts_by_key = Counter()
        targets = 0
        for group, short, long in suite.cases():
            counts_by_key[short[0].language, group] += 1
            for source, target, case in (short, long):
                score = counts(target, target, case, False)
                self.assertEqual(score["exact"], 1)
                self.assertEqual(score["lost_wording"] + score["exposed"], 0)
                self.assertEqual(source.turns[0].text == target[0], group == "clean")
            self.assertIn(short[0].turns[0].text, long[0].turns[0].text)
            self.assertEqual(short[2]["probes"], long[2]["probes"])
            for request, _, case in (short, long):
                self.assertEqual(
                    [request.turns[0].text[a:b] for a, b in case["marks"][0]], case["probes"]
                )
            targets += len(short[2]["probes"])
        self.assertEqual(len(counts_by_key), 9)
        self.assertEqual(set(counts_by_key.values()), {8})
        self.assertEqual(targets, 111)

    def test_changed_reference_and_bad_offsets_fail(self):
        row = json.loads(suite.PATH.read_text().splitlines()[8])
        with self.assertRaisesRegex(ValueError, "misaligned"):
            suite.variant(row | {"target": "A paraphrase."}, True)
        for triple in (
            (0, 100000, "[PERSON_1]"),
            (0, 1, "[DETAIL_1]"),
            (0, 1, "[MONEY_1]"),
            (1, 1, "[PERSON_1]"),
        ):
            with self.assertRaisesRegex(ValueError, "bad mark"):
                suite.variant(row | {"mentions": [triple]}, False)
        with (
            patch.object(suite, "PIN", "changed"),
            self.assertRaisesRegex(ValueError, "unrecognized"),
        ):
            list(suite.cases())

    def test_paired_failures_retain_refusals_exposure_and_wording(self):
        group, short, long = next(x for x in suite.cases() if x[0] == "sparse")
        responses = [
            {"greedy": (short[1], None), "contextual": (short[1], None)},
            {"greedy": (long[2]["turns"], None), "contextual": (None, "conflict")},
        ]
        with (
            patch.object(suite, "cases", return_value=[(group, short, long)]),
            patch.object(suite, "outputs", side_effect=responses) as call,
        ):
            data = suite.compare(model=object())
        self.assertEqual(call.call_count, 2)
        for method in ("greedy", "contextual"):
            self.assertEqual(data[method]["all"]["changes"]["dropped_exact"], 1)
        self.assertEqual(data["greedy"]["sparse"]["changes"]["new_exposed"], 1)
        self.assertEqual(data["greedy"]["sparse"]["long"]["probed_returns"], 1)
        self.assertEqual(data["contextual"]["all"]["long"]["refusal_conflict"], 1)
        self.assertEqual(data["contextual"]["all"]["long"]["probed_returns"], 0)
        self.assertNotIn(long[0].turns[0].text, json.dumps(data))

    def test_rules_replay_counts_both_lengths(self):
        result = suite.compare()["rules"]
        for length in ("short", "long"):
            self.assertEqual(result["all"][length]["cases"], 72)
            self.assertEqual(result["all"][length]["marked"], 48)
            values = result["all"][length]
            self.assertEqual(values["probed_returns"], values["marked_returns"])
            self.assertEqual(
                values["returned_marks"],
                values["covered_marks"] + values["partial_marks"] + values["untouched_marks"],
            )
            self.assertEqual(result["clean"][length]["clean"], 24)
            self.assertEqual(
                result["all"][length]["abstained"] + result["all"][length]["returned_eligible"], 72
            )
