import json
import tempfile
import unittest
from pathlib import Path

from anonymini.audit import probe_hits, residual
from anonymini.hai import typed_candidate
from anonymini.schema import KINDS, LANGUAGES, Reject
from evaluation.score import blind_prompt, fixtures, score
from research.corpus import annotations, digest, paragraphs, serialized
from research.review import render, reviewed, ticket


class CorpusTests(unittest.TestCase):
    def test_repeatable_disjoint_inputs_and_value_pools(self):
        train, validation = list(paragraphs("train")), list(paragraphs("validation"))
        self.assertEqual(len(train), 4458)
        self.assertEqual(len(validation), 135)
        for name, rows in (("train", train), ("validation", validation)):
            self.assertEqual(digest(rows), digest(list(paragraphs(name))))
            self.assertEqual(len({r["id"] for r in rows}), len(rows))
            self.assertEqual({r["language"] for r in rows}, set(LANGUAGES))
            self.assertEqual({s.kind for r in rows for s in annotations(r)}, set(KINDS))
            self.assertTrue(any(not r["spans"] for r in rows))
        for key in ("id", "family", "text"):
            self.assertTrue({x[key] for x in train}.isdisjoint(x[key] for x in validation))

        def values(rows):
            return {s.source(r["text"]).casefold() for r in rows for s in annotations(r)}

        self.assertFalse(values(train) & values(validation))
        tests = {text for case, _ in fixtures() for text in case["turns"]}
        self.assertTrue(tests.isdisjoint(r["text"] for r in train + validation))

    def test_all_targets_render_and_remove_the_marked_values(self):
        for split in ("train", "validation"):
            for r in paragraphs(split):
                result = render(r)
                clues = [s.source(r["text"]) for s in annotations(r)]
                self.assertEqual(probe_hits([result], clues), 0, r["id"])
                self.assertFalse(residual([result]), r["id"])
                if not r["spans"]:
                    self.assertEqual(r["text"], result)
                for s in annotations(r):
                    if s.kind not in {"AGE", "PLACE"}:
                        self.assertNotIn(s.source(r["text"]), result)
        self.assertTrue(any(ticket(r)["disagreement"] for r in paragraphs("train")))

    def test_content_bound_review(self):
        first = next(paragraphs("train"))
        queue = ticket(first)
        valid = {
            "id": queue["id"],
            "binding": queue["binding"],
            "reviewer": "human",
            "decision": "approve",
            "spans": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "decisions.jsonl"
            path.write_text(serialized(valid))
            self.assertEqual(reviewed("train", path)[0], first)
            with self.assertRaisesRegex(Reject, "missing"):
                reviewed("train", path, require_all=True)
            path.write_text(serialized(dict(valid, decision="exclude")))
            self.assertNotIn(first, reviewed("train", path))
            path.write_text(serialized(dict(valid, decision="correct", spans=first["spans"])))
            self.assertEqual(reviewed("train", path)[0], first)
            for span, reason in (
                ({"start": 0, "end": len(first["text"]), "kind": "CONTACT"}, "review_meaning"),
                (
                    {"start": 0, "end": first["text"].index("did") + 1, "kind": "JOB"},
                    "review_alignment",
                ),
            ):
                path.write_text(serialized(dict(valid, decision="correct", spans=[span])))
                with self.assertRaisesRegex(Reject, reason):
                    reviewed("train", path)
            for invalid in (
                dict(valid, id="other"),
                dict(valid, binding="outdated"),
                dict(valid, decision="correct"),
                dict(valid, text="injected"),
                dict(valid, decision="correct", spans=[{"start": 0, "end": 99999, "kind": "ID"}]),
                dict(valid, decision="pending"),
            ):
                path.write_text(serialized(invalid))
                with self.assertRaises(Reject):
                    reviewed("train", path)
            path.write_text(serialized(valid) + "\n" + serialized(valid))
            with self.assertRaisesRegex(Reject, "schema"):
                reviewed("train", path)

    def test_blind_prompt_cannot_include_keys(self):
        raw = blind_prompt().splitlines()[1:]
        checked = 0
        for (case, _answer), line in zip(fixtures(), raw, strict=True):
            self.assertEqual(json.loads(line), [case["id"], case["language"], case["turns"]])
            for phrase in case["probes"]:
                self.assertIn(phrase.casefold(), " ".join(case["turns"]).casefold())
            if case["expect"] != "reject":
                self.assertEqual(score(case, case["turns"])["anchor_error"], 0)
            else:
                self.assertEqual(score(case, case["turns"])["unsafe_return"], 1)
            checked += 1
        self.assertEqual(checked, 54)

    def test_ordered_words_outside_labels_are_required_for_meaning(self):
        case = {
            "id": 110,
            "expect": "rewrite",
            "probes": ["Mira Rye"],
            "turns": ["Mira Rye was not paid."],
            "anchors": [["not", "paid"]],
        }
        for text in ("We noticed unpaid bills.", "[DETAIL: not paid]", "Paid or not?"):
            with self.subTest(text=text):
                self.assertEqual(score(case, [text])["anchor_error"], 1)
        self.assertEqual(score(case, ["[PERSON_1] was not paid."])["anchor_error"], 0)

    def test_refusal_and_overredaction_do_not_score_as_success(self):
        case = {
            "id": 99,
            "expect": "same",
            "probes": [],
            "turns": ["I do not agree."],
            "anchors": [["not agree"]],
        }
        self.assertEqual(score(case, None)["passed_probes_and_anchors"], 0)
        self.assertEqual(score(case, ["I agree."])["anchor_error"], 1)
        self.assertEqual(score(case, ["I do not agree [ORG_1]."])["overredacted"], 1)
        self.assertEqual(score(case, ["I do not agree."])["passed_probes_and_anchors"], 1)


class PreparationContractTests(unittest.TestCase):
    source = b'{"turns":[{"speaker":"A","text":"I propose a payment."},{"speaker":"B","text":"I refuse."}]}'
    first = {"speaker": "A", "act": "proposal", "subject": "payment"}
    last = {"speaker": "B", "act": "refusal", "subject": "payment"}

    def test_closed_shape(self):
        body = {"turns": [self.first, self.last]}
        self.assertEqual(
            typed_candidate(self.source, json.dumps(body).encode(), view="shared", language="en"),
            body,
        )
        for turns in (
            [self.first],
            [self.last, self.first],
            [dict(self.first, text="private"), self.last],
            [dict(self.first, amount="under_100"), dict(self.last, age="30-49")],
            [dict(self.first, timing=None), self.last],
            [dict(self.first, act="yes"), self.last],
            [dict(self.first, region="Stockholm"), self.last],
        ):
            self.assertTrue(
                typed_candidate(
                    self.source, json.dumps({"turns": turns}).encode(), view="shared", language="en"
                )["reject"]
            )

    def test_private_and_language_fail_closed(self):
        candidate = json.dumps({"turns": [self.first, self.last]}).encode()
        for scope, lang in (("private", "en"), ("shared", "sv"), ("shared", "unknown")):
            self.assertEqual(
                typed_candidate(self.source, candidate, view=scope, language=lang), {"reject": True}
            )
        for invalid in (
            b'{"turns":[],"turns":[]}',
            b'{"status":"review"}',
            b'{"reject":true}',
            b"",
        ):
            self.assertEqual(
                typed_candidate(self.source, invalid, view="shared", language="en"),
                {"reject": True},
            )


class RenderedEvidenceTests(unittest.TestCase):
    def test_returned_text_and_exact_span_counts_are_separate(self):
        from evaluation.validation import transformations

        rows = list(paragraphs("validation"))
        data = transformations(rows)
        self.assertEqual(data["seed_spans"]["tp"] + data["seed_spans"]["fn"], 189)
        totals = data["rules"]["all"]
        self.assertEqual(totals["total"], len(rows))
        self.assertEqual(totals["unchanged"], 30)
        self.assertEqual(totals["probe_cases"], 105)
        self.assertGreater(totals["exposed_cases"], 0)
        self.assertEqual(
            totals["exact_target"], sum(data["rules"][lang]["exact_target"] for lang in LANGUAGES)
        )
        self.assertLessEqual(totals["exact_target"], totals["returned_eligible"])

    def test_source_outside_a_span_is_checked_in_order(self):
        from evaluation.validation import assessment

        record = assessment(next(paragraphs("train")))
        self.assertEqual(
            score(record, ["[PERSON_1] accepted my offer of [MONEY_1]."])["anchor_error"], 1
        )
        self.assertEqual(
            score(record, ["[PERSON_1] did not accept my offer of [MONEY_1]."])["anchor_error"], 0
        )
        self.assertTrue(all(record["probes"]))

    def test_overlap_distinguishes_exact_reuse_from_shared_clues(self):
        from evaluation.validation import overlap

        source = {
            "text": "Canary had a loose tile under the mat.",
            "spans": [{"kind": "PERSON", "start": 0, "end": 6}],
        }
        cases = [
            {
                "turns": [
                    source["text"],
                    "Canary, had a loose tile under the mat?",
                    "We found a loose tile under the mat.",
                    "Canary had a loose",
                    "tile under the mat.",
                ],
                "probes": ["canary", "absent"],
            }
        ]
        result = overlap([source], [], {"check": cases})["check"]
        self.assertEqual(result["turns"], 5)
        self.assertEqual(result["duplicate_text"], 1)
        self.assertEqual(result["duplicate_word_sequence"], 2)
        self.assertEqual(result["shared_six_words"], 3)
        self.assertEqual(result["probes_matching_training_values"], 1)
        self.assertNotIn("canary", str(result).casefold())

    def test_report_detects_corrupted_evaluation_fixtures(self):
        from unittest.mock import patch

        from evaluation import score as scorer

        with patch.dict(scorer.PINS, {"blind.jsonl": "0" * 64}):
            with self.assertRaisesRegex(ValueError, "unrecognized"):
                list(scorer.fixtures("blind"))

    def test_frontier_review_format_contains_one_fictional_record_per_task(self):
        from research.review import queue

        cases = list(queue("train", disagreements=True, prompts=True, limit=3))
        self.assertEqual(len(cases), 3)
        for case in cases:
            self.assertEqual(case["kinds"], KINDS)
            self.assertEqual(set(case), {"instruction", "kinds", "record"})
            row = case["record"]
            self.assertTrue(row["disagreement"])
            self.assertIn("binding", row)
            self.assertIn("target", row)
            self.assertNotIn("decision", row)
        with self.assertRaises(ValueError):
            list(queue("validation", limit=0))
