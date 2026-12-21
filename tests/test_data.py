import json
import re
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
        self.assertEqual(len(train), 6426)
        self.assertEqual(len(validation), 207)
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

    def test_turn_openers_have_both_readings_in_both_positions(self):
        from research.readings import READINGS

        training = {}
        for row in paragraphs("train"):
            training.setdefault(row["family"], []).append(row)
        for lang, block in READINGS.items():
            first_words = set()
            for pair in block.strip().splitlines():
                group = training[digest([lang, pair])[:16]]
                self.assertEqual(len(group), 4)
                word = group[0]["text"].split()[0]
                first_words.add(word)
                self.assertEqual([len(r["spans"]) for r in group], [0, 0, 1, 1])
                for row in group[2:]:
                    (mark,) = annotations(row)
                    self.assertEqual((mark.kind, mark.source(row["text"])), ("PERSON", word))
                    self.assertEqual(render(row), row["text"].replace(word, "[PERSON_1]"))
                self.assertEqual(group[2]["spans"][0]["start"], 0)
                self.assertGreater(group[3]["spans"][0]["start"], 0)
                self.assertTrue(group[1]["text"].endswith(group[0]["text"]))
                self.assertTrue(group[3]["text"].endswith(group[2]["text"]))
            self.assertEqual(len(first_words), 40)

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
                    value = s.source(r["text"])
                    if s.kind == "PERSON" and r["text"].count(value) > 1:
                        # 'Sol' can also start 'Solo'. Every standalone name
                        # disappears, including case changes. Ordinary words remain.
                        self.assertNotRegex(
                            result.casefold(), rf"(?<!\w){re.escape(value.casefold())}(?!\w)"
                        )
                    elif s.kind not in {"AGE", "PLACE"}:
                        self.assertNotIn(value, result)
        self.assertTrue(any(ticket(r)["disagreement"] for r in paragraphs("train")))

    def test_every_reviewed_annotation_can_survive_the_rule_merger(self):
        from anonymini.pipeline import draft
        from anonymini.schema import parse

        class Gold:
            def __init__(self, row):
                self.row = row

            def detect(self, text):
                if text != self.row["text"]:
                    raise AssertionError("source changed")
                return annotations(self.row)

        for split in ("train", "validation"):
            for row in paragraphs(split):
                view = parse(
                    {
                        "language": row["language"],
                        "view": "private",
                        "turns": [{"speaker": "A", "text": row["text"]}],
                    }
                )
                actual = draft(view, Gold(row))
                self.assertEqual(actual["turns"][0]["text"], render(row), row["id"])

    def test_each_language_has_short_and_unusual_context_without_a_fixed_case_rule(self):
        rows = list(paragraphs("train"))
        for language in LANGUAGES:
            subset = [r for r in rows if r["language"] == language]
            short = {
                (s.kind, s.source(r["text"]))
                for r in subset
                for s in annotations(r)
                if " " not in s.source(r["text"])
            }
            for kind in ("JOB", "EVENT", "DETAIL", "ORG"):
                self.assertGreaterEqual(len({text for k, text in short if k == kind}), 6)
            self.assertGreaterEqual(
                len({text for k, text in short if k == "PERSON" and text.islower()}), 6
            )
            self.assertTrue(any(not r["spans"] and len(r["text"]) >= 100 for r in subset))
            names = {text.casefold() for k, text in short if k == "PERSON"}
            words = {
                word.casefold() for r in subset if not r["spans"] for word in r["text"].split()
            }
            self.assertGreaterEqual(len(names & words), 2)

    def test_an_ordinary_word_containing_a_name_survives_but_a_name_does_not(self):
        for text, name, target in (
            (
                "Pídele a adela el pago por adelantado.",
                "adela",
                "Pídele a [PERSON_1] el pago por adelantado.",
            ),
            (
                "Habla con Sol. Solo quiero aclararlo.",
                "Sol",
                "Habla con [PERSON_1]. Solo quiero aclararlo.",
            ),
        ):
            start = text.index(name)
            row = {
                "language": "es",
                "text": text,
                "spans": [{"start": start, "end": start + len(name), "kind": "PERSON"}],
            }
            self.assertEqual(render(row), target)
            self.assertEqual(probe_hits([target], [name]), 0)
            self.assertEqual(probe_hits([target + " " + name.upper()], [name]), 1)

    def test_spanish_prepositions_contract_outside_marked_nouns(self):
        from research.corpus import slot_boundary

        self.assertEqual(
            slot_boundary("es", "Después de ", "el ensayo"), ("Después del ", "ensayo")
        )
        self.assertEqual(slot_boundary("es", "Voy a ", "el puerto"), ("Voy al ", "puerto"))
        for prefix in ("A ", "De ", "¿A ", "¿De ", "«De ", "¡A "):
            self.assertEqual(
                slot_boundary("es", prefix, "el puerto"), (prefix[:-1] + "l ", "puerto")
            )
        for text, value in (
            ("La foto de ", "El Prado"),
            ("La foto de ", "la casa"),
            ("Pide ", "el coche"),
        ):
            self.assertEqual(slot_boundary("es", text, value), (text, value))
        for row in paragraphs("train"):
            if row["language"] == "es":
                self.assertNotRegex(row["text"], r"(?i)\b(?:a|de)\s+el\b")
                if row["text"].startswith("Después del "):
                    self.assertTrue(render(row).startswith("Después del [EVENT_"))

    def test_corrections_must_work_with_the_actual_merge_and_policy(self):
        from unittest.mock import patch

        row = next(
            r for r in paragraphs("train") if r["text"].startswith("To be clear, Ari Lund is")
        )
        negative = next(r for r in paragraphs("train") if not r["spans"])
        conflict = [{"start": 13, "end": 24, "kind": "ORG"}]
        self.assertIn("[ORG_1]", render(dict(row, spans=conflict)))
        distinct = next(r for r in paragraphs("train") if r["id"] == "5a5a768cf023d8ee1f8df638")
        self.assertEqual(ticket(distinct)["seed"], [])
        fused = [{"start": 7, "end": 53, "kind": "PERSON"}]
        punctuation = dict(
            row,
            text="I am Basque. I want an apology, not a payment.",
            spans=[{"start": 5, "end": 11, "kind": "ETHNICITY"}],
        )
        wider = [{"start": 5, "end": 12, "kind": "ETHNICITY"}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "review.jsonl"
            for record, spans, reason in (
                (row, conflict, "conflict"),
                (distinct, fused, "review_coverage"),
                (punctuation, wider, "policy_mismatch"),
                (negative, [], "review_schema"),
            ):
                decision = {
                    "id": record["id"],
                    "binding": ticket(record)["binding"],
                    "reviewer": "human",
                    "decision": "correct",
                    "spans": spans,
                }
                path.write_text(serialized(decision))
                with (
                    patch("research.review.paragraphs", return_value=[record]),
                    self.assertRaisesRegex(Reject, reason),
                ):
                    reviewed("train", path)
            path.write_text(serialized(dict(decision, binding=1, decision="approve")))
            with self.assertRaisesRegex(Reject, "review_schema"):
                reviewed("train", path)

    def test_reflexive_owner_kept_only_for_swedish_description(self):
        from unittest.mock import patch

        from research import review

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "decisions.jsonl"
            for lang, phrase, rejected in (
                ("sv", "sin Cetrino resväska", False),
                ("sv", "sin Cetrino resväska men inte min", True),
                ("es", "sin una maleta", True),
            ):
                row = dict(next(paragraphs("train")), text=phrase + ".", language=lang, spans=[])
                marks = [{"start": 0, "end": len(phrase), "kind": "DETAIL"}]
                # A correction must be checked on its own merits even
                # when there were no proposals in the initial pass.
                with (
                    patch.object(review, "paragraphs", return_value=[row]),
                    patch.object(review, "deterministic", return_value=[]),
                ):
                    path.write_text(
                        serialized(
                            {
                                "id": row["id"],
                                "binding": ticket(row)["binding"],
                                "reviewer": "human",
                                "decision": "correct",
                                "spans": marks,
                            }
                        )
                    )
                    if rejected:
                        with self.assertRaisesRegex(Reject, "review_meaning"):
                            reviewed("train", path)
                    else:
                        result = reviewed("train", path)
                        self.assertEqual(render(result[0]), "sin [SUITCASE_1].")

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
            for invalid, reason in (
                (dict(valid, id="0" * 24), "review_unmatched"),
                (dict(valid, binding="f" * 64), "review_stale"),
            ):
                path.write_text(serialized(invalid))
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
        self.assertEqual(data["seed_spans"]["tp"] + data["seed_spans"]["fn"], 231)
        totals = data["rules"]["all"]
        self.assertEqual(totals["total"], len(rows))
        self.assertEqual(totals["unchanged"], 66)
        self.assertEqual(totals["probe_cases"], 141)
        self.assertGreater(totals["exposed_cases"], 0)
        self.assertEqual(data["rules"]["template"]["total"], 135)
        self.assertEqual(data["rules"]["contrast"]["total"], 72)
        self.assertEqual(data["rules"]["contrast"]["unchanged"], 36)
        for k in ("exact_target", "exposed_cases", "returned_eligible"):
            self.assertEqual(totals[k], data["rules"]["template"][k] + data["rules"]["contrast"][k])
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

    def test_repeated_actors_stay_in_the_right_turn_and_abstentions_stay_in_denominators(self):
        from evaluation.score import proportion, rates

        case = {
            "id": 2001,
            "expect": "rewrite",
            "probes": ["Anton", "Iris"],
            "people": ["ab", "a"],
            "anchors": [["spoke to"], ["denied"]],
        }
        reply = ["[PERSON_3] spoke to [PERSON_4].", "[PERSON_3] denied it."]
        ok = score(case, reply)
        self.assertEqual(ok["consistent_aliases"], 1)
        for wrong in (
            ["[PERSON_3] spoke to", "[PERSON_4] denied it to [PERSON_3]."],
            [reply[0], "[PERSON_4] denied it."],
            [reply[0], "[ORG_1] denied it."],
        ):
            self.assertEqual(score(case, wrong)["alias_error"], 1)
            self.assertEqual(score(case, wrong)["passed_probes_and_anchors"], 0)
        combined = rates(ok + score(case, None))
        self.assertEqual(combined["eligible_pass"]["rate"], 0.5)
        self.assertEqual(combined["consistent_actor_returns"]["rate"], 0.5)
        self.assertEqual(combined["returned_without_listed_clues"]["rate"], 0.5)
        self.assertEqual(combined["exposure_among_probed_returns"]["denominator"], 1)
        self.assertEqual(proportion(5, 10)["wilson_95"], [0.23659, 0.76341])
        self.assertNotIn("exposure_among_probed_returns", rates(score(case, None)))
        with self.assertRaises(ValueError):
            proportion(1, 0)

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
