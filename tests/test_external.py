"""Privacy, accounting and import checks for the external synthetic benchmark."""

import json
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch

from anonymini.pipeline import _trace_draft, draft
from anonymini.schema import Reject, Span
from evaluation.field import (
    absolute,
    covered,
    measure,
    paragraphs,
    positions,
    prepare_view,
    raw_counts,
    returned_counts,
)
from evaluation.sources import (
    SOURCES,
    Document,
    Mark,
    document,
    documents,
    maskera,
    read_labels,
    urls,
    verify,
)


def case(text="Mira called.", marks=None):
    if marks is None:
        marks = (Mark(0, 4, "PERSON"),)
    return Document("presidio", "en", text, "example", marks)


class SourceTests(unittest.TestCase):
    def test_downloads_use_immutable_public_revisions(self):
        for name, src in SOURCES.items():
            self.assertRegex(src["sha256"], r"^[a-f0-9]{64}$")
            self.assertRegex(src["revision"], r"^[a-f0-9]{40}$")
            self.assertEqual(Path(src["file"]).name, src["file"])
            for url in urls(name, src):
                self.assertIn(src["revision"], url)
                self.assertRegex(url, r"^https://(raw\.githubusercontent\.com|huggingface\.co)/")
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "x"
            f.write_bytes(b"synthetic")
            with self.assertRaisesRegex(ValueError, "dataset bytes"):
                verify(f, {"bytes": 9, "sha256": "0" * 64})

    def test_mozilla_keep_and_ignore_are_separate(self):
        row = {
            "text": "Umeå met Mira in May.",
            "group_id": "fiction",
            "spans": [
                {"start": 0, "end": 4, "label": "LOCATION", "type": "LOCATION"},
                {"start": 9, "end": 13, "label": "PERSON", "type": "PERSON"},
                {"start": 17, "end": 20, "label": "IGNORE", "type": "UNCLASSIFIED"},
            ],
        }
        d = document("mozilla", row, "en")
        self.assertEqual((len(d.keep), len(d.marks), len(d.ignore)), (1, 1, 1))
        counts = returned_counts(
            d, [Mark(0, 13, "PERSON")], ["[PERSON_1] in May."], {"PERSON": Counter()}
        )
        self.assertEqual(counts["keep_changed"], 1)
        self.assertEqual(counts["extra_characters"], 3)
        self.assertEqual(counts["unlabelled_characters"], 6)
        self.assertEqual(counts["full_no_probe"], 1)

    def test_mismatching_text_or_offsets_exclude_entire_row(self):
        for start, end, value in [(0, 2, "Mira"), (-1, 4, "Mira"), (0, 7, "Mira")]:
            row = {
                "text": "Mira",
                "uid": "x",
                "spans": repr([{"start": start, "end": end, "label": "first_name", "text": value}]),
            }
            self.assertIsNone(document("nemotron", row, "en"))
        row = {
            "text": "1234",
            "uid": "x",
            "spans": repr([{"start": 0, "end": 4, "label": "pin", "text": 1234}]),
        }
        self.assertEqual(document("nemotron", row, "en").marks, (Mark(0, 4, "SECRET"),))

    def test_string_spans_are_not_guessed(self):
        repeated = "Mira met Mira."
        with self.assertRaisesRegex(ValueError, "unlocatable"):
            list(
                read_labels(
                    "gretel", {"entities": "[{'entity':'Mira','types':['name']}]"}, repeated
                )
            )
        marks = list(read_labels("maskera", {"forvantad": ["Mira"]}, repeated))
        self.assertEqual([m[:2] for m in marks], [(0, 4), (9, 13)])
        with self.assertRaises((ValueError, SyntaxError)):
            list(maskera("export default [\n open('untrusted')\n]"))

    def test_discard_unsafe_origins_and_conflicting_duplicates(self):
        row = {
            "text": "Mira",
            "group_id": "group",
            "spans": [],
            "language": "es",
            "origin": "synthetic",
        }
        rows = [dict(row, origin="public"), dict(row, language="it"), row, row]
        with (
            patch.dict(SOURCES, {"mozilla": {"rows": 4, "file": "fixture"}}, clear=True),
            patch("evaluation.sources.verify"),
            patch("evaluation.sources.records", return_value=rows),
        ):
            audit = {}
            self.assertEqual(len(list(documents(Path("."), audit))), 1)
            self.assertEqual(audit["mozilla"]["out_of_scope"], 2)
            self.assertEqual(audit["mozilla"]["duplicate"], 1)
            rows[-1] = dict(
                row, spans=[{"start": 0, "end": 4, "label": "PERSON", "type": "PERSON"}]
            )
            with self.assertRaisesRegex(ValueError, "conflicting"):
                list(documents(Path("."), {}))


class MeasureTests(unittest.TestCase):
    def test_no_hidden_truncation_and_original_offsets(self):
        prefix = "Words for the long example. " * 25
        text = "   " + prefix + "\r\nMira called."
        indices = list(paragraphs(text))
        self.assertGreater(len(indices), 1)
        self.assertEqual("".join(text[a:b] for a, b in indices), text)
        starts, view = prepare_view(case(text))
        last = view.turns[-1].text.index("Mira")
        groups = [[] for _ in starts]
        groups[-1] = [Span(last, last + 4, "PERSON")]
        self.assertEqual(
            absolute(starts, groups), {Mark(text.index("Mira"), text.index("Mira") + 4, "PERSON")}
        )
        counts, _, reason, _ = measure(case("a" * 1601), None)
        self.assertEqual((counts["documents"], counts["returned"], reason), (1, 0, "size"))

    def test_same_checked_draft_without_exposing_offsets(self):
        d = case("I could meet in Stockholm.", (Mark(16, 25, "PLACE"),))
        _, view = prepare_view(d)
        traced, edits = _trace_draft(view, None)
        public = draft(view)
        self.assertEqual(set(public), {"status", "turns"})
        self.assertEqual(traced["turns"][0]["text"], public["turns"][0]["text"])
        self.assertEqual(edits, [[Span(16, 25, "PLACE")]])
        counts, _, reason, _ = measure(d, None)
        self.assertEqual((reason, counts["full"], counts["extra_characters"]), ("", 1, 0))

    def test_partial_replacement_and_a_repeated_clue(self):
        d = case("Mira called Mira.")
        for end, full, partial in ((2, 0, 1), (4, 1, 0)):
            counts = returned_counts(
                d, [Mark(0, end, "PERSON")], ["[PERSON_1] called Mira."], {"PERSON": Counter()}
            )
            self.assertEqual((counts["full"], counts["partial"]), (full, partial))
            self.assertEqual((counts["with_probe"], counts["full_no_probe"]), (1, 0))
        self.assertFalse(covered("Mira", Mark(0, 4, "PERSON"), {0, 1, 3}))

    def test_nonspace_coverage_does_not_mean_the_right_type(self):
        d = case("Mira Lind", (Mark(0, 9, "PERSON"),))
        guesses = {Mark(0, 4, "ORG"), Mark(5, 9, "ORG")}
        self.assertTrue(covered(d.text, d.marks[0], positions(d.text, guesses)))
        raw = raw_counts(d, guesses)
        self.assertEqual(
            (raw["raw_covered"], raw["raw_matches"], raw["raw_typed_matches"]), (1, 0, 0)
        )
        raw = raw_counts(d, {Mark(0, 9, "ORG")})
        self.assertEqual((raw["raw_matches"], raw["raw_typed_matches"]), (1, 0))

    def test_rejections_stay_in_denominators_with_no_source_leaks(self):
        model = Mock()
        counts, kinds, reason, _ = result = measure(case("Mira <private_canary>"), model)
        model.detect.assert_not_called()
        self.assertEqual((counts["targets"], counts["full"], counts["returned"]), (1, 0, 0))
        self.assertEqual(kinds["PERSON"]["targets"], 1)
        self.assertEqual(reason, "unsafe_markup")
        self.assertNotIn("private_canary", json.dumps(result))
        model.detect.side_effect = Reject("model")
        with self.assertRaisesRegex(Reject, "model"):
            measure(case(), model)

    def test_partial_detector_calls_are_not_raw_completions(self):
        d = case("Mira called. " + "It is quiet. " * 48)
        model = Mock()
        model.detect.side_effect = [[Span(0, 4, "PERSON")], Reject("size")]
        counts, _, reason, _ = measure(d, model)
        self.assertEqual((counts["detector_calls"], counts["raw_complete"], reason), (1, 0, "size"))

    def test_unlabelled_text_never_counts_as_full_coverage(self):
        counts, _, reason, _ = measure(case("I could wait.", ()), None)
        self.assertEqual((counts["negative_untouched"], counts["full"], reason), (1, 0, ""))


@unittest.skipUnless(
    os.environ.get("ANONYMINI_TEST_EXTERNAL"), "set the offline synthetic data path"
)
class PinnedDatasetTests(unittest.TestCase):
    def test_selection_and_normalized_overlap(self):
        from evaluation.experiment import authored_keys, text_key

        authored = authored_keys()
        self.assertEqual(len(authored), 6633)
        audit = {}
        totals = Counter()
        for d in documents(Path(os.environ["ANONYMINI_TEST_EXTERNAL"]), audit):
            self.assertNotIn(text_key(d.text), authored)
            totals[d.language] += 1
        self.assertEqual(totals, {"en": 22162, "sv": 969, "es": 1548})
        self.assertEqual(sum(x["targets"] for x in audit.values()), 149282)
        self.assertEqual(sum(x["invalid_annotation"] for x in audit.values()), 378)
        self.assertEqual(sum(x["duplicate"] for x in audit.values()), 111)
