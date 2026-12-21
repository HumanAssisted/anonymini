"""Privacy, accounting and import checks for the external synthetic benchmark."""

import hashlib
import io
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
    fetch,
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

    def test_download_is_verified_before_install_and_reused_offline(self):
        data = b"documents"
        source = {
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "file": "example.parquet",
            "repo": "example/test",
            "revision": "0" * 40,
            "path": "data/test.parquet",
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(SOURCES, {"example": source}, clear=True),
            patch("evaluation.sources.shutil.disk_usage", return_value=Mock(free=25 * 2**30)),
            patch("evaluation.sources.urllib.request.urlopen") as connect,
        ):
            root = Path(tmp)
            path = root / source["file"]
            for invalid in (b"short", b"corrupted", data + b" excess"):
                connect.return_value = io.BytesIO(invalid)
                with self.assertRaises(ValueError):
                    fetch(root)
                self.assertEqual(list(root.iterdir()), [])
            connect.return_value = io.BytesIO(data)
            fetch(root)
            self.assertEqual(path.read_bytes(), data)
            connect.reset_mock()
            fetch(root)
            path.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "incorrect dataset"):
                fetch(root)
            connect.assert_not_called()

    def test_overlap_includes_normalized_paragraphs(self):
        from evaluation.experiment import check_overlap, text_key

        authored = {text_key("I need a receipt.")}
        text = "I NEED a  receipt. " + "x" * 500 + "."
        with self.assertRaisesRegex(ValueError, "authored split"):
            check_overlap(text, authored)
        authored.add(text_key("I’m still waiting. Café today?"))
        for raw in (
            "Intro. I need a receipt. More.",
            "One.\nI'm STILL waiting. Cafe\u0301 today? Next.",
        ):
            with self.assertRaisesRegex(ValueError, "authored split"):
                check_overlap(raw, authored)
        check_overlap("This receipt is different.", authored)

    def test_source_risk_survives_a_broader_type(self):
        for action, label in (
            ("DOB", "DATE"),
            ("SECRET_IN_CONTEXT", "ID_IN_CONTEXT"),
            ("ID_IN_CONTEXT", "national_id"),
            ("ID_IN_CONTEXT", "idcardnum"),
        ):
            row = {
                "text": "Mock",
                "group_id": "fiction",
                "spans": [{"start": 0, "end": 4, "label": action, "type": label}],
            }
            self.assertTrue(document("mozilla", row, "en").risk_label)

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

    def test_swedish_positions_genitives_compounds_and_nested_names(self):
        text = "Per och Pers. Personal."
        marks = list(read_labels("maskera", {"forvantad": ["Per"]}, text))
        self.assertEqual([m[:2] for m in marks], [(0, 3), (8, 11)])
        item = document(
            "maskera",
            {"kategori": "names", "text": "Per Lind. Per.", "forvantad": ["Per Lind", "Per"]},
            "sv",
        )
        self.assertEqual(item.nested, 1)
        self.assertEqual([(m.start, m.end) for m in item.marks], [(0, 8), (10, 13)])
        with self.assertRaisesRegex(ValueError, "unlocatable"):
            list(read_labels("maskera", {"forvantad": ["Per"]}, "Personal."))

    def test_explicit_risk_and_ignored_labels_are_separate(self):
        hidden = {"start": 0, "end": 4, "label": "SECRET_IN_CONTEXT", "type": "pin"}
        ignore = {"start": 5, "end": 9, "label": "IGNORE", "type": "IGNORE"}
        keep = {"start": 10, "end": 13, "label": "DATE", "type": "DATE"}
        row = {
            "text": "1234 Mira May",
            "group_id": "x",
            "spans": [ignore, keep, hidden, ignore, keep],
        }
        doc = document("mozilla", row, "en")
        self.assertTrue(doc.risk_label)
        self.assertEqual((len(doc.keep), len(doc.ignore)), (1, 1))
        predictions = {Mark(0, 4, "ID"), Mark(5, 9, "PERSON"), Mark(10, 13, "DATE")}
        counts = raw_counts(doc, predictions)
        self.assertEqual((counts["raw_matches"], counts["raw_predictions"]), (1, 2))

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

    def test_preserved_owner_is_not_an_edited_interval(self):
        from evaluation.field import effective_edits

        doc = case("Your suitcase.")
        _, view = prepare_view(doc)
        edits = effective_edits(view, [[Span(0, 13, "DETAIL")]], [["Your [SUITCASE_1]"]])
        self.assertEqual(edits, [[(Span(5, 13, "DETAIL"), "[SUITCASE_1]")]])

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
        self.assertEqual((counts["detector_failed"], counts["supplementary_failed"]), (1, 0))

    def test_pipeline_veto_must_not_select_raw_detector_sample(self):
        text = "I did not agree. " + "It is quiet. " * 45
        d = case(text, (Mark(0, 1, "PERSON"),))
        starts, view = prepare_view(d)
        self.assertEqual(len(view.turns), 2)
        model = Mock()
        model.detect.side_effect = [[Span(6, 15, "DETAIL")], [Span(0, 2, "PERSON")]]
        counts, _, reason, _ = measure(d, model)
        self.assertEqual(reason, "meaning")
        self.assertEqual((counts["screen_passed"], counts["returned"]), (1, 0))
        self.assertEqual((counts["raw_complete"], counts["raw_predictions"]), (1, 2))
        self.assertEqual((counts["detector_calls"], counts["supplementary_calls"]), (1, 1))
        split = case(text, (Mark(starts[1] - 3, starts[1] + 2, "PERSON"),))
        self.assertEqual(measure(split, None)[0]["split_targets"], 1)

    def test_screen_failure_never_triggers_supplementary_inference(self):
        model = Mock()
        c, _, reason, _ = measure(case("My passport was lost."), model)
        self.assertEqual((reason, c["screen_passed"], c["raw_complete"]), ("ineligible", 0, 0))
        model.detect.assert_not_called()

    def test_invariant_failures_abort_instead_of_earning_refusal_credit(self):
        for reason in ("metadata", "invalid_spans"):
            with (
                patch("evaluation.field._trace_draft", side_effect=Reject(reason)),
                self.assertRaisesRegex(Reject, reason),
            ):
                measure(case(), None)

    def test_unlabelled_text_never_counts_as_full_coverage(self):
        counts, _, reason, _ = measure(case("I could wait.", ()), None)
        self.assertEqual((counts["negative_untouched"], counts["full"], reason), (1, 0, ""))


@unittest.skipUnless(
    os.environ.get("ANONYMINI_TEST_EXTERNAL"), "set the offline synthetic data path"
)
class PinnedDatasetTests(unittest.TestCase):
    def test_selection_and_normalized_overlap(self):
        from evaluation.experiment import authored_keys, check_overlap, dialogue_keys, text_key

        authored = authored_keys()
        self.assertEqual(len(authored), 6633 + 6480)
        authored |= dialogue_keys()
        audit = {}
        totals = Counter()
        for d in documents(Path(os.environ["ANONYMINI_TEST_EXTERNAL"]), audit):
            self.assertNotIn(text_key(d.text), authored)
            check_overlap(d.text, authored)
            totals[d.language] += 1
        self.assertEqual(totals, {"en": 22162, "sv": 969, "es": 1548})
        self.assertEqual(sum(x["targets"] for x in audit.values()), 149278)
        self.assertEqual(audit["maskera"]["nested_removed"], 3)
        self.assertEqual(audit["maskera"]["targets"], 963)
        self.assertEqual(sum(x["invalid_annotation"] for x in audit.values()), 378)
        self.assertEqual(sum(x["duplicate"] for x in audit.values()), 111)
