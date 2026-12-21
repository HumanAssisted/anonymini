"""Check approved contrasts, offset accuracy and retention of ordinary complaints."""

import hashlib
import importlib.util
import tempfile
import unittest
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from anonymini.descriptions import detail_kind
from anonymini.schema import LANGUAGES, Reject, Span, strict_json
from evaluation.objects import Replay
from research import edge
from research.corpus import annotations, digest, serialized


class EdgeTests(unittest.TestCase):
    def test_every_target_and_control_replay(self):
        rows = edge.reviewed_rows()
        self.assertEqual(len(rows), 192)
        self.assertEqual(len({r["id"] for r in rows}), 192)
        self.assertEqual(len({r["family"] for r in rows}), 96)
        self.assertEqual(
            digest(rows), "b1f7c4f8d83e6b3df97c2fd8cd7629cd4403afdb9e192c8f76ddd68420936ce0"
        )
        groups = Counter()
        for positive, ordinary in zip(rows[::2], rows[1::2], strict=True):
            self.assertEqual(positive["family"], ordinary["family"])
            self.assertEqual(positive["language"], ordinary["language"])
            self.assertFalse(ordinary["spans"])
            (span,) = annotations(positive)
            self.assertEqual(positive["spans"], [asdict(span)])
            category = detail_kind(span.source(positive["text"]), positive["language"])
            groups[positive["language"], category] += 1
        self.assertEqual(set(groups.values()), {1})
        for lang in LANGUAGES:
            self.assertEqual(sum(v for (language, _), v in groups.items() if language == lang), 32)

    def test_source_and_receipts_cannot_drift(self):
        item = strict_json(edge.DATA.read_text().splitlines()[0])
        for change in (
            {"plain": "{}"},
            {"described": "without marks"},
            {"described": "I want my {chair with gilded feet}."},
            {"described": "{ a}"},
            {"described": "{a}{b}"},
            {"category": "WRONG"},
            {"language": "xyz"},
            {"unknown": "key"},
        ):
            with self.subTest(change=change), self.assertRaises(Reject):
                list(edge.pair(item | change))
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "decisions.jsonl"
            lines = edge.LEDGER.read_text().splitlines()
            for changed in (lines[1:], [lines[0].replace("approve", "exclude"), *lines[1:]]):
                path.write_text("\n".join(changed) + "\n")
                with self.assertRaisesRegex(Reject, "review_digest"):
                    edge.reviewed_rows(path)
                with (
                    patch.object(
                        edge, "LEDGER_SHA256", hashlib.sha256(path.read_bytes()).hexdigest()
                    ),
                    self.assertRaisesRegex(Reject, "edge_review"),
                ):
                    edge.reviewed_rows(path)

            first = strict_json(lines[0])
            corrupted = first["binding"]
            corrupted = ("1" if corrupted[0] == "0" else "0") + corrupted[1:]
            for rows, reason in (
                ([serialized(first | {"binding": corrupted}), *lines[1:]], "edge_review"),
                ([*lines, lines[0]], "review_schema"),
                ([*lines, serialized(first | {"id": "0" * 24})], "review_unmatched"),
            ):
                path.write_text("\n".join(rows) + "\n")
                with (
                    patch.object(
                        edge, "LEDGER_SHA256", hashlib.sha256(path.read_bytes()).hexdigest()
                    ),
                    self.assertRaisesRegex(Reject, reason),
                ):
                    edge.reviewed_rows(path)

    def test_full_owner_and_indirect_object(self):
        item = strict_json(edge.DATA.read_text().splitlines()[0]) | {"category": "CLOCK"}
        for lang, source, expected in (
            ("en", "I lent her {the clock with etched minnows}.", "I lent her [CLOCK_1]."),
            ("en", "I lent {her clock with etched minnows}.", "I lent her [CLOCK_1]."),
            ("sv", "Jag visade er {den graverade klockan}.", "Jag visade er [CLOCK_1]."),
            ("sv", "Han sålde {sin utsmyckade klocka}.", "Han sålde sin [CLOCK_1]."),
            ("es", "Traje {vuestro reloj grabado}.", "Traje vuestro [CLOCK_1]."),
        ):
            _, target = next(edge.pair(item | {"language": lang, "described": source}))
            self.assertEqual(target, expected)
        for lang, source in (
            ("en", "I lent her {clock with etched minnows}."),
            ("sv", "Han glömde sin {klocka med målat glas}."),
            ("sv", "De sålde era {klockor med gravyr}."),
            ("es", "Guardé vuestras {cajas con dibujos}."),
            ("es", "Guardé mis {cajas con dibujos}."),
        ):
            with self.assertRaisesRegex(Reject, "edge_owner"):
                list(edge.pair(item | {"language": lang, "described": source}))

    def test_recognition_refuses_a_partial_new_description(self):
        from anonymini.pipeline import draft
        from anonymini.schema import parse

        for noun, tail in (
            ("the clock", "lined with hammered silver"),
            ("the piano", "crowned with tiny clay musicians"),
            ("the bicycle", "painted like a sunset"),
        ):
            text = "She took " + noun + " " + tail + "."
            source = parse(
                {"view": "private", "language": "en", "turns": [{"speaker": "A", "text": text}]}
            )
            start = text.index(noun)
            mark = Span(start, start + len(noun), "DETAIL")
            with self.assertRaisesRegex(Reject, "recognition"):
                draft(source, Replay({"turns": [text]}, [[mark]]))

    def test_machine_compound_does_not_change_other_makers(self):
        self.assertEqual(
            detail_kind("my coffee maker with a ceramic fin", "en"), "KITCHEN_EQUIPMENT"
        )
        for phrase in ("a violin maker", "a clock maker", "the kite maker"):
            self.assertEqual(detail_kind(phrase, "en"), "JOB")

    @unittest.skipUnless(importlib.util.find_spec("peft"), "requires model extras")
    def test_training_labels_roundtrip(self):
        from anonymini.model import decode_labels, encode_labels

        for row in edge.reviewed_rows():
            gold = annotations(row)
            text = row["text"]
            self.assertEqual(decode_labels(text, encode_labels(text, gold)), gold)
