"""Keep test phrases out of training and allow ordinary repeated nouns."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evaluation import overlap
from evaluation.overlap import screen


class Overlap(unittest.TestCase):
    def test_focus_and_probes_are_checked_independently_of_labels(self):
        test = {
            "topic": "name",
            "text": "Wren was a typography example.",
            "focus": {"start": 0, "end": 4},
            "spans": [],
        }
        for examples, probes, vocabulary, issue in (
            (["Wren was a typography example!"], [], set(), "wording"),
            ([], ["TYPOGRAPHY"], set(), "clue"),
            ([], [], {"wren"}, "keyword"),
        ):
            with self.subTest(issue=issue), self.assertRaisesRegex(ValueError, issue):
                screen([test], examples, probes, vocabulary)

    def test_accent_folded_clues_and_mixed_role_material(self):
        legacy = {"topic": "item", "text": "A heading about diagrams."}
        role = {
            "topic": "age",
            "role": "AGE",
            "text": "Veintidós era mi edad al empezar.",
            "focus": {"start": 0, "end": 9},
        }
        age = {
            "topic": "age",
            "role": "KEEP",
            "text": "Thirty-two tyres were in the lot.",
            "focus": {"start": 0, "end": 10},
        }
        for row, clue in ((role, "veintidos"), (age, "thírty two"), (role, "edád al")):
            for reserved in ([], ["No shared phrasing."]):
                with self.assertRaisesRegex(ValueError, "role focus|contrast clue"):
                    screen(iter([row, legacy]), iter(reserved), iter([clue]), [])
        self.assertEqual(
            screen([age, legacy], ["Spare phrase."], ["No overlap."], [])[
                "four_word_fragments_shared"
            ],
            0,
        )

    def test_accent_collision_allowed_only_in_reviewed_context(self):
        row = {
            "topic": "age",
            "role": "AGE",
            "language": "sv",
            "text": "Tjugo är min ålder.",
            "focus": {"start": 0, "end": 5},
        }
        for spelling in ("ålder", "a\u030alder"):
            good = dict(row, text=f"Tjugo är min {spelling}.")
            self.assertEqual(screen([good], [], ["alder"], [])["reviewed_ordinary_nouns"], 1)
        for variant in (
            "ålder\u0300",
            "åld\u0338er",
            "ålder\u0300s alder",
            "ålder\u0338s ålder\u0300",
        ):
            bad = dict(row, text=f"Tjugo är min {variant}.")
            with self.assertRaisesRegex(ValueError, "contrast clue"):
                screen([bad], [], ["alder"], [])
        for end in (0, 13):
            wide = dict(row, text="a b c d e f g", focus={"start": 0, "end": end})
            with self.assertRaisesRegex(ValueError, "contrast clue"):
                screen([wide], [], [], [])
        for bad, clue in (
            (row, "min alder"),
            (row, "ålder"),
            (dict(row, language="en"), "alder"),
            (dict(row, focus={"start": 13, "end": 18}), "alder"),
        ):
            with self.assertRaises(ValueError):
                screen([bad], [], [clue], [])

    def test_decomposed_clues_and_duplicate_rows(self):
        row = {
            "topic": "age",
            "role": "AGE",
            "language": "es",
            "text": "Veintidós e\u0301xito total.",
            "focus": {"start": 0, "end": 9},
        }
        for text in (
            row["text"],
            "Veintidós éxi\u0301to total.",
            "Veintidós e\u0301xi\u0338to total.",
        ):
            with self.assertRaisesRegex(ValueError, "contrast clue"):
                screen([dict(row, text=text)], [], ["exito"], [])
        with self.assertRaisesRegex(ValueError, "role context"):
            screen([row, row], [], [], [])
        handle = dict(row, text="Otra cosa con asa.", focus={"start": 0, "end": 4})
        for clues in (["Åsa"], ["Åsa", "asa"], ["ása"], ["asa"], ["ÁSA"]):
            with self.assertRaisesRegex(ValueError, "contrast clue"):
                overlap.role_clues([handle], clues)

    def test_generic_four_word_match_is_counted(self):
        row = {"topic": "item", "text": "The suitcase with a striped handle."}
        evidence = screen([row], ["The suitcase with a broken latch."], ["red wheel"], set())
        self.assertEqual(evidence, {"four_word_fragments_shared": 1, "distinct_keywords": 0})
        with self.assertRaisesRegex(ValueError, "wording"):
            screen([row], ["The suitcase with a striped clasp."], [], set())

    def test_probe_cannot_span_split_boundaries(self):
        rows = [{"topic": "item", "text": t} for t in ("A dark green", "clasp will work.")]
        self.assertEqual(screen(rows, [], ["green clasp"], set())["four_word_fragments_shared"], 0)

    def test_iterators_and_short_sentences_cannot_escape_second_pass(self):
        row = {"topic": "collection", "text": "Maple, please!", "focus": {"start": 0, "end": 5}}
        for source, clues, vocab, reason in (
            (["Maple please."], [], [], "wording"),
            ([], ["Maple"], [], "clue"),
            ([], [], ["birch", "máple"], "keyword"),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                screen(iter([row]), iter(source), iter(clues), iter(vocab))
        counts = screen(
            iter([{"text": "A line of text survives."}]),
            iter(["A line of text changes."]),
            iter([]),
            iter([]),
        )
        self.assertEqual(counts["four_word_fragments_shared"], 1)

    def test_every_fixture_and_generated_stress_suite_is_bound(self):
        rows = [{"text": "A neutral invented predicate."}]
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for f in overlap.FIXTURES:
                name = f + ".jsonl"
                (folder / name).write_bytes((overlap.ROOT / name).read_bytes())
            with patch.object(overlap, "ROOT", folder):
                self.assertEqual(len(overlap.fixtures()), 13)
                (folder / "transfer.jsonl").write_bytes(b"")
                with self.assertRaisesRegex(ValueError, "evaluation fixtures"):
                    overlap.evidence({"train": iter(rows)})
        with patch("evaluation.stress.cases", return_value=iter([])):
            with self.assertRaisesRegex(ValueError, "stress cases"):
                overlap.evidence({"train": rows})

    def test_evidence_covers_each_family_and_materializes_single_pass_splits(self):
        from evaluation import stress
        from research import edge, privacy

        data = {"train": [], "validation": []}
        for row, _ in privacy.proposals():
            data[row["split"]].append(row)
        data["edge"] = edge.reviewed_rows()
        audit = overlap.evidence({k: iter(rows) for k, rows in data.items()})
        self.assertEqual(audit["public_files"], 13)
        self.assertEqual(audit["stress_cases"], 1059)
        self.assertGreaterEqual(audit["probes"], 2227)
        self.assertEqual(audit["train"]["distinct_keywords"], 70)
        self.assertEqual(audit["validation"]["distinct_keywords"], 22)
        self.assertEqual([audit[k]["retired_shared_four_word_fragments"] for k in data], [3, 0, 2])
        for text in ("Lumaro", next(stress.cases())["turns"][0]):
            with (
                self.subTest(text=text),
                self.assertRaisesRegex(ValueError, "contrast (clue|wording)"),
            ):
                overlap.evidence({"train": iter([{"topic": "item", "text": text}])})

    def test_ordinary_noun_must_be_outside_all_focused_values(self):
        row = {
            "text": "En ny fråga om min ålder.",
            "language": "sv",
            "focuses": [{"start": 0, "end": 2}, {"start": 3, "end": 12}],
        }
        self.assertEqual(overlap.role_clues([row], ["Alder"], whole_text=True), 1)
        for focus in (
            [],
            [{"start": 0, "end": 2}, {"start": 16, "end": 24}],
            [{"start": 0, "end": 24}],
            [{"start": True, "end": 7}],
            [{"start": 0, "end": 90}],
        ):
            with self.subTest(focus=focus), self.assertRaises(ValueError):
                overlap.role_clues([dict(row, focuses=focus)], ["Alder"], whole_text=True)
        with self.assertRaisesRegex(ValueError, "contrast clue"):
            overlap.role_clues([row], ["fråga om min"], whole_text=True)

    def test_additional_audit_uses_same_rows_and_probes_and_cannot_hide_counts(self):
        rows = [{"text": "A neutral invented predicate."}]
        seen = []

        def check(materialized, held, clues):
            self.assertEqual(materialized, rows)
            seen.append((len(held), len(clues)))
            return {"extra": len(materialized)}

        summary = overlap.evidence({"train": iter(rows), "dev": iter(rows)}, extra_check=check)
        self.assertEqual(seen, [(summary["reference_turns"], summary["probes"])] * 2)
        self.assertEqual([summary[s]["extra"] for s in ("train", "dev")], [1, 1])
        with self.assertRaisesRegex(ValueError, "duplicate contrast metric"):
            overlap.evidence(
                {"train": iter(rows)}, extra_check=lambda *_: {"distinct_keywords": 90}
            )

    def test_full_probe_inventory_excludes_alias_codes_and_includes_short_mentions(self):
        from anonymini.schema import strict_json
        from evaluation import frontier, stress
        from evaluation.validation import _utility_probes

        item = next(r for r in stress.cases() if r["task"] == "name")
        checks = [next(overlap.marked(item))]
        sources = overlap.fixtures()
        for key in ("dialogue-pairs", "utility", "generalization"):
            phrases = (
                phrase
                for line in sources[key].splitlines()
                for phrase in (
                    overlap.marked(strict_json(line))
                    if key == "dialogue-pairs"
                    else _utility_probes(strict_json(line))
                )
            )
            checks.append(
                next(
                    s for s in phrases if len(overlap.words(s)) == 2 and s not in overlap.BARE_NOUNS
                )
            )
        retired = next(
            c
            for c in frontier.cases()
            if len(overlap.words(c.turns[0])) >= 5
            and c.probes
            and any(len(overlap.words(p)) >= 2 for p in c.probes)
        )
        checks.append(next(p for p in retired.probes if len(overlap.words(p)) >= 2))
        with patch.object(overlap, "screen", wraps=screen) as check:
            overlap.evidence({"edge": [{"text": "a ab ba"}]})
        _, held, clues, terms = check.call_args.args
        self.assertTrue({"a", "ab", "ba"}.isdisjoint(map(str.lower, clues)))
        self.assertNotIn("a", overlap.COMMON_PUBLIC_WORDS)
        for phrase in checks:
            with self.subTest(phrase=phrase), self.assertRaisesRegex(ValueError, "clue"):
                screen(
                    [{"topic": "item", "text": "Prefix " + phrase + " suffix."}], held, clues, terms
                )
        with self.assertRaisesRegex(ValueError, "wording"):
            screen([{"text": retired.turns[0]}], held, [], terms)
