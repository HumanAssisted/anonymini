"""Synthetic role checks, grouped receipt replay and isolation tests."""

import importlib.util
import json
import tempfile
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path

from anonymini.schema import Reject
from evaluation import overlap, role_overlap
from research import corpus, edge, privacy, roles, supplement


class TestRoles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.split = roles.reviewed()

    def test_exact_surface_takes_distinct_roles(self):
        for name, expected in roles.SPLITS.items():
            rows = self.split[name]
            self.assertEqual(len(rows), expected)
            for group in roles.siblings(rows):
                self.assertEqual(len({roles.focus(r) for r in group}), 1)
                self.assertEqual(len({r["text"] for r in group}), len(group))
                self.assertEqual([r["role"] for r in group], list(roles.KINDS[group[0]["topic"]]))
                for r in group:
                    if r["role"] == "KEEP":
                        self.assertEqual(r["spans"], [])
                        self.assertEqual(r["focus"]["expected"], roles.focus(r))
                    else:
                        self.assertEqual(
                            r["spans"],
                            [
                                {
                                    "kind": r["role"],
                                    "start": r["focus"]["start"],
                                    "end": r["focus"]["end"],
                                }
                            ],
                        )
            for lang in ("en", "sv", "es"):
                g = [r for r in rows if r["language"] == lang]
                title = {roles.focus(r).lower() for r in g if r["topic"] == "surface"}
                self.assertEqual(title, {roles.focus(r) for r in g if r["topic"] == "parcel"})
                self.assertEqual(len(title), 16 if name == "train" else 4)
                by_age = Counter(r["focus"]["expected"] for r in g if r["role"] == "AGE")
                self.assertEqual(set(by_age), {f"[AGE_{a}]" for a in roles.AGE_BANDS})
                self.assertEqual(len(set(by_age.values())), 1)

    def test_earlier_screen_binds_input_only_vocabulary_and_wording(self):
        from unittest.mock import patch

        from research.corpus import digest

        sample = {
            "text": "Alpha belongs to this group",
            "topic": "name",
            "focus": {"start": 0, "end": 5},
        }
        empty = digest([])
        with patch.object(role_overlap, "EARLIER_FOUR", {"prior": empty}):
            with self.assertRaisesRegex(ValueError, "missing earlier rows"):
                role_overlap.earlier_reserved({"prior": iter(())}, ["Covered."])
            for other, error in (
                ("Álpha came late.", "keyword"),
                ("Who bélongs to this group?", "wording"),
            ):
                with self.subTest(other=other), self.assertRaisesRegex(ValueError, error):
                    role_overlap.earlier_reserved({"prior": iter([sample])}, iter([other]))
            checked = role_overlap.earlier_reserved({"prior": [sample]}, ["We left the hall."])
            self.assertEqual(checked["prior"]["distinct_keywords"], 1)

    def test_prior_and_reserved_material_cannot_include_blank_records(self):
        from unittest.mock import patch

        from research.corpus import digest

        sample = {
            "text": "Gold kept a parcel",
            "topic": "name",
            "focus": {"start": 0, "end": 4},
            "spans": [{"start": 0, "end": 4, "kind": "PERSON"}],
        }
        for empty in ("", "   ", "!?"):
            with (
                self.subTest(empty=empty),
                patch.object(role_overlap, "EARLIER_FOUR", {"prior": digest([])}),
            ):
                blank = dict(sample, text=empty)
                for rows, turns in (
                    ([sample], ["Accepted", empty]),
                    ([sample, blank], ["Accepted"]),
                    ([], ["Accepted"]),
                    ([sample], []),
                ):
                    with self.assertRaises(ValueError):
                        role_overlap.separate(iter(rows), iter(turns))
                    with self.assertRaises(ValueError):
                        role_overlap.earlier_reserved({"prior": iter(rows)}, iter(turns))
                    with self.assertRaises(ValueError):
                        role_overlap.footprint(iter(rows), iter(turns))
        bad = dict(sample, text="!? and more", spans=[{"start": 0, "end": 2, "kind": "PERSON"}])
        with self.assertRaisesRegex(ValueError, "empty earlier label"):
            role_overlap.footprint([bad], ["Accepted"])

    def test_all_marked_phrases_and_constituents_are_checked(self):
        from unittest.mock import patch

        desc = {"text": "A coral case.", "spans": [{"start": 2, "end": 12, "kind": "DETAIL"}]}
        second = {"text": "About twenty.", "spans": [{"start": 6, "end": 12, "kind": "AGE"}]}
        rows = [desc, second]
        turns = ["Another coral-case here.", "Count TWÉNTY please."]
        summary = role_overlap.footprint(iter(rows), iter(turns))
        self.assertEqual(summary["shared_by_label"], {"AGE": 1, "DETAIL": 1})
        self.assertEqual(summary["shared_words"], 3)
        self.assertNotIn("coral", json.dumps(summary))
        with patch.object(role_overlap, "EARLIER_LABELS", {"objects": summary["overlap_sha256"]}):
            self.assertEqual(
                role_overlap.prior_overlap({"objects": rows}, turns)["objects"], summary
            )
            with self.assertRaisesRegex(ValueError, "missing prior source"):
                role_overlap.prior_overlap({"other": rows}, turns)
            with self.assertRaisesRegex(ValueError, "unreviewed earlier labels"):
                role_overlap.prior_overlap({"objects": rows}, ["Another coral box."])
        for other in ([], [""], ["A córal CASE!"]):
            with self.assertRaises(ValueError):
                role_overlap.footprint(rows, other)
        five = dict(desc, text="A coral case stood behind her.")
        with self.assertRaisesRegex(ValueError, "reused earlier wording"):
            role_overlap.footprint([five], ["One coral case stood behind her."])

    def test_complete_reuses_validation_even_for_iterators(self):
        from unittest.mock import patch

        from evaluation import fresh

        split = {"train": iter([1]), "validation": iter([2, 3])}

        def consume(rows, *args):
            for part in rows.values():
                list(part)
            return {}

        with (
            patch.object(role_overlap, "audit", side_effect=consume),
            patch.object(privacy, "separate") as check,
            patch.object(overlap, "evidence", return_value={}),
            patch.object(role_overlap, "earlier_reserved", return_value={}),
            patch.object(role_overlap, "prior_overlap", return_value={}) as all_sources,
            patch.object(fresh, "cases", return_value=[]),
        ):
            role_overlap.complete(
                split,
                [0] * 12906,
                [0] * 207,
                [0] * 192,
                {"train": [0] * 2880, "validation": [0] * 240},
            )
            self.assertEqual(check.call_count, 2)
            self.assertEqual(
                {k: len(v) for k, v in all_sources.call_args.args[0].items()},
                {
                    "base": 12906,
                    "validation": 207,
                    "objects": 192,
                    "prior": 2880,
                    "prior_validation": 240,
                },
            )
            for call in check.call_args_list:
                self.assertEqual(call.kwargs["original_validation"], [0] * 207 + [2, 3])

    def test_all_frames_separate_from_prior_inputs(self):
        a = list(corpus.paragraphs("train")) + [x for x, _ in supplement.proposals()]
        b = list(corpus.paragraphs("validation"))
        for line in edge.DATA.read_text(encoding="utf-8").splitlines():
            a.extend(r for r, _ in edge.pair(json.loads(line)))
        for row, _ in privacy.proposals():
            (a if row["split"] == "train" else b).append(row)
        info = role_overlap.audit({k: iter(v) for k, v in self.split.items()}, iter(a), iter(b))
        self.assertEqual(info["prior_splits_sha256"], role_overlap.PRIOR)
        self.assertGreater(info["reserved_turns"], 0)
        from unittest.mock import patch

        with patch("evaluation.fresh.cases", return_value=[]):
            with self.assertRaisesRegex(ValueError, "missing reserved data"):
                role_overlap.audit(self.split, a, b)
        with self.assertRaisesRegex(ValueError, "invalid prior split"):
            role_overlap.audit(self.split, [b[0], *a[1:]], [a[0], *b[1:]])
        with self.assertRaisesRegex(ValueError, "invalid role split"):
            role_overlap.audit(
                {"train": self.split["validation"], "validation": self.split["train"]}, a, b
            )
        with self.assertRaisesRegex(ValueError, "invalid prior split"):
            role_overlap.audit(self.split, a[:-1] + a[:1], b)
        self.assertEqual(info["prior"], 16425)
        for key, count in (("train", 88), ("validation", 16)):
            self.assertEqual(info["public"][key]["reviewed_ordinary_nouns"], count)
            self.assertEqual(info["role_splits_sha256"][key], role_overlap.records(self.split[key]))
        altered = dict(a[0], family="wrong family", spans=[])
        with self.assertRaisesRegex(ValueError, "invalid prior split"):
            role_overlap.audit(self.split, [altered, *a[1:]], b)
        validation = self.split["validation"]
        changed = [dict(validation[0], topic="wrong"), *validation[1:]]
        self.assertNotEqual(info["role_splits_sha256"]["validation"], role_overlap.records(changed))
        for k, n in roles.SPLITS.items():
            self.assertEqual(info[k]["paragraphs"], n)
            self.assertEqual(info["public"][k]["four_word_fragments_shared"], 0)
        with self.assertRaises(ValueError):
            role_overlap.audit(self.split, a[:-1], b)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires model extras")
    def test_every_role_round_trips_through_the_word_tagger(self):
        from research import reasons

        for rows in self.split.values():
            for r in rows:
                self.assertTrue(reasons.align(r, authored=True)["labels"])

    def test_no_public_written_age_or_variant(self):
        row = {
            "text": "Enter thirty-two as my current age.",
            "focus": {"start": 6, "end": 16},
            "role": "AGE",
            "topic": "age",
        }
        with self.assertRaisesRegex(ValueError, "role focus"):
            overlap.screen([row], ["We counted thírty two lamps."], [], [])

    def test_inventory_checks(self):
        groups = list(roles.inventory().values())
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "roles.jsonl"
            for topic, bad, why in (
                ("amount", "1998", "role_number"),
                ("age", "eighty", "role_age"),
                ("age", "tjugotvå", "role_age"),
                ("surface", "lower", "role_case"),
            ):
                group = deepcopy(
                    next(g for g in groups if g["topic"] == topic and g["language"] == "en")
                )
                group["values"][0] = bad
                path.write_text(json.dumps(group), encoding="utf-8")
                with self.assertRaisesRegex(Reject, why):
                    roles.inventory(path)

    def test_standalone_numbers_in_each_language(self):
        for value in ("veintiún", "veintiun", "treinta y un", "veinte y uno", "twenty-one"):
            self.assertEqual(roles.age_value(value, "es"), -1)
        for lang, value in (("en", "twenty-one"), ("es", "veintiuno"), ("sv", "tjugoett")):
            self.assertEqual(roles.age_value(value, lang), 21)

    def test_possessive_cues_are_balanced_for_every_topic_and_split(self):
        pronouns = {
            "en": ({"my", "mine"}, {"his", "her", "hers"}),
            "sv": ({"min", "mina", "mitt"}, {"hans", "hennes", "sin", "sitt", "sina"}),
            "es": ({"mi", "mis"}, {"su", "sus"}),
        }
        for (language, topic, split), entry in roles.inventory().items():
            for terms in pronouns[language]:
                rates = []
                for patterns in zip(*entry["frames"], strict=True):
                    rates.append(
                        sum(bool(terms.intersection(overlap.words(text))) for text in patterns)
                    )
                with self.subTest(language=language, topic=topic, split=split, terms=terms):
                    self.assertGreater(min(rates), 0)
                    self.assertLess(max(rates), len(entry["frames"]))
                    self.assertEqual(len(set(rates)), 1)

    def test_narrator_and_swedish_reflexive_cues_do_not_indicate_the_role(self):
        # Count frames, independently of the four interchangeable values.
        cues = {
            "en": ({"i"}, {"me"}),
            "sv": ({"jag"}, {"mig"}, {"sin", "sitt", "sina"}, {"hans", "hennes"}),
            "es": ({"yo"}, {"me"}, {"mí"}, {"conmigo"}),
        }
        for (language, topic, split), entry in roles.inventory().items():
            for terms in cues[language]:
                with self.subTest(language=language, topic=topic, split=split, terms=terms):
                    rates = {
                        sum(bool(terms.intersection(overlap.words(p))) for p in patterns)
                        for patterns in zip(*entry["frames"], strict=True)
                    }
                    self.assertEqual(len(rates), 1)

    def test_lowercase_lookup_needs_more_than_the_previous_word(self):
        for (language, topic, split), entry in roles.inventory().items():
            if topic != "parcel":
                continue
            same_prefix = 0
            for sensitive, ordinary in entry["frames"]:
                a, b = (x.partition("@")[0] for x in (sensitive, ordinary))
                with self.subTest(language=language, split=split, sensitive=sensitive):
                    self.assertTrue(overlap.words(a))
                    self.assertEqual(overlap.words(a)[-1], overlap.words(b)[-1])
                    same_prefix += a == b
            self.assertGreaterEqual(4 * same_prefix, 3 * len(entry["frames"]))

    def test_hyphenated_age_and_space_variant_count_as_the_same_number(self):
        entry = deepcopy(roles.inventory()["en", "age", "train"])
        entry["values"][4] = entry["values"][0].replace("-", " ")
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "roles.jsonl"
            file.write_text(json.dumps(entry), encoding="utf-8")
            with self.assertRaisesRegex(Reject, "role_age"):
                roles.inventory(file)

    def test_canonical_multiword_leaks(self):
        r = {"text": "Someone wrote tréinta y dos.", "focus": {"start": 14, "end": 27}}
        self.assertEqual(roles.focus(r), "tréinta y dos")
        for bad in ("Treinta-y-dos!", "She wrote treinta y dos."):
            with self.assertRaisesRegex(ValueError, "role focus|role context"):
                role_overlap.separate([r], [bad])
        with self.assertRaisesRegex(ValueError, "role context"):
            role_overlap.separate([r], ["Someone, wrote TREINTA y something"])

    def test_broken_group_or_focus(self):
        batch = next(g for g in roles.siblings(self.split["train"]) if len(g) == 3)
        altered = deepcopy(batch)
        altered[1]["focus"]["end"] -= 1
        for bad in (batch[:-1], list(reversed(batch)), altered):
            with self.assertRaisesRegex(Reject, "role_siblings"):
                list(roles.siblings(bad))

    def test_no_unreviewed_substitutions(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.jsonl"
            path.write_bytes(roles.LEDGER.read_bytes() + b"\n")
            with self.assertRaisesRegex(Reject, "review_digest"):
                roles.reviewed(path)
            data = roles.DATA.read_text(encoding="utf-8")
            self.assertIn("was my age back", data)
            path.write_text(
                data.replace("was my age back", "was my own age back", 1), encoding="utf-8"
            )
            with self.assertRaisesRegex(Reject, "role_review"):
                roles.reviewed(data=path)
            first, *others = data.splitlines()
            v = json.loads(first)
            v["frames"][0][1] = v["frames"][0][1].replace("@", "omitted")
            path.write_text("\n".join([json.dumps(v), *others]), encoding="utf-8")
            with self.assertRaisesRegex(Reject, "role_frame"):
                roles.inventory(path)
