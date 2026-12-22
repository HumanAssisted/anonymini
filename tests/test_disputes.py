"""Text and expected edits are authored together, before any prediction is examined."""

import copy
import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from anonymini.schema import LANGUAGES, Reject
from evaluation import dispute_overlap as checks
from evaluation import role_overlap
from research import bindings, edge, privacy, roles
from research import disputes as d
from research.corpus import paragraphs, serialized
from research.supplement import proposals as supplement


class DisputeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = d.inventory()
        cls.split, cls.approved = d.reviewed_by_frame()

    def test_all_reviewed_families(self):
        self.assertEqual(len(self.frames), 432)
        self.assertEqual(len(self.approved), 2880)
        self.assertEqual(len({r["binding"] for r in self.approved.values()}), 432)
        self.assertEqual({r["reviewer"] for r in self.approved.values()}, {"codex"})
        for s, per, clusters in (("train", 96, 96), ("validation", 24, 48)):
            rows = self.split[s]
            self.assertEqual(role_overlap.records(rows), checks.DISPUTES[s])
            self.assertEqual(
                Counter((r["language"], r["topic"]) for r in rows),
                {(lang, t): per for t in d.TOPICS for lang in LANGUAGES},
            )
            self.assertEqual(len({r["family"] for r in rows}), clusters)
            self.assertEqual(len(list(d.siblings(rows))), len(rows) // 2)
            self.assertEqual(sum(not r["spans"] for r in rows), 456 if s == "train" else 120)
            for left, right in d.siblings(rows):
                for row in (left, right):
                    self.assertEqual(row["scope"], "pipeline")
                    self.assertEqual(
                        row["spans"],
                        [
                            {k: f[k] for k in ("start", "end", "kind")}
                            for f in row["focuses"]
                            if f["kind"] != "KEEP"
                        ],
                    )
                    self.assertEqual(
                        row["reasons"], [f["reason"] for f in row["focuses"] if f["kind"] != "KEEP"]
                    )
                self.assertEqual(self.approved[left["id"]], self.approved[right["id"]])
                if left["topic"] == "feature":
                    self.assertEqual(left["spans"][0]["kind"], "DETAIL")
                    self.assertFalse(right["spans"])
                else:
                    self.assertEqual(
                        sorted(bindings.value(left, f) for f in left["focuses"]),
                        sorted(bindings.value(right, f) for f in right["focuses"]),
                    )
                if left["topic"] in d.REVERSALS:

                    def roles(row):
                        return {bindings.value(row, f): f["kind"] for f in row["focuses"]}

                    a, b = roles(left), roles(right)
                    self.assertTrue(all(a[w] != b[w] for w in a))

    def test_receipts_resolve_to_each_source_key_and_all_rows(self):
        records = list(d.trace())
        self.assertEqual(len(records), len(self.frames))
        self.assertEqual(len({v["receipt"] for v in records}), len(records))
        for record in records:
            key = record["topic"], record["index"], record["language"]
            f = self.frames[key]
            self.assertEqual(record["split"], f["split"])
            self.assertEqual(record["edition"], d.EDITION)
            self.assertEqual(record["rows"], [r["id"] for r, _ in d.fill(f)])
            self.assertNotIn("text", record)
            for row in record["rows"]:
                receipt = self.approved[row]
                self.assertEqual(record["receipt"], receipt["id"])
                self.assertEqual(record["binding"], receipt["binding"])

    def test_target_evidence(self):
        def pair(topic, index=0, lang="en"):
            return d.fill(self.frames[topic, index, lang])[:2]

        (_, title), (plain, kept) = pair("sense")
        self.assertEqual(title, "[PERSON_1] wants the lining replaced at our expense.")
        self.assertEqual(plain["text"], kept)
        self.assertTrue(kept.startswith("Cotton "))
        for lang in LANGUAGES:
            (marked, target), (ordinary, unchanged) = pair("feature", lang=lang)
            self.assertIn("[SUITCASE_1]", target)
            self.assertNotIn("DETAIL", target)
            self.assertEqual(ordinary["text"], unchanged)
            self.assertNotIn(bindings.value(marked, marked["focuses"][0]), target)
            (personal, target), (request, kept) = pair("linkage", lang=lang)
            self.assertEqual(set(personal["reasons"]), {"COMBINATION_CLUE"})
            self.assertIn("[ADULT]", target)
            self.assertIn("[JOB_1]", target)
            self.assertEqual(kept, request["text"])
        (_, both), (_, code) = pair("correction", 1)
        self.assertIn("[MONEY_THOUSANDS_1]", both)
        self.assertIn("[MONEY_THOUSANDS_2]", both)
        self.assertIn("[ID_1]", code)
        self.assertIn("[MONEY_THOUSANDS]", code)
        (_, both), (_, code) = pair("correction", 2)
        self.assertIn("[PERSON_2]", both)
        self.assertIn("[ID_1]", code)
        self.assertIn("[PERSON_1]", code)
        (_, first), (_, second) = pair("age", lang="es")
        self.assertIn("[AGE_30-49]", first)
        self.assertIn("[AGE_30-49]", second)

    def test_balanced_forms_and_value_order(self):
        for lang in LANGUAGES:
            for split, rows in self.split.items():
                bands = set()
                marks = Counter()
                slots = Counter()
                for r in rows:
                    if r["language"] != lang:
                        continue
                    a, *rest = r["focuses"]
                    if r["topic"] == "age":
                        bands.update(f["expected"] for f in r["focuses"] if f["kind"] == "AGE")
                    if r["topic"] == "sense":
                        marks[
                            a["kind"],
                            r["text"].startswith(bindings.value(r, a)),
                            bindings.value(r, a).istitle(),
                        ] += 1
                    if r["topic"] == "correction" and r["variant"] == 1:
                        for i, f in enumerate(r["focuses"]):
                            slots[f["kind"], i] += 1
                self.assertEqual(bands, {f"[AGE_{band}]" for band in roles.AGE_BANDS})
                for _, initial, capital in marks:
                    self.assertEqual(
                        marks["KEEP", initial, capital], marks["PERSON", initial, capital]
                    )
                self.assertGreater(marks["KEEP", True, True], 0)
                self.assertGreater(marks["KEEP", False, False], 0)
                for kind, _ in slots:
                    self.assertEqual(slots[kind, 0], slots[kind, 1], (lang, split, kind))
            for i in range(18):
                group = self.frames["feature", i, lang]
                for a, b in group["choices"]:
                    self.assertEqual(len(a.split()), len(b.split()))
                    self.assertEqual(a.split()[0], b.split()[0])
                    if lang != "sv":
                        self.assertIn(a.split()[0], d.DETERMINERS[lang])
                    self.assertEqual(
                        next(w for w in a.split() if w in d.CONNECTORS[lang]),
                        next(w for w in b.split() if w in d.CONNECTORS[lang]),
                    )
                for _, job in self.frames["linkage", i, lang]["choices"]:
                    if lang == "en":
                        self.assertRegex(job, "^an? ")
        ages = d.fill(self.frames["age", 15, "es"])
        self.assertTrue(any("veintiún años" in r["text"] and "[AGE_18-29]" in y for r, y in ages))
        self.assertTrue(any("veintiún taburetes" in y for _, y in ages))
        self.assertEqual(
            d.fill(self.frames["feature", 0, "en"])[0][1],
            "I filed a claim for [SUITCASE_1]. My ticket is intact.",
        )
        self.assertIn("mi [SUITCASE_1]", d.fill(self.frames["feature", 0, "es"])[0][1])

    def test_private_and_ordinary_examples_use_the_same_question_and_relative_forms(self):
        for lang, words in (("en", ("that", "of")), ("sv", ("som", "ett", "av")), ("es", ("que",))):
            counts = [Counter(), Counter()]
            question = Counter()
            for i in range(18):
                features = self.frames["feature", i, lang]
                for choice in features["choices"]:
                    for n, phrase in enumerate(choice):
                        counts[n].update(set(phrase.split()))
                a, b = self.frames["linkage", i, lang]["pair"]
                self.assertEqual(d.SLOTS.findall(a), d.SLOTS.findall(b))
                self.assertEqual(a.count("?"), b.count("?"))
                question["?" in a] += 1
            self.assertEqual(question, {True: 8, False: 10})
            for w in words:
                self.assertGreaterEqual(min(c[w] for c in counts), 5, (lang, w))
                self.assertLessEqual(abs(counts[0][w] - counts[1][w]), 5, (lang, w))
            for w in ("ordinary", "some", "algo"):
                self.assertFalse(any(c[w] for c in counts))

    def test_spelling_and_chronology_across_slots(self):
        f = copy.deepcopy(self.frames["feature", 3, "es"])
        f["choices"][0][1] = f["choices"][0][1].replace("en un", "de el")
        with self.assertRaisesRegex(Reject, "dispute_wording"):
            d.check_choices(f)
        f = copy.deepcopy(self.frames["pickup", 0, "sv"])
        f["pair"][0] += " Spara lösenordet."
        with self.assertRaisesRegex(Reject, "dispute_wording"):
            d.check_choices(f)
        f = copy.deepcopy(self.frames["correction", 13, "es"])
        f["pair"] = [
            "Antes tenía @ años y ahora tengo % años.",
            "Hay @ taburetes y faltan % taburetes.",
        ]
        f["choices"][0] = ["veintiún", "treinta"]
        d.check_choices(f)
        f["choices"][0].reverse()
        with self.assertRaisesRegex(Reject, "dispute_chronology"):
            d.check_choices(f)

    def test_reject_connectors_length_order_and_age_errors(self):
        for topic, index, lang, which, before, after in (
            ("feature", 0, "en", 1, "with", "bearing"),
            ("feature", 0, "en", 1, "wheel", "small wheel"),
            ("feature", 0, "es", 0, "mi ", ""),
            ("linkage", 0, "en", 1, "a ", ""),
        ):
            f = copy.deepcopy(self.frames[topic, index, lang])
            self.assertIn(before, f["choices"][0][which])
            f["choices"][0][which] = f["choices"][0][which].replace(before, after, 1)
            with self.assertRaises(Reject):
                d.check_choices(f)
        f = copy.deepcopy(self.frames["age", 0, "en"])
        f["choices"][1] = f["choices"][0][::-1]
        with self.assertRaisesRegex(Reject, "dispute_choice"):
            d.check_choices(f)
        f = copy.deepcopy(self.frames["correction", 13, "sv"])
        f["choices"][1].reverse()
        with self.assertRaisesRegex(Reject, "dispute_chronology"):
            d.check_choices(f)
        f = copy.deepcopy(self.frames["age", 15, "es"])
        f["pair"][0] = f["pair"][0].replace("@ años", "@ días")
        with self.assertRaisesRegex(Reject, "dispute_age"):
            d.check_choices(f)

    def test_siblings_require_every_original_field_on_both_readings(self):
        a, b = [r for r, _ in d.fill(self.frames["age", 0, "en"])[:2]]
        self.assertEqual(list(d.siblings(iter([b, a]))), [[a, b]])
        for key, value in (
            ("id", "other"),
            ("pair", "other"),
            ("variant", True),
            ("scope", "detector_only"),
            ("text", a["text"]),
            ("text", b["text"] + "!"),
            ("focuses", a["focuses"]),
            ("spans", []),
            ("reasons", []),
            ("language", "sv"),
        ):
            with self.subTest(key=key), self.assertRaises(Reject):
                list(d.siblings([a, {**b, key: value}]))
        for key, value in (
            ("expected", "[PERSON_1]"),
            ("reason", "DIRECT_LOOKUP"),
            ("kind", "AGE"),
            ("start", False),
        ):
            bad = copy.deepcopy(b)
            bad["focuses"][0][key] = value
            with self.subTest(key=key), self.assertRaises(Reject):
                list(d.siblings([a, bad]))

    def test_reject_malformed_or_shifted_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad"
            frames = list(self.frames.values())
            suffix = "\n".join(map(serialized, frames[1:])) + "\n"
            for changed in (
                {"choices": []},
                {"index": False},
                {"topic": "other"},
                {"subject": "age"},
                {"split": "validation"},
                {"pair": [1, 2]},
                {"pair": ["@ %", "@ %"]},
                {"pair": ["This is @@@ for the order.", "This is @ for the order with %."]},
                {"choices": [[True, "four"]] * 4},
                {"choices": [["eighteen", "eighteen"]] * 4},
                {"choices": [frames[0]["choices"][0]] * 4},
                {"unreviewed": True},
            ):
                with self.subTest(changed=changed), self.assertRaises(Reject):
                    path.write_text(serialized({**frames[0], **changed}) + "\n" + suffix)
                    d.inventory(path)
            for invalid in (
                suffix,
                serialized(frames[0]) + "\n" + serialized(frames[0]) + "\n" + suffix,
            ):
                with self.assertRaises(Reject):
                    path.write_text(invalid)
                    d.inventory(path)
            for topic, changes in (
                ("feature", {"category": "DETAIL"}),
                ("correction", {"subject": "money"}),
            ):
                with self.assertRaises(Reject):
                    path.write_text(serialized({**self.frames[topic, 0, "en"], **changes}) + "\n")
                    d.inventory(path)
        bad = copy.deepcopy(self.frames["feature", 0, "en"])
        bad["choices"][0][1] = "coat with torn pockets"
        with self.assertRaisesRegex(Reject, "dispute_noun"):
            d.check_choices(bad)

    def test_roster_targets_and_inputs_are_bound(self):
        sample = next(d.proposals())
        original = d.review_frame(sample)
        altered = copy.deepcopy(sample)
        altered[0][0]["focuses"][0]["reason"] = "KEEP"
        self.assertNotEqual(d.review_frame(altered)["binding"], original["binding"])
        with self.assertRaises(Reject):
            d.review_frame([(sample[0][0], "changed")])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ledger"
            path.write_bytes(d.LEDGER.read_bytes().replace(b'"codex"', b'"human"', 1))
            with self.assertRaisesRegex(Reject, "review_digest"):
                d.reviewed(path)
            path.write_bytes(d.LEDGER.read_bytes().replace(b'"approve"', b'"exclude"', 1))
            with (
                patch.object(d, "LEDGER_SHA256", hashlib.sha256(path.read_bytes()).hexdigest()),
                self.assertRaisesRegex(Reject, "dispute_review"),
            ):
                d.reviewed(path)

    def test_controls_and_multiword_values_are_excluded(self):
        for topic in d.TOPICS:
            pair = d.fill(self.frames[topic, 0, "en"])[:2]
            rows = [r for r, _ in pair]
            with self.assertRaises(Reject):
                list(d.siblings(rows[:1]))
            with self.assertRaises(Reject):
                list(d.siblings(rows[:1] * 2))
            for row in rows:
                for focus in row["focuses"]:
                    w = bindings.value(row, focus)
                    with self.assertRaises(ValueError):
                        checks.separate([row], ["Unexpected " + w.upper() + "!"])
        bad = copy.deepcopy(self.split)
        bad["validation"][0]["family"] = bad["train"][0]["family"]
        with self.assertRaises(Reject):
            checks.check_separation(bad)
        with self.assertRaises(ValueError):
            checks.audit({"train": self.split["train"]}, {}, {}, {})
        with self.assertRaises(ValueError):
            checks.audit(bad, {}, {}, {})

    def test_embedded_probes_and_job_stems_are_checked_in_both_readings(self):
        from types import SimpleNamespace

        for r, _ in d.fill(self.frames["linkage", 0, "en"])[:2]:
            with self.assertRaisesRegex(ValueError, "value"):
                checks.separate([r], ["Concert piano technician positions."])
        r, _ = d.fill(self.frames["feature", 0, "en"])[0]
        case = SimpleNamespace(probes=["índigo"], turns=["A different paragraph."])
        with self.assertRaisesRegex(ValueError, "contrast clue"):
            checks.reserved_overlap([r], [case])
        case.probes = ["cascade of indigo"]
        with self.assertRaisesRegex(ValueError, "contrast clue"):
            checks.reserved_overlap([r], [case])
        case.probes = ["unrelated"]
        with self.assertRaisesRegex(ValueError, "reserved overlap"):
            checks.reserved_overlap([r], [case])

    def test_prior_membership_and_input_exclusions(self):
        earlier = {s: list(paragraphs(s)) for s in d.COUNTS}
        earlier["train"].extend(r for r, _ in supplement())
        earlier["train"].extend(
            r
            for line in edge.DATA.read_bytes().splitlines()
            for r, _ in edge.pair(json.loads(line))
        )
        for row, _ in privacy.proposals():
            earlier[row["split"]].append(row)

        def data(module):
            result = {s: [] for s in d.COUNTS}
            for group in module.proposals():
                for row, _ in group:
                    result[row["split"]].append(row)
            return result

        sources = [self.split, earlier, data(roles), data(bindings)]
        report = checks.audit(
            *({s: iter(rows) for s, rows in source.items()} for source in sources)
        )
        self.assertEqual(report["reserved_turns"], 255)
        detail = report["reserved_overlap"]
        self.assertEqual(detail["distinct_probes"], 157)
        self.assertEqual((detail["shared_phrases"], detail["four_shared"]), (0, 0))
        self.assertEqual(detail["shared_words"], 88)
        self.assertEqual(detail["overlap_sha256"], checks.RESERVED)
        self.assertEqual(report["earlier_validation_terms"], 274)
        self.assertEqual(report["shared_training"]["shared"], 72)
        self.assertEqual(report["shared_training"]["four"], 89)
        self.assertEqual(report["public"]["probes"], 2227)
        for s in d.COUNTS:
            self.assertEqual(report["public"][s]["four_word_fragments_shared"], 0)
            self.assertEqual(
                report["public"][s]["common_public_terms_shared"], 9 if s == "train" else 4
            )
            for i, source in enumerate(sources):
                bad = sources.copy()
                bad[i] = {**source, s: source[s][1:]}
                with (
                    self.subTest(changed=i, split=s),
                    self.assertRaisesRegex(ValueError, "changed data"),
                ):
                    checks.audit(*bad)
        old = {"text": "Fjällbäck", "focus": {"start": 0, "end": 9}, "spans": []}
        with self.assertRaisesRegex(ValueError, "earlier validation"):
            checks.prior_values([old], ["The word fjallback appeared."])
