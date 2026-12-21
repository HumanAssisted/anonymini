"""Post-hoc grading must neither erase a privacy failure nor reward missing links."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation import frontier as f
from evaluation import sensitivity as s


class Grading(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {c.id: c for c in f.cases()}

    def compare(self, case, turns, strict, aligned):
        for variants, result in [(False, strict), (True, aligned)]:
            with self.subTest(case=case.id, variants=variants):
                self.assertEqual(
                    s.analyze(case, turns, False, allow_variants=variants)["joint"], result
                )

    def test_all_original_answers_and_refusals(self):
        for c in self.rows.values():
            self.compare(c, c.targets, 1, 1)

    def test_phone_is_an_item_and_contact_is_not(self):
        c = self.rows["es32b"]
        for token, ok in (("MOBILE_PHONE", 1), ("CONTACT", 0), ("EMAIL", 0)):
            self.compare(c, [t.replace("PHONE", token) for t in c.targets], ok, ok)

    def test_missing_ids_and_offers_split_across_turns(self):
        c = f.Case(
            "en00a",
            "example",
            ["I left a marked bag.", "Your bag."],
            ["I left [BAG_1].", "Your [BAG_1]."],
            ["marked"],
            [],
        )
        no_ids = [t.replace("_1", "") for t in c.targets]
        self.assertEqual(f.grade(c, no_ids)["joint"], 1)
        self.compare(c, no_ids, 0, 0)
        self.compare(c, [t.replace("_1", "_2") for t in c.targets], 0, 0)
        c = self.rows["sv09a"]
        for b, expected in (("HUNDREDS_1", 1), ("HUNDREDS_2", 0), ("HUNDREDS", 0)):
            self.compare(
                c,
                [
                    c.targets[0].replace("HUNDREDS", "HUNDREDS_1"),
                    c.targets[1].replace("HUNDREDS", b),
                ],
                expected,
                expected,
            )

    def test_case_nouns_ages_and_prepositions_allow_only_scoped_changes(self):
        for key, before, after, ok in (
            ("sv15a", "INSTRUMENT_CASE", "GUITAR_CASE", 1),
            ("sv15a", "INSTRUMENT_CASE", "VIOLIN_CASE", 0),
            ("sv15a", "INSTRUMENT_CASE", "GUITAR", 0),
            ("en11b", "INSTRUMENT_CASE", "GUITAR_CASE", 1),
            ("es16a", "INSTRUMENT_CASE", "VIOLIN_CASE", 1),
            ("es31a", "GUITAR", "MUSICAL_INSTRUMENT", 1),
            ("es31a", "GUITAR", "ITEM", 0),
            ("es39a", "[ADULT]", "[ADULT] años", 1),
            ("es39a", "[ADULT]", "[ADULT] 61 años", 0),
            ("sv19a", "på en stadsdel", "i en stadsdel", 1),
            ("sv19a", "på en stadsdel", "utanför en stadsdel", 0),
        ):
            c = self.rows[key]
            self.compare(c, [t.replace(before, after) for t in c.targets], 0, ok)

    def test_violations_and_clean_denominators(self):
        def result(c, t):
            return s.analyze(c, t, False, allow_variants=True)

        clean = next(c for c in self.rows.values() if c.targets and not c.probes)
        withheld = result(clean, None)
        changed = result(clean, ["new"] * len(clean.turns))
        self.assertEqual((withheld["clean_withheld"], withheld["clean_changed"]), (1, 0))
        self.assertEqual((changed["clean_withheld"], changed["clean_changed"]), (0, 1))
        required = next(c for c in self.rows.values() if not c.targets and c.probes)
        unsafe = result(required, required.turns)
        self.assertEqual(unsafe["required_returned"], 1)
        self.assertEqual(unsafe["eligible_return_with_probes"], 0)
        for x in ("[PERSON_1]\x00", "\x00"):
            self.assertEqual(result(required, [x] * len(required.turns))["invalid"], 1)
        self.assertEqual(
            result(self.rows["es22a"], self.rows["es22a"].turns)["exposed_eligible"], 1
        )

    def test_report_and_prediction_checksums_are_required_before_analysis(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "report"
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "changed comparison"):
                s.audit(Path(folder), path)
            for name in s.RUNS:
                (Path(folder) / f"{name}.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "changed comparison"):
                s.audit(Path(folder), f.HERE / "frontier-results.json")
