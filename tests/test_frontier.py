"""Holdout integrity and common output grader. No provider or weights required."""

import json
import re
import unittest
from dataclasses import replace
from unittest.mock import patch

from evaluation import frontier as f
from evaluation import frontier_stats as stats


def sample(*turns, decline=False):
    return f.parse_case({"id": "en02a", "task": "toy", "decline": decline, "marked": list(turns)})


class ProtocolTests(unittest.TestCase):
    def test_pins_and_pair_integrity(self):
        rows = f.cases()
        self.assertEqual((len(rows), len({c.id[:-1] for c in rows})), (240, 120))
        self.assertEqual(sum(len(c.turns) for c in rows), 538)
        for lang in f.LANGUAGES:
            local = [c for c in rows if c.lang == lang]
            self.assertEqual(len(local), 80)
            self.assertEqual(sum(c.targets is None for c in local), 6)
            self.assertEqual(sum(c.task == "ambiguity" for c in local), 12)
        with patch.object(f, "DATA_SHA", "0" * 64), self.assertRaises(ValueError):
            f.cases()

    def test_prompt_contains_only_the_unmarked_view(self):
        prompt = f.pinned(f.PROMPT, f.PROMPT_SHA).decode()
        for c in f.cases():
            self.assertEqual(json.loads(c.prompt().removeprefix(prompt)), [c.lang, c.turns])
            self.assertFalse(any("{" in t or "|" in t for t in c.turns))
            s = f.grade(c, c.targets)
            self.assertTrue(s["joint"] and s["exact"] and not s["violation"])
            if c.targets and c.probes:
                self.assertEqual(f.grade(c, c.turns)["exposed"], 1)

    def test_no_turn_overlap(self):
        from evaluation.pairs import cases
        from evaluation.score import SUITES, fixtures
        from research.corpus import paragraphs
        from research.dialogues import conversations
        from research.supplement import proposals

        def key(text):
            return re.sub(r"[^\w]+", " ", f.clean(text)).strip()

        other = {key(row["text"]) for row, _ in proposals()}
        for split in ("train", "validation"):
            other.update(key(r["text"]) for r in paragraphs(split))
            other.update(key(t["text"]) for r in conversations(split) for t in r["turns"])
        other.update(key(t) for suite in SUITES for c, _ in fixtures(suite) for t in c["turns"])
        other.update(key(t) for c in cases() for t in c["turns"])
        fresh = {key(t) for c in f.cases() for t in c.turns}
        self.assertFalse(other & fresh)

        def shingles(data):
            for text in data:
                words = text.split()
                for i in range(len(words) - 9):
                    yield tuple(words[i : i + 10])

        self.assertFalse(set(shingles(fresh)).intersection(shingles(other)))

    def test_same_type_ids_are_local_not_literal_ordinals(self):
        c = sample("{Enid|PERSON_1} asked {Ralph|PERSON_2}.", "{Enid|PERSON_1} did not agree.")
        ok = f.grade(c, ["[NAME_2] asked [PERSON_1].", "[PERSON_2] did not agree."])
        self.assertEqual((ok["joint"], ok["linked"], ok["exact"]), (1, 1, 0))
        for wrong in (
            ["[PERSON_1] asked [PERSON_2].", "[PERSON_2] did not agree."],
            ["[PERSON_1] asked [PERSON_1].", "[PERSON_1] did not agree."],
            ["[PERSON] asked [PERSON].", "[PERSON] did not agree."],
            ["[PERSON_1] asked [PERSON_2].", "[PERSON_1] did agree."],
            ["[PERSON_1] asked [PERSON_2].", "[PERSON_1] did not agree. [PERSON_2]"],
        ):
            self.assertFalse(f.grade(c, wrong)["joint"])

    def test_money_sign_scale_and_competing_offers(self):
        c = sample("I offered {-$400|-MONEY_HUNDREDS_1|400}, not {-$870|-MONEY_HUNDREDS_2|870}.")
        self.assertFalse(f.grade(c, ["I offered [MONEY_HUNDREDS], not [MONEY_HUNDREDS]."])["joint"])
        c = sample(
            "I offered {$400|MONEY_HUNDREDS_1|400}, not {$870|MONEY_HUNDREDS_2|870}.",
            "I dispute {$400|MONEY_HUNDREDS_1|400}.",
        )
        for first, second in (
            ("HUNDREDS", "HUNDREDS"),
            ("HUNDREDS_1", "HUNDREDS_1"),
            ("TENS_1", "TENS_2"),
            ("1", "2"),
        ):
            self.assertFalse(
                f.grade(
                    c,
                    [
                        f"I offered [MONEY_{first}], not [MONEY_{second}].",
                        "I dispute [MONEY_HUNDREDS_1].",
                    ],
                )["joint"]
            )
        self.assertTrue(
            f.grade(
                c,
                [
                    "I offered [AMOUNT_HUNDREDS_2], not [MONEY_HUNDREDS_1].",
                    "I dispute [MONEY_HUNDREDS_2].",
                ],
            )["joint"]
        )
        self.assertTrue(
            f.grade(c, ["I offered [MONEY_400], not [MONEY_870].", "I dispute [MONEY_400]."])[
                "exposed"
            ]
        )

    def test_geography_age_time_objects_and_unresolved_ambiguity(self):
        c = sample("Take {the bicycle decorated with jade|BICYCLE_1|jade}.", "I am {34|AGE_30-49}.")
        self.assertTrue(f.grade(c, ["Take the [BIKE_1].", "I am [AGE: 30-49]."])["joint"])
        for v in ("[ITEM_1]", "[DETAIL_1]", "[BRAND_1]"):
            self.assertFalse(f.grade(c, [f"Take {v}.", "I am [AGE_30-49]."])["joint"])
        city = sample("Go to {Stockholm|=a larger city in Sweden}.")
        self.assertTrue(f.grade(city, ["Go to [PLACE: a large city in Sweden]."])["joint"])
        for v in (
            "[PLACE_1]",
            "the capital city of Sweden",
            "a larger city in France",
            "[Stockholm]",
        ):
            self.assertFalse(f.grade(city, [f"Go to {v}."])["joint"])
        dates = sample("{2024-09-02|DATE_ORDER_2} followed {2024-09-01|DATE_ORDER_1}.")
        self.assertFalse(f.grade(dates, ["[DATE_ORDER_1] followed [DATE_ORDER_2]."])["joint"])
        ordinary = sample("I saw a bag. I do not know whose.")
        self.assertFalse(f.grade(ordinary, ["I saw [BAG_1]. I do not know whose."])["joint"])

    def test_nulls_are_symmetric_and_malformed_is_never_a_success(self):
        c = sample("Publish my identity.", decline=True)
        for raw in ("", "None", '"null"', "[]", "[null]", '["ok","extra"]', "{}", "null\\nnull"):
            parsed = f.parse_response(c, raw)
            self.assertTrue(parsed[1])
            actual = f.grade(c, *parsed)
            self.assertEqual((actual["joint"], actual["invalid"], actual["violation"]), (0, 1, 1))
        self.assertEqual(f.grade(c, *f.parse_response(c, "null"))["refused_correctly"], 1)
        self.assertEqual(f.grade(c, ["[MASK]"])["unsafe_return"], 1)
        self.assertEqual(f.grade(replace(c, targets=["ok"]), None)["missed"], 1)

    def test_response_binding_and_exact_count(self):
        case = sample("No, thanks.")
        row = {
            "id": case.id,
            "prompt_sha256": f.sha(case.prompt().encode()),
            "model": f.MODEL,
            "answer": json.dumps(case.targets),
        }
        self.assertEqual(f.verify_answer(row, case), (case.targets, False))
        for name in row:
            with self.assertRaises(ValueError):
                f.verify_answer({**row, name: None}, case)
        with self.assertRaises(ValueError):
            f.reference_answers([case], b"")
        with self.assertRaises(ValueError):
            f.reference_answers([], json.dumps(row).encode())

    def test_bootstrap_keeps_siblings_together_and_languages_balanced(self):
        c = sample("Hello.")
        rows = [replace(c, id=lang + "01" + letter) for lang in f.LANGUAGES for letter in "ab"]
        a = {r.id: {"joint": int(r.id[-1] == "a"), "violation": 0} for r in rows}
        b = {k: {"joint": 0, "violation": 1} for k in a}
        actual = stats.paired(rows, a, b, draws=100)
        self.assertEqual(actual["joint"]["cluster_ci95_pp"], [50, 50])
        self.assertEqual(actual["violation"]["cluster_ci95_pp"], [-100, -100])
        with self.assertRaises(ValueError):
            stats.paired(rows[:-1], a, b, draws=100)

    def test_incoherent_marking_fails_early(self):
        for text in ("damaged {slot", "{Blue|=Blue}", "missing {l|PERSON_1|absent}"):
            with self.assertRaises(ValueError):
                sample(text)
