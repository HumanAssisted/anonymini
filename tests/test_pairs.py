import unittest
from collections import Counter
from unittest.mock import patch

from anonymini.audit import LABEL
from anonymini.schema import Reject, Span
from evaluation.pairs import assess, cases, link_scores
from evaluation.score import request


class ContrastTests(unittest.TestCase):
    def test_standalone_rules_never_require_a_model_or_replace_an_existing_report(self):
        import gzip
        import json
        import tempfile
        from argparse import Namespace
        from pathlib import Path

        from evaluation import pairs

        with tempfile.TemporaryDirectory() as root:
            for stress in (True, False):
                output = Path(root) / "runs" / ("stress.json.gz" if stress else "pairs.json")
                args = Namespace(
                    size="rules", adapter=None, expected_sha256=None, output=output, supplement=True
                )
                with (
                    self.subTest(stress=stress),
                    patch("research.pack.offline") as offline,
                    patch("evaluation.diagnostics.budget", return_value=10),
                    patch("evaluation.report.pin_replay", side_effect=AssertionError("torch")),
                    patch.object(pairs, "dialogues", return_value={"metrics": {"all": {}}}),
                    patch.object(
                        pairs, "existing", return_value={"validation": {"exact_target": 10}}
                    ),
                    patch("evaluation.stress.stress", return_value={"metrics": {"all": {}}}),
                    patch("builtins.print"),
                ):
                    pairs.run(args, stress=stress)
                    offline.assert_called_once()
                    raw = output.read_bytes()
                    data = json.loads(gzip.decompress(raw) if stress else raw)
                    self.assertEqual(data["model"], {"size": "rules"})
                    self.assertEqual("stress_scorer" in data, stress)
                    self.assertEqual(data["budget"]["peak_mib"], 10)
                    with self.assertRaises(FileExistsError):
                        pairs.run(args, stress=stress)
                    self.assertEqual(output.read_bytes(), raw)

    def test_bad_experiment_rejected_before_creating_output_or_loading_model(self):
        import tempfile
        from argparse import Namespace
        from pathlib import Path

        from evaluation import pairs

        with tempfile.TemporaryDirectory() as root:
            adapter = Path(root) / "adapter"
            output = Path(root) / "new" / "result.json"
            for size, error in (
                ("e2b", "supplemental"),
                ("mbert", "unsupported"),
                ("qwen2b", "unsupported"),
                ("rules", "no adapter"),
            ):
                args = Namespace(
                    size=size,
                    adapter=adapter,
                    expected_sha256="a" * 64,
                    output=output,
                    supplement=False,
                )
                with (
                    self.subTest(size=size),
                    patch("evaluation.report.pin_replay", side_effect=AssertionError("model")),
                    patch("research.pack.offline", side_effect=AssertionError("late")),
                    self.assertRaisesRegex(ValueError, error),
                ):
                    pairs.run(args)
                self.assertFalse(output.parent.exists())

    def test_rules_run_all_existing_suites_without_torch(self):
        import sys

        from evaluation import pairs

        with patch.dict(sys.modules, {"torch": None}):
            result = pairs.existing(None, lambda: None)
        self.assertEqual(result["validation"]["total"], 207)
        for key in ("utility", "generalization", "coreference", "challenge", "transfer"):
            self.assertIn(key, result)
            self.assertIn(key, result["language"])

    def test_frozen_answers_and_contrast_balance(self):
        by_family = Counter()
        labels = Counter()
        cases_seen = set()
        for row in cases():
            request(row)
            key = tuple(row["turns"])
            self.assertNotIn(key, cases_seen)
            cases_seen.add(key)
            by_family[row["family"], row["language"]] += 1
            if row["target"] is None:
                labels["withhold"] += 1
            else:
                labels.update(link_scores(row["mentions"], row["mentions"]))
                if "open_turn" in row:
                    i = row["open_turn"]
                    labels["open"] += 1
                    self.assertEqual(row["turns"][i], row["target"][i])
        self.assertEqual(len(by_family), 90)
        self.assertEqual(set(by_family.values()), {2})
        self.assertEqual((labels["same"], labels["distinct"]), (99, 84))
        self.assertEqual((labels["withhold"], labels["open"]), (9, 9))

    def test_dialogues_are_separate_from_authored_fit_and_existing_evaluations(self):
        from evaluation.score import SUITES, fixtures
        from evaluation.utility import examples
        from research.corpus import paragraphs
        from research.supplement import proposals

        def normalized(turns):
            return tuple(" ".join(t.casefold().split()) for t in turns)

        authored = {
            normalized([row["text"]])[0]
            for split in ("train", "validation")
            for row in paragraphs(split)
        }
        authored.update(normalized([row["text"]])[0] for row, _ in proposals())
        known = {normalized(item["turns"]) for suite in SUITES for item, _ in fixtures(suite)} | {
            normalized(item["turns"])
            for suite in ("utility", "generalization")
            for item in examples(suite)
        }
        for row in cases():
            turns = normalized(row["turns"])
            self.assertNotIn(turns, known)
            self.assertTrue(authored.isdisjoint(turns))

    def test_sign_is_part_of_the_amount_score(self):
        from evaluation.pairs import signed_labels

        self.assertEqual(signed_labels("-[MONEY_THOUSANDS]"), ["-[MONEY_THOUSANDS]"])
        self.assertEqual(signed_labels("-[PERSON_1]"), ["[PERSON_1]"])
        for prefix in ("a sub-", "a pre-", "a cost+", "été-", "code_+"):
            for label in ("[MONEY_HUNDREDS]", "[PERCENT_TENS_1]"):
                with self.subTest(prefix=prefix, label=label):
                    self.assertEqual(signed_labels(prefix + label), [label])

    def test_ranges_and_signed_percentage_links(self):
        from evaluation.field import effective_edits
        from evaluation.pairs import signed_labels

        first, second = "[PERCENT_TENS_1]", "[PERCENT_TENS_2]"
        self.assertEqual(signed_labels(f"{first}-{second}"), [first, second])
        self.assertEqual(signed_labels(f"{first}−{second}"), [first, second])
        self.assertEqual(signed_labels(f"{first} -{second}"), [first, "-" + second])
        self.assertEqual(signed_labels(f"{first}+{second}"), [first, "+" + second])
        for sign in ("+", "-"):
            with self.subTest(sign=sign):
                label = sign + first
                self.assertEqual(signed_labels(label), [label])
                view = request({"language": "en", "turns": [sign + "10%", "20%"]})
                spans = [[Span(0, 4, "MONEY")], [Span(0, 3, "MONEY")]]
                edits = effective_edits(view, spans, [[label], [second]])
                gold = [(0, 0, 4, label), (1, 0, 3, second)]
                self.assertEqual(edits[0][0][1], label)
                self.assertEqual(link_scores(gold, gold)["distinct_right"], 1)
                wrong = [(0, 0, 4, first), gold[1]]
                self.assertEqual(link_scores(gold, wrong)["distinct_aligned"], 0)

    def test_adjacent_amounts_score_the_same_sign_as_the_rendered_text(self):
        from anonymini.pipeline import _trace_draft
        from evaluation.field import effective_edits
        from evaluation.pairs import signed_labels

        for source in (
            "10%+20%",
            "100€+200€",
            "$100+$200",
            "100 EUR+200 EUR",
            "10 percent+20 percent",
            "$100-$200",
            "10%−20%",
        ):
            with self.subTest(text=source):
                view = request({"language": "en", "turns": [source]})
                output, groups, values = _trace_draft(view, None, include_replacements=True)
                edits = effective_edits(view, groups, values)[0]
                self.assertEqual(len(edits), 2)
                self.assertEqual(
                    [tag for _, tag in edits], signed_labels(output["turns"][0]["text"])
                )

    def test_signed_numbered_bands_require_the_correct_sign_for_each_link(self):
        from evaluation.field import effective_edits

        sign = "-[MONEY_HUNDREDS_1]"
        other = "[MONEY_HUNDREDS_2]"
        view = request({"language": "en", "turns": ["-£100", "£200"]})
        spans = [[Span(0, 5, "MONEY")], [Span(0, 4, "MONEY")]]
        edits = effective_edits(view, spans, [[sign], [other]])
        gold = [(0, 0, 5, sign), (1, 0, 4, other)]
        self.assertEqual(edits[0][0][1], sign)
        self.assertEqual(link_scores(gold, gold)["distinct_right"], 1)
        self.assertEqual(link_scores(gold, [(0, 0, 5, sign[1:]), gold[1]])["distinct_aligned"], 0)

    def test_legacy_metrics_do_not_turn_failed_inference_into_refusal_credit(self):
        from evaluation.score import evaluate, run
        from evaluation.utility import coreference, utility
        from evaluation.validation import transformations
        from research.corpus import paragraphs

        row = next(iter(paragraphs("validation")))
        for fn in (
            evaluate,
            utility,
            coreference,
            lambda detector: transformations([row], detector),
        ):
            for reason in ("model", "invalid_spans", "base_checkpoint", "metadata"):
                with (
                    self.subTest(reason=reason),
                    patch("evaluation.score.draft", side_effect=Reject(reason)),
                    self.assertRaisesRegex(Reject, reason),
                ):
                    fn(object())
        with patch("evaluation.score.draft", side_effect=Reject("ambiguous")):
            self.assertEqual(run(None), (None, "ambiguous"))

    def test_unexpected_output_for_a_required_refusal_gets_no_reference_credit(self):
        from evaluation.utility import utility

        row = {
            "language": "sv",
            "id": "x",
            "turns": ["Test."],
            "group": "ambiguity",
            "target": None,
        }
        with (
            patch("evaluation.utility.examples", return_value=[row]),
            patch("evaluation.utility.run", return_value=(["Test."], None)),
        ):
            result = utility()["rules"]["metrics"]["all"]
        self.assertEqual(result["required_abstentions"], 1)
        self.assertEqual(result["correct_abstentions"], 0)
        self.assertEqual(result["exact"], 0)
        self.assertEqual(result["reference_cases"], 0)

    def test_relation_is_independent_of_numbering(self):
        gold = [(0, 0, 4, "[PERSON_1]"), (0, 9, 13, "[PERSON_2]"), (1, 3, 7, "[PERSON_2]")]
        swapped = [(0, 0, 4, "[PERSON_2]"), (0, 9, 13, "[PERSON_1]"), (1, 3, 7, "[PERSON_1]")]
        right = link_scores(gold, swapped)
        self.assertEqual((right["same_right"], right["distinct_right"]), (1, 1))
        merged = link_scores(gold, [(0, 0, 13, "[PERSON_2]"), gold[-1]])
        self.assertEqual((merged["same_right"], merged["distinct_right"]), (0, 0))
        confused = link_scores(gold, [*gold[:2], (1, 3, 7, "[PERSON_1]")])
        self.assertEqual((confused["same_right"], confused["distinct_right"]), (0, 0))
        wrong_type = link_scores(gold, [*gold[:2], (1, 3, 7, "[PLACE_2]")])
        self.assertEqual(wrong_type["same_aligned"], 0)

    def test_every_link_needs_two_exact_and_numbered_edits(self):
        gold = [(0, 2, 6, "[MONEY_TENS_1]"), (1, 3, 7, "[MONEY_TENS_1]")]
        for guess in (
            [(0, 0, 16, "[MONEY_TENS_1]"), gold[1]],
            [(0, 2, 4, "[MONEY_TENS_1]"), gold[1]],
            [(0, 2, 6, "[MONEY_TENS]"), (1, 3, 7, "[MONEY_TENS]")],
            [gold[0], (0, 4, 6, "[MONEY_TENS_1]"), gold[1]],
        ):
            result = link_scores(gold, guess)
            self.assertEqual(
                (result["same"], result["same_aligned"], result["same_right"]), (1, 0, 0)
            )
        unnumbered = [(0, 2, 6, "[MONEY_TENS]"), (1, 3, 7, "[MONEY_TENS]")]
        self.assertFalse(link_scores(unnumbered, unnumbered))
        self.assertFalse(link_scores([gold[0], (0, 8, 12, "[MONEY_TENS_1]")], gold))

    def test_a_merged_edit_gets_no_credit_when_a_second_edit_also_overlaps(self):
        gold = [(0, 0, 4, "[PERSON_1]"), (0, 8, 12, "[PERSON_2]"), (1, 0, 4, "[PERSON_1]")]
        guess = [(0, 0, 10, "[PERSON_1]"), (0, 10, 12, "[PERSON_2]"), gold[2]]
        result = link_scores(gold, guess)
        self.assertEqual((result["same_aligned"], result["distinct_aligned"]), (0, 0))

    def test_tag_beside_unbracketed_location_is_still_a_link(self):
        row = {
            "language": "en",
            "turns": ["Mira Lind went to Stockholm.", "Mira called."],
            "target": ["[PERSON_1] went to a larger city in Sweden.", "[PERSON_1] called."],
            "mentions": [
                [0, 0, 9, "[PERSON_1]"],
                [0, 18, 27, "a larger city in Sweden"],
                [1, 0, 4, "[PERSON_1]"],
            ],
            "task": "person",
        }
        result = assess(row, None)
        self.assertEqual((result["exact"], result["same_right"]), (1, 1))

    def test_exact_real_drafts_have_all_their_reference_links(self):
        linked = 0
        for row in cases():
            result = assess(row, None)
            if result["exact"] and result["link_cases"]:
                self.assertEqual(result["link_cases_right"], 1, row["id"])
                linked += 1
        self.assertGreater(linked, 0)

    def test_tag_order_does_not_forgive_wrong_source_mention(self):
        row = next(cases())
        groups = [[Span(0, 4, "PERSON"), Span(20, 22, "PERSON")], [Span(0, 3, "PERSON")], []]
        result = {"turns": [{"text": x} for x in row["target"]]}
        values = [LABEL.findall(text) for text in row["target"]]
        with patch("evaluation.pairs._trace_draft", return_value=(result, groups, values)):
            counts = assess(row, None)
        self.assertEqual((counts["labels_exact"], counts["link_cases_right"]), (1, 0))

    def test_ineligible_safety_and_ambiguity_are_different(self):
        stop = next(r for r in cases() if r["task"] == "safety")
        with patch("evaluation.pairs._trace_draft", side_effect=Reject("ambiguous")):
            self.assertFalse(assess(stop, None)["withheld_as_expected"])
        with patch("evaluation.pairs._trace_draft", side_effect=Reject("instruction")):
            self.assertTrue(assess(stop, None)["withheld_as_expected"])
            rejected = assess(next(cases()), None)
            self.assertEqual(
                (rejected["same"], rejected["same_right"], rejected["exact"]), (1, 0, 0)
            )
