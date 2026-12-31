"""Gold spans test downstream behavior. A gold identity never enters the detector."""

import unittest
from unittest.mock import patch

from anonymini.schema import Reject, Span
from evaluation import attribution as study
from evaluation import pairs
from evaluation.objects import Replay, boundaries


class AttributionTests(unittest.TestCase):
    def test_validation_filter_excludes_training_and_post_selection_probes(self):
        with patch.object(study.objects, "cases", side_effect=AssertionError("post-selection")):
            result = study.compare(validation_only=True)
        self.assertEqual(result["all"]["rules"]["cases"], 24)
        self.assertEqual(result["all"], result["dialogues_validation"])
        self.assertNotIn("dialogues_train", result)

    def test_dialogue_controls_and_distinctive_unseen_objects(self):
        totals = study.compare()
        stats = totals["all"]
        self.assertEqual(set(stats), {"rules", "first", "full"})
        for method, values in stats.items():
            self.assertEqual(values["cases"], 240)
            self.assertEqual(values["marks"], 606)
            self.assertEqual(values["ambiguous"], 48)
            self.assertEqual(values["claim"], 72)
            self.assertEqual(values["link_cases"], 177)
            self.assertEqual(values["link_pairs"], 432)
            self.assertEqual(values["right"] + values["wrong_relation"], values["aligned"])
            self.assertEqual(values["aligned"] + values["unaligned"], values["link_pairs"])
            self.assertEqual(values["ambiguous_kept"], 48)
            self.assertEqual(values["claim_kept"], 72)
            self.assertEqual(values["ambiguous_returned"], 48)
            self.assertEqual(values["claim_returned"], 72)
            self.assertEqual(values["link_pairs_returned"], 432)
            self.assertEqual(values["controls_returned"], 24)
            self.assertEqual(values["untouched"] + values["overedited"], 24)
            self.assertGreater(values["within_distinct"], 0)
            self.assertEqual(totals["dialogues_train"][method]["cases"], 144)
            self.assertEqual(totals["dialogues_validation"][method]["cases"], 24)
            if method != "rules":
                self.assertEqual(values["right"], 432)
                self.assertEqual(values["exact"], 240)
                self.assertEqual(values["exposed"], 0)
            self.assertEqual(
                sum(totals[key][method]["marks"] for key in ("en", "sv", "es")), values["marks"]
            )

    def test_referents_do_not_escape_or_turn_a_pronoun_into_a_gold_edit(self):
        example = next(
            case
            for name, case in study.examples()
            if name == "dialogues_validation" and case.source.language == "en"
        )
        first, full = study.proposals(example)
        self.assertEqual(list(map(len, first)), [2, 0, 0])
        self.assertEqual(list(map(len, full)), [2, 1, 1])
        for mark in (m for group in full for m in group):
            self.assertIs(type(mark), Span)
            self.assertEqual(mark.kind, "PERSON")
        for _, case in study.examples():
            _, groups = study.proposals(case)
            for index, a, b, _ in case.preserve:
                self.assertFalse(any(s.start < b and s.end > a for s in groups[index]))

    def test_rejected_endpoint_is_unaligned_not_a_wrong_link_or_a_privacy_success(self):
        probe = next(
            p for name, p in study.examples() if name == "objects_craft" and len(p.mentions) == 2
        )
        first, _ = study.proposals(probe)
        source = {"turns": [t.text for t in probe.source.turns]}
        errors = [Reject("size") for _ in first]
        stats = study.measure(probe, Replay(source, errors))
        self.assertEqual(stats["refusal_size"], 1)
        self.assertGreater(stats["unaligned"], 0)
        self.assertEqual(stats["unaligned_refused"], stats["unaligned"])
        for key in (
            "link_cases_returned",
            "link_pairs_returned",
            "unaligned_returned",
            "claim_returned",
        ):
            self.assertEqual(stats[key], 0)
        for metric in (
            "exact",
            "aligned",
            "wrong_relation",
            "right",
            "claim_kept",
            "probed_returns",
        ):
            self.assertEqual(stats[metric], 0)
        self.assertEqual(boundaries(first, errors), {"anchors": 1, "raw_unscored": 1})

    def test_bare_financial_bands_are_not_first_mentions(self):
        case = next(
            p for _, p in study.examples() if any(m[3] == "[MONEY_HUNDREDS]" for m in p.mentions)
        )
        first, full = study.proposals(case)
        for i, a, b, tag in case.mentions:
            if tag == "[MONEY_HUNDREDS]":
                self.assertIn(Span(a, b, "MONEY"), full[i])
                self.assertNotIn(Span(a, b, "MONEY"), first[i])

    def test_returned_uncovered_phrase_and_wrong_relation_are_separate(self):
        probe = next(
            p for name, p in study.examples() if name == "objects_open" and len(p.mentions) == 2
        )
        with patch("evaluation.attribution._trace_draft") as trace:
            empty = [[] for _ in probe.source.turns]
            trace.return_value = (
                {"turns": [{"text": t.text} for t in probe.source.turns]},
                empty,
                empty,
            )
            result = study.measure(probe, None)
            self.assertEqual(result["incomplete"], 1)
            self.assertEqual(result["exposed"], 1)
            self.assertEqual(result["incomplete_without_probe_hit"], 0)
            with patch("evaluation.attribution.probe_hits", return_value=[]):
                self.assertEqual(study.measure(probe, None)["incomplete_without_probe_hit"], 1)
            self.assertGreater(result["unaligned"], 0)
            self.assertEqual(result["wrong_relation"], 0)
            _, full = study.proposals(probe)
            tag = probe.mentions[0][3].rsplit("_", 1)[0]
            labels = [
                [tag + ("_1]" if i == 0 else "_2]") for _ in spans] for i, spans in enumerate(full)
            ]
            output = [{"text": t} for t in probe.target]
            index = probe.mentions[-1][0]
            output[index]["text"] = output[index]["text"].replace(tag + "_1]", tag + "_2]")
            trace.return_value = ({"turns": output}, full, labels)
            result = study.measure(probe, None)
            self.assertEqual(result["incomplete"], 0)
            self.assertEqual(result["unaligned"], 0)
            self.assertEqual(result["wrong_relation"], 1)
            self.assertEqual(result["exact"], 0)

    def test_non_object_types_continuations_and_partial_views(self):
        for role in ("PERSON", "MONEY"):
            first = Span(1, 5, role)
            for detected, metric in (
                (first, "complete"),
                (Span(1, 4, role), "fragment"),
                (Span(0, 6, role), "overextended"),
                (Span(1, 4, "DETAIL"), "wrong_type"),
            ):
                self.assertEqual(
                    boundaries([[first]], [[detected]]), {"anchors": 1, "raw_" + metric: 1}
                )
            self.assertEqual(
                boundaries([[first], []], [[first], Reject("size")]),
                {"anchors": 1, "raw_unscored": 1},
            )
        self.assertEqual(
            boundaries([[Span(3, 6, "DETAIL")]], [[Span(0, 6, "DETAIL")]], ["my bag"]),
            {"anchors": 1, "raw_possessive": 1},
        )

    def test_repeated_feature_probes_are_distinct_from_common_nouns(self):
        from anonymini.audit import probe_hits
        from evaluation.objects import FOLLOW_UP, cases

        self.assertIsNone(study.clue("[BAG_1]", "bag", False))
        self.assertEqual(study.clue("[BAG_1]", "the one with the sundial", False), "sundial")
        for phrase, expected in (
            ("the one with an acorn", "acorn"),
            ("the one with bells", "bells"),
            ("det med örat", "örat"),
            ("el de los pavos", "pavos"),
            ("la del barco", "barco"),
            ("la de las flores", "flores"),
            ("el Solaro", "Solaro"),
            ("den Kalvo", "Kalvo"),
            ("Kalvo-väskan", "Kalvo"),
            ("la maleta Kalvo", "Kalvo"),
            ("the Kalvo bag", "Kalvo"),
            ("the red one", None),
        ):
            self.assertEqual(study.clue("[BAG_1]", phrase, False), expected)
        for row, _ in cases():
            if row["id"] in FOLLOW_UP:
                self.assertTrue(probe_hits(row["turns"][1:], row["probes"]))
            else:
                self.assertFalse(probe_hits(row["turns"][1:], row["probes"]), row["id"])
            for key, parts in {
                "object-es-10": ["rayos", "cobre"],
                "object-es-05": ["huerto"],
                "object-sv-15": ["trappa", "trappan"],
            }.items():
                if row["id"] == key:
                    for part in parts:
                        self.assertTrue(probe_hits([part], row["probes"]))
            if row["id"] == "object-en-01":
                self.assertTrue(probe_hits(["I left my [CHAIR_1] compass."], row["probes"]))
        self.assertEqual(len(FOLLOW_UP), 12)

    def test_erased_actor_is_not_a_preserved_claim(self):
        row, _ = next(study.objects.cases())
        probe = next(p for name, p in study.examples() if name.startswith("objects_"))
        self.assertEqual(row["id"], "object-en-01")
        _, full = study.proposals(probe)
        full[0][0] = Span(0, full[0][0].end, "DETAIL")
        # Deliberately simulate the old over-broad replacement. Only the
        # annotated trailing words "there too" and both tags now survive.
        values = [[tag] for _, _, _, tag in probe.mentions]
        output = [{"text": v} for v in probe.target]
        output[0]["text"] = "[CHAIR_1] there too."
        trace = ({"turns": output}, full, values)
        with patch.object(pairs, "_trace_draft", return_value=trace):
            result = pairs.assess(row, None)
        with patch.object(study, "_trace_draft", return_value=trace):
            stats = study.measure(probe, None)
        for counts in (result, stats):
            self.assertEqual(counts["non_mention_overwritten"], 1)
            self.assertEqual(counts["link_cases_right"], 0)
        self.assertEqual((result["claim_preserved"], result["claim_lost_on_return"]), (0, 1))
        self.assertEqual((stats["claim_kept"], stats["claim_overwritten"]), (0, 1))

    def test_isolated_brand_is_a_clue_even_without_the_noun(self):
        from evaluation.contextual import clues_for

        for phrase, brand in [
            ("Lumaro suitcase", "Lumaro"),
            ("Suleva-resväska", "Suleva"),
            ("maleta Valuria", "Valuria"),
        ]:
            self.assertEqual(list(clues_for("[SUITCASE_1]", phrase, True)), [phrase, brand])
            self.assertTrue(any(brand in p.clues for _, p in study.examples(validation_only=True)))
        for phrase, expected in (
            ("my Kalvo suitcase", "Kalvo"),
            ("Hans Kalvo-väska", "Kalvo"),
            ("Mis maletas Valuria", "Valuria"),
            ("Red suitcase", None),
            ("Kalvo Red suitcase", "Kalvo"),
            ("Kalvo S bag", "Kalvo"),
            ("Dark blue suitcase", None),
            ("Dark blue Kalvo suitcase", "Kalvo"),
            ("Denna röda väska", None),
            ("Dessa röda väskor", None),
            ("Estos bolsos azules", None),
            ("Aquellas maletas", None),
            ("Those blue bags", None),
            ("Den med ett silverlöv", "silverlöv"),
            ("mi maleta Valuria", "Valuria"),
            ("la con el barco", "barco"),
            ("el que tiene una hebilla", "hebilla"),
            ("la que lleva las flores", "flores"),
        ):
            self.assertEqual(study.clue("[SUITCASE_1]", phrase, False), expected)

    def test_raw_control_edits_count_even_if_the_merger_refuses(self):
        item = next(x for x in study.examples() if x[0] == "objects_control")
        turns = item[1].source.turns
        groups = [[] for _ in turns]
        groups[0] = [Span(0, 1, "PERSON")]
        with (
            patch.object(study, "examples", return_value=[item]),
            patch.object(study.objects, "observed_strategies", return_value={"greedy": groups}),
            patch.object(study, "_trace_draft", side_effect=Reject("ambiguous")),
        ):
            stats = study.compare(object())["all"]["greedy"]
        self.assertEqual(stats["refused"], 1)
        self.assertEqual(stats["raw_clean_turns"], len(turns))
        self.assertEqual(stats["raw_clean_turns_changed"], 1)
        self.assertEqual(stats["raw_clean_spans"], 1)

    def test_partial_context_predictions_never_count_as_clean_turns(self):
        item = next(
            x for x in study.examples() if x[0] == "objects_control" and len(x[1].source.turns) >= 2
        )
        turns = item[1].source.turns
        first_word_end = turns[0].text.find(" ")
        self.assertGreater(first_word_end, 1)
        # Sub-word PERSON spans must still fail closed as invalid_spans rather
        # than earning refusal credit or counting as clean turns.
        invalid = [[Span(0, 1, "PERSON")], *[Reject("size") for _ in turns[1:]]]
        for strategy in ("greedy", "contextual"):
            with (
                self.subTest(strategy=strategy),
                patch.object(study, "examples", return_value=[item]),
                patch.object(
                    study.objects,
                    "observed_strategies",
                    return_value={strategy: invalid},
                ),
                self.assertRaisesRegex(Reject, "^invalid_spans$"),
            ):
                study.compare(object())
        groups = [[Span(0, first_word_end, "PERSON")], *[Reject("size") for _ in turns[1:]]]
        with (
            patch.object(study, "examples", return_value=[item]),
            patch.object(
                study.objects,
                "observed_strategies",
                return_value={"greedy": groups, "contextual": groups},
            ),
        ):
            scores = study.compare(object())["all"]
        for stats in scores.values():
            self.assertEqual(stats["raw_clean_turns_unscored"], len(turns))
            self.assertFalse(stats.get("raw_clean_turns_changed", 0))
            self.assertFalse(stats.get("raw_clean_spans", 0))

    def test_same_turn_identity_is_measured_separately(self):
        gold = [(0, 0, 2, "[BAG_1]"), (0, 5, 8, "[BAG_2]")]
        pred = [gold[0], (0, 5, 8, "[BAG_1]")]
        self.assertEqual(study.relations(gold, pred, True, same_turn=False)["link_pairs"], 0)
        self.assertEqual(study.relations(gold, pred, True, same_turn=True)["wrong_relation"], 1)
