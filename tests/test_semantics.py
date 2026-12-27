"""Semantic replacements must preserve references without giving away distinguishing clues."""

import unittest

from anonymini.amounts import amount
from anonymini.audit import AuditCase, audit_cohort, probe_hits, residual
from anonymini.descriptions import detail_kind
from anonymini.pipeline import draft
from anonymini.schema import Reject, Span, parse
from evaluation.utility import examples, labels_by_turn, utility
from research.corpus import paragraphs
from research.review import ticket
from tests.test_pipeline import render, request


class ShortReferenceTests(unittest.TestCase):
    def test_coarse_prices_with_grouped_units_and_currency_symbols(self):
        for raw, label in [
            ("15 000 €", "TENS_OF_THOUSANDS"),
            ("€15,000", "TENS_OF_THOUSANDS"),
            ("£12.50", "TENS"),
            ("15 €", "TENS"),
            ("25 pesos", "TENS"),
            ("15 pesos", "TENS"),
        ]:
            with self.subTest(raw=raw):
                self.assertEqual(
                    render(f"Tengo {raw}.", language="es"), [f"Tengo [MONEY_{label}]."]
                )

    def test_an_explicit_major_unit_does_not_remove_subunit_ambiguity(self):
        for lang, first, next_turn in [
            ("en", "I paid €0.50, or 50 cents.", "I could pay 50."),
            ("en", "I paid $50 and 50 cents.", "I dispute 50."),
            ("sv", "Jag betalade 0,50 kr, eller 50 öre.", "Jag kan betala 50."),
        ]:
            with self.subTest(first=first), self.assertRaisesRegex(Reject, "ambiguous"):
                render(first, next_turn, language=lang)

    def test_swedish_other_definite_is_a_distinct_candidate(self):
        first = "Min gröna resväska med ett silverlöv på locket försvann."
        for turn in (
            "Den andra resväskan står här.",
            "Jag gillar den gröna lampan.",
            "Jag gillar det gröna huset.",
        ):
            with self.subTest(turn=turn):
                self.assertEqual(render(first, turn, language="sv")[1], turn)
        with self.assertRaisesRegex(Reject, "ambiguous"):
            render(first, "Den andra röda väskan står här.", language="sv")

    def test_resolve_articles_from_the_head(self):
        from anonymini.references import _article

        for lang, text, article in [
            ("es", "mi reloj verde con una garza", "el"),
            ("es", "el broche de plata", "el"),
            ("es", "la lámpara de escritorio verde", "la"),
            ("sv", "mitt skrivbord", "det"),
            ("sv", "ekbordet med ljusa ben", "det"),
            ("sv", "min väska med ett hus", "den"),
        ]:
            self.assertEqual(_article(text, lang), article)

    def test_business_language_not_a_personal_reputation(self):
        for lang, text in [
            ("sv", "Kostnaden var känd i förväg för båda parter."),
            ("es", "La tarifa era conocida en su momento por ambas partes."),
        ]:
            with self.subTest(lang=lang):
                self.assertEqual(render(text, language=lang), [text])

    def test_modifiers_do_not_become_links_even_with_a_tag(self):
        from anonymini.references import ordinary_reference

        for lang, first, other, words in (
            (
                "sv",
                "Min gröna resväska med ett silverlöv på locket försvann.",
                "Jag gillar den gröna och blåa lampan.",
                "den gröna",
            ),
            (
                "es",
                "Dejé mi maleta roja con un búho en el asa.",
                "La roja y blanca lámpara sigue allí.",
                "La roja",
            ),
            (
                "es",
                "Dejé mi maleta roja con un búho en el asa.",
                "La roja lámpara sigue allí.",
                "La roja",
            ),
            (
                "sv",
                "Min gröna resväska med ett silverlöv på locket försvann.",
                "Jag gillar den gröna färgen.",
                "den gröna",
            ),
        ):
            with self.subTest(other=other):
                a = other.index(words)
                self.assertTrue(ordinary_reference(other, Span(a, a + len(words), "DETAIL"), lang))
                self.assertEqual(render(first, other, language=lang)[1], other)

    def test_reject_unclear_color_and_overlapping_feature_references(self):
        for lang, first, follow in (
            (
                "en",
                "I sent my green suitcase with an owl in the clasp.",
                (
                    'You wrote "the green one".',
                    "I want the green one with the owl.",
                    "Keep the GREEN one.",
                    "I saw the one with the owl and the golden dragon.",
                ),
            ),
            (
                "sv",
                "Min gröna resväska med ett silverlöv på locket försvann.",
                (
                    'Hon skrev "den gröna".',
                    "Den gröna med silverlövet står här.",
                    "Det gröna står här.",
                    "Den gröna med guldspännet gick sönder.",
                ),
            ),
            (
                "es",
                "Dejé mi maleta verde con un búho en el asa.",
                (
                    'Escribió "la verde".',
                    "La verde del búho está aquí.",
                    "El verde está aquí.",
                    "Hablé con el del búho.",
                ),
            ),
        ):
            for other in follow:
                with self.subTest(other=other), self.assertRaises(Reject):
                    render(first, other, language=lang)

    def test_swedish_color_before_a_complete_predicate(self):
        self.assertEqual(
            render(
                "Min gröna resväska med ett silverlöv på locket försvann.",
                "Den gröna gick sönder.",
                language="sv",
            )[1],
            "[SUITCASE_1] gick sönder.",
        )

    def test_indefinite_bag_does_not_refer_to_a_previous_swedish_suitcase(self):
        first = "Min gröna resväska med ett silverlöv på locket försvann."
        for other in (
            "Hon tog sin röda väska.",
            "Han har en annan väska här.",
            "Min andra väska är här.",
            "Ingen resväska kom.",
        ):
            with self.subTest(other=other):
                result = render(first, other, language="sv")
                self.assertEqual(result[1], other)
        self.assertEqual(
            render(
                "Din gröna resväska med ett hjärta på locket försvann.",
                "Jag såg den med hjärtat.",
                language="sv",
            )[1],
            "Jag såg [SUITCASE_1].",
        )

    def test_price_anchors_and_bare_subunits(self):
        for lang, first, reply in (
            ("en", "I could pay £880–1,350.", "I dispute 1350."),
            ("en", "I could pay $1,490.", "I dispute 1,490."),
            ("sv", "Jag kan betala 1 430 kr.", "Jag bestrider 1 430."),
        ):
            with self.subTest(reply=reply):
                self.assertIn("[MONEY_THOUSANDS]", render(first, reply, language=lang)[1])
        for first, follow in (
            ("I paid 5000 cents, not 50 cents.", "I dispute 50."),
            ("I paid 5000 cents.", "I could pay 50."),
        ):
            with self.subTest(follow=follow), self.assertRaises(Reject):
                render(first, follow)

    def test_do_not_split_prices_as_age(self):
        for lang, text, band in (
            ("en", "At 15,000 euros, we stopped.", "TENS_OF_THOUSANDS"),
            ("en", "At 25,000 euros, the offer is too high.", "TENS_OF_THOUSANDS"),
            ("es", "Tengo 15,000 euros.", "TENS_OF_THOUSANDS"),
            ("es", "Tengo 25,50 €. ", "TENS"),
            ("es", "Tengo 12,50 €.", "TENS"),
            ("es", "Tengo 25 000 kr.", "TENS_OF_THOUSANDS"),
        ):
            with self.subTest(text=text):
                self.assertIn("[MONEY_" + band + "]", render(text.strip(), language=lang)[0])
        from anonymini.rules import screen

        for txt in (
            "At 15, she left.",
            "She was 12. I left.",
            "Tengo 16, pero nadie lo sabe.",
            "I am 17 years old.",
        ):
            with self.subTest(txt=txt), self.assertRaisesRegex(Reject, "ineligible"):
                screen(txt)

    def test_fact_punctuation_is_preserved(self):
        from anonymini.pipeline import combine, refine

        for text, kind, raw in (("of £567.", "MONEY", "£567"), ("At 32,", "AGE", "32")):
            i = text.index(raw)
            expected = Span(i, i + len(raw), kind)
            self.assertEqual(combine(text, [expected], [Span(0, len(text), kind)]), [expected])
        for text, kind, raw in (
            ("(INV-3204)", "ID", "INV-3204"),
            ("(Basque)", "ETHNICITY", "Basque"),
            ("(.50 EUR)", "MONEY", ".50 EUR"),
            ("(32)", "AGE", "32"),
            ("(202) 555-0199", "CONTACT", "(202) 555-0199"),
        ):
            self.assertEqual(refine(text, Span(0, len(text), kind)).source(text), raw)

    def test_reputation_vs_business_phrases(self):
        from anonymini.rules import screen

        for text in (
            "Soy famosa en el barrio por tallar los remos del faro.",
            "Jag är berömd över hela ön för att laga karuseller.",
            "I am known in the village as the woman who built the glass lighthouse.",
        ):
            with self.subTest(text=text), self.assertRaisesRegex(Reject, "recognition"):
                screen(text)
        for text in (
            "The issue was known in March. I asked for a refund.",
            "Kostnaden var känd i förväg för båda parter.",
            "The fee was known in time for the deadline.",
            "La tarifa era conocida en su momento por ambas partes.",
        ):
            screen(text)

    def test_colour_and_feature_without_the_noun(self):
        for language, first, next_turn, expected in (
            (
                "sv",
                "Min gröna resväska med ett silverlöv på locket försvann.",
                "Den gröna står här.",
                "[SUITCASE_1] står här.",
            ),
            (
                "es",
                "Dejé mi maleta roja con un búho en el asa.",
                "La roja está aquí.",
                "[SUITCASE_1] está aquí.",
            ),
            (
                "es",
                "Dejé mi maleta roja con un búho en el asa.",
                "Me quedo con la del búho.",
                "Me quedo con [SUITCASE_1].",
            ),
        ):
            with self.subTest(language=language, turn=next_turn):
                self.assertEqual(render(first, next_turn, language=language)[1], expected)

    def test_do_not_merge_two_same_colour_objects_or_a_modifier(self):
        first = "Min gröna resväska med ett silverlöv på locket försvann."
        for language, text, other in [
            ("sv", first, "Jag gillar den gröna färgen."),
            ("es", "Dejé mi maleta roja con un búho en el asa.", "La roja lámpara sigue allí."),
        ]:
            self.assertEqual(render(text, other, language=language)[1], other)
        with self.assertRaisesRegex(Reject, "ambiguous"):
            render(
                first,
                "Din gröna resväska med ett hjärta på locket försvann.",
                "Jag vill ha den gröna.",
                language="sv",
            )

    def test_repeat_of_known_offer_with_omitted_unit(self):
        for language, first, follow, expected in [
            (
                "en",
                "I could pay $1,430, not $1,490.",
                "I dispute 1490.",
                "I dispute [MONEY_THOUSANDS_2].",
            ),
            (
                "sv",
                "Jag kan betala 1 430 kr.",
                "Jag bestrider 1430.",
                "Jag bestrider [MONEY_THOUSANDS].",
            ),
            (
                "es",
                "Podría pagar 1430 euros.",
                "Reclamaría los 1430.",
                "Reclamaría los [MONEY_THOUSANDS].",
            ),
        ]:
            with self.subTest(language=language):
                self.assertEqual(render(first, follow, language=language)[1], expected)

    def test_not_an_amount_or_unspecified_currency(self):
        for first, other in [
            ("I could pay $1,430.", "Room 1430 is occupied."),
            ("I could pay $1,430.", "I dispute 1460."),
            ("I could pay $1,430.", "I dispute 1430 units."),
            ("I could pay $1,430.", "I dispute 1430.95."),
            ("I propose 1430%.", "I dispute 1430."),
        ]:
            with self.subTest(other=other), self.assertRaises(Reject):
                render(first, other)
        with self.assertRaisesRegex(Reject, "ambiguous"):
            render("I could pay £1,430 or $1,430.", "I dispute 1430.")
        self.assertIn("DURATION", render("I could pay $1,430.", "I dispute 1430 hours.")[1])

    def test_rule_spans_keep_prepositions_and_conditions(self):
        from anonymini.pipeline import combine

        for text, kind, n in [
            ("on May 12", "DATE", 3),
            ("of £567", "MONEY", 3),
            ("i tre dagar", "DURATION", 2),
            ("en junio", "DATE", 3),
            ("for two months", "DURATION", 4),
        ]:
            accepted = Span(n, len(text), kind)
            with self.subTest(text=text):
                self.assertEqual(combine(text, [accepted], [Span(0, len(text), kind)]), [accepted])
        for text in ["if £567", "not £567", "to offer £567", "no £567"]:
            with self.assertRaises(Reject):
                combine(
                    text, [Span(text.index("£"), len(text), "MONEY")], [Span(0, len(text), "MONEY")]
                )


class PossessionTests(unittest.TestCase):
    def test_one_sided_addressee_and_returns(self):
        for lang, first, second, label in (
            (
                "en",
                "I found your blue suitcase with a brass clasp.",
                "Please collect your bag.",
                "your [SUITCASE_1]",
            ),
            ("sv", "Din Kalvo telefon är här.", "Din telefon återlämnades.", "Din [PHONE_1]"),
            ("sv", "Din Kalvo dator är här.", "Din dator lämnades.", "Din [COMPUTER_1]"),
            ("es", "Tu maleta Kalvo está aquí.", "Tu maleta volvió.", "Tu [SUITCASE_1]"),
        ):
            with self.subTest(lang=lang, label=label):
                value = request(first, second, language=lang, scope="private")
                value["turns"][1]["speaker"] = "A"
                turns = draft(parse(value))["turns"]
                self.assertIn(label, turns[0]["text"])
                self.assertIn(label, turns[1]["text"])

    def test_second_person_cannot_pick_up_my_item(self):
        value = request(
            "I found my blue suitcase with a brass clasp.",
            "Please collect your bag.",
            scope="private",
        )
        value["turns"][1]["speaker"] = "A"
        self.assertEqual(draft(parse(value))["turns"][1]["text"], "Please collect your bag.")


class MoneyTests(unittest.TestCase):
    def test_spelled_money_cannot_end_or_start_with_a_separate_hyphen(self):
        for raw in ("twenty- dollars", "--twenty dollars", "a -hundred dollars"):
            with self.subTest(raw=raw), self.assertRaisesRegex(Reject, "amount"):
                amount(raw)

    def test_powers_of_ten_and_capped_upper_tail(self):
        for source, expected in (
            ("£0", "ZERO"),
            ("0,45 €", "SUBUNIT"),
            ("65 cents", "SUBUNIT"),
            ("$1", "UNITS"),
            ("$9.99", "UNITS"),
            ("USD 10", "TENS"),
            ("99,99 kr", "TENS"),
            ("€100", "HUNDREDS"),
            ("999,99 euros", "HUNDREDS"),
            ("£1,000", "THOUSANDS"),
            ("9 999,99 kr", "THOUSANDS"),
            ("€10.000,00", "TENS_OF_THOUSANDS"),
            ("$100k", "HUNDREDS_OF_THOUSANDS"),
            ("$1.5M", "MILLIONS"),
            ("USD 10 million", "TENS_OF_MILLIONS"),
            ("1.2e8", "INVALID"),
            ("100 000 000 SEK", "HUNDREDS_OF_MILLIONS"),
            ("1,4 miljarder kronor", "BILLIONS_OR_MORE"),
            ("$34,000,000,000", "BILLIONS_OR_MORE"),
        ):
            with self.subTest(source=source):
                if expected == "INVALID":
                    with self.assertRaises(Reject):
                        render(source)
                else:
                    self.assertEqual(render(source), [f"[MONEY_{expected}]"])

    def test_exact_forms_and_counteroffer_references(self):
        self.assertEqual(
            render(
                "I propose $1.25k, not $1,900.",
                "I could pay 1250 if it works.",
                "I still want $1,900.00.",
            ),
            [
                "I propose [MONEY_THOUSANDS_1], not [MONEY_THOUSANDS_2].",
                "I could pay [MONEY_THOUSANDS_1] if it works.",
                "I still want [MONEY_THOUSANDS_2].",
            ],
        )
        self.assertEqual(render("£1300", "£1,300.00"), ["[MONEY_THOUSANDS]"] * 2)
        self.assertEqual(render("£1300", "€1300"), ["[MONEY_THOUSANDS_1]", "[MONEY_THOUSANDS_2]"])
        with self.assertRaisesRegex(Reject, "^ambiguous$"):
            render("I can pay 1300.", "£1300 or €1300?")
        self.assertEqual(
            render("My share is 15%, not 19%.", "I accept 15 percent."),
            ["My share is [PERCENT_TENS_1], not [PERCENT_TENS_2].", "I accept [PERCENT_TENS_1]."],
        )
        self.assertEqual(render("I can pay £1,900."), ["I can pay [MONEY_THOUSANDS]."])

    def test_payments_in_words_and_explicit_polarity(self):
        for language, text, expected in (
            ("sv", "Fyrtiofem euro.", "[MONEY_TENS]."),
            ("sv", "Tvåtusen femhundra kronor.", "[MONEY_THOUSANDS]."),
            ("en", "$-87.10 and €0.45.", "-[MONEY_TENS] and [MONEY_SUBUNIT]."),
            ("en", "I owe twelve hundred dollars.", "I owe [MONEY_THOUSANDS]."),
            ("es", "Subió un treinta y cinco por ciento.", "Subió un [PERCENT_TENS]."),
            ("es", "Pagué 3,2 millones de euros.", "Pagué [MONEY_MILLIONS]."),
            ("es", "Pagué ochenta mil euros.", "Pagué [MONEY_TENS_OF_THOUSANDS]."),
        ):
            with self.subTest(text=text):
                self.assertEqual(render(text, language=language), [expected])

    def test_invalid_whole_spans_do_not_fabricate_precision(self):
        for value in (
            "roundabout",
            "twelve three dollars",
            "1,234,56 euros",
            "€1.234.00",
            "1k or 2k",
            "99 USD now",
        ):
            with self.subTest(value=value), self.assertRaisesRegex(Reject, "^amount$"):
                amount(value)
        self.assertNotIn("3345", repr(amount("3345 USD")))

    def test_fractional_percentages_and_ambiguous_scale(self):
        for source, label in (
            ("2.375%", "PERCENT_UNITS"),
            ("1,0625%", "PERCENT_UNITS"),
            ("00.125 EUR", "MONEY_SUBUNIT"),
            ("$1.2500", "MONEY_UNITS"),
            ("1,000.250 EUR", "MONEY_THOUSANDS"),
            ("50 öre", "MONEY_SUBUNIT"),
        ):
            self.assertEqual(render(source), [f"[{label}]"])
        with self.assertRaisesRegex(Reject, "^amount$"):
            render("$1.250M")

        class Unscaled:
            def detect(self, text):
                return [Span(0, 2, "MONEY"), Span(3, len(text), "MONEY")]

        with self.assertRaisesRegex(Reject, "^amount$"):
            render("$3–5 million", detector=Unscaled())

    def test_bare_prediction_cannot_hide_a_shared_multiplier(self):
        class Bare:
            def detect(self, text):
                return [Span(3, 4, "MONEY")]

        for tail in ("hundred", "grand", "millions", "bn", "millones", "miljarder"):
            source = "$3–5 " + tail
            with self.subTest(tail=tail), self.assertRaisesRegex(Reject, "^amount$"):
                render(source, detector=Bare())

    def test_currency_aliases_need_an_unambiguous_scope(self):
        self.assertEqual(render("SEK 5000", "5000 kr"), ["[MONEY_THOUSANDS]"] * 2)
        self.assertEqual(render("$500 USD", "$500"), ["[MONEY_HUNDREDS]"] * 2)
        self.assertEqual(render("€0.75", "75 cents"), ["[MONEY_SUBUNIT]"] * 2)
        for turns in (
            ("USD 500 and CAD 500.", "$500"),
            ("SEK 456 and NOK 456.", "456 kr"),
            ("£650 or €400?", "I could pay 650."),
        ):
            with self.subTest(scope=turns), self.assertRaisesRegex(Reject, "^ambiguous$"):
                render(*turns)

    def test_intervals_and_coincident_unit_markers(self):
        for source, expected in (
            ("$1,200 USD", "[MONEY_THOUSANDS]"),
            ("CHF 89.10", "[MONEY_TENS]"),
            ("£880–1,350", "[MONEY_HUNDREDS]–[MONEY_THOUSANDS]"),
            ("900–1,250 SEK", "[MONEY_HUNDREDS]–[MONEY_THOUSANDS]"),
            ("15–30%", "[PERCENT_TENS_1]–[PERCENT_TENS_2]"),
            ("I paid €1,450 or 1,500.", "I paid [MONEY_THOUSANDS_1] or [MONEY_THOUSANDS_2]."),
        ):
            with self.subTest(source=source):
                self.assertEqual(render(source), [expected])
        for source in ("USD 1,200 EUR", "three and a half million dollars"):
            with self.subTest(source=source), self.assertRaisesRegex(Reject, "^amount$"):
                render(source)


class ObjectTests(unittest.TestCase):
    def test_common_heads_for_special_equipment_and_property(self):
        for lang, description, label in (
            ("en", "a guitar case covered in amber stars", "INSTRUMENT_CASE"),
            ("en", "the restored mandolin with ivory tuning knobs", "MUSICAL_INSTRUMENT"),
            ("en", "a hand-built fruit press with a deer emblem", "WORKSHOP_EQUIPMENT"),
            ("en", "the converted warehouse loft above the old mill", "APARTMENT"),
            ("en", "a greenhouse with a copper chimney", "BUILDING"),
            ("sv", "vindslägenheten med mosaik", "APARTMENT"),
            ("sv", "det runda takfönstret", "WINDOW"),
            ("sv", "väggtavlan med en ekram", "ARTWORK"),
            ("sv", "flygbiljetterna", "TICKET"),
            ("es", "nuestra prensa tallada a mano", "WORKSHOP_EQUIPMENT"),
            ("es", "la seda morada con bordado rojo", "TEXTILE"),
            ("es", "un manuscrito pintado a mano", "DOCUMENT"),
            ("es", "mi microscopio de cobre", "DEVICE"),
        ):
            with self.subTest(language=lang, description=description):
                self.assertEqual(detail_kind(description, lang), label)

    def test_keep_repairs_ordinary_damage_and_pronouns(self):
        class Proposed:
            def detect(self, text):
                if text.startswith("Hon "):
                    return [Span(0, 3, "DETAIL"), Span(4, text.index(" ringde"), "DETAIL")]
                return [Span(text.index("my "), text.index("."), "DETAIL")]

        self.assertEqual(
            render("Hon som reparerade takfönstret ringde.", language="sv", detector=Proposed()),
            ["Hon som reparerade [WINDOW_1] ringde."],
        )
        self.assertEqual(
            render("Please return my old mandolin with a cracked bridge.", detector=Proposed()),
            ["Please return my [MUSICAL_INSTRUMENT_1] with a cracked bridge."],
        )

    def test_a_verb_is_not_a_demographic_claim(self):
        class Word:
            def detect(self, text):
                start = text.index("Polish")
                return [Span(start, start + 6, "ETHNICITY")]

        self.assertEqual(
            render("Please Polish our chairs.", detector=Word()), ["Please Polish our chairs."]
        )
        self.assertEqual(
            render("The Polish supplier called.", detector=Word()),
            ["The [ORIGIN_1] supplier called."],
        )
        self.assertEqual(render("My Mexican neighbor called."), ["My [ORIGIN_1] neighbor called."])
        self.assertEqual(
            render("I am Diné and I declined."), ["I am [ETHNICITY_1] and I declined."]
        )
        self.assertEqual(render("I drove a Cherokee."), ["I drove [VEHICLE_1]."])

    def test_an_implied_vehicle_can_be_named_again_without_guessing_a_speaker(self):
        self.assertEqual(
            render("I parked a Calvino.", "The Calvino is still here."),
            ["I parked [VEHICLE_1].", "[VEHICLE_1] is still here."],
        )
        self.assertEqual(render("Jag körde en Noreli.", language="sv"), ["Jag körde [VEHICLE_1]."])
        self.assertEqual(render("Conduje un Verolin.", language="es"), ["Conduje [VEHICLE_1]."])
        self.assertEqual(render("Calvino asked for help."), ["[PERSON_1] asked for help."])

    def test_split_common_heads_and_unmodified_damage(self):
        class Fragments:
            def detect(self, text):
                return [Span(0, 5, "DATE"), Span(5, 8, "DETAIL"), Span(15, 19, "DETAIL")]

        self.assertEqual(
            render("Carry-on has a dent.", detector=Fragments()),
            ["[LUGGAGE_ITEM_1] has a dent."],
        )
        self.assertEqual(detail_kind("min silverkompass", "sv"), "DEVICE")
        self.assertEqual(
            render("I am a Kurdish-British resident."), ["I am a [ETHNICITY_1] resident."]
        )

    def test_an_unknown_description_withholds_the_entire_view(self):
        class Unknown:
            def detect(self, text):
                return (
                    []
                    if "Zelvon" not in text
                    else [Span(text.index("Zelvon"), text.index("."), "DETAIL")]
                )

        with self.assertRaisesRegex(Reject, "^unsupported_detail$"):
            render("I can pay $450.", "I still need the Zelvon.", detector=Unknown())

    def test_references_with_location_verbs_and_compound_nouns(self):
        for lang, first, later, expected in (
            (
                "en",
                "I left my Virvona backpack.",
                "Your bag remained in storage.",
                "Your [BACKPACK_1] remained in storage.",
            ),
            (
                "sv",
                "Jag tog min Virvona-resväska.",
                "Din väska låg där.",
                "Din [SUITCASE_1] låg där.",
            ),
            (
                "es",
                "Dejé mi maleta Virvona.",
                "Tu maleta se quedó aquí.",
                "Tu [SUITCASE_1] se quedó aquí.",
            ),
        ):
            with self.subTest(language=lang):
                self.assertEqual(render(first, later, language=lang)[1], expected)
        self.assertEqual(
            render("I lost my Zhalla backpack.", "Your bag maker called.")[1],
            "Your bag maker called.",
        )

    def test_ownerless_followup_can_refer_to_third_party_property(self):
        first = "I found her blue suitcase with a sun in the lining."
        self.assertEqual(render(first, "I moved the bag.")[1], "I moved [SUITCASE_1].")
        self.assertEqual(render(first, "I moved my bag.")[1], "I moved my bag.")
        self.assertEqual(
            render(first, "I have my silver suitcase with an engraved handle.", "I moved the bag.")[
                2
            ],
            "I moved the bag.",
        )
        self.assertEqual(
            render(
                'She wrote "my silver suitcase with an engraved handle".', "Please bring the bag."
            )[1],
            "Please bring the bag.",
        )

    def test_preserve_return_request_and_relation_to_masked_year(self):
        class Modifier:
            def detect(self, text):
                return [
                    Span(
                        text.index("the "),
                        text.index(" 1998") if "1998" in text else len(text) - 1,
                        "DETAIL",
                    )
                ]

        self.assertEqual(
            render("I found the mint van from 1998.", detector=Modifier()),
            ["I found [VEHICLE_1] from [DATE_YEAR_1]."],
        )
        self.assertEqual(
            render(
                "I want the crimson backpack with a pearl on the grip back.", detector=Modifier()
            ),
            ["I want [BACKPACK_1] back."],
        )
        self.assertEqual(
            render("I want the crimson backpack with a pearl on the back.", detector=Modifier()),
            ["I want [BACKPACK_1]."],
        )

    def test_neural_year_is_also_a_protected_complement(self):
        class Linked:
            def detect(self, text):
                return [
                    Span(text.index("den röda"), text.index(" 1981"), "DETAIL"),
                    Span(text.index("1981"), text.index("1981") + 4, "DATE"),
                ]

        self.assertEqual(
            render(
                "Jag vill sälja den röda minibussen från 1981.", language="sv", detector=Linked()
            ),
            ["Jag vill sälja [VEHICLE_1] från [DATE_YEAR_1]."],
        )

    def test_repeated_places_do_not_collapse_when_they_share_a_description(self):
        self.assertEqual(
            render("I left London for Stockholm.", "Londres or Oslo?", "London."),
            ["I left [CITY_1] for [CITY_2].", "[CITY_1] or [CITY_3]?", "[CITY_1]."],
        )
        self.assertEqual(
            render("Vasastan eller Södermalm?", "Jag bor i Vasastan.", language="sv"),
            ["[DISTRICT_1] eller [DISTRICT_2]?", "Jag bor i [DISTRICT_1]."],
        )
        self.assertEqual(
            render("En Estocolmo.", "En Stockholm.", language="es"),
            ["En una ciudad grande de Suecia."] * 2,
        )

    def test_marked_instrument_cases_still_preserve_the_complaint(self):
        for lang, first, reply, expected in (
            (
                "en",
                "I moved my cello case with a bronze leaf on the front.",
                "Your cello case stayed here.",
                ["I moved my [INSTRUMENT_CASE_1].", "Your [INSTRUMENT_CASE_1] stayed here."],
            ),
            (
                "sv",
                "Jag fick gitarrfodralet med en stjärna på utsidan, men låset är trasigt.",
                "Gitarrfodralet låg där.",
                [
                    "Jag fick [INSTRUMENT_CASE_1], men låset är trasigt.",
                    "[INSTRUMENT_CASE_1] låg där.",
                ],
            ),
            (
                "es",
                "Dejé el estuche de guitarra con una flor en el costado.",
                "El estuche de guitarra sigue allí.",
                ["Dejé [INSTRUMENT_CASE_1].", "[INSTRUMENT_CASE_1] sigue allí."],
            ),
        ):
            with self.subTest(language=lang):
                self.assertEqual(render(first, reply, language=lang), expected)
        self.assertEqual(
            render("I need a cello case with a handle."), ["I need a cello case with a handle."]
        )

    def test_truncated_modifier_does_not_release_an_unrecognized_mark(self):
        class Split:
            def detect(self, text):
                return [Span(0, text.index(" initials"), "DETAIL")]

        with self.assertRaisesRegex(Reject, "^recognition$"):
            render("The blue cabinet with the outline of initials carved in oak.", detector=Split())

    def test_ordinary_commands_are_distinct_from_appositive_names(self):
        class First:
            def detect(self, text):
                return [Span(0, text.index(" "), "PERSON")]

        for lang, source in (
            ("en", "Park our rental truck here."),
            ("en", "Look through those documents first."),
            ("sv", "Lova mig att du ringer."),
        ):
            with self.subTest(language=lang):
                self.assertEqual(render(source, detector=First(), language=lang), [source])
        for source in (
            "Mark the plumber arrived.",
            "Park the mechanic refused.",
            "Wade asked for help.",
        ):
            self.assertEqual(
                render(source, detector=First()), ["[PERSON_1]" + source[source.index(" ") :]]
            )

    def test_elliptical_reference_cannot_repeat_a_distinctive_feature(self):
        for lang, first, followup, expected in (
            (
                "en",
                "I need the suitcase with an owl on the clasp.",
                "I saw the one with the owl beside my own.",
                "I saw [SUITCASE_1] beside my own.",
            ),
            (
                "sv",
                "Jag behöver resväskan med en ros på locket.",
                "Jag såg den med rosen.",
                "Jag såg [SUITCASE_1].",
            ),
            (
                "es",
                "Quiero la maleta con una luna en la tapa.",
                "La de la luna está aquí.",
                "[SUITCASE_1] está aquí.",
            ),
        ):
            with self.subTest(language=lang):
                self.assertEqual(render(first, followup, language=lang)[1], expected)
        with self.assertRaisesRegex(Reject, "^ambiguous$"):
            render(
                "I saw the suitcase with a clock on the clasp and the backpack with a clock in its lining.",
                "I moved the one with the clock.",
            )

    def test_a_colored_followup_must_be_grounded(self):
        for first, followup in (
            ("I sent the red suitcase with a painted tree.", "Keep the green one."),
            ("I lost my red suitcase with an engraved lock.", "My red bag is here."),
            (
                "I sent my green suitcase with an owl in the clasp.",
                'You wrote "my green suitcase".',
            ),
        ):
            with self.subTest(text=first), self.assertRaisesRegex(Reject, "^ambiguous$"):
                render(first, followup)
        for lang, first, followup in (
            ("es", "Mi maleta Gorvia es tuya.", "Quiero la Gorvia verde."),
            ("sv", "Min Gorvia-resväska är här.", "Jag vill ha min Gorvia Deluxe."),
        ):
            with self.subTest(lang=lang), self.assertRaisesRegex(Reject, "^ambiguous$"):
                render(first, followup, language=lang)

    def test_owner_evidence_and_different_aliases(self):
        self.assertEqual(
            render(
                "I need the blue suitcase with a compass on the clasp.",
                "My bag is missing.",
                "I have my bag.",
            ),
            # Needing an item is not evidence that the next speaker owns it.
            ["I need [SUITCASE_1].", "My bag is missing.", "I have my bag."],
        )
        self.assertEqual(
            render(
                "I need your blue suitcase with a compass on the clasp.",
                "My bag is missing.",
                "I have my bag.",
            ),
            ["I need your [SUITCASE_1].", "My [SUITCASE_1] is missing.", "I have my bag."],
        )
        self.assertEqual(
            render(
                "I left the blue suitcase with a lamp in the lid and the red suitcase with a glass bird on its clasp.",
                "I saw the suitcase.",
                "Please check the red one first.",
            ),
            [
                "I left [SUITCASE_1] and [SUITCASE_2].",
                "I saw the suitcase.",
                "Please check [SUITCASE_2] first.",
            ],
        )

    def test_relation_survives_one_overwide_prediction(self):
        class Wide:
            def detect(self, text):
                return [Span(text.index("the suitcase"), text.index("."), "DETAIL")]

        self.assertEqual(
            render(
                "Return the suitcase with an engraved clasp beside the backpack with a painted rose.",
                detector=Wide(),
            ),
            ["Return [SUITCASE_1] beside [BACKPACK_1]."],
        )

    def test_uncovered_unique_decoration_must_be_withheld(self):
        class Partial:
            def detect(self, text):
                return [Span(0, text.index(" with"), "DETAIL")]

        with self.assertRaisesRegex(Reject, "^recognition$"):
            render("The table with the winding river of marble.", detector=Partial())
        self.assertEqual(
            render("The table with a broken leg.", detector=Partial()),
            ["[TABLE_1] with a broken leg."],
        )

    def test_compounds_and_claims(self):
        self.assertEqual(
            render("Jag ringde Elin Dahl från Vikenkonsult.", "Elin svarade.", language="sv"),
            ["Jag ringde [PERSON_1] från [ORG_1].", "[PERSON_1] svarade."],
        )
        self.assertEqual(
            render("Den ljusgröna lastcykeln och den handmålade trälådan försvann.", language="sv"),
            ["[BICYCLE_1] och [BOX_1] försvann."],
        )
        self.assertEqual(
            render("I still need the portable printing press for work."),
            ["I still need [WORKSHOP_EQUIPMENT_1] for work."],
        )

    def test_category_follows_the_head_and_generalizes_rare_items(self):
        for language, description, kind in (
            ("en", "my striped suitcase with a violin on the handle", "SUITCASE"),
            ("en", "the violin case with a model ship in the lid", "INSTRUMENT_CASE"),
            ("en", "the boat with a piano on the deck", "BOAT"),
            ("en", "the painting of a suitcase", "ARTWORK"),
            ("en", "the suitcase repair shop", "SHOP"),
            ("en", "the only piano tuner", "JOB"),
            ("en", "the mysterious Florinex", "DETAIL"),
            ("en", "the luggage with my initials", "LUGGAGE_ITEM"),
            ("en", "a hurdy-gurdy from the parade", "MUSICAL_INSTRUMENT"),
            ("es", "la caja de herramientas con forma de maleta", "TOOLBOX"),
            ("es", "el asa de la maleta", "DETAIL"),
            ("sv", "min nya resväska med ett broderat rådjur", "SUITCASE"),
            ("sv", "väskan med två spännen", "BAG"),
        ):
            with self.subTest(description=description):
                self.assertEqual(detail_kind(description, language), kind)

    def test_owner_is_bound_to_the_turn_and_quoted_references_are_left_alone(self):
        self.assertEqual(
            render(
                "I brought my dark suitcase with a fox in the lining.",
                "I brought my dark suitcase with a fox in the lining. Your suitcase is safe.",
                'I will collect my bag. The message said "my bag".',
            ),
            [
                "I brought my [SUITCASE_1].",
                "I brought my [SUITCASE_2]. Your [SUITCASE_1] is safe.",
                'I will collect my bag. The message said "my bag".',
            ],
        )
        self.assertEqual(render("I need my bag back."), ["I need my bag back."])

    def test_two_items_do_not_collapse_or_reveal_their_colors(self):
        self.assertEqual(
            render(
                "I left the blue suitcase with an engraved clasp and the red suitcase with a clock in its handle.",
                "I moved the red one. The blue bag is here.",
                "Please bring the bag. I need it.",
            ),
            [
                "I left [SUITCASE_1] and [SUITCASE_2].",
                "I moved [SUITCASE_2]. [SUITCASE_1] is here.",
                "Please bring the bag. I need it.",
            ],
        )
        with self.assertRaisesRegex(Reject, "^ambiguous$"):
            render(
                "I left the blue suitcase with an engraved clasp and the blue suitcase with a clock in its handle.",
                "I moved the blue one.",
            )

    def test_named_item_and_shorter_reference(self):
        self.assertEqual(
            render(
                "I bought my Faronia suitcase for £1,600.",
                "Please return the Faronia. Your bag is still at reception.",
            ),
            [
                "I bought my [SUITCASE_1] for [MONEY_THOUSANDS].",
                "Please return [SUITCASE_1]. Your [SUITCASE_1] is still at reception.",
            ],
        )
        with self.assertRaisesRegex(Reject, "^ambiguous$"):
            render("I bought my Faronia suitcase.", "Faronia sent a letter.")

    def test_damage_is_not_a_recognition_clue(self):
        class TooLong:
            def detect(self, text):
                return [Span(text.index("red"), text.index("."), "DETAIL")]

        self.assertEqual(
            render("I have my red suitcase with a broken handle.", detector=TooLong()),
            ["I have my [SUITCASE_1] with a broken handle."],
        )
        self.assertEqual(
            render("Can you fix my suitcase with a broken lock?"),
            ["Can you fix my suitcase with a broken lock?"],
        )

    def test_ordinary_object_does_not_become_a_reference(self):
        self.assertEqual(
            render(
                "My green suitcase with a glass bird on its lid went missing.",
                "I have another bag. The bag is here. I asked the bag maker.",
            ),
            [
                "My [SUITCASE_1] went missing.",
                "I have another bag. The bag is here. I asked the bag maker.",
            ],
        )


class TargetTests(unittest.TestCase):
    def test_label_grammar_is_closed_and_probe_checks_impossible_ordinals(self):
        for fake in ("[MONEY_ORLIN]", "[SUITCASE_BRAND_1]", "[MONEY_THOUSANDS_0]", "[HOUSE_123_A]"):
            self.assertTrue(residual([fake]))
        self.assertFalse(residual(["[MONEY_TENS_OF_THOUSANDS] [LUGGAGE_ITEM_1] [PERCENT_TENS_2]"]))
        self.assertEqual(probe_hits(["[MONEY_THOUSANDS_1234]"], ["1234"]), 1)
        self.assertEqual(probe_hits(["[SUITCASE_1]"], ["suitcase"]), 0)

    def test_review_keeps_span_labels_and_gives_separate_usable_targets(self):
        row = next(r for r in paragraphs("train") if "Alina Cort" in r["text"])
        result = ticket(row)
        self.assertEqual(
            [item["kind"] for item in result["proposed"]], ["PERSON", "DETAIL", "PERSON", "DETAIL"]
        )
        self.assertEqual(result["replacements"], ["[PERSON_1]", "[SUITCASE_1]"] * 2)
        self.assertTrue(result["target"].endswith("return [SUITCASE_1] tomorrow."))

    def test_fixture_is_disjoint_and_reports_references_by_turn(self):
        rows = list(examples())
        self.assertEqual(len({r["id"] for r in rows}), 72)
        sources = {row["text"].casefold() for s in ("train", "validation") for row in paragraphs(s)}
        self.assertTrue(sources.isdisjoint(t.casefold() for r in rows for t in r["turns"]))
        counts = utility()["rules"]["metrics"]
        for lang in ("en", "sv", "es"):
            self.assertEqual(counts[lang]["cases"], 24)
            self.assertEqual(counts[lang]["reference_labels_exact"], 10)
            self.assertEqual(counts[lang]["correct_abstentions"], 2)
        self.assertEqual(counts["amount"]["exact"], 18)
        self.assertNotEqual(
            labels_by_turn(["[PERSON_1]", "[PERSON_2]"]),
            labels_by_turn(["[PERSON_1] [PERSON_2]", ""]),
        )

    def test_cohort_keeps_semantic_types_as_linkage_risks(self):
        views = [
            parse(request(text))
            for text in ("I can pay $1250.", "I can pay $1550.", "I can pay $220.")
        ]
        report = audit_cohort([AuditCase(view, draft(view), ()) for view in views], minimum=2)
        self.assertEqual(report["en"]["rare_profile"], 1)
