"""The detector may overrun a noun. Keep the complaint and the terms."""

import unittest

from anonymini.descriptions import detail_kind
from anonymini.schema import Reject, Span
from tests.test_pipeline import render


class Mark:
    def __init__(self, phrase):
        self.phrase = phrase

    def detect(self, text):
        start = text.index(self.phrase)
        return [Span(start, start + len(self.phrase), "DETAIL")]


class Boundaries(unittest.TestCase):
    def test_detected_damage_clause(self):
        for lang, obj, damage, verb, label in [
            (
                "en",
                "The old mandolin",
                " with a cracked bridge",
                " arrived yesterday.",
                "MUSICAL_INSTRUMENT",
            ),
            ("sv", "En röd resväska", " med ett trasigt handtag", " gick sönder.", "SUITCASE"),
            ("es", "La maleta azul", " con un asa rota", " necesita reparación.", "SUITCASE"),
        ]:
            with self.subTest(lang=lang):
                self.assertEqual(
                    render(obj + damage + verb, language=lang, detector=Mark(obj + damage)),
                    [f"[{label}_1]" + damage + verb],
                )

    def test_claims_inside_an_overlong_span_are_never_erased(self):
        for lang, word in [
            ("es", "ofrezco"),
            ("es", "ofrezca"),
            ("es", "consintió"),
            ("es", "acordamos"),
            ("es", "acordó"),
            ("es", "acordaron"),
            ("sv", "bestred"),
        ]:
            with self.subTest(word=word), self.assertRaises(Reject):
                phrase = f"Jag {word} avgiften" if lang == "sv" else f"Yo {word} la tarifa"
                render(phrase + ".", language=lang, detector=Mark(phrase))
        phrase = "El acordeón tallado a mano"
        self.assertEqual(
            render(phrase + " llegó.", language="es", detector=Mark(phrase)),
            ["[MUSICAL_INSTRUMENT_1] llegó."],
        )

    def test_possessive_compounds_have_the_right_head(self):
        for phrase, label in [
            ("nuestro estuche de guitarra", "INSTRUMENT_CASE"),
            ("nuestra silla de ruedas", "MOBILITY_AID"),
            ("esa caja de herramientas", "TOOLBOX"),
            ("ese banco de jardín", "BENCH"),
        ]:
            with self.subTest(phrase=phrase):
                self.assertEqual(detail_kind(phrase, "es"), label)

    def test_ambiguous_shades_do_not_force_a_link(self):
        with self.assertRaisesRegex(Reject, "^ambiguous$"):
            render(
                "A dark-blue suitcase with a silver clasp arrived.",
                "A pale-blue suitcase with an engraved buckle arrived.",
                "Return the blue one.",
            )
