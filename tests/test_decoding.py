"""The diagnostic decoder must respect BIO globally, including malformed local maxima."""

import itertools
import math
import random
import unittest

from anonymini.schema import MAX_TOKENS, Reject, Span
from evaluation.decoding import WIDTH, Replay, labels


def row(*values):
    return [*values, *([-100.0] * (WIDTH - len(values)))]


def legal(path):
    return all(k == 0 or k % 2 or i and path[i - 1] in (k - 1, k) for i, k in enumerate(path))


class DecoderTests(unittest.TestCase):
    def test_never_start_inside_or_jump_between_kinds(self):
        scores = [row(2, 3, 50), row(2, 1, 8, 1, 9)]
        self.assertEqual(labels(scores, None), [2, 4])
        self.assertEqual(labels(scores, 0), [1, 2])

    def test_future_word_can_change_first_choice(self):
        scores = [row(5, 4), row(2, 0, 7)]
        self.assertEqual(labels(scores, None), [0, 2])
        self.assertEqual(labels(scores, 0), [1, 2])

    def test_bonus_can_also_absorb_a_word(self):
        scores = [row(1, 7), row(1, 0, 0.8)]
        self.assertEqual(labels(scores, 0), [1, 0])
        self.assertEqual(labels(scores, 0.5), [1, 2])
        self.assertEqual(labels([row(0, 0, 0)] * 2, 0), [0, 0])
        # The leading O always wins a tie at the end of a path.
        self.assertEqual(labels([row(0, 0), row(0, 0, 0)], 0), [0, 0])

    def test_agrees_with_exhaustive_path_search(self):
        rng = random.Random(1729)
        paths = [x for x in itertools.product(range(5), repeat=4) if legal(x)]
        for _ in range(20):
            scores = [row(*(rng.uniform(-5, 5) for _ in range(5))) for _ in range(4)]
            for bonus in (0.0, 0.5):

                def score(path, weight=bonus, emissions=scores):
                    return sum(
                        z[k] + weight * (k in {2, 4}) for z, k in zip(emissions, path, strict=True)
                    )

                self.assertEqual(tuple(labels(scores, bonus)), max(paths, key=score))

    def test_bounded_finite_scores_and_single_view(self):
        for bad in (
            [],
            [row(1)] * (MAX_TOKENS + 1),
            [[0]],
            [row(math.nan)],
            [row(-math.inf)],
            [row(1e30)],
        ):
            with self.assertRaises(Reject):
                labels(bad, None)
        with self.assertRaises(Reject):
            labels([row(1)], 0.75)
        reader = Replay("Mira", [Span(0, 4, "PERSON")])
        reader.detect("Mira").clear()
        self.assertEqual(reader.detect("Mira"), [Span(0, 4, "PERSON")])
        with self.assertRaises(ValueError):
            reader.detect("Mina")
