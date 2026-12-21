"""The diagnostic decoder must respect BIO globally, including malformed local maxima."""

import itertools
import math
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch

from anonymini.schema import MAX_TOKENS, Reject, Span
from evaluation.decoding import WIDTH, Replay, labels, paired
from evaluation.diagnostics import budget, write_new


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

                expected = min(
                    paths, key=lambda path, objective=score: (-objective(path), path[::-1])
                )
                self.assertEqual(tuple(labels(scores, bonus)), expected)

    def test_bounded_finite_scores_and_single_view(self):
        for bad in (
            [],
            [row(1)] * (MAX_TOKENS + 1),
            [[0]],
            [row(math.nan)],
            [row(-math.inf)],
            [row(1e30)],
            [row(1e20)],
            [row(-1e30)],
            [row(math.inf)],
            [row(True)],
            [row(None)],
            [row(10**500)],
            [None],
            None,
            3,
        ):
            for bonus in (None, 0.0, 0.5):
                with self.assertRaises(Reject):
                    labels(bad, bonus)
        for bonus in (0.75, False, True, "0.5", {}):
            with self.assertRaises(Reject):
                labels([row(1)], bonus)
        reader = Replay("Mira", [Span(0, 4, "PERSON")])
        reader.detect("Mira").clear()
        self.assertEqual(reader.detect("Mira"), [Span(0, 4, "PERSON")])
        with self.assertRaises(ValueError):
            reader.detect("Mina")

    def test_ties_prefer_lower_last_state_then_predecessor(self):
        scores = [
            row(0, 0, -100, 0, -100),
            row(-100, -100, 0, -100, 1),
            row(0, -100, 1, -100, -100),
        ]
        self.assertEqual(labels(scores, 0), [3, 4, 0])

    def test_every_category_can_be_continued(self):
        for start in range(1, WIDTH, 2):
            scores = [row(0), row(0), row(0)]
            scores[0][start], scores[1][start + 1], scores[2][start + 1] = 5, 7, 8
            self.assertEqual(labels(scores, 0), [start, start + 1, start + 1])

    def test_refusal_changes_and_unsafe_new_returns_are_counted(self):
        change = paired(Counter(exposed=1, lost_wording=1), Counter(abstained=1))
        self.assertEqual(+change, Counter(new_exposed=1, new_lost_wording=1, dropped_abstained=1))
        self.assertEqual(
            paired(Counter(abstained=1), Counter(exact_text=1))["dropped_exact_text"], 1
        )

    def test_atomic_write_never_follows_symlinks_or_clobbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "file"
            with self.assertRaises(ValueError):
                write_new(path, {"bad": math.nan})
            self.assertEqual(list(path.parent.iterdir()), [])
            write_new(path, {"ok": 1})
            with self.assertRaises(FileExistsError):
                write_new(path, {})
            link = path.with_name("link")
            link.symlink_to(path.with_name("missing"))
            with self.assertRaises(FileExistsError):
                write_new(link, {})
            with self.assertRaises(FileExistsError):
                write_new(path / "child", {})
            self.assertIn('"ok": 1', path.read_text())

    def test_streamed_budget_disallows_dense_base(self):
        for system, units in (("darwin", 2**30), ("linux", 2**20)):
            with (
                self.subTest(system=system),
                patch("evaluation.diagnostics.sys.platform", system),
                patch(
                    "evaluation.diagnostics.resource.getrusage",
                    return_value=Mock(ru_maxrss=6 * units),
                ),
                self.assertRaisesRegex(SystemExit, "memory limit"),
            ):
                budget(Path.cwd(), "e2b")
