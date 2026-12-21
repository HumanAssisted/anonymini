import json
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evaluation import fresh, frontier
from evaluation import fresh_stats as stats


class Comparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = fresh.cases()
        cls.gold = {c.id: frontier.grade(c, c.targets) for c in cls.rows}
        cls.stamp = {"rules": "policy", "learned": "learned"}
        cls.development = {"rules": {"implementation": "policy"}}
        cls.records = {
            c.id: {"score": cls.gold[c.id], "turns": c.targets, "invalid": False} for c in cls.rows
        }

    def test_frozen_cohort_and_labels(self):
        totals = stats.aggregate(self.rows, self.gold)
        self.assertEqual(
            [
                totals["all"][k]
                for k in (
                    "cases",
                    "pairs",
                    "eligible",
                    "joint",
                    "both_joint",
                    "links",
                    "clean",
                    "required",
                )
            ],
            [144, 72, 135, 144, 72, 48, 27, 9],
        )
        for lang in ("en", "es", "sv"):
            self.assertEqual(totals[lang]["pairs"], 24)
        self.assertEqual(len({c.task for c in self.rows}), 24)
        self.assertEqual(sum(len(c.turns) for c in self.rows), 255)
        for c in self.rows:
            self.assertEqual(
                json.loads(c.prompt().split("Input [language, turns]\n")[-1]), [c.lang, c.turns]
            )
            self.assertNotIn("|", c.prompt().split("Input [language, turns]\n")[-1])

    def test_archived_comparison_reconciles_every_paired_count(self):
        # These claims belong to the first pinned implementation. Subsequent
        # policy changes must not silently update the earlier model results.
        root = fresh.DATA.parent
        pin = "99d4222850e11660d7efee753e813fcca1bbdf87efa1fcf8f1557ef3a4a9474e"
        raw = frontier.pinned(root / "fresh-results.json", pin)
        archive = json.loads(raw)
        review = json.loads(
            frontier.pinned(
                root / "fresh-review.json",
                "9470b4fb4bea2b65fb2fbb0d61a8fa856f5179a0803853243087a59ca080aff5",
            )
        )
        self.assertEqual(review["results_sha256"], pin)
        self.assertEqual(archive["primary"], fresh.PRIMARY)
        self.assertEqual(
            archive["analysis_sha256"], frontier.sha(Path(stats.__file__).read_bytes())
        )
        self.assertEqual(archive["binding"]["data"], fresh.DATA_SHA)
        self.assertEqual(archive["binding"]["prompt"], frontier.PROMPT_SHA)
        self.assertEqual(archive["verdict"], "criterion_not_met")
        self.assertEqual(archive["clusters"], 24)
        self.assertEqual(archive["draws"], 20_000)
        systems = archive["systems"]
        self.assertEqual(len(systems), 17)
        self.assertEqual(systems[fresh.PRIMARY]["meta"]["parent"], fresh.PRIMARY_PARENT)
        self.assertEqual(systems["neon"]["meta"]["model"], frontier.MODEL)
        topics = {r.task for r in self.rows}
        languages = {"en", "es", "sv"}
        for name, result in systems.items():
            with self.subTest(name=name):
                self.assertEqual(set(result), {"counts", "meta", "sha256"})
                by = result["counts"]
                self.assertEqual(set(by), {"all"} | topics | languages)
                all_rows = by["all"]
                self.assertEqual(all_rows["cases"], 144)
                for parts in [languages, topics]:
                    self.assertEqual(
                        Counter(all_rows), sum((Counter(by[k]) for k in parts), Counter())
                    )
                if name in review["counts"]:
                    count = review["language_counts"][name]
                    self.assertEqual(set(count), languages)
                    self.assertTrue(all(sum(c.values()) == 48 for c in count.values()))
                    self.assertEqual(
                        sum((Counter(c) for c in count.values()), Counter()),
                        Counter(review["counts"][name]),
                    )
        self.assertEqual(set(review["counts"]), {"neon", fresh.PRIMARY})
        self.assertEqual(len(archive["paired"]), 25)
        for label, metrics in archive["paired"].items():
            local, other = label.split(" vs ")
            self.assertEqual(set(metrics), set(stats.METRICS))
            for field, value in metrics.items():
                with self.subTest(label=label, field=field):
                    a, b = [systems[k]["counts"]["all"][field] for k in [local, other]]
                    self.assertEqual(a - b, value["local_only"] - value["reference_only"])
                    n = 72 if field == "both_joint" else 144
                    self.assertEqual(value["n"], n)
                    self.assertEqual(value["delta_pp"], round(100 * (a - b) / n, 3))

    def test_all_languages_and_siblings_resampled_together(self):
        scores = deepcopy(self.gold)
        for c in self.rows:
            if c.task == "name":
                scores[c.id]["joint"] = 0
        delta = stats.paired(self.rows, scores, self.gold, draws=2000)
        for name, n, count in (("joint", 144, 6), ("both_joint", 72, 3)):
            self.assertEqual((delta[name]["n"], delta[name]["reference_only"]), (n, count))
            self.assertEqual(delta[name]["delta_pp"], -4.167)
            self.assertEqual(delta[name]["cluster_ci95_pp"], [-12.5, 0.0])
        self.assertEqual(delta["violation"]["cluster_ci95_pp"], [0.0, 0.0])
        for rows in (self.rows[:-1], self.rows[:-2], self.rows[:-48] + self.rows[:48]):
            with self.assertRaises(ValueError):
                stats.paired(rows, scores, self.gold, draws=20)

    def test_regrade_instead_of_trusting_counts(self):
        ref = {"system": "rules", "meta": {}, "binding": self.stamp, "cases": self.records}
        self.assertEqual(stats.checked(ref, self.rows, self.stamp, self.development), self.gold)
        for change in ["missing", "score", "turns", "invalid", "stamp", "wrong_parent"]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                data = deepcopy(ref)
                c = self.rows[0]
                if change == "missing":
                    del data["cases"][c.id]
                elif change == "score":
                    data["cases"][c.id]["score"]["joint"] = True
                elif change == "turns":
                    data["cases"][c.id]["turns"] = c.turns
                elif change == "invalid":
                    data["cases"][c.id]["invalid"] = True
                elif change == "stamp":
                    data["binding"] = {}
                else:
                    data["meta"] = {"parent": fresh.PRIMARY_PARENT}
                stats.checked(data, self.rows, self.stamp, self.development)

    def test_reference_requires_matching_prompt_and_first_answer(self):
        raw = b"".join(
            (
                json.dumps(
                    {
                        "id": c.id,
                        "model": frontier.MODEL,
                        "answer": json.dumps(c.targets),
                        "prompt_sha256": frontier.sha(c.prompt().encode()),
                    }
                )
                + "\n"
            ).encode()
            for c in self.rows
        )
        ref = {
            "system": "neon",
            "meta": {"reference_sha256": frontier.sha(raw), "model": frontier.MODEL},
            "binding": self.stamp,
            "cases": deepcopy(self.records),
        }
        self.assertEqual(
            stats.checked(ref, self.rows, self.stamp, self.development, raw), self.gold
        )
        with self.assertRaises(ValueError):
            stats.checked(ref, self.rows, self.stamp, self.development, None)
        c = self.rows[0]
        ref["cases"][c.id] = {"turns": None, "invalid": False, "score": frontier.grade(c, None)}
        with self.assertRaises(ValueError):
            stats.checked(ref, self.rows, self.stamp, self.development, raw)

    def test_local_only_never_claims_a_win(self):
        primary = {
            "base": "m",
            "base_revision": "r",
            "adapter_sha256": "a" * 64,
            "parent": fresh.PRIMARY_PARENT,
            "plan_sha256": "d" * 64,
        }
        parent = {"base": "m", "base_revision": "r", "adapter_sha256": fresh.PRIMARY_PARENT}
        runs = {
            **self.development,
            "mbert": {**parent, "implementation": "learned"},
            fresh.PRIMARY: {**primary, "implementation": "learned"},
        }
        evidence = json.dumps({"runs": runs, "seed": 1729, "scope": "development-only"}).encode()
        pin = frontier.sha(evidence)
        with (
            TemporaryDirectory() as tmp,
            patch.object(fresh, "fingerprint", return_value=self.stamp),
        ):
            paths = []
            for key, meta in [
                ("mbert", parent),
                (fresh.PRIMARY, primary),
                ("rules", {}),
                ("mask", {}),
            ]:
                data = {
                    "binding": self.stamp,
                    "system": key,
                    "meta": meta,
                    "cases": self.records
                    if key != "mask"
                    else frontier.run_records("mask", self.rows),
                }
                path = Path(tmp) / str(len(paths))
                path.write_text(json.dumps(data))
                paths.append(path)
            result = stats.summarize(paths, evidence, pin)
            self.assertEqual(result["verdict"], "no_reference")
            self.assertNotIn("turns", json.dumps(result))
            self.assertEqual(
                result["paired"][fresh.PRIMARY + " vs mbert"]["joint"]["delta_pp"], 0.0
            )
            for altered in [paths[1:], paths + paths[-1:]]:
                with self.assertRaises(ValueError):
                    stats.summarize(altered, evidence, pin)
            with self.assertRaises(ValueError):
                stats.summarize(paths, evidence, "0" * 64)
            primary["adapter_sha256"] = "e" * 64
            altered = json.dumps(
                {
                    "runs": {**runs, fresh.PRIMARY: {**primary, "implementation": "learned"}},
                    "scope": "development-only",
                    "seed": 1729,
                }
            ).encode()
            with self.assertRaises(ValueError):
                stats.summarize(paths, altered, frontier.sha(altered))
