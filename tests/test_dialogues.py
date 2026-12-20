"""Check every authored conversation, mention and approval in the second configuration."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from anonymini.audit import LABEL, probe_hits, residual
from anonymini.schema import Reject
from evaluation.score import SUITES, fixtures
from evaluation.utility import examples
from research.corpus import paragraphs, serialized
from research.dialogues import LEDGER, conversations, reviewed, ticket, view


class DialogueTests(unittest.TestCase):
    def test_actions_exactly_reconstruct_targets_and_unknown_links_stay_unknown(self):
        data = reviewed()
        for split, count, families, nturns, unresolved in (
            ("train", 144, 36, 420, 36),
            ("validation", 24, 24, 66, 6),
        ):
            rows = data[split]
            self.assertEqual(len(rows), count)
            self.assertEqual(len({r["family"] for r in rows}), families)
            self.assertEqual(
                Counter(r["language"] for r in rows), dict.fromkeys(("en", "sv", "es"), count // 3)
            )
            turns = ambiguous = 0
            for row in rows:
                self.assertEqual(row["review"], "codex")
                previous = set()
                self.assertEqual(view(row).view, "shared")
                for j, t in enumerate(row["turns"]):
                    self.assertEqual(t["speaker"], "AB"[j % 2])
                    turns += 1
                    offset = 0
                    result = []
                    removed = []
                    for mention in t["mentions"]:
                        a, b = mention["start"], mention["end"]
                        self.assertTrue(offset <= a < b <= len(t["text"]))
                        value = t["text"][a:b]
                        labels = mention["referents"]
                        self.assertTrue(labels and all(LABEL.fullmatch(x) for x in labels))
                        result.append(t["text"][offset:a])
                        if mention["action"] == "replace":
                            self.assertEqual(len(labels), 1)
                            result.append(labels[0])
                            previous.add(labels[0])
                            removed.append(value)
                        else:
                            self.assertEqual(mention["action"], "preserve")
                            self.assertTrue(set(labels) <= previous)
                            ambiguous += int(len(labels) > 1)
                            result.append(value)
                        offset = b
                    result.append(t["text"][offset:])
                    self.assertEqual("".join(result), t["target"])
                    self.assertFalse(residual([t["target"]]))
                    self.assertEqual(probe_hits([t["target"]], removed), 0)
            self.assertEqual((turns, ambiguous), (nturns, unresolved))

    def test_families_and_dialogue_turns_do_not_cross_splits(self):
        older = {t.casefold() for suite in SUITES for r, _ in fixtures(suite) for t in r["turns"]}
        paragraphs_seen = {
            r["text"].casefold() for s in ("train", "validation") for r in paragraphs(s)
        }
        families = set()
        utterances = set()
        for split in ("train", "validation"):
            rows = list(conversations(split))
            group = {r["family"] for r in rows}
            text = {t["text"].casefold() for r in rows for t in r["turns"]}
            self.assertFalse(families & group)
            self.assertFalse(text & (utterances | older | paragraphs_seen))
            families.update(group)
            utterances.update(text)
        prompts = {t.casefold() for r in examples() for t in r["turns"]}
        self.assertFalse(utterances & prompts)
        fresh = list(examples("generalization"))
        self.assertEqual(Counter(x["language"] for x in fresh), {"en": 12, "sv": 12, "es": 12})
        challenge = {t.casefold() for r in fresh for t in r["turns"]}
        self.assertFalse(challenge & (prompts | utterances | older | paragraphs_seen))

    def test_reviews_are_bound_to_utterances_targets_links_and_rule_drafts(self):
        row = next(conversations("train"))
        old = ticket(row)
        self.assertEqual(old, ticket(row))
        self.assertNotIn("Speaker ", serialized(old))
        row["turns"][0]["mentions"][0]["referents"] = ["[SUITCASE_4]"]
        self.assertNotEqual(ticket(row)["binding"], old["binding"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "decisions.jsonl"
            lines = LEDGER.read_text(encoding="utf8").splitlines()
            path.write_text("\n".join(lines[1:]), encoding="utf8")
            with self.assertRaisesRegex(Reject, "reference_review"):
                reviewed(path)
            changed = json.loads(lines[0])
            changed["binding"] = "0" * 64
            lines[0] = serialized(changed)
            path.write_text("\n".join(lines), encoding="utf8")
            with self.assertRaisesRegex(Reject, "reference_review"):
                reviewed(path)
