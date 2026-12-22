"""Protect the registered comparison from reuse as a new primary verdict."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation import fresh, fresh_stats, frontier, role_replay
from research import roles


class Replay(unittest.TestCase):
    def test_input_files_must_be_bounded_regular_objects(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "summary"
            p.write_bytes(b"{}")
            link = p.parent / "alias"
            link.symlink_to(p)
            for invalid in (p.parent, link, p.parent / "missing"):
                with self.assertRaises(ValueError):
                    role_replay.pinned(invalid, frontier.sha(b"{}"))
            self.assertEqual(role_replay.pinned(p, frontier.sha(b"{}")), {})
            for raw in (b"[]", b"null", b" " * (2**22) + b"{}"):
                p.write_bytes(raw)
                with self.assertRaises(ValueError):
                    role_replay.pinned(p, frontier.sha(raw))

    def test_rechecks_reference_counts_prompts_parents_and_outputs(self):
        rows = fresh.cases()
        pin = fresh.PRIMARY_PARENT
        binding = fresh.fingerprint()
        outputs = {
            c.id: {
                "turns": list(c.targets) if c.targets is not None else None,
                "invalid": False,
                "score": frontier.grade(c, c.targets),
            }
            for c in rows
        }
        counts = fresh_stats.aggregate(rows, {k: v["score"] for k, v in outputs.items()})
        answers = b"".join(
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
            for c in rows
        )
        base = {"base": "m", "base_revision": "r", "adapter_sha256": pin}
        candidate = dict(base, parent=pin, adapter_sha256="c" * 64, plan_sha256="d" * 64)
        systems = {"mbert": base, "mbert/roles_context": candidate}
        development = {
            "scope": "development-only",
            "seed": fresh_stats.SEED,
            "suite": "roles",
            "role_edition": roles.lineage(),
            "runs": {k: dict(v, implementation=binding["learned"]) for k, v in systems.items()},
        }
        comparison = {
            "seed": fresh_stats.SEED,
            "primary": fresh.PRIMARY,
            "draws": fresh_stats.DRAWS,
            "clusters": fresh.TOPICS,
            "analysis_sha256": frontier.sha(Path(fresh_stats.__file__).read_bytes()),
            "verdict": "criterion_not_met",
            "binding": binding,
            "systems": {
                "mbert": {"meta": base},
                "neon": {
                    "meta": {"model": frontier.MODEL, "reference_sha256": frontier.sha(answers)},
                    "counts": counts,
                },
            },
        }
        with TemporaryDirectory() as tmp:
            files = []
            for k, meta in systems.items():
                path = Path(tmp) / str(len(files))
                path.write_text(
                    json.dumps({"system": k, "binding": binding, "meta": meta, "cases": outputs})
                )
                files.append(path)
            replay = role_replay.analysis
            actual = replay(files, development, comparison, answers)
            self.assertNotIn("verdict", actual)
            self.assertNotIn("turns", json.dumps(actual))
            self.assertEqual(actual["scope"], "exploratory-role-replay")
            self.assertEqual(actual["archived_binding"], comparison["binding"])
            for bad in (
                dict(binding, other="untrusted"),
                dict(binding, learned="not a digest"),
                dict(binding, rules=None),
                {k: v for k, v in binding.items() if k != "rules"},
            ):
                with self.assertRaises(ValueError):
                    replay(files, development, dict(comparison, binding=bad), answers)
            for bad in (
                {k: v for k, v in comparison.items() if k != "primary"},
                dict(comparison, systems=None),
                dict(comparison, systems={"neon": None}),
                dict(comparison, systems={"neon": comparison["systems"]["neon"], "mbert": {}}),
            ):
                with self.assertRaises(ValueError):
                    replay(files, development, bad, answers)
            for bad in (None, {}, {"mbert": {}}):
                with self.assertRaises(ValueError):
                    replay(files, dict(development, runs=bad), comparison, answers)
            invalid = Path(tmp) / "bad"
            invalid.write_text("[]")
            with self.assertRaises(ValueError):
                replay([*files, invalid], development, comparison, answers)
            with self.assertRaises(ValueError):
                replay(files, [], comparison, answers)
            self.assertEqual(
                actual["paired"]["mbert/roles_context vs mbert"]["joint"]["delta_pp"], 0.0
            )
            self.assertEqual(
                actual["paired"]["mbert/roles_context vs neon"]["violation"]["delta_pp"], 0.0
            )
            with self.assertRaises(ValueError):
                role_replay.pinned(files[0], "d" * 64)
            for broken in [
                (files, development, comparison, answers + b"\n"),
                (files, development, dict(comparison, verdict="no_reference"), answers),
                (files, dict(development, role_edition={}), comparison, answers),
                (files[1:], development, comparison, answers),
                (files[:1], development, comparison, answers),
                (files + files, development, comparison, answers),
            ]:
                with self.assertRaises(ValueError):
                    replay(*broken)
            comparison["systems"]["mbert"] = {"meta": dict(base, adapter_sha256="f" * 64)}
            with self.assertRaises(ValueError):
                replay(files, development, comparison, answers)
            comparison["systems"]["mbert"] = {"meta": base}
            comparison["systems"]["neon"]["counts"] = {}
            with self.assertRaises(ValueError):
                replay(files, development, comparison, answers)
