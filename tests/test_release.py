"""Only pinned, complete E2B and mBERT experiments can enter local Apache 2.0 drafts."""

import copy
import hashlib
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from anonymini.schema import Reject
from research import release

HAS_MODEL = all(importlib.util.find_spec(n) for n in ("torch", "peft", "transformers"))
VERSION = "a" * 40
PIN = "b" * 64
IDS = {"train": "e" * 64, "validation": "d" * 64}


def manifest():
    from anonymini.model import checksum
    from research.gemma4 import BASE, REVISION
    from research.resources import THREADS
    from research.supplement import lineage
    from research.train import BATCH, EPOCHS, expanded_code, recipe

    counts = {
        "tp": 61,
        "fp": 0,
        "fn": 0,
        "paragraphs": 69,
        "exact": 69,
        "unchanged": 8,
        "overredacted": 0,
    }
    row = {k: v * 3 for k, v in counts.items()}
    row.update(
        loss=0.1,
        macro_f2=1.0,
        f2=1.0,
        languages={lang: dict(counts, f2=1.0) for lang in ("en", "es", "sv")},
    )
    return {
        "base": BASE,
        "revision": REVISION,
        "private": "canary",
        "experiment": {
            "train_sha256": IDS["train"],
            "validation_sha256": IDS["validation"],
            "review_sha256": checksum(release.TRAIN_REVIEW),
            "validation_review_sha256": checksum(release.VALIDATION_REVIEW),
            "batch_size": BATCH,
            "seed": 1729,
            "threads": 1,
            "selected_epoch": 1,
            "supplement": lineage(),
            "training_rows": 12906,
            "recipe": recipe(),
            "expanded_code": expanded_code(BASE),
            "history": [dict(row, epoch=i) for i in range(1, EPOCHS + 1)],
            "fit_limits": {
                "threads": dict.fromkeys(THREADS, "1"),
                "device": "cpu",
                "monitor_swap": True,
                "nice": 19,
                "reserve_override_gib": None,
            },
            "unrelated": "canary",
        },
    }


def report():
    metrics = {"metrics": {k: {} for k in ("all", "en", "sv", "es")}}
    return {
        "inputs": {"train_spans": 19790},
        "validation": {"macro_f2": 0.9, "exact": 188},
        "validation_drafts": {"gemma": {"all": {"exact_target": 166}}},
        "coreference": {"gemma": metrics},
        "implementation": {"sha256": PIN},
        "adapter_sha256": PIN,
        "selected_epoch": 2,
        "base_revision": VERSION,
        "transfer": dict.fromkeys(("gemma", "rules", "reference", "mask"), metrics),
    }


class CardTests(unittest.TestCase):
    def assert_pair_documented(self, text):
        for word in (
            "bindings",
            "disputes",
            "Unicode 14.0.0",
            "sha256sum -c SHA256SUMS",
            "ARM64",
            "No GPU is required",
            '(cd "$ADAPTER" && shasum -a 256 -c SHA256SUMS)',
            '(cd "$DATASET" && shasum -a 256 -c SHA256SUMS)',
            "supplemental training review",
            "dataset.json",
            "SHA256SUMS",
            "review.json",
            "provider terms and redistribution rights",
            "SlotStatus::Unavailable",
            "busy",
            "Restart the process",
        ):
            self.assertIn(word, text)
        for section in text.split("### Rust"):
            for limit in (
                "RAYON_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "MKL_NUM_THREADS",
            ):
                self.assertIn(limit + "=1", section)
            self.assertIn("TOKENIZERS_PARALLELISM=false", section)

    def test_source_pin_rejects_uncommitted_or_malformed_values(self):
        for commit, status in [(b"a" * 40, b"?? model.py"), (b"invalid", b"")]:
            with (
                patch("subprocess.check_output", side_effect=[commit, status]),
                self.assertRaises(Reject),
            ):
                release.revision()
        with patch("subprocess.check_output", side_effect=[VERSION.encode() + b"\n", b""]):
            self.assertEqual(release.revision(), VERSION)

    def test_mbert_dispatch_and_overlap_rejection(self):
        with (
            patch(
                "sys.argv",
                [
                    "release",
                    "--size",
                    "mbert",
                    "--adapter",
                    "source",
                    "--output",
                    "new",
                    "--expected-sha256",
                    PIN,
                ],
            ),
            patch.object(release, "stage") as stage,
        ):
            release.main()
        stage.assert_called_once_with(Path("new"), Path("source"), PIN, size="mbert")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "fit"
            source.mkdir()
            link = root / "alias"
            link.symlink_to(source)
            for dest in (source / "draft", link / "draft"):
                with self.assertRaisesRegex(Reject, "overlapping_paths"):
                    release.stage(dest, source, PIN, size="mbert")
            self.assertEqual(list(source.iterdir()), [])

    def test_encoder_card_identifies_the_pinned_runner_and_license(self):
        sample = report()
        text = release.describe(sample, VERSION, 182, size="mbert")
        self.assert_pair_documented(text)
        self.assertIn("google-bert/bert-base-multilingual-cased", text)
        self.assertIn("license: apache-2.0", text)
        self.assertIn("--size mbert", text)
        self.assertIn("Rust 1.88", text)
        self.assertIn("VECLIB_MAXIMUM_THREADS=1", text.split("### Rust")[1])
        self.assertIn("mBERT with rules, Spanish", text)
        self.assertIn("tree/" + VERSION, text)
        self.assertIn("anonymini-mbert-cased-bio-v1", text)
        self.assertNotIn("Gemma", text)
        self.assertNotIn("{{", text)
        with self.assertRaisesRegex(Reject, "arguments"):
            release.stage(Path("unused"), Path("adapter"), PIN, size="unknown")
        with (
            self.assertRaisesRegex(Reject, "arguments"),
            patch("sys.argv", ["release", "--size", "e2b", "--size", "mbert"]),
        ):
            release.main()

    def test_uses_scores_not_private_metadata(self):
        from research.pack import card

        sample = report() | {"private": "canary"}
        text = release.describe(sample, VERSION, 315)
        for phrase in (
            "5.1 billion total",
            "2.3 billion effective",
            "9.54 GiB",
            "frozen prefix layers",
        ):
            self.assertIn(phrase, text)
        self.assertIn("license: apache-2.0", text)
        self.assert_pair_documented(text)
        self.assertIn("google/gemma-4-E2B-it", text)
        self.assertIn("166 of 207", text)
        self.assertIn(PIN, text)
        self.assertIn("19,790 reviewed spans", text)
        self.assertIn("anonymini-gemma4-e2b-bio-v1", text)
        self.assertIn("README.md", release.SCOPE)
        self.assertIn(".gitignore", release.SCOPE)
        self.assertIn("SlotStatus::Unavailable", text)
        self.assertIn("rust", release.SCOPE)
        self.assertIn("tests", release.SCOPE)
        self.assertIn("--size e2b", text)
        self.assertIn("cargo build --release --locked", text)
        self.assertIn("tree/" + VERSION, text)
        self.assertNotIn("canary", text)
        self.assertNotIn("{{", text)
        with self.assertRaisesRegex(ValueError, "unfilled template"):
            card("model-gemma4", code=VERSION)
        with self.assertRaisesRegex(Reject, "source_changed"):
            card("model-gemma4")


@unittest.skipUnless(HAS_MODEL, "requires model extras")
class DraftTests(unittest.TestCase):
    def setUp(self):
        context = patch.dict(os.environ)
        context.start()
        self.addCleanup(context.stop)

    def test_complete_expanded_fit_is_sanitized(self):
        meta = manifest()
        clean = release.experiment(meta, IDS)
        self.assertNotIn("canary", repr(clean))
        self.assertEqual(clean["history"], meta["experiment"]["history"])
        for key, value in (
            ("train_sha256", "0" * 64),
            ("validation_review_sha256", "x"),
            ("training_rows", 6426),
            ("selected_epoch", 2),
            ("seed", 1730),
            ("expanded_code", {}),
            ("supplement", {}),
            ("history", meta["experiment"]["history"][:-1]),
        ):
            bad = copy.deepcopy(meta)
            bad["experiment"][key] = value
            with self.subTest(key=key), self.assertRaises(Reject):
                release.experiment(bad, IDS)

    def test_malformed_pin_and_existing_draft_stop_before_load(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("research.infer.load_pinned") as load,
        ):
            root = Path(tmp)
            for bad in (None, "", VERSION[:-1], VERSION.upper()):
                with self.assertRaisesRegex(Reject, "source_changed"):
                    release.stage_model(root, root, PIN, IDS, bad)
            for pin in (None, " ", PIN.upper(), PIN[:-1], PIN + "\n"):
                with self.assertRaises(Reject):
                    release.stage(root / "out", root, pin)
            with self.assertRaises(FileExistsError):
                release.stage(root, root, PIN)
            link = root / "out"
            link.symlink_to(root / "missing")
            with self.assertRaises(FileExistsError):
                release.stage(link, root, PIN)
            load.assert_not_called()

    def test_paired_verification_rejects_stale_recipe_or_history_before_base(self):
        from argparse import Namespace

        from research import infer, mbert
        from research.train import expanded_code

        with tempfile.TemporaryDirectory() as root, patch.object(infer, "_load") as load:
            adapter = Path(root)
            (adapter / "adapter.safetensors").write_bytes(b"example")
            meta = manifest()
            exp = meta["experiment"]
            expected = {
                k: exp[k]
                for k in (
                    "train_sha256",
                    "validation_sha256",
                    "review_sha256",
                    "validation_review_sha256",
                    "supplement",
                )
            }
            args = Namespace(size="e2b", adapter=adapter, expected_sha256=PIN)
            for field, invalid in (
                ("expanded_code", {}),
                ("history", []),
                ("history", [exp["history"][0]]),
                ("training_rows", 1),
                ("seed", 1730),
                ("fit_limits", {}),
                ("recipe", {}),
            ):
                changed = {**meta, "experiment": {**exp, field: invalid}}
                (adapter / "adapter.json").write_text(json.dumps(changed))
                with self.subTest(size="e2b", field=field, invalid=invalid):
                    with self.assertRaises(Reject):
                        infer.load_pinned(args, expected_fit=expected)
                load.assert_not_called()
            for top_field in ("base", "revision"):
                changed = {**meta, top_field: "wrong"}
                (adapter / "adapter.json").write_text(json.dumps(changed))
                with self.subTest(size="e2b", top_field=top_field):
                    with self.assertRaisesRegex(Reject, "dataset_mismatch"):
                        infer.load_pinned(args, expected_fit=expected)
                load.assert_not_called()
            (adapter / "adapter.json").write_text(json.dumps(meta))
            infer.load_pinned(args, expected_fit=expected)
            load.assert_called_once()

            load.reset_mock()
            mbert_meta = copy.deepcopy(meta)
            mbert_meta.update(base=mbert.BASE, revision=mbert.REVISION)
            mbert_meta["experiment"]["expanded_code"] = expanded_code(mbert.BASE)
            mbert_meta["experiment"]["challenger_code"] = mbert.implementation()
            mbert_args = Namespace(size="mbert", adapter=adapter, expected_sha256=PIN)
            for field, invalid in (
                ("training_rows", 1),
                ("history", [exp["history"][0]]),
                ("challenger_code", "stale"),
            ):
                changed = copy.deepcopy(mbert_meta)
                changed["experiment"][field] = invalid
                (adapter / "adapter.json").write_text(json.dumps(changed))
                with self.subTest(size="mbert", field=field), self.assertRaises(Reject):
                    infer.load_pinned(mbert_args, expected_fit=expected)
                load.assert_not_called()
            (adapter / "adapter.json").write_text(json.dumps(mbert_meta))
            infer.load_pinned(mbert_args, expected_fit=expected)
            load.assert_called_once()

    def test_replay_encoder_only_after_verified_reencoding(self):
        from huggingface_hub import ModelCard

        from research import mbert
        from research.train import expanded_code

        meta = manifest()
        meta.update(base=mbert.BASE, revision=mbert.REVISION)
        meta["experiment"]["expanded_code"] = expanded_code(mbert.BASE)
        with self.assertRaisesRegex(Reject, "invalid_fit"):
            release.experiment(meta, IDS, size="mbert")
        meta["experiment"]["challenger_code"] = mbert.implementation()
        clean = release.experiment(meta, IDS, size="mbert")
        self.assertNotIn("canary", repr(clean))
        with self.assertRaises(Reject):
            release.experiment(meta, IDS)
        self.assertEqual(clean["challenger_code"], mbert.implementation())
        original, final = Mock(), Mock()
        final.adapter.return_value = {"projection": Mock(numel=lambda: 901)}
        evidence = report()
        evidence["base_revision"] = mbert.REVISION
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("evaluation.diagnostics.budget"),
            patch(
                "research.infer.load_pinned",
                side_effect=[(original, meta), (final, {"experiment": clean})],
            ) as load,
            patch("evaluation.report.replay", return_value=evidence),
        ):
            root = Path(tmp) / "model"
            adapter = Path(tmp) / "source"
            original.save.side_effect = lambda path, meta: path.mkdir()
            release.stage_model(root, str(adapter), PIN, IDS, VERSION, size="mbert")
            self.assertIn("gemma", evidence["transfer"])
            self.assertNotIn("mbert", evidence["transfer"])
            original.save.assert_called_once_with(root, clean)
            self.assertEqual([c.args[0].adapter for c in load.call_args_list], [adapter, root])
            self.assertTrue(
                all(
                    c.args[0].expected_sha256 == PIN and c.args[0].size == "mbert"
                    for c in load.call_args_list
                )
            )
            card = ModelCard.load(root / "README.md")
            self.assertEqual(card.data.base_model, mbert.BASE)
            data = json.loads((root / "evaluation.json").read_text())
            self.assertIn("mbert", data["validation_drafts"])
            self.assertIn("mbert", data["transfer"])
            self.assertNotIn("gemma", data["transfer"])
            self.assertIn("BERT", (root / "NOTICE").read_text())
            self.assertEqual(data["code_revision"], VERSION)

    def test_atomic_encoder_reload_and_rejection(self):
        from research import mbert
        from research.train import expanded_code

        meta = manifest()
        meta.update(base=mbert.BASE, revision=mbert.REVISION)
        meta["experiment"].update(
            expanded_code=expanded_code(mbert.BASE), challenger_code=mbert.implementation()
        )
        clean = release.experiment(meta, IDS, size="mbert")

        def dataset(path, *, supplement, code):
            self.assertEqual((supplement, code), (True, VERSION))
            path.mkdir(parents=True)
            (path / "review.json").write_text("{}\n")
            return IDS

        for mode, reason in [
            ("ok", None),
            ("digest", "checkpoint_changed"),
            ("experiment", "checkpoint_changed"),
            ("duplicate", "ambiguous_result"),
            ("revision", "source_changed"),
        ]:
            initial, checked = Mock(), Mock()
            initial.save.side_effect = lambda path, experiment: path.mkdir()
            checked.adapter.return_value = {"head": Mock(numel=lambda: 901)}
            evidence = report()
            evidence["base_revision"] = mbert.REVISION
            if mode == "digest":
                evidence["adapter_sha256"] = "1" * 64
            if mode == "duplicate":
                evidence["transfer"]["mbert"] = {}
            readonly = {"experiment": {} if mode == "experiment" else clean}
            with (
                self.subTest(mode=mode),
                tempfile.TemporaryDirectory() as tmp,
                patch("research.release.dataset", side_effect=dataset),
                patch(
                    "research.release.revision",
                    side_effect=[VERSION, "2" * 40 if mode == "revision" else VERSION],
                ),
                patch("research.resources.single_job"),
                patch("research.resources.check_pressure"),
                patch("evaluation.diagnostics.budget"),
                patch("evaluation.report.pin_replay"),
                patch(
                    "research.infer.load_pinned", side_effect=[(initial, meta), (checked, readonly)]
                ),
                patch("evaluation.report.replay", return_value=evidence) as replay,
            ):
                root = Path(tmp)
                output = root / "draft"
                if reason is None:
                    release.stage(output, root / "source", PIN, size="mbert")
                    row = json.loads((output / "model/evaluation.json").read_bytes())
                    self.assertIn("mbert", row["transfer"])
                    self.assertIn("  dataset.json\n", (output / "model/SHA256SUMS").read_text())
                    self.assertTrue((output / "dataset/SHA256SUMS").is_file())
                else:
                    with self.assertRaisesRegex(Reject, reason):
                        release.stage(output, root / "source", PIN, size="mbert")
                    self.assertEqual(list(root.iterdir()), [])
                self.assertEqual(replay.call_count, int(mode != "experiment"))
                initial.close.assert_not_called()
                checked.close.assert_not_called()

    def test_atomic_reload_and_public_card(self):
        from huggingface_hub import ModelCard

        meta = manifest()
        clean = release.experiment(meta, IDS)

        def dataset(path, *, supplement, code):
            self.assertEqual(code, VERSION)
            self.assertTrue(supplement)
            path.mkdir(parents=True)
            (path / "fiction").write_text("draft")
            (path / "review.json").write_text("{}\n")
            return IDS

        def save(path, experiment):
            self.assertEqual(experiment, clean)
            self.assertNotIn("canary", repr(experiment))
            path.mkdir()
            (path / "adapter.safetensors").write_bytes(b"mock weights")
            (path / "adapter.json").write_text(json.dumps(experiment))

        for mode in ("ok", "validation", "experiment", "digest", "revision", "output"):
            original, final = Mock(), Mock()
            original.save.side_effect = save
            final.adapter.return_value = {"head": Mock(numel=lambda: 901)}
            revisions = [VERSION, "1" * 40 if mode == "revision" else VERSION]
            readonly = {"experiment": {} if mode == "experiment" else clean}
            evidence = report()
            if mode == "digest":
                evidence["adapter_sha256"] = "0" * 64
            with (
                self.subTest(mode=mode),
                tempfile.TemporaryDirectory() as tmp,
                patch("research.release.dataset", side_effect=dataset),
                patch("research.release.revision", side_effect=revisions),
                patch("research.resources.single_job"),
                patch("research.resources.check_pressure"),
                patch.dict(os.environ, {"TOKENIZERS_PARALLELISM": "true"}),
                patch("evaluation.diagnostics.budget"),
                patch("evaluation.report.pin_replay"),
                patch(
                    "research.infer.load_pinned",
                    side_effect=[(original, meta), (final, readonly)],
                ) as load,
                patch("evaluation.report.replay", return_value=evidence) as replay,
            ):
                root = Path(tmp)
                output, adapter = root / "out", root / "in"
                if mode == "validation":
                    replay.side_effect = ValueError("changed validation")
                if mode == "output":
                    replay.side_effect = lambda *a, dest=output, data=evidence, **k: (
                        dest.mkdir() or data
                    )
                if mode == "ok":
                    release.stage(output, adapter, PIN)
                    card = ModelCard.load(output / "model/README.md")
                    self.assertEqual(card.data.license, "apache-2.0")
                    self.assertEqual(card.data.base_model, "google/gemma-4-E2B-it")
                    self.assertIn("901 newly trained", card.text)
                    self.assertEqual(
                        json.loads((output / "model/evaluation.json").read_text()),
                        evidence | {"code_revision": VERSION},
                    )
                    summary = json.loads((output / "model/dataset.json").read_bytes())
                    self.assertEqual(
                        summary,
                        {
                            "version": 1,
                            "default_fit": {
                                "train_sha256": IDS["train"],
                                "validation_sha256": IDS["validation"],
                            },
                            "inventory_sha256": hashlib.sha256(
                                (output / "dataset/SHA256SUMS").read_bytes()
                            ).hexdigest(),
                            "review_sha256": hashlib.sha256(
                                (output / "dataset/review.json").read_bytes()
                            ).hexdigest(),
                        },
                    )
                    self.assertIn("  dataset.json\n", (output / "model/SHA256SUMS").read_text())
                    for sub in ("model", "dataset"):
                        self.assertTrue((output / sub / "SHA256SUMS").is_file())
                    self.assertIn("Apache License", (output / "model/LICENSE").read_text())
                    self.assertIn("Google DeepMind", (output / "model/NOTICE").read_text())
                else:
                    error = {
                        "validation": ValueError,
                        "revision": Reject,
                        "output": FileExistsError,
                    }.get(mode, Reject)
                    with self.assertRaises(error):
                        release.stage(output, adapter, PIN)
                    if mode == "output":
                        self.assertEqual(list(output.iterdir()), [])
                    else:
                        self.assertEqual(list(root.iterdir()), [])
                self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
                self.assertEqual(os.environ["TOKENIZERS_PARALLELISM"], "false")
                self.assertEqual(
                    [
                        (c.args[0].size, c.args[0].adapter, c.args[0].expected_sha256)
                        for c in load.call_args_list
                    ],
                    [("e2b", adapter, PIN), ("e2b", original.save.call_args.args[0], PIN)],
                )
                original.close.assert_called_once()
                final.close.assert_called_once()
                if mode == "experiment":
                    replay.assert_not_called()
                else:
                    replay.assert_called_once_with(final, readonly, progress=release.log_phase)

    def test_full_replay_control_flow_calls_every_phase(self):
        from evaluation import report as scoring

        meta = manifest() | {"sha256": PIN}
        chosen = meta["experiment"]["history"][0]
        valid = {key: value for key, value in chosen.items() if key not in ("loss", "epoch")}
        rows = [{"spans": [{}, {}]}] * meta["experiment"]["training_rows"]
        calls = []
        with (
            patch(
                "research.train.prepare",
                side_effect=[(rows, IDS["train"]), ([], IDS["validation"])] * 3,
            ),
            patch("research.train.validate", return_value=valid),
            patch.object(scoring, "span_breakdown", return_value={"PERSON": valid}),
            patch.object(scoring, "overlap", return_value={}),
            patch.object(scoring, "comparison_views", return_value=[]),
            patch.object(scoring, "transformations", return_value={}),
            patch.object(scoring, "coreference", return_value={}),
            patch.object(scoring, "utility", return_value={}),
            patch.object(scoring, "evaluate", return_value={}) as evaluate,
        ):
            # The orchestration must work with and without the optional logger.
            result = scoring.replay(Mock(), meta, progress=calls.append)
            self.assertEqual(result, scoring.replay(Mock(), meta))
            self.assertEqual(evaluate.call_count, 2 * len(scoring.SUITES))
            with (
                patch.object(
                    scoring, "experiment_provenance", side_effect=[{"before": 1}, {"after": 2}]
                ),
                self.assertRaisesRegex(ValueError, "changed replay inputs"),
            ):
                scoring.replay(Mock(), meta)
        self.assertEqual(evaluate.call_count, 3 * len(scoring.SUITES))
        self.assertEqual(
            calls,
            [
                "validation",
                "span_counts",
                "validation_drafts",
                "utility",
                "generalization",
                "coreference",
                *scoring.SUITES,
            ],
        )
        self.assertEqual(result["inputs"]["train_spans"], len(rows) * 2)
        self.assertEqual(result["validation"], valid)

    def test_replay_cli_passes_external_artifact_pin(self):
        import io
        import sys
        from contextlib import redirect_stdout

        from evaluation import report

        for flag, name in (([], "report"), (["--comparison-only"], "comparison_only")):
            with (
                patch.object(
                    sys, "argv", ["report", "--adapter", "fit", "--expected-sha256", PIN, *flag]
                ),
                patch("research.resources.single_job"),
                patch.object(report, "check_pressure"),
                patch.object(report, "pin_replay"),
                patch.object(report, name, return_value={}) as call,
                patch.dict(os.environ, {"HF_HUB_OFFLINE": "0"}),
                redirect_stdout(io.StringIO()),
            ):
                report.main()
                call.assert_called_once_with(Path("fit"), expected_sha256=PIN)
                self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")

    def test_pack_budget_stops_before_creating_any_files(self):
        from research.pack import stage

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("research.resources.single_job"),
            patch("research.pack.source_version", return_value=VERSION),
            patch("evaluation.diagnostics.budget", side_effect=SystemExit("disk")) as budget,
            patch("evaluation.report.pin_replay") as pin,
        ):
            leaf = Path(tmp) / "new" / "out"
            with self.assertRaisesRegex(SystemExit, "disk"):
                stage(leaf, Path("adapter"), expected_sha256=PIN)
            budget.assert_called_once_with(Path(tmp), "270m")
            pin.assert_not_called()
            self.assertFalse(leaf.parent.exists())

    def test_replay_cli_requires_one_trusted_pin_and_directory(self):
        import io
        import sys
        from contextlib import redirect_stderr

        from evaluation import report as scoring

        for tail in (
            [],
            ["--expected-sha256", "not-a-digest"],
            ["--expected-sha256", PIN, "--expected-sha256", PIN],
            ["--expected-sha256", PIN, "--adapter", "other"],
        ):
            err = io.StringIO()
            with (
                patch.object(sys, "argv", ["report", "--adapter", "fit", *tail]),
                patch("research.resources.single_job") as lock,
                redirect_stderr(err),
                self.assertRaises(SystemExit) as exited,
            ):
                scoring.main()
            self.assertEqual(exited.exception.code, 2)
            self.assertNotIn("Traceback", err.getvalue())
            lock.assert_not_called()

    def test_staging_rejects_non_regular_adapter_before_loading_either_base(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch("evaluation.diagnostics.budget"),
            patch("research.infer._load") as load,
        ):
            source = Path(root)
            for size in ("e2b", "mbert"):
                for name in ("adapter.json", "adapter.safetensors"):
                    path = source / name
                    path.write_bytes(b"original")
                bad = source / "adapter.safetensors"
                bad.unlink()
                os.mkfifo(bad)
                with self.assertRaisesRegex(Reject, "incompatible_adapter"):
                    release.stage_model(source / "draft", source, PIN, IDS, VERSION, size=size)
                bad.unlink()
                bad.symlink_to(source / "adapter.json")
                with self.assertRaisesRegex(Reject, "incompatible_adapter"):
                    release.stage_model(source / "draft", source, PIN, IDS, VERSION, size=size)
                bad.unlink()
            load.assert_not_called()

    def test_replay_cli_takes_lock_before_importing_model_libraries(self):
        import subprocess
        import sys

        # Run in a clean interpreter even in a suite that already uses torch.
        code = """
import sys
from unittest.mock import patch
from evaluation import report
assert 'torch' not in sys.modules and 'transformers' not in sys.modules
with patch.object(sys, 'argv', ['report', '--adapter', 'absent', '--expected-sha256', 'a' * 64]), patch(
    'research.resources.single_job', side_effect=SystemExit('busy')
):
    try:
        report.main()
    except SystemExit as error:
        assert str(error) == 'busy'
    else:
        raise AssertionError('lock was ignored')
assert 'torch' not in sys.modules and 'transformers' not in sys.modules
"""
        subprocess.run([sys.executable, "-S", "-c", code], cwd=release.ROOT, check=True)

    def test_locked_staging_does_not_initialize_or_create_output(self):
        from research.pack import stage

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("research.release.revision", return_value=VERSION),
            patch("research.pack.source_version", return_value=VERSION),
            patch("research.resources.single_job", side_effect=SystemExit("busy")),
            patch("evaluation.report.pin_replay") as pin,
        ):
            leaf = Path(tmp) / "absent"
            for callback in (
                lambda: stage(leaf / "draft", Path(tmp) / "in", expected_sha256=PIN),
                lambda: release.stage(leaf / "draft", Path(tmp) / "in", PIN),
            ):
                with self.assertRaisesRegex(SystemExit, "busy"):
                    callback()
            pin.assert_not_called()
            self.assertFalse(leaf.exists())
