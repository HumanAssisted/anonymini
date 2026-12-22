"""Public reproduction and local experimental inference safety contracts."""

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from anonymini.pipeline import draft
from anonymini.schema import MAX_BYTES, Reject
from research import infer, supplement, verify


class VerificationTests(unittest.TestCase):
    def test_stdlib_replay_with_fixed_fiction_and_no_dependencies(self):
        result = subprocess.run(
            [sys.executable, "-S", "-m", "research.verify", "--show"],
            capture_output=True,
            cwd=verify.ROOT,
            env={
                **os.environ,
                "LC_ALL": "C",
                "PYTHONCOERCECLOCALE": "0",
                "PYTHONUTF8": "0",
                "PYTHONIOENCODING": "ascii",
            },
            check=True,
        )
        self.assertFalse(result.stderr)
        rows = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(
            rows[-1],
            {
                "total": 14,
                "matched": 14,
                "method": "rules",
                "mismatches": [],
                "dataset_verified": False,
            },
        )
        self.assertEqual(len(rows), 15)
        self.assertEqual(
            {row["expected"]["withhold"] for row in rows[:-1] if isinstance(row["expected"], dict)},
            {"instruction", "recognition"},
        )

    def test_trained_mode_adds_three_real_validation_targets(self):
        from research.corpus import paragraphs
        from research.review import ticket

        valid = {r["id"]: r for r in paragraphs("validation")}
        codes = []
        for _, data, _, expectation in verify.examples():
            if "validation_id" in expectation:
                row = valid[expectation["validation_id"]]
                self.assertEqual(row["text"], data["turns"][0]["text"])
                self.assertEqual(ticket(row)["target"], expectation["turns"][0])
                codes.append(row["language"])
        self.assertEqual(sorted(codes), ["en", "es", "sv"])
        # A fake adapter that never supplies an edit cannot pass.
        detector = Mock()
        detector.detect.return_value = []
        result = verify.replay(detector)
        self.assertEqual(result["total"], 17)
        self.assertEqual(set(result["mismatches"]), {f"validation-{s}" for s in codes})

    def test_changes_to_fixtures_and_expected_results_are_detected_before_use(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "research").mkdir()
            fixture = root / "research/verification.json"
            shutil.copyfile(verify.ROOT / "research/verification.json", fixture)
            (root / "examples").mkdir()
            (root / "examples/ambiguity.json").write_text("unsolicited")
            output = io.StringIO()
            with redirect_stdout(output), self.assertRaisesRegex(ValueError, "fixture"):
                verify.replay(show=True, root=root)
            self.assertEqual(output.getvalue(), "")
            fixture.write_text("{}")
            with self.assertRaisesRegex(ValueError, "fixture"):
                verify.replay(root=root)

    def test_mismatch_never_echoes_changed_text_or_unknown_error(self):
        def broken(view, model):
            result = draft(view)
            result["turns"][0]["text"] = "untrusted"
            return result

        output = io.StringIO()
        with patch.object(verify, "draft", side_effect=broken), redirect_stdout(output):
            result = verify.replay(show=True)
        self.assertEqual(result["matched"], 2)
        self.assertNotIn("untrusted", output.getvalue())
        with (
            patch.object(verify, "draft", side_effect=Reject("untrusted")),
            self.assertRaises(Reject),
        ):
            verify.replay()
        with patch.object(verify, "draft", side_effect=Reject("model")), self.assertRaises(Reject):
            verify.replay()

    def test_speaker_ids_are_consistent_distinct_and_fresh(self):
        def same(view, detector):
            result = draft(view)
            for turn in result["turns"]:
                turn["speaker"] = "Speaker " + "f" * 24
            return result

        with (
            patch.object(verify, "draft", side_effect=same),
            self.assertRaisesRegex(Reject, "metadata"),
        ):
            verify.replay()

        def reused(view, detector):
            result = draft(view)
            result["turns"][0]["speaker"] = "Speaker " + "d" * 24
            result["turns"][-1]["speaker"] = "Speaker " + "d" * 24
            return result

        with (
            patch.object(verify, "draft", side_effect=reused),
            self.assertRaisesRegex(ValueError, "reused"),
        ):
            verify.replay()

    def test_checks_all_rebuilt_files_without_trusting_downloaded_paths(self):
        def stage(root, *, supplement):
            self.assertTrue(supplement)
            (root / "dataset/data").mkdir(parents=True)
            (root / "dataset/data/train.jsonl").write_bytes(b"one\n")
            (root / "dataset/SHA256SUMS").write_bytes(b"checked locally")

        with tempfile.TemporaryDirectory() as tmp, patch("research.pack.stage", side_effect=stage):
            root = Path(tmp)
            stage(root, supplement=True)
            ds = root / "dataset"
            verify.verify_dataset(ds)
            for path in (ds / "data/extra.jsonl", ds / "unexpected"):
                path.write_text("unknown")
                with self.assertRaisesRegex(ValueError, "layout"):
                    verify.verify_dataset(ds)
                path.unlink()
            moved = root / "other"
            (ds / "data").rename(moved)
            (ds / "data").symlink_to(moved, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "layout"):
                verify.verify_dataset(ds)
            (ds / "data").unlink()
            moved.rename(ds / "data")
            original = ds / "data/train.jsonl"
            target = root / "external"
            original.rename(target)
            original.symlink_to(target)
            with self.assertRaises(ValueError):
                verify.verify_dataset(ds)
            original.unlink()
            target.rename(original)
            (ds / ".gitattributes").write_text("")
            verify.verify_dataset(ds)
            (ds / "data/train.jsonl").write_bytes(b"two\n")
            with self.assertRaises(ValueError):
                verify.verify_dataset(ds)
            (ds / "data/train.jsonl").write_bytes(b"one\n")
            (ds / "SHA256SUMS").write_text("../../other")
            with self.assertRaises(ValueError):
                verify.verify_dataset(ds)

    def test_paired_verification_rebuilds_the_inventory_and_decisions(self):
        from research.pack import bind_dataset, checksums

        code = "1" * 40
        ids = {"train": "a" * 64, "validation": "b" * 64}
        receipts = {
            "train-review.jsonl": "c" * 64,
            "validation-review.jsonl": "d" * 64,
            supplement.LEDGER.name: supplement.lineage()["files"][supplement.LEDGER.name],
        }

        def rebuild(root, *, supplement, card_revision):
            self.assertTrue(supplement)
            self.assertEqual(card_revision, code)
            path = root / "dataset"
            path.mkdir(parents=True)
            (path / "README.md").write_text(code)
            (path / "review.json").write_text(json.dumps({"receipts": receipts}))
            checksums(path)
            return ids

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("research.pack.stage", side_effect=rebuild),
        ):
            root = Path(tmp)
            rebuild(root, supplement=True, card_revision=code)
            adapter = root / "model"
            adapter.mkdir()
            path = adapter / "dataset.json"
            for name in ("adapter.safetensors", "adapter.json"):
                (adapter / name).touch()

            def verify_pair():
                return verify.verify_dataset(root / "dataset", adapter=adapter, code_revision=code)

            with self.assertRaises(ValueError):
                verify_pair()
            bind_dataset(root, ids)
            fit = {k + "_sha256": v for k, v in ids.items()}
            fit.update(
                review_sha256="c" * 64,
                validation_review_sha256="d" * 64,
                supplement=supplement.lineage(),
            )
            self.assertEqual(verify_pair(), fit)
            with patch.object(
                supplement, "lineage", return_value={"files": {supplement.LEDGER.name: "f" * 64}}
            ):
                with self.assertRaisesRegex(ValueError, "supplement review"):
                    verify_pair()
            original = path.read_bytes()
            record = json.loads(original)
            for key in ("inventory_sha256", "review_sha256", "default_fit"):
                with self.subTest(field=key), self.assertRaises(ValueError):
                    path.write_text(
                        json.dumps(record | {key: "0" * 64}, separators=(",", ":"), sort_keys=True)
                        + "\n"
                    )
                    verify_pair()
            path.write_bytes(original)
            foreign = root / "external"
            path.rename(foreign)
            path.symlink_to(foreign)
            with self.assertRaises(ValueError):
                verify_pair()

    def test_symlinked_directories_and_model_files_fail_before_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp, patch("research.pack.stage") as stage:
            root = Path(tmp)
            ds, model = root / "data", root / "model"
            ds.mkdir()
            model.mkdir()
            alias = root / "alias"
            for target in (ds, model):
                alias.symlink_to(target, target_is_directory=True)
                with self.assertRaises(ValueError):
                    if target == ds:
                        verify.verify_dataset(alias)
                    else:
                        verify.verify_dataset(ds, adapter=alias)
                alias.unlink()
            external = root / "payload"
            external.touch()
            for name in ("dataset.json", "adapter.json", "adapter.safetensors"):
                path = model / name
                path.symlink_to(external)
                with self.assertRaises(ValueError):
                    verify.verify_dataset(ds, adapter=model)
                path.unlink()
                path.touch()
            stage.assert_not_called()

    def test_replay_opens_regular_adapter_files_once_before_the_pinned_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "model"
            directory.mkdir()
            args = Namespace(size="e2b", adapter=directory, expected_sha256="d" * 64)
            names = ("adapter.json", "adapter.safetensors")
            for name in names:
                (directory / name).write_bytes(b"original")

            seen = []

            def load(local):
                seen.append(local.adapter)
                self.assertNotEqual(local.adapter, directory)
                for name in names:
                    (directory / name).write_bytes(b"replaced")
                    self.assertEqual((local.adapter / name).read_bytes(), b"original")
                return "checked"

            with patch.object(infer, "_load", side_effect=load):
                self.assertEqual(infer.load_pinned(args, regular_files=True), "checked")
            self.assertFalse(seen[0].exists())
            self.assertEqual(args.adapter, directory)
            with patch.object(infer, "_load") as load:
                for name in names:
                    path = directory / name
                    path.rename(root / name)
                    path.symlink_to(root / name)
                    with self.assertRaisesRegex(Reject, "incompatible_adapter"):
                        infer.load_pinned(args, regular_files=True)
                    path.unlink()
                    os.mkfifo(path)
                    with self.assertRaisesRegex(Reject, "incompatible_adapter"):
                        infer.load_pinned(args, regular_files=True)
                    path.unlink()
                    (root / name).rename(path)
                alias = root / "alias"
                alias.symlink_to(directory, target_is_directory=True)
                args.adapter = alias
                with self.assertRaisesRegex(Reject, "incompatible_adapter"):
                    infer.load_pinned(args, regular_files=True)
                load.assert_not_called()

    def test_unpaired_replay_and_inference_require_bounded_files(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict(os.environ),
            patch.dict(sys.modules, {"evaluation.report": Mock()}),
            patch("research.resources.single_job"),
            patch("research.resources.check_pressure"),
            patch.object(infer, "_load") as load,
        ):
            args = Namespace(
                size="e2b",
                adapter=Path(root),
                expected_sha256="d" * 64,
                show=False,
                dataset=None,
                text="en",
            )
            metadata = args.adapter / "adapter.json"
            weights = args.adapter / "adapter.safetensors"
            metadata.write_bytes(b"{}")
            for path in (metadata, weights):
                metadata.write_bytes(b"{}")
                weights.write_bytes(b"weights")
                path.unlink()
                with self.assertRaisesRegex(Reject, "incompatible_adapter"):
                    verify.verify(args)
                os.mkfifo(path)
                with self.assertRaisesRegex(Reject, "incompatible_adapter"):
                    infer.response(args, b"The door is open.")
                path.unlink()
                path.symlink_to("other")
                with self.assertRaisesRegex(Reject, "incompatible_adapter"):
                    infer.response(args, b"The door is open.")
                path.unlink()
                path.mkdir()
                with self.assertRaisesRegex(Reject, "incompatible_adapter"):
                    infer.load_pinned(args)
                path.rmdir()
                for size in (0, 65537 if path == metadata else 16_000_001):
                    with path.open("wb") as out:
                        out.truncate(size)
                    with self.assertRaisesRegex(Reject, "incompatible_adapter"):
                        infer.load_pinned(args)
            metadata.write_bytes(b"{}")
            weights.write_bytes(b"weights")
            with self.assertRaisesRegex(Reject, "arguments"):
                infer.load_pinned(args, regular_files=False)
            real = os.fstat
            reads = 0

            def changed(fd):
                nonlocal reads
                reads += 1
                info = real(fd)
                if reads == 1:
                    metadata.write_bytes(b"grew")
                return info

            with (
                patch.object(os, "fstat", side_effect=changed),
                self.assertRaisesRegex(Reject, "incompatible_adapter"),
            ):
                infer.load_pinned(args)
            load.assert_not_called()

    def test_paired_source_is_opened_once_even_if_download_directory_is_replaced(self):
        expected = {
            k + "_sha256": "e" * 64 for k in ("train", "validation", "review", "validation_review")
        }
        expected["supplement"] = supplement.lineage()
        meta = {"experiment": expected}
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / "model"
            directory.mkdir()
            (directory / "adapter.json").write_text(json.dumps(meta))
            (directory / "adapter.safetensors").write_bytes(b"pinned")
            (directory / "dataset.json").write_text("linked")
            args = Namespace(
                size="e2b",
                adapter=directory,
                expected_sha256="d" * 64,
                dataset=Path(root) / "data",
                show=False,
            )

            def rebuild(_dataset, *, adapter, code_revision):
                self.assertNotEqual(directory, adapter)
                self.assertEqual((adapter / "dataset.json").read_text(), "linked")
                directory.rename(Path(root) / "previous")
                directory.mkdir()
                (directory / "adapter.safetensors").write_bytes(b"different")
                return expected

            model = Mock()

            def load(local):
                self.assertEqual((local.adapter / "adapter.safetensors").read_bytes(), b"pinned")
                return model, meta

            with (
                patch.dict(os.environ),
                patch.dict(sys.modules, {"evaluation.report": Mock()}),
                patch("research.resources.single_job"),
                patch("research.resources.check_pressure"),
                patch("research.pack.clean_recipe") as recipe,
                patch("research.pack.clean_progress") as progress,
                patch.object(infer, "_load", side_effect=load),
                patch.object(verify, "verify_dataset", side_effect=rebuild),
                patch.object(verify, "_replay", return_value={"mismatches": []}),
            ):
                self.assertTrue(verify.verify(args)["dataset_verified"])
            recipe.assert_called_once_with(meta)
            progress.assert_called_once_with(expected)
            model.close.assert_called_once()
            self.assertEqual(args.adapter, directory)

    def test_public_adapter_link_is_checked_before_base_loader(self):
        with tempfile.TemporaryDirectory() as root, patch.object(infer, "_load") as load:
            args = Namespace(size="e2b", adapter=Path(root), expected_sha256="d" * 64)
            (args.adapter / "adapter.json").write_text('{"experiment":{}}')
            (args.adapter / "adapter.safetensors").write_bytes(b"pinned")
            with self.assertRaisesRegex(Reject, "dataset_mismatch"):
                infer.load_pinned(args, expected_fit={"train_sha256": "e" * 64})
            load.assert_not_called()

    def test_paired_session_checks_four_digests_and_supplement_before_loading(self):
        args = Namespace(size="e2b", adapter=Path("local"), expected_sha256="f" * 64)
        good = {
            "train_sha256": "a" * 64,
            "validation_sha256": "b" * 64,
            "review_sha256": "c" * 64,
            "validation_review_sha256": "d" * 64,
            "supplement": supplement.lineage(),
        }
        with patch.object(infer, "load_pinned") as load:
            for bad in (
                {},
                [],
                {"train_sha256": "a" * 64},
                good | {"other": "a" * 64},
                good | {"review_sha256": None},
                {k: v for k, v in good.items() if k != "supplement"},
                good | {"supplement": {}},
                good | {"validation_sha256": "g" * 64},
            ):
                with (
                    self.assertRaisesRegex(Reject, "dataset_mismatch"),
                    infer.model_session(args, expected_fit=bad),
                ):
                    self.fail("incomplete link reached replay")
            load.assert_not_called()

    def test_paired_replay_uses_checked_transformer_and_releases_disk_backed_weights(self):
        expected = {
            "train_sha256": "a" * 64,
            "validation_sha256": "b" * 64,
            "review_sha256": "c" * 64,
            "validation_review_sha256": "d" * 64,
            "supplement": supplement.lineage(),
        }
        for size in ("e2b", "mbert", "270m"):
            for valid in (True, False):
                args = Namespace(
                    size=size,
                    adapter=Path("local"),
                    expected_sha256="1" * 64,
                    dataset=Path("data"),
                    show=False,
                )
                model = Mock()
                fit = expected if valid else expected | {"review_sha256": "9" * 64}
                with (
                    self.subTest(size=size, valid=valid),
                    patch.dict(os.environ),
                    patch.dict(sys.modules, {"evaluation.report": Mock()}),
                    patch("research.resources.single_job"),
                    patch("research.resources.check_pressure"),
                    patch.object(verify, "adapter_files", return_value=nullcontext(args.adapter)),
                    patch.object(
                        infer, "load_pinned", return_value=(model, {"experiment": fit})
                    ) as load,
                    patch.object(verify, "verify_dataset", return_value=expected),
                    patch.object(verify, "_replay", return_value={"mismatches": []}) as replay,
                ):
                    if valid:
                        self.assertEqual(
                            verify.verify(args),
                            {"mismatches": [], "dataset_verified": True, "method": size},
                        )
                        replay.assert_called_once()
                        self.assertIs(replay.call_args.args[1], model)
                    else:
                        with self.assertRaisesRegex(Reject, "dataset_mismatch"):
                            verify.verify(args)
                        replay.assert_not_called()
                    load.assert_called_once_with(args, regular_files=True, expected_fit=expected)
                self.assertEqual(model.close.call_count, int(size == "e2b"))

    def test_verify_manifest_matches_the_loaded_bytes_before_replay_and_closes(self):
        expected = {
            "train_sha256": "a" * 64,
            "validation_sha256": "b" * 64,
            "review_sha256": "c" * 64,
            "validation_review_sha256": "d" * 64,
            "supplement": supplement.lineage(),
        }
        args = Namespace(
            size="e2b",
            adapter=Path("local"),
            expected_sha256="1" * 64,
            dataset=Path("data"),
            show=True,
            code_revision="e" * 40,
        )
        for bad in (
            None,
            {},
            {"experiment": 42},
            {"experiment": expected | {"train_sha256": "c" * 64}},
            {"experiment": {"train_sha256": "a" * 64}},
            {"experiment": expected | {"validation_review_sha256": "1" * 64}},
            {"experiment": {k: v for k, v in expected.items() if k != "supplement"}},
            {
                "experiment": expected
                | {
                    "supplement": supplement.lineage()
                    | {"files": {supplement.LEDGER.name: "0" * 64}}
                }
            },
            {"experiment": {k: v for k, v in expected.items() if k != "review_sha256"}},
        ):
            model = Mock()
            with (
                patch.dict(os.environ),
                patch.dict(sys.modules, {"evaluation.report": Mock()}),
                patch("research.resources.single_job"),
                patch("research.resources.check_pressure"),
                patch.object(verify, "adapter_files", return_value=nullcontext(args.adapter)),
                patch.object(infer, "load_pinned", return_value=(model, bad)) as load,
                patch.object(verify, "verify_dataset", return_value=expected) as check,
                patch.object(verify, "_replay") as replay,
                patch.object(verify, "write_result") as output,
                self.assertRaisesRegex(Reject, "dataset_mismatch"),
            ):
                verify.verify(args)
            load.assert_called_once_with(args, regular_files=True, expected_fit=expected)
            check.assert_called_once_with(
                args.dataset, code_revision=args.code_revision, adapter=args.adapter
            )
            model.close.assert_called_once_with()
            replay.assert_not_called()
            output.assert_not_called()

    def test_code_revision_requires_a_dataset(self):
        with (
            patch("sys.argv", ["verify", "--code-revision", "a" * 40]),
            redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(verify.main(), 2)
        self.assertEqual(json.loads(output.getvalue()), {"status": "verification_failed"})


class ResearchInferenceTests(unittest.TestCase):
    def test_stdout_missing_never_leaks_tracebacks(self):
        args = ["infer", "--size", "1b", "--adapter", "ignored", "--expected-sha256", "a" * 64]
        for stream in (None, object()):
            with (
                patch.object(sys, "stdout", stream),
                patch.object(sys, "argv", args),
                patch.object(sys, "stdin", Mock(buffer=io.BytesIO(b"irrelevant"))),
                patch.object(infer, "response", return_value={"status": "review"}),
            ):
                self.assertEqual(infer.main(), 2)

    def test_non_streamed_models_do_not_need_close(self):
        for size in ("270m", "1b"):
            args = Namespace(adapter=Path("adapter"), size=size, expected_sha256="1" * 64)
            model, report, expanded = Mock(spec=["detect"]), Mock(), Mock()
            expanded.load_experiment.return_value = (model, {})
            with (
                self.subTest(size=size),
                patch.dict(os.environ),
                patch.dict(
                    sys.modules, {"evaluation.report": report, "research.expanded": expanded}
                ),
                patch("research.resources.single_job"),
                patch("research.resources.check_pressure") as check,
                patch.object(infer, "adapter_files", return_value=nullcontext(args.adapter)),
                infer.model_session(args) as (loaded, guard),
            ):
                self.assertIs(loaded, model)
                self.assertIs(check, guard)
                expanded.load_experiment.assert_called_once_with(size, args.adapter, "1" * 64)

    def test_offline_session_uses_exact_pin_and_closes_e2b_on_pressure(self):
        from research.resources import THREADS, MemoryPressure

        args = Namespace(adapter=Path("adapter"), size="e2b", expected_sha256="1" * 64)
        for fail_at in (1, 2, 3, None):
            events = [MemoryPressure() if fail_at == n else None for n in (1, 2, 3)]
            model, report, expanded = Mock(), Mock(), Mock()
            expanded.load_experiment.return_value = (model, {})
            with (
                self.subTest(fail_at=fail_at),
                patch.dict(os.environ, dict.fromkeys(THREADS, "8") | {"HF_HUB_OFFLINE": "0"}),
                patch.dict(
                    sys.modules, {"evaluation.report": report, "research.expanded": expanded}
                ),
                patch("research.resources.single_job") as slot,
                patch("research.resources.check_pressure", side_effect=events) as check,
                patch.object(infer, "adapter_files", return_value=nullcontext(args.adapter)),
            ):
                entered = False
                try:
                    with infer.model_session(args) as (loaded, guard):
                        entered = True
                        self.assertIs(loaded, model)
                        self.assertIs(guard, check)
                        self.assertTrue(all(os.environ[k] == "1" for k in THREADS))
                        self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
                        self.assertEqual(os.environ["TOKENIZERS_PARALLELISM"], "false")
                        self.assertEqual(os.environ["HF_HUB_DISABLE_TELEMETRY"], "1")
                        model.close.assert_not_called()
                except MemoryPressure:
                    self.assertIsNotNone(fail_at)
                else:
                    self.assertIsNone(fail_at)
                self.assertEqual(entered, fail_at in (3, None))
                self.assertEqual(check.call_count, fail_at or 3)
                slot.return_value.__exit__.assert_called_once()
                report.pin_replay.assert_called_once_with()
                if fail_at == 1:
                    expanded.load_experiment.assert_not_called()
                else:
                    expanded.load_experiment.assert_called_once_with("e2b", args.adapter, "1" * 64)
                    model.close.assert_called_once_with()

    def test_qwen_uses_only_explicit_pin_and_always_closes(self):
        args = Namespace(adapter=Path("adapter"), size="qwen2b", expected_sha256="1" * 64)
        model, report, qwen, expanded = Mock(), Mock(), Mock(), Mock()
        qwen.load.return_value = (model, {})
        with (
            patch.dict(os.environ),
            patch.dict(
                sys.modules,
                {"evaluation.report": report, "research.qwen": qwen, "research.expanded": expanded},
            ),
            patch("research.resources.single_job"),
            patch("research.resources.check_pressure"),
        ):
            with (
                self.assertRaisesRegex(Reject, "size"),
                patch.object(infer, "adapter_files", return_value=nullcontext(args.adapter)),
                infer.model_session(args) as (loaded, _),
            ):
                self.assertIs(loaded, model)
                raise Reject("size")
            qwen.load.assert_called_once_with(args.adapter, args.expected_sha256)
            expanded.load_experiment.assert_not_called()
            model.close.assert_called_once()
            args.expected_sha256 = None
            with self.assertRaisesRegex(Reject, "arguments"):
                infer.load_pinned(args)
            qwen.load.assert_called_once()
            qwen.check_load.assert_called_once_with()
            args.expected_sha256 = "1" * 64
            qwen.check_load.side_effect = SystemExit("pressure")
            with (
                self.assertRaisesRegex(SystemExit, "pressure"),
                patch.object(infer, "adapter_files", return_value=nullcontext(args.adapter)),
            ):
                infer.load_pinned(args)
            self.assertEqual(model.close.call_count, 2)

    def test_bad_arguments_never_reach_loader_or_echo_arguments(self):
        for module, args in (
            ("infer", ["--size", "e2b", "--adapter", "canary"]),
            ("infer", ["--size", "qwen2b", "--adapter", "canary"]),
            ("verify", ["--size", "1b", "--size", "e2b", "--adapter", "canary"]),
            ("verify", ["--expected-sha256", "canary"]),
            ("verify", ["--dataset", " "]),
            ("infer", ["--adapter", "", "--expected-sha256", "1" * 64, "--size", "e2b"]),
            ("infer", ["--adapter", "canary", "--expected-sha256", "0" * 64, "--size", "unknown"]),
        ):
            result = subprocess.run(
                [sys.executable, "-S", "-m", "research." + module, *args],
                input=b"canary",
                capture_output=True,
                cwd=verify.ROOT,
            )
            self.assertEqual(result.returncode, 2)
            self.assertNotIn(b"canary", result.stdout)
            self.assertFalse(result.stderr)

    def test_ineligible_input_and_oversize_never_load_a_base(self):
        args = Namespace(text=None, size="e2b", adapter=Path("fake"), expected_sha256="1" * 64)
        with patch.object(infer, "model_session") as session:
            for raw, reason in (
                (b"." * (MAX_BYTES + 1), "size"),
                ((verify.ROOT / "examples/decline.json").read_bytes(), "instruction"),
            ):
                with self.assertRaisesRegex(Reject, reason):
                    infer.response(args, raw)
            session.assert_not_called()

    def test_late_fixture_corruption_prevents_any_inference_or_display(self):
        original = verify.examples

        def corrupt():
            yield next(original())
            raise ValueError("canary")

        with (
            patch.object(verify, "examples", side_effect=corrupt),
            patch.object(verify, "model_session") as loader,
            patch.object(verify, "write_result") as output,
        ):
            with self.assertRaises(ValueError):
                verify.verify(
                    Namespace(
                        adapter=Path("missing"),
                        expected_sha256="1" * 64,
                        size="e2b",
                        dataset=None,
                        show=True,
                    )
                )
        output.assert_not_called()
        loader.assert_not_called()

    def test_pressure_stops_before_the_next_model_call(self):
        from research.resources import MemoryPressure

        args = Namespace(adapter=Path("test"), expected_sha256="2" * 64, size="e2b", text="en")
        detector = Mock()
        detector.detect.return_value = []
        check = Mock(side_effect=[None, MemoryPressure("test")])
        with patch.object(infer, "model_session") as session:
            session.return_value.__enter__.return_value = (detector, check)
            with self.assertRaises(MemoryPressure):
                infer.response(args, b"I can read it.\nI have not signed.\n")
        self.assertEqual(check.call_count, 2)
        detector.detect.assert_called_once_with("I can read it.")

    def test_validate_context_before_reading_stdin(self):
        argv = ["infer", "--size", "1b", "--adapter", "test", "--expected-sha256", "0" * 64]
        for lang, version, error in [
            ("en", SystemExit("private"), "unavailable"),
            ("zz", None, "language"),
        ]:
            with (
                patch("sys.argv", argv + ["--text", lang]),
                patch("sys.stdin") as stdin,
                patch.object(infer, "python_version", side_effect=version),
                redirect_stdout(io.StringIO()) as out,
            ):
                self.assertEqual(infer.main(), 2)
                self.assertEqual(json.loads(out.getvalue())["reason"], error)
                stdin.buffer.read.assert_not_called()

    def test_cli_text_and_closed_pipe(self):
        detector = Mock()
        detector.detect.return_value = []
        args = Namespace(adapter=Path("fake"), expected_sha256="1" * 64, size="1b", text="en")
        with patch.object(infer, "model_session") as loader:
            loader.return_value.__enter__.return_value = (detector, lambda: None)
            value = infer.response(args, b"I can pay $125.\nI did not agree.\n")
        self.assertEqual(
            [r["text"] for r in value["turns"]], ["I can pay [MONEY_HUNDREDS].", "I did not agree."]
        )
        self.assertEqual(len({r["speaker"] for r in value["turns"]}), 1)
        with (
            patch("sys.argv", ["verify"]),
            patch.object(verify, "write_result", side_effect=BrokenPipeError),
        ):
            self.assertEqual(verify.main(), 2)
        with (
            patch("sys.argv", ["verify"]),
            patch.object(verify, "verify", return_value={"mismatches": ["a"]}),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(verify.main(), 1)
        with (
            patch(
                "sys.argv",
                ["infer", "--size", "e2b", "--adapter", "test", "--expected-sha256", "5" * 64],
            ),
            patch("sys.stdin") as stdin,
            patch.object(infer, "response", side_effect=SystemExit("private")),
            redirect_stdout(io.StringIO()) as out,
        ):
            stdin.buffer.read.return_value = b"private"
            self.assertEqual(infer.main(), 2)
            self.assertEqual(
                json.loads(out.getvalue()), {"status": "abstain", "reason": "unavailable"}
            )

    def test_runtime_failure_cannot_exit_successfully_or_expose_input(self):
        for failure in (SystemExit("canary"), SystemExit(0), OSError("canary")):
            out = io.StringIO()
            with (
                patch.object(verify, "verify", side_effect=failure),
                patch("sys.argv", ["verify"]),
                redirect_stdout(out),
            ):
                self.assertEqual(verify.main(), 2)
            self.assertEqual(json.loads(out.getvalue()), {"status": "verification_failed"})
