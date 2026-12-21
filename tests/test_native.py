"""Offline native benchmark invariants without model weights or real conversations."""

import unicodedata
import unittest

from anonymini.pipeline import draft
from anonymini.schema import Reject, parse, strict_json
from evaluation.native import compare, encoded, normalized, private, requests, summary
from research.export_rust import CHARACTERS, DESTINATION, PY_CHARACTERS, characters, export


def reference_sample():
    from evaluation.native import ADAPTER, THREADS

    sample = summary([1000000] * 13)
    return {
        "backend": "python",
        "runner_sha256": None,
        "debug_assertions": None,
        "started_ns": 10,
        "boot_sha256": "4" * 64,
        "python": [3, 11, 12],
        "unicode": "14.0.0",
        "first_call_ms": 1.0,
        "first_pass": None,
        "timing_by_turns": {"single": sample},
        "system": "Linux",
        "machine": "aarch64",
        "cpu_sha256": "b" * 64,
        "nice": 19,
        "adapter_sha256": ADAPTER,
        "suite": "examples",
        "warmup": 0,
        "groups": {"examples": sample},
        "repeats": 1,
        "thread_limits": dict.fromkeys(THREADS, "1"),
        "requests_sha256": "a" * 64,
        "outcomes": {"review": 13},
        "load_ms": 2,
        "ready_ms": 3,
        "peak_mib": 500,
        "rss_mib": [480, 490],
        "review": sample,
        "pipe": sample,
        "timing_by_outcome": {"review": sample},
        "rows": [["examples", "d" * 64, "review", "c" * 64] for _ in range(13)],
        "implementation": {},
    }


class NativeTests(unittest.TestCase):
    def test_startup_alternates_and_requires_matching_cli_exit_and_content(self):
        from subprocess import CompletedProcess
        from unittest.mock import patch

        from evaluation.startup import invoke, order

        self.assertEqual(order(0), ("python", "rust"))
        self.assertEqual(order(1), ("rust", "python"))
        self.assertEqual(order(2), order(0))
        refusal = encoded({"status": "abstain", "reason": "instruction"})
        for status, reason in ((0, "instruction"), (2, "size")):
            with (
                patch(
                    "evaluation.startup.subprocess.run",
                    return_value=CompletedProcess([], status, refusal),
                ),
                self.assertRaisesRegex(ValueError, "unexpected CLI"),
            ):
                invoke(["runner"], encoded(private("example")), reason)
        with patch(
            "evaluation.startup.subprocess.run", return_value=CompletedProcess([], 2, refusal)
        ):
            self.assertEqual(invoke(["runner"], b"{}", "instruction")[1], ("instruction", None))

        with (
            patch(
                "evaluation.startup.subprocess.run",
                return_value=CompletedProcess([], 2, refusal, stderr=b"secret"),
            ),
            self.assertRaisesRegex(ValueError, "unexpected CLI"),
        ):
            invoke(["runner"], b"{}", "instruction")

    def test_startup_checks_the_cli_build_and_creates_private_output_folder(self):
        import os
        import tempfile
        from pathlib import Path
        from subprocess import CompletedProcess
        from unittest.mock import patch

        from evaluation.native import ADAPTER
        from evaluation.startup import build_info, main

        valid = {
            "debug_assertions": False,
            "version": "0.2.0",
            "backend": "portable",
            "default_sha256": ADAPTER,
        }
        with patch("evaluation.startup.subprocess.run") as run:
            run.return_value = CompletedProcess([], 0, encoded(valid))
            self.assertEqual(build_info(Path("runner"))["backend"], "portable")
            for bad in (
                {"debug_assertions": True},
                {"version": "0"},
                {"backend": "unknown"},
                {"backend": []},
                {"private_note": "unexpected"},
                {"default_sha256": "0" * 64},
            ):
                run.return_value = CompletedProcess([], 0, encoded({**valid, **bad}))
                with self.assertRaisesRegex(ValueError, "unexpected CPU build"):
                    build_info(Path("runner"))
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "intermediate" / "results" / "new.json"
            with (
                patch.dict(os.environ),
                patch(
                    "sys.argv",
                    [
                        "startup",
                        "--runner",
                        "cli",
                        "--base",
                        "base",
                        "--adapter",
                        "model",
                        "--output",
                        str(output),
                    ],
                ),
                patch("evaluation.startup.single_job") as job,
                patch("os.setpriority") as priority,
                patch("evaluation.startup.measure") as measure,
            ):
                job.side_effect = SystemExit("busy")
                with self.assertRaisesRegex(SystemExit, "busy"):
                    main()
                self.assertFalse(output.parent.parent.exists())
                job.side_effect = None
                main()
                job.return_value.__enter__.assert_called_once()
                priority.assert_not_called()
                self.assertFalse(output.parent.parent.stat().st_mode & 0o077)
                measure.assert_called_once()
                self.assertTrue(output.parent.is_dir())
                self.assertFalse(output.parent.stat().st_mode & 0o077)

    def test_reference_protocol_and_worker_identity_are_checked_early(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from evaluation.native import boot_digest, reference_run, worker_header

        with (
            patch("evaluation.native.sys.platform", "linux"),
            patch.object(Path, "read_bytes", return_value=b"21111111-bbbb-1111-bbbb-cccccccccccc"),
        ):
            boot = boot_digest()
            self.assertEqual(len(boot), 64)
            self.assertNotIn("cccccccccccc", boot)
        with (
            patch("evaluation.native.sys.platform", "darwin"),
            patch(
                "evaluation.native.subprocess.check_output",
                return_value=b"21111111-BBBB-1111-BBBB-CCCCCCCCCCCC\n",
            ),
        ):
            self.assertEqual(boot, boot_digest())
        protocol = {"suite": "examples", "repeats": 1, "boot_sha256": boot}
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "reference.json"
            with self.assertRaisesRegex(ValueError, "invalid reference"):
                reference_run(f, protocol)
            sample = {**reference_sample(), **protocol}
            f.write_bytes(encoded(sample))
            self.assertEqual(reference_run(f, protocol), sample)
            for replacement in (
                {"suite": "field"},
                {"repeats": 2},
                {"boot_sha256": "a" * 64},
                {"rows": []},
                {"requests_sha256": None},
                {"requests_sha256": "z" * 64},
                {"deferred": False},
                {"unrelated": "ignored"},
                {"started_ns": False},
                {"started_ns": 2**85},
                {"rows": [["examples", "a" * 64, ["secret"], None]] * 13},
                {"rows": [["examples", "a" * 64, "secret", None]] * 13},
            ):
                f.write_bytes(encoded({**sample, **replacement}))
                with self.assertRaisesRegex(ValueError, "protocol"):
                    reference_run(f, protocol)
        valid = {"backend": "portable", "debug_assertions": False, "load_ns": 100}
        self.assertEqual(worker_header(valid, True, 101), "portable")
        with patch("evaluation.native.sys.platform", "linux"), self.assertRaises(ValueError):
            worker_header({**valid, "backend": "accelerate"}, True, 101)
        for bad in (
            None,
            [],
            {},
            {**valid, "load_ns": True},
            {**valid, "load_ns": 102},
            {**valid, "load_ns": 0},
            {**valid, "debug_assertions": True},
            {**valid, "extra": 1},
        ):
            with self.assertRaisesRegex(ValueError, "worker startup"):
                worker_header(bad, True, 101)

    def test_linux_memory_uses_procfs_without_ps(self):
        from unittest.mock import patch

        from evaluation.native import rss_mib

        with (
            patch("evaluation.native.sys.platform", "linux"),
            patch(
                "evaluation.native.Path.read_text",
                return_value="Name:\tpython\nVmRSS:\t  1536 kB\n",
            ) as read,
            patch("evaluation.native.subprocess.check_output", side_effect=AssertionError),
        ):
            self.assertEqual(rss_mib(12), 1.5)
            read.return_value = "Name:\texited\n"
            with self.assertRaisesRegex(SystemExit, "Missing Linux"):
                rss_mib(12)

    def test_cpu_class_cannot_leak_host_identifiers_or_match_different_cpus(self):
        from unittest.mock import patch

        from evaluation.hardware import hardware

        with (
            patch("evaluation.hardware.sys.platform", "linux"),
            patch("evaluation.hardware.Path.read_text") as read,
        ):
            read.return_value = "model name: ExampleCPU\nSerial: private\n"
            first = hardware()
            self.assertNotIn("private", str(first))
            self.assertNotIn("ExampleCPU", str(first))
            read.return_value = "model name: ExampleCPU\nSerial: other\n"
            self.assertEqual(hardware(), first)
            read.return_value = "CPU implementer: 0x41\nCPU part: 0xd07\n"
            self.assertNotEqual(first, hardware())
            read.return_value = "Serial: private\n"
            with self.assertRaisesRegex(ValueError, "missing CPU"):
                hardware()

    def test_public_timing_omits_request_digests_and_checks_the_pair(self):
        from copy import deepcopy

        from evaluation.performance import trial

        sample = summary([1000000] * 13)
        python = reference_sample()
        native = {
            **deepcopy(python),
            "backend": "openblas",
            "started_ns": 15,
            "debug_assertions": False,
            "parity": {"exact": 13},
            "runner_sha256": "f" * 64,
            "differences": [],
        }
        result = trial(python, native, {})
        self.assertEqual(result["parity"], {"exact": 13})
        self.assertNotIn("d" * 64, str(result))
        self.assertNotIn("c" * 64, str(result))
        self.assertEqual(result["first"], "python")
        self.assertEqual(result["subgroup_median_ratio_python_over_rust"]["review_only"], 1)
        deferred = {**native, "started_ns": 5, "deferred": True}
        del deferred["parity"], deferred["differences"]
        other = trial(python, deferred, {})
        self.assertEqual(other["first"], "rust")
        self.assertNotIn("boot_sha256", other)
        self.assertEqual(other["parity"], {"exact": 13})
        for change in (
            {"debug_assertions": True},
            {"deferred": True},
            {"deferred": 1},
            {"started_ns": 10},
            {"boot_sha256": "3" * 64},
            {"boot_sha256": None},
            {"groups": {"secret": sample}},
            {"machine": "x86_64"},
            {"cpu_sha256": "0" * 64},
            {"timing_by_outcome": {}},
            {"timing_by_turns": {}},
            {"timing_by_turns": {"multiple": sample}},
            {"parity": {"exact": 12}},
            {"rows": native["rows"][:-1]},
            {"peak_mib": float("nan")},
            {"timing_by_outcome": {"PII": sample}},
            {"groups": ["examples"]},
            {"groups": {"examples": []}},
            {"timing_by_outcome": ["review"]},
            {"timing_by_turns": []},
            {"rows": [["examples", "d" * 64, [], None]] * 13},
            {"rows": [["examples", "d" * 64, "review", []]] * 13},
            {"started_ns": 9},
            {"extra": "untrusted"},
            {"review": {**sample, "extra": "untrusted"}},
            {"outcomes": {"review": 13.0}},
            {"rss_mib": {}},
            {"backend": []},
            {"parity": {"exact": 13.0}},
            {"warmup": False},
            {"runner_sha256": []},
        ):
            with self.assertRaises(ValueError):
                trial(python, {**native, **change}, {})

        for corrupt in (
            [],
            None,
            {},
            {**python, "unused": 1},
            {**python, "runner_sha256": "a" * 64},
            {**python, "debug_assertions": False},
            {**python, "warmup": False},
        ):
            with self.assertRaises(ValueError):
                trial(corrupt, native, {})
        for change in (
            {"machine": []},
            {"system": []},
            {"python": [3, 11, -2]},
            {"suite": []},
            {"nice": 19.0},
        ):
            with self.assertRaises(ValueError):
                trial({**python, **change}, {**native, **change}, {})
        with self.assertRaises(ValueError):
            trial({**python, "deferred": True}, native, {})
        with self.assertRaises(ValueError):
            trial({**python, "nice": 20}, {**native, "nice": 20}, {})

        timed = summary([2345678] * 515)
        rows = (python["rows"] + [["transfer", "b" * 64, "review", "c" * 64]] * 90) * 5
        warm = {
            **python,
            "suite": "latency",
            "warmup": 103,
            "repeats": 5,
            "rows": rows,
            "first_pass": summary([3456789] * 103),
            "outcomes": {"review": 515},
            "review": timed,
            "pipe": timed,
            "timing_by_turns": {"single": timed},
            "timing_by_outcome": {"review": timed},
            "groups": {"examples": summary([2345678] * 65), "transfer": summary([2345678] * 450)},
        }
        other = {
            **warm,
            "started_ns": 1,
            "backend": "openblas",
            "deferred": True,
            "debug_assertions": False,
            "runner_sha256": "f" * 64,
        }
        replay = trial(warm, other, {})
        self.assertEqual(replay["rust"]["groups"]["transfer"]["count"], 450)
        self.assertEqual(replay["python"]["first_pass"]["count"], 103)
        self.assertEqual(replay["first"], "rust")
        with self.assertRaises(ValueError):
            trial(warm, {**other, "first_pass": sample}, {})

    def test_malformed_worker_output_is_rejected_without_echo(self):
        from evaluation.native import normalized

        for reply in (None, [], {"status": "abstain", "reason": ["private"]}):
            with self.assertRaisesRegex(ValueError, "invalid worker response"):
                normalized({}, reply)

    def test_export_matches_checked_in_policy(self):
        self.assertEqual(DESTINATION.read_text(encoding="utf-8"), export())

    def test_all_unicode_scalar_ranges_match_reference(self):
        self.assertEqual(unicodedata.unidata_version, "14.0.0", "regenerate with Python 3.11")
        self.assertEqual(CHARACTERS.read_text(encoding="utf-8"), characters())
        self.assertEqual(PY_CHARACTERS.read_text(encoding="utf-8"), characters(python=True))

    def test_parity_checks_turns_and_speakers(self):
        value = private("I could meet in Stockholm.")
        left = draft(parse(value))
        right = draft(parse(value))
        self.assertNotEqual(left, right)
        self.assertEqual(normalized(value, left), normalized(value, right))
        right["turns"][0]["text"] = "I cannot meet."
        self.assertNotEqual(normalized(value, left), normalized(value, right))
        right["turns"][0]["speaker"] = "canary"
        with self.assertRaisesRegex(Reject, "metadata"):
            normalized(value, right)
        with self.assertRaisesRegex(ValueError, "invalid worker response"):
            normalized(value, {"status": "abstain", "reason": "model"})

    def test_authored_evidence_is_validated_on_the_wire(self):
        observed = set()
        for group, value in requests("authored"):
            if group in observed:
                continue
            raw = encoded(value)
            data = strict_json(raw)
            view = parse(data)
            review = draft(view)
            self.assertIn(normalized(data, review)[0], {"review", review.get("reason")})
            observed.add(group)
        self.assertTrue({"dialogues", "pairs", "stress"} <= observed)

    def test_refusal_latency_and_oversized_wire_views(self):
        from anonymini.schema import MAX_BYTES, MAX_CHARS
        from evaluation.native import FRAME_LIMIT, review_wire
        from evaluation.performance import timing

        self.assertEqual(timing(summary([200]))["p50_ms"], 0.0002)
        with self.assertRaises(ValueError):
            summary([0])
        raw = encoded(private(" " * (MAX_CHARS + 1)))
        self.assertEqual(review_wire(raw, None), {"status": "abstain", "reason": "schema"})
        raw = encoded(private("?" * MAX_BYTES))
        self.assertTrue(MAX_BYTES < len(raw) <= FRAME_LIMIT)
        self.assertEqual(review_wire(raw, None), {"status": "abstain", "reason": "size"})

    def test_performance_samples_and_refusal_accounting(self):
        self.assertEqual(len(list(requests("latency"))), 103)
        self.assertEqual(len(list(requests("authored"))), 1933)
        self.assertEqual(summary([1_000_000 * n for n in range(1, 21)])["p95_ms"], 19)
        left = [["example", "abc", "review", "result"]]
        right = [["example", "abc", "meaning", None]]
        self.assertEqual(compare(left, right)[0], {"extra_abstention": 1})
        self.assertEqual(compare(right, left)[0], {"unexpected_draft": 1})
        self.assertEqual(compare(left, left)[0], {"exact": 1})
        with self.assertRaisesRegex(ValueError, "order"):
            compare(left, [["example", "other", "meaning", None]])
