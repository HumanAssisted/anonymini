"""Offline native benchmark invariants without model weights or real conversations."""

import unicodedata
import unittest

from anonymini.pipeline import draft
from anonymini.schema import Reject, parse, strict_json
from evaluation.native import compare, encoded, normalized, private, requests, summary
from research.export_rust import CHARACTERS, DESTINATION, PY_CHARACTERS, characters, export


def reference_sample():
    from evaluation.native import ADAPTER, LIBRARIES, THREADS

    sample = summary([1000000] * 13)
    return {
        "backend": "python",
        "runner_sha256": None,
        "debug_assertions": None,
        "started_ns": 10_000_000_000,
        "libraries": dict.fromkeys(LIBRARIES, "1.2.3"),
        "monitor_swap": True,
        "worker_wall_s": 1.0,
        "worker_active_s": 1.0,
        "worker_cpu_s": 0.85,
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
        "architecture": "270m",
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

    def test_isolated_cli_usage_covers_a_fresh_subprocess(self):
        import sys

        from evaluation.startup import isolated

        script = (
            "import sys; sys.stdin.buffer.read();"
            """print('{"status":"abstain","reason":"instruction"}');"""
            "sys.exit(2)"
        )
        duration, result, peak, cpu = isolated(
            [sys.executable, "-B", "-S", "-c", script], encoded(private("test")), "instruction"
        )
        self.assertEqual(result, ["instruction", None])
        self.assertGreater(min(duration, peak, cpu), 0)

    def test_rust_build_fingerprint_matches_full_input_list(self):
        import re

        from evaluation.native import ROOT, fingerprint

        body = (ROOT / "rust/build.rs").read_text().split("let files = [", 1)[1].split("];", 1)[0]
        declared = re.findall(r'"([^"]+)"', body)
        expected = [path[5:] for path in sorted(fingerprint()) if path.startswith("rust/")]
        self.assertEqual(declared, expected)

    def test_startup_checks_the_cli_build_and_creates_private_output_folder(self):
        import os
        import tempfile
        from pathlib import Path
        from subprocess import CompletedProcess
        from unittest.mock import patch

        from evaluation.native import ADAPTER, rust_revision
        from evaluation.startup import build_info, main

        valid = {
            "debug_assertions": False,
            "version": "0.2.0",
            "backend": "portable",
            "default_sha256": ADAPTER,
            "source_sha256": rust_revision(),
        }
        with patch("evaluation.startup.subprocess.run") as run:
            run.return_value = CompletedProcess([], 0, encoded(valid))
            self.assertEqual(build_info(Path("runner"))["backend"], "portable")
            missing = {k: v for k, v in valid.items() if k != "source_sha256"}
            run.return_value = CompletedProcess([], 0, encoded(missing))
            with self.assertRaisesRegex(ValueError, "unexpected CPU build"):
                build_info(Path("runner"))
            for bad in (
                {"source_sha256": "0" * 64},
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

    def test_fresh_process_priming_and_time_order(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from evaluation import startup

        calls = []

        def measurement(command, raw, expected, *, volume):
            calls.append(("rust" if command[0].endswith("runner") else "python", expected))
            # One Rust measurement overruns the requested CPU budget.
            cpu = 0.1 if len(calls) == 5 else 0.002
            return 1000000 * len(calls), [expected, "digest"], 234, cpu

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("evaluation.startup.runtime_versions", return_value={}),
            patch("evaluation.startup.build_info", return_value={}),
            patch("evaluation.startup.isolated", side_effect=measurement),
            patch("evaluation.startup.check_resources"),
            patch("evaluation.startup.hardware", return_value={"cpu_sha256": "b" * 64}),
            patch("evaluation.startup.os.environ", dict.fromkeys(startup.THREADS, "1")),
            patch("builtins.print"),
        ):
            runner, output = Path(tmp) / "runner", Path(tmp) / "test.json"
            runner.write_bytes(b"test")
            startup.measure(runner, Path("adapter"), output, 2)
            data = strict_json(output.read_bytes())
        self.assertTrue(data["matched_weight_access"])
        self.assertEqual(data["job_lock"], "parent")
        self.assertEqual(data["priming_passes"], 1)
        self.assertEqual(data["first"], ["python", "rust"])
        self.assertEqual(len(calls), 6 * len(startup.FIXTURES))
        self.assertEqual(
            [c[0] for c in calls[:6]], ["rust", "python", "python", "rust", "rust", "python"]
        )
        self.assertEqual(data["trials"]["city"]["python"]["count"], 2)
        self.assertEqual([v["wall_ms"] for v in data["trials"]["city"]["passes"]["rust"]], [4, 5])
        self.assertEqual(data["trials"]["token_limit"]["outcome"], "size")
        self.assertEqual(data["trials"]["city"]["passes"]["rust"][0]["cpu_per_wall"], 0.5)
        self.assertTrue(data["trials"]["city"]["passes"]["rust"][0]["within_cpu_budget"])
        self.assertFalse(data["trials"]["city"]["rust"]["within_cpu_budget"])
        self.assertTrue(data["trials"]["city"]["python"]["within_cpu_budget"])
        self.assertNotIn("digest", str(data))

    def test_invalid_cli_measurement_does_not_produce_a_speed(self):
        from unittest.mock import patch

        from evaluation.startup import isolated

        with patch("evaluation.startup.supervise") as run:
            run.return_value.returncode = 0
            run.return_value.stderr = b""
            for payload in (None, 1, {}, [1, 2, 3], "abcd", [1, [], 1, 2, 3]):
                run.return_value.stdout = encoded(payload)
                with self.subTest(payload=payload), self.assertRaisesRegex(ValueError, "CLI usage"):
                    isolated(["runner"], b"", "review")
            for ns, peak, cpu in (
                (0, 10, 1),
                (True, 10, 1),
                (1, 10, 1),
                (499, 10, 1),
                (1000, False, 1),
                (1000, 10, True),
                (1000, 0.01, 1),
                (1000, 1, 1e-9),
            ):
                run.return_value.stdout = encoded([ns, [], peak, cpu])
                with (
                    self.subTest(ns=ns, peak=peak, cpu=cpu),
                    self.assertRaisesRegex(ValueError, "CLI usage"),
                ):
                    isolated(["runner"], b"", "review")

    def test_large_cli_uses_the_same_architecture_and_pin(self):
        from pathlib import Path

        from evaluation import startup

        for arch, module, expected in (
            ("270m", "anonymini", startup.ADAPTER),
            ("e2b", "research.infer", startup.PINS["e2b"]),
            ("mbert", "research.infer", startup.PINS["mbert"]),
        ):
            pin, cmds = startup.cli_pair(Path("runner"), Path("adapter"), arch)
            self.assertEqual(pin, expected)
            self.assertEqual(cmds["python"][2], module)
            self.assertEqual(cmds["python"][3:], cmds["rust"][1:])
            for cmd in cmds.values():
                self.assertEqual(cmd[cmd.index("--expected-sha256") + 1], expected)
                if arch != "270m":
                    self.assertEqual(cmd[cmd.index("--size") + 1], arch)
                else:
                    self.assertNotIn("--size", cmd)
        with self.assertRaises(KeyError):
            startup.cli_pair(Path("runner"), Path("adapter"), "other")

    def test_cold_timeout_ends_only_the_supervised_process_group(self):
        import sys

        from evaluation import startup

        with self.assertRaisesRegex(ValueError, "CLI measurement timeout"):
            startup.supervise(
                [sys.executable, "-c", "import time; time.sleep(2)"],
                b"",
                startup.ROOT,
                timeout=0.01,
            )

    def test_cold_timeout_retries_only_its_own_unreaped_group_on_macos(self):
        from unittest.mock import Mock, call, patch

        from evaluation import startup

        for platform, failures, expected in (
            ("darwin", [PermissionError(), PermissionError(), None], 3),
            ("darwin", [ProcessLookupError()], 1),
            ("darwin", [PermissionError()] * 5, 5),
            ("linux", [PermissionError()], 1),
        ):
            child = Mock(pid=12345, returncode=None)
            with (
                self.subTest(platform=platform, attempts=expected),
                patch.object(startup.sys, "platform", platform),
                patch.object(startup.time, "sleep") as pause,
                patch.object(startup.os, "killpg", side_effect=failures) as stop,
            ):
                startup._stop_measurement(child)
                if isinstance(failures[-1], PermissionError):
                    child.terminate.assert_called_once_with()
                    child.wait.assert_called_once_with(timeout=1.0)
                else:
                    child.terminate.assert_not_called()
                    child.wait.assert_called_once_with(timeout=5.0)
                self.assertEqual(
                    stop.call_args_list, [call(child.pid, startup.signal.SIGKILL)] * expected
                )
                self.assertEqual(pause.call_count, expected - 1)
                child.returncode = 0
                startup._stop_measurement(child)
                self.assertEqual(stop.call_count, expected)

    def test_supervisor_reaps_nested_cli_even_if_group_signal_is_denied(self):
        import fcntl
        import sys
        import tempfile
        import time
        from pathlib import Path
        from unittest.mock import patch

        from evaluation import startup

        with tempfile.TemporaryDirectory() as temp:
            marker = Path(temp) / "worker"
            worker = (
                "import sys,fcntl,time; f=open(sys.argv[1],'x'); "
                "fcntl.flock(f,fcntl.LOCK_EX); f.write('started'); f.flush(); time.sleep(6)"
            )
            # Expire the supervisor's deadline once the nested worker holds the lock.
            # Keep a real upper bound in case the wrapper never starts the worker.
            timeout = 30.0

            def supervisor_time():
                ready = marker.exists() and marker.stat().st_size
                return time.monotonic() + (timeout if ready else 0)

            with (
                patch.object(startup, "time", wraps=time) as clock,
                patch.object(startup.os, "killpg", side_effect=PermissionError),
                patch.object(startup, "check_resources"),
                self.assertRaisesRegex(ValueError, "CLI measurement timeout"),
            ):
                clock.monotonic.side_effect = supervisor_time
                startup.supervise(
                    [
                        sys.executable,
                        "-B",
                        "-S",
                        "-c",
                        "from evaluation.startup import sample;sample()",
                        "review",
                        sys.executable,
                        "-B",
                        "-S",
                        "-c",
                        worker,
                        str(marker),
                    ],
                    b"{}",
                    Path(temp),
                    timeout=timeout,
                )
            self.assertEqual(marker.read_text(), "started")
            with marker.open("rb") as f:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_timing_slot_and_monitored_cold_process(self):
        import os
        from unittest.mock import patch

        from evaluation import startup
        from research import resources

        with (
            startup.measurement_series(),
            self.assertRaisesRegex(SystemExit, "already running"),
            startup.measurement_series(),
        ):
            self.fail("A second series cannot interleave")
        with (
            patch.dict(os.environ, ANONYMINI_MONITOR_SWAP="1"),
            patch.object(startup.sys, "platform", "darwin"),
            patch.object(resources, "_initial_swapouts", None),
        ):
            self.assertEqual(startup.measurement_environment()["ANONYMINI_MONITOR_SWAP"], "1")
            resources._initial_swapouts = 0
            self.assertNotIn("ANONYMINI_MONITOR_SWAP", startup.measurement_environment())
            self.assertEqual(os.environ["ANONYMINI_MONITOR_SWAP"], "1")
            with patch.object(startup.sys, "platform", "linux"):
                self.assertEqual(startup.measurement_environment()["ANONYMINI_MONITOR_SWAP"], "1")

    def test_cold_rust_takes_lock_and_research_cli_owns_its_lock(self):
        import io
        import sys
        from unittest.mock import patch

        from evaluation import startup

        for cmd, locks in (
            (["runner", "--size", "e2b"], 1),
            ([sys.executable, "-m", "research.infer", "--size", "e2b"], 0),
            (["runner"], 0),
        ):
            with (
                patch("sys.argv", ["sample", "review", *cmd]),
                patch("sys.stdin") as std,
                patch.object(startup, "single_job") as slot,
                patch.object(startup, "invoke", return_value=(1000, ["review", None])) as invoke,
                patch("builtins.print"),
            ):
                std.buffer = io.BytesIO(b"{}")
                startup.sample()
                self.assertEqual(slot.call_count, locks)
                invoke.assert_called_once_with(cmd, b"{}", "review")

    def test_reference_protocol_and_worker_identity_are_checked_early(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from evaluation.native import (
            ADAPTER,
            E2B_ADAPTER,
            boot_digest,
            reference_run,
            rust_revision,
            worker_header,
        )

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
            with patch("evaluation.native.time.monotonic_ns", return_value=11_000_000_000):
                self.assertEqual(reference_run(f, protocol), sample)
            with (
                patch("evaluation.native.time.monotonic_ns", return_value=10_500_000_000),
                self.assertRaisesRegex(ValueError, "different benchmark protocol"),
            ):
                reference_run(f, protocol)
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
        valid = {
            "backend": "portable",
            "debug_assertions": False,
            "load_ns": 100,
            "version": "0.2.0",
            "default_sha256": ADAPTER,
            "source_sha256": rust_revision(),
        }
        self.assertEqual(worker_header(valid, True, 101), "portable")
        e2b = dict(valid, architecture="e2b", adapter_sha256=E2B_ADAPTER)
        del e2b["default_sha256"]
        self.assertEqual(worker_header(e2b, True, 101, architecture="e2b"), "portable")
        from evaluation.native import PINS, fingerprint

        for path in (
            "research/mbert.py",
            "research/infer.py",
            "research/pack.py",
            "research/expanded.py",
            "research/scale.py",
        ):
            self.assertIn(path, fingerprint())
        mbert = dict(e2b, architecture="mbert", adapter_sha256=PINS["mbert"])
        self.assertEqual(worker_header(mbert, True, 101, architecture="mbert"), "portable")
        self.assertEqual(
            worker_header(
                {
                    "backend": "python",
                    "load_ns": 10,
                    "architecture": "mbert",
                    "adapter_sha256": PINS["mbert"],
                },
                False,
                11,
                architecture="mbert",
            ),
            "python",
        )
        for invalid in (dict(mbert, adapter_sha256=E2B_ADAPTER), dict(mbert, architecture="e2b")):
            with self.assertRaisesRegex(ValueError, "worker startup"):
                worker_header(invalid, True, 101, architecture="mbert")
        self.assertEqual(
            worker_header(
                {
                    "backend": "python",
                    "load_ns": 10,
                    "architecture": "e2b",
                    "adapter_sha256": E2B_ADAPTER,
                },
                False,
                11,
                architecture="e2b",
            ),
            "python",
        )
        with self.assertRaisesRegex(ValueError, "worker startup"):
            worker_header(e2b, True, 101)
        for bad in (
            valid,
            dict(e2b, adapter_sha256=ADAPTER),
            dict(e2b, architecture="270m"),
            dict(e2b, default_sha256=ADAPTER),
        ):
            with self.assertRaisesRegex(ValueError, "worker startup"):
                worker_header(bad, True, 101, architecture="e2b")
        with patch("evaluation.native.sys.platform", "linux"), self.assertRaises(ValueError):
            worker_header({**valid, "backend": "accelerate"}, True, 101)
        for bad in (
            None,
            [],
            {},
            {**valid, "load_ns": True},
            {**valid, "source_sha256": "0" * 64},
            {**valid, "default_sha256": "0" * 64},
            {**valid, "version": "0.1.0"},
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
            "started_ns": 15_000_000_000,
            "debug_assertions": False,
            "parity": {"exact": 13},
            "runner_sha256": "f" * 64,
            "differences": [],
        }
        from evaluation.native import ADAPTER, E2B_ADAPTER

        python_e2b = dict(python, architecture="e2b", adapter_sha256=E2B_ADAPTER)
        native_e2b = dict(native, architecture="e2b", adapter_sha256=E2B_ADAPTER)
        large = trial(python_e2b, native_e2b, {})
        self.assertEqual(large["adapter_sha256"], E2B_ADAPTER)
        self.assertEqual(large["architecture"], "e2b")
        self.assertNotEqual(large["weight_access"]["python"], large["weight_access"]["rust"])
        self.assertIn("resident Rust", large["comparison_scope"])
        self.assertFalse(large["matched_weight_access"])
        self.assertIsNone(large["median_ratio_python_over_rust"])
        self.assertIsNone(large["throughput_ratio_rust_over_python"])
        self.assertEqual(large["subgroup_median_ratio_python_over_rust"], {})
        from evaluation.native import PINS

        small = trial(
            dict(python, architecture="mbert", adapter_sha256=PINS["mbert"]),
            dict(native, architecture="mbert", adapter_sha256=PINS["mbert"]),
            {},
        )
        self.assertTrue(small["matched_weight_access"])
        self.assertIn("encoders", small["comparison_scope"])
        self.assertIsNotNone(small["median_ratio_python_over_rust"])
        padded = trial(python, dict(native, worker_active_s=0.5), {})
        self.assertFalse(padded["rust"]["within_cpu_budget"])
        self.assertIsNone(padded["median_ratio_python_over_rust"])
        for bad in (0, 0.0001, 1.1):
            with self.assertRaises(ValueError):
                trial(python, dict(native, worker_active_s=bad), {})
        for bad in (
            {"adapter_sha256": "0" * 64},
            {"architecture": "270m"},
            {"architecture": "e2b", "adapter_sha256": ADAPTER},
        ):
            with self.assertRaisesRegex(ValueError, "unknown platform or inputs"):
                trial({**python_e2b, **bad}, {**native_e2b, **bad}, {})
        for lhs, rhs in ((python, native_e2b), (python_e2b, native)):
            with self.assertRaisesRegex(ValueError, "different benchmark protocols"):
                trial(lhs, rhs, {})
        result = trial(python, native, {})
        self.assertEqual(result["parity"], {"exact": 13})
        self.assertNotIn("d" * 64, str(result))
        self.assertNotIn("c" * 64, str(result))
        self.assertEqual(result["first"], "python")
        self.assertEqual(result["subgroup_median_ratio_python_over_rust"]["review_only"], 1)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            trial(python, {**native, "started_ns": 10_500_000_000}, {})
        for left, right in (
            ({**python, "worker_cpu_s": 3.0}, native),
            (python, {**native, "worker_cpu_s": 3.0}),
        ):
            over = trial(left, right, {})
            self.assertIsNone(over["median_ratio_python_over_rust"])
            self.assertIsNone(over["throughput_ratio_rust_over_python"])
            self.assertEqual(over["subgroup_median_ratio_python_over_rust"], {})
            self.assertEqual(over["parity"], {"exact": 13})
        deferred = {**native, "started_ns": 5_000_000_000, "deferred": True}
        del deferred["parity"], deferred["differences"]
        with self.assertRaisesRegex(ValueError, "overlapping"):
            trial(python, {**deferred, "started_ns": 9_500_000_000}, {})
        trial(python, {**deferred, "started_ns": 9_000_000_000}, {})
        for change in ({"worker_wall_s": 1e-10}, {"started_ns": 2**63 - 100}):
            with (
                self.subTest(change=change),
                self.assertRaisesRegex(ValueError, "invalid worker interval"),
            ):
                trial(python, {**native, **change}, {})
        other = trial(python, deferred, {})
        self.assertEqual(other["first"], "rust")
        self.assertNotIn("boot_sha256", other)
        self.assertEqual(other["parity"], {"exact": 13})
        for change in (
            {"debug_assertions": True},
            {"deferred": True},
            {"deferred": 1},
            {"started_ns": python["started_ns"]},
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
            {"worker_cpu_s": 0},
            {"worker_wall_s": False},
            {"libraries": {"extra": "1.2"}},
            {"monitor_swap": 1},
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

        import hashlib

        from evaluation.native import GROUPS

        fixtures = list(requests("latency"))
        self.assertEqual(len(fixtures), 205)
        self.assertEqual(sum(len(v["turns"]) == 1 for _, v in fixtures), 103)
        rows = [
            [group, hashlib.sha256(encoded(v)).hexdigest(), "review", "c" * 64]
            for group, v in fixtures
        ] * 5
        timed = summary([2345678] * len(rows))
        warm = {
            **python,
            "suite": "latency",
            "warmup": len(fixtures),
            "repeats": 5,
            "rows": rows,
            "first_pass": summary([3456789] * len(fixtures)),
            "outcomes": {"review": len(rows)},
            "review": timed,
            "pipe": timed,
            "timing_by_turns": {
                "single": summary([2345678] * 515),
                "multiple": summary([2345678] * 510),
            },
            "timing_by_outcome": {"review": timed},
            "groups": {name: summary([2345678] * (n * 5)) for name, n in GROUPS["latency"].items()},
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
        self.assertEqual(replay["python"]["first_pass"]["count"], 205)
        self.assertEqual(replay["turn_fixtures"], {"single": 103, "multiple": 102})
        with self.assertRaises(ValueError):
            trial(warm, {**other, "timing_by_turns": {"single": timed}}, {})
        mismatched = deepcopy(other)
        for i in range(0, len(rows), 205):
            mismatched["rows"][i][3] = "a" * 64
            mismatched["rows"][i + 1][2:] = ["meaning", None]
        mismatched["outcomes"] = {"review": len(rows) - 5, "meaning": 5}
        mismatched["timing_by_outcome"] = {
            "review": summary([2345678] * (len(rows) - 5)),
            "abstain": summary([2345678] * 5),
        }
        truncated = deepcopy(mismatched)
        near = next(i for i, row in enumerate(rows) if row[0] == "near_limit")
        for i in range(0, len(rows), 205):
            truncated["rows"][i + 1][2:] = ["review", "c" * 64]
            truncated["rows"][i + near][2:] = ["size", None]
        truncated["outcomes"] = {"review": len(rows) - 5, "size": 5}
        with self.assertRaisesRegex(ValueError, "near-limit"):
            trial(warm, truncated, {})
        from evaluation.native import MBERT_ADAPTER

        def encoder_trial(report):
            edited = deepcopy(report)
            edited.update(architecture="mbert", adapter_sha256=MBERT_ADAPTER)
            for i in range(near, len(rows), 205):
                for j in (i, i + 1):
                    edited["rows"][j][2:] = ["size", None]
            edited["outcomes"] = {"review": len(rows) - 10, "size": 10}
            edited["timing_by_outcome"] = {
                "review": summary([2345678] * (len(rows) - 10)),
                "abstain": summary([2345678] * 10),
            }
            return edited

        left, right = encoder_trial(warm), encoder_trial(other)
        bert = trial(left, right, {})
        self.assertEqual(bert["rust_outcomes"]["size"], 10)
        self.assertEqual(bert["mismatched_fixtures"], 0)
        # The Swedish control needs 247 tokens and must still succeed.
        for i in range(near, len(rows), 205):
            right["rows"][i + 1][2:] = ["review", "c" * 64]
            right["rows"][i + 2][2:] = ["size", None]
        with self.assertRaisesRegex(ValueError, "near-limit"):
            trial(left, right, {})
        diff = trial(warm, mismatched, {})
        self.assertEqual(diff["mismatched_fixtures"], 2)
        self.assertEqual(diff["parity"]["extra_abstention"], 5)
        self.assertEqual(diff["transitions"]["extra_abstention/review/meaning"], 1)
        self.assertEqual(diff["transitions"]["different_text/review/review"], 1)
        self.assertEqual(diff["subgroup_median_ratio_python_over_rust"], {})
        self.assertIsNone(diff["median_ratio_python_over_rust"])
        self.assertIsNone(diff["throughput_ratio_rust_over_python"])
        self.assertEqual(replay["first"], "rust")
        with self.assertRaises(ValueError):
            trial(warm, {**other, "first_pass": sample}, {})

    def test_malformed_worker_output_is_rejected_without_echo(self):
        from evaluation.native import normalized

        for reply in (None, [], {"status": "abstain", "reason": ["private"]}):
            with self.assertRaisesRegex(ValueError, "invalid worker response"):
                normalized({}, reply)

    def test_fixture_uses_training_tokenizer_and_rejects_misaligned_offsets(self):
        from unittest.mock import Mock, patch

        from evaluation import native

        model = Mock()

        def check(offsets, mask):
            raw = {"input_ids": [2, 8], "offset_mapping": offsets, "attention_mask": mask}
            model.tokenizer.return_value = {
                k: [Mock(tolist=Mock(return_value=v))] for k, v in raw.items()
            }
            return native.token_columns(model, "Åsa", lambda text: [(0, len(text))])

        self.assertEqual(check([(0, 0), (0, 3)], [1, 1]), ([2, 8], [1]))
        model.tokenizer.assert_called_once_with(
            ["Åsa"],
            padding=True,
            truncation=False,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        for offsets, mask in (
            ([(0, 0), (0, 1)], [1, 1]),
            ([(0, 0), (3, 4)], [1, 1]),
            ([(0, 0), (0, 3)], [1, 0]),
        ):
            with self.assertRaisesRegex(Reject, "alignment"):
                check(offsets, mask)
        with patch.object(native, "MAX_TOKENS", 1), self.assertRaisesRegex(Reject, "size"):
            check([(0, 0), (0, 3)], [1, 1])

    def test_startup_timeout_and_swap_guard_during_partial_header(self):
        import os
        from unittest.mock import patch

        from evaluation import native
        from research.resources import MemoryPressure

        read, write = os.pipe()
        with (
            os.fdopen(read, "rb") as pipe,
            os.fdopen(write, "wb", buffering=0) as writer,
            patch.object(native, "check_resources") as check,
        ):
            writer.write(b"{")
            check.side_effect = MemoryPressure("stop")
            with self.assertRaises(MemoryPressure):
                native.worker_intro(pipe, ".", timeout=1)
            check.assert_called_once_with(".")
            check.side_effect = None
            with self.assertRaisesRegex(ValueError, "timed out"):
                native.worker_intro(pipe, ".", timeout=0.02)
            writer.write(b'{"backend":"python"}\n')
            self.assertEqual(native.worker_intro(pipe, "."), {"backend": "python"})
            for raw in (b"{}\n{}\n", b"a" * 1024):
                writer.write(raw)
                with self.assertRaisesRegex(ValueError, "invalid worker startup"):
                    native.worker_intro(pipe, ".")

    def test_supervisor_keeps_swap_baseline_and_does_not_duplicate_it_on_macos(self):
        import os
        from unittest.mock import patch

        from evaluation import native
        from research import resources

        with (
            patch.dict(os.environ, ANONYMINI_MONITOR_SWAP="1"),
            patch.object(native.sys, "platform", "darwin"),
            patch.object(resources, "_initial_swapouts", 42),
            patch.object(resources.subprocess, "check_output", return_value=b"2"),
            patch.object(resources, "_vm_stats", return_value=(42, 15 * 2**30)) as stats,
            patch.object(resources.time, "sleep") as sleep,
        ):
            self.assertNotIn(native._SWAP_BASELINE, native.worker_environment(False))
            env = native.worker_environment(True)
            self.assertEqual(env["ANONYMINI_MONITOR_SWAP"], "1")
            self.assertEqual(env[native._SWAP_BASELINE], "42")
            with patch.dict(os.environ, env):
                resources._initial_swapouts = None
                native.supervised_startup()
                self.assertEqual(resources._initial_swapouts, 42)
                self.assertNotIn(native._SWAP_BASELINE, os.environ)
            sleep.assert_not_called()
            for invalid in ((43, 15 * 2**30), (42, 11 * 2**30)):
                stats.return_value = invalid
                with patch.dict(os.environ, env), self.assertRaises(resources.MemoryPressure):
                    native.supervised_startup()

    def test_request_deadline_covers_partial_frames_and_blocked_writes(self):
        import os
        from unittest.mock import patch

        from evaluation import native
        from research.resources import MemoryPressure

        receive, send = os.pipe()
        read, write = os.pipe()
        os.set_blocking(send, False)
        with (
            os.fdopen(receive, "rb") as peer,
            os.fdopen(send, "wb", buffering=0) as req,
            os.fdopen(read, "rb") as res,
            os.fdopen(write, "wb", buffering=0) as writer,
            patch.object(native, "check_resources", side_effect=MemoryPressure("stop")),
        ):
            with (
                patch.object(native.os, "write", side_effect=BrokenPipeError),
                self.assertRaisesRegex(ValueError, "invalid worker"),
            ):
                native.exchange(req, res, b"cancelled\n", ".")
            writer.write(b"42\t{}\n")
            self.assertEqual(native.exchange(req, res, b"one\n", "."), b"42\t{}\n")
            self.assertEqual(peer.readline(), b"one\n")
            writer.write(b"unexpected\nsecond\n")
            with self.assertRaisesRegex(ValueError, "invalid worker"):
                native.exchange(req, res, b"two\n", ".")
            writer.write(b"partial")
            with self.assertRaisesRegex(ValueError, "timed out"):
                native.exchange(req, res, b"three\n", ".", timeout=0.03)
            with self.assertRaises(MemoryPressure):
                native.exchange(req, res, b"four\n", ".", timeout=2)
            with self.assertRaisesRegex(ValueError, "timed out"):
                native.exchange(req, res, b"x" * (2**21), ".", timeout=0.03)

    def test_mbert_worker_binding_is_mandatory_and_exclusive(self):
        from pathlib import Path
        from unittest.mock import patch

        from evaluation import native

        with (
            patch.object(native, "mbert_model") as loader,
            patch.object(native, "serve") as serve,
            patch.object(native, "supervised_startup") as monitor,
        ):
            native.worker(Path("adapter"), architecture="mbert")
            monitor.assert_called_once_with()
            header = serve.call_args.args[1]
            self.assertEqual(header["adapter_sha256"], native.MBERT_ADAPTER)
            self.assertEqual(
                native.worker_header(header, False, header["load_ns"], architecture="mbert"),
                "python",
            )
            for other in ("270m", "e2b"):
                with self.assertRaises(ValueError):
                    native.worker_header(header, False, header["load_ns"], architecture=other)
            loader.return_value.close.assert_not_called()
        with (
            patch.object(native, "mbert_model") as loader,
            patch.object(native, "save_logits") as save,
        ):
            native.logits(Path("adapter"), Path("output"), architecture="mbert")
            save.assert_called_once_with(loader.return_value, Path("output"), architecture="mbert")
            loader.return_value.close.assert_not_called()

    def test_e2b_worker_header_and_cleanup_on_success_and_failure(self):
        import sys
        from pathlib import Path
        from unittest.mock import Mock, patch

        from evaluation import native

        loader = Mock()
        with patch.object(native, "e2b_model", loader), patch.object(native, "serve") as serve:
            native.worker(None, architecture="e2b")
            model, header = serve.call_args.args
            self.assertIs(model, loader.return_value)
            self.assertEqual(
                native.worker_header(header, False, header["load_ns"], architecture="e2b"), "python"
            )
            for bad in ({"architecture": "270m"}, {"adapter_sha256": "0" * 64}):
                with self.assertRaisesRegex(ValueError, "invalid worker"):
                    native.worker_header(
                        {**header, **bad}, False, header["load_ns"], architecture="e2b"
                    )
            serve.side_effect = OSError
            with self.assertRaises(OSError):
                native.worker(None, architecture="e2b")
            self.assertEqual(loader.return_value.close.call_count, 2)
            with (
                patch.object(native, "save_logits", side_effect=Reject("alignment")),
                self.assertRaises(Reject),
            ):
                native.logits(None, None, architecture="e2b")
            self.assertEqual(loader.return_value.close.call_count, 3)
        with (
            patch.dict(native.os.environ),
            patch.object(native, "worker") as run,
            patch.object(native, "python_version"),
            patch.object(
                sys,
                "argv",
                [
                    "native",
                    "--size",
                    "e2b",
                    "--worker",
                    "--base",
                    "local_base",
                    "--adapter",
                    "adapter",
                ],
            ),
        ):
            native.os.environ.pop("ANONYMINI_BASE", None)
            native.main()
            self.assertEqual(native.os.environ["ANONYMINI_BASE_E2B"], "local_base")
            self.assertNotIn("ANONYMINI_BASE", native.os.environ)
            run.assert_called_once_with(Path("adapter"), architecture="e2b")

    def test_e2b_commands_bind_the_same_adapter_and_fail_before_launch_on_stale_reference(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import patch

        from evaluation import native

        with (
            TemporaryDirectory() as tmp,
            patch.object(native, "hardware", return_value={"cpu_sha256": "b" * 64}),
            patch.object(native, "check_resources"),
            patch.object(native, "runtime_versions", return_value={}),
            patch.object(native, "boot_digest", return_value="a" * 64),
            patch.dict(native.os.environ, dict.fromkeys(native.THREADS, "1")),
            patch.object(native.subprocess, "Popen", side_effect=OSError("stub")) as launch,
        ):
            root = Path(tmp)
            args = SimpleNamespace(
                size="e2b",
                adapter=root / "adapter",
                runner=None,
                suite="examples",
                data=None,
                reference=None,
                output=root / "report",
                base=root / "base",
            )
            with self.assertRaisesRegex(OSError, "stub"):
                native.measure(args)
            self.assertEqual(launch.call_args.args[0][-2:], ["--size", "e2b"])
            args.runner = root / "runner"
            args.runner.write_bytes(b"stub")
            with self.assertRaisesRegex(OSError, "stub"):
                native.measure(args)
            self.assertEqual(launch.call_args.args[0][-2:], ["e2b", native.E2B_ADAPTER])
            args.reference = root / "old"
            args.reference.write_bytes(encoded(reference_sample()))
            with self.assertRaisesRegex(ValueError, "different benchmark protocol"):
                native.measure(args)
            self.assertEqual(launch.call_count, 2)
            self.assertFalse(args.output.exists())
            args.size = "invalid"
            with self.assertRaisesRegex(ValueError, "architecture"):
                native.measure(args)

    def test_worker_pipe_uses_child_only_and_rejects_stderr(self):
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch

        from evaluation import native

        original = subprocess.Popen
        stub = (
            "from evaluation import native;"
            "native.python_model = lambda adapter: None;"
            "native.worker(None)"
        )
        for size, warning in (
            ("270m", ""),
            ("270m", "import sys; print('private',file=sys.stderr);"),
            ("e2b", ""),
        ):
            if size == "e2b":
                stub = (
                    "from evaluation import native;"
                    "native.e2b_model=lambda adapter:type('Stub',(),{'close':lambda x:None,'detect':lambda x,t:[]})();"
                    "native.worker(None,architecture='e2b')"
                )
            with (
                self.subTest(warning=bool(warning)),
                tempfile.TemporaryDirectory() as tmp,
                patch.object(native, "rss_mib", return_value=24),
                patch.object(native, "runtime_versions", return_value={}),
                patch.object(native, "check_resources"),
                patch.object(native, "boot_digest", return_value="a" * 64),
                patch.object(native, "hardware", return_value={"cpu_sha256": "b" * 64}),
                patch.dict(native.os.environ, dict.fromkeys(native.THREADS, "1")),
                patch("builtins.print"),
                patch(
                    "subprocess.Popen",
                    side_effect=lambda _command, warning=warning, stub=stub, **kw: original(
                        [sys.executable, "-B", "-S", "-c", warning + stub], cwd=native.ROOT, **kw
                    ),
                ),
            ):
                output = Path(tmp) / "output"
                args = SimpleNamespace(
                    size=size,
                    runner=None,
                    adapter=Path("fake"),
                    suite="examples",
                    data=None,
                    reference=None,
                    output=output,
                )
                if warning:
                    with self.assertRaisesRegex(ValueError, "invalid worker exit"):
                        native.measure(args)
                    self.assertFalse(output.exists())
                else:
                    native.measure(args)
                    data = strict_json(output.read_bytes())
                    self.assertEqual(data["architecture"], size)
                    self.assertEqual(
                        data["adapter_sha256"],
                        native.E2B_ADAPTER if size == "e2b" else native.ADAPTER,
                    )
                    self.assertEqual(len(data["rows"]), 13)
                    self.assertGreater(data["worker_cpu_s"], 0)
                    self.assertGreater(data["worker_wall_s"], 0)
                    self.assertGreater(data["peak_mib"], 0)

    def test_reused_references_and_duplicate_native_runs(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from evaluation import performance

        reference = reference_sample()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(performance, "fingerprint", return_value={}),
        ):
            source = Path(tmp) / "reference"
            output = Path(tmp) / "aggregate"
            source.write_bytes(encoded(reference))
            cli = ["performance", "--output", str(output)]
            for i in range(2):
                path = Path(tmp) / f"rust{i}"
                native = {
                    **reference,
                    "backend": "openblas",
                    "started_ns": (13 + i) * 10**9,
                    "runner_sha256": "0" * 64,
                    "debug_assertions": False,
                    "deferred": True,
                }
                path.write_bytes(encoded(native))
                cli.extend(["--pair", str(source), str(path)])
            with patch("sys.argv", cli):
                performance.main()
            data = strict_json(output.read_bytes())
            self.assertEqual([t["reference_uses"] for t in data["trials"]], [2, 2])
            self.assertEqual(data["trials"][0]["python"]["cpu_per_wall"], 0.85)
            with (
                patch("sys.argv", cli + cli[-3:]),
                self.assertRaisesRegex(ValueError, "duplicate native"),
            ):
                performance.main()
            path.write_bytes(encoded({**native, "started_ns": 13_500_000_000}))
            with patch("sys.argv", cli), self.assertRaisesRegex(ValueError, "overlapping"):
                performance.main()
            path.write_bytes(encoded(native))
            alternate = Path(tmp) / "another"
            alternate.write_bytes(encoded({**reference, "worker_cpu_s": 0.6}))
            cli[-2] = str(alternate)
            with patch("sys.argv", cli), self.assertRaisesRegex(ValueError, "overlapping"):
                performance.main()

    def test_all_admitted_latin_capitals_have_the_same_case_sensitive_detector(self):
        from anonymini.descriptions import CAPITAL
        from anonymini.schema import safe_char

        for i in range(0x110000):
            if 0x1F100 <= i <= 0x1F1FF:  # screened before detection
                continue
            letter = chr(i)
            if safe_char(letter) and unicodedata.is_normalized("NFKC", letter):
                self.assertEqual(bool(CAPITAL.fullmatch(letter)), letter.isupper(), hex(i))

    def test_candidate_searches_cannot_gain_lookaround_or_backreferences(self):
        from research.export_rust import _filter

        for source in (
            "(?<!a)b",
            "(?<=a)b",
            "a(?!b)",
            "a(?=b)",
            r"(a)\1",
            r"(?P<x>a)(?P=x)",
            r"(a)\k<1>",
            r"(a)\g{1}",
            "(?>a)",
            "(?#comment)a",
            "a++",
            "a{1,3}+",
            "a*+",
            "a?+",
            "x*",
            "a|",
            "^",
            "[",
        ):
            with self.assertRaisesRegex(ValueError, "non-regular"):
                _filter(source)
        self.assertEqual(_filter(r"\b(?:one|two)\b"), r"\b(?:one|two)\b")

        self.assertEqual(_filter(r"\++\z"), r"\++\z")

    def test_policy_only_export_cannot_silently_change_capitals(self):
        from unittest.mock import patch

        with (
            patch("anonymini.descriptions.UPPER", "A-Z"),
            self.assertRaisesRegex(ValueError, "Latin capital"),
        ):
            export()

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
        latency = list(requests("latency"))
        self.assertEqual(len(latency), 205)
        self.assertEqual(sum(k in {"examples", "transfer"} for k, _ in latency), 103)
        longer = [v for k, v in latency if k == "near_limit"]
        self.assertEqual({v["language"] for v in longer}, {"en", "es", "sv"})
        for request in longer:
            self.assertGreaterEqual(len(parse(request).turns[0].text.split()), 160)
        self.assertEqual(len(list(requests("authored"))), 1933)
        self.assertEqual(summary([1_000_000 * n for n in range(1, 21)])["p95_ms"], 19)
        left = [["example", "abc", "review", "result"]]
        right = [["example", "abc", "meaning", None]]
        self.assertEqual(compare(left, right)[0], {"extra_abstention": 1})
        self.assertEqual(compare(right, left)[0], {"unexpected_draft": 1})
        self.assertEqual(compare(left, left)[0], {"exact": 1})
        with self.assertRaisesRegex(ValueError, "order"):
            compare(left, [["example", "other", "meaning", None]])
