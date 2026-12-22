"""Protect denominators, paired comparisons and local adapter isolation."""

import importlib.util
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch

from anonymini.schema import Reject, Span
from evaluation.field import measure
from evaluation.sources import Document, Mark
from research.resources import LOWEST, THREADS, single_job

HAS_MODEL = all(
    importlib.util.find_spec(name) for name in ("torch", "peft", "transformers", "numpy")
)


class ResourceTests(unittest.TestCase):
    def setUp(self):
        # Exercise the same nonblocking flock without contending with a real fit.
        lock = self.enterContext(tempfile.NamedTemporaryFile())
        self.enterContext(patch("research.resources.__file__", lock.name))

    def test_lowest_priority_is_reproducible_across_launchers(self):
        with patch.dict(os.environ, dict.fromkeys(THREADS, "1")):
            for start in sorted({0, 19, LOWEST}):
                with (
                    patch("os.getpriority", side_effect=[start, LOWEST]),
                    patch("os.setpriority") as change,
                    single_job(),
                ):
                    if start == LOWEST:
                        change.assert_not_called()
                    else:
                        change.assert_called_once_with(os.PRIO_PROCESS, 0, LOWEST)
            with (
                patch("os.getpriority", return_value=0),
                patch("os.setpriority"),
                self.assertRaisesRegex(SystemExit, "scheduling priority"),
                single_job(),
            ):
                self.fail("unexpected priority")

    def test_low_priority_refusal_does_not_expose_os_errors(self):
        with (
            patch.dict(os.environ, dict.fromkeys(THREADS, "1")),
            patch("os.getpriority", return_value=0),
            patch("os.setpriority", side_effect=PermissionError("canary")),
            self.assertRaisesRegex(SystemExit, "^Cannot verify low scheduling priority.$"),
            single_job(),
        ):
            self.fail("restricted process must stop")

    def test_linux_nested_limits_include_ancestors_without_root_limit(self):
        from research import resources

        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp) / "proc"
            (proc / "self").mkdir(parents=True)
            (proc / "meminfo").write_text("MemAvailable:   2048000 kB\n")
            (proc / "vmstat").write_text("pswpout 0\n")
            leaf = proc / "self/cgroup"
            leaf.write_text("0::/work.slice/unit\n")
            root = Path(tmp) / "controllers"
            parent = root / "work.slice"
            node = parent / "unit"
            node.mkdir(parents=True)
            (node / "memory.max").write_text("max\n")
            (parent / "memory.max").write_text(str(1024 * 2**20))
            (parent / "memory.stat").write_text("inactive_file 0\n")
            (parent / "memory.current").write_text(str(960 * 2**20))
            with self.assertRaisesRegex(resources.MemoryPressure, "container"):
                resources._linux_stats(proc, root)
            (parent / "memory.current").write_text(str(384 * 2**20))
            self.assertEqual(resources._linux_stats(proc, root), 0)
            (node / "memory.pressure").write_text(
                "some avg10=12.00 total=200\nfull avg10=0.00 total=0\n"
            )
            with self.assertRaisesRegex(resources.MemoryPressure, "stalls"):
                resources._linux_stats(proc, root)
            for unsafe in ("0::/../../etc", "0::relative", "0::/gone"):
                leaf.write_text(unsafe)
                with self.assertRaisesRegex(ValueError, "cgroup"):
                    resources._linux_stats(proc, root)

    def test_linux_available_swap_stalls_and_container_headroom(self):
        from research import resources

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("research.resources.sys.platform", "linux"),
            patch("research.resources._initial_swapouts", None),
        ):
            root = Path(tmp)
            read = resources._linux_stats
            with patch.object(resources, "_linux_stats", side_effect=lambda: read(root, root)):
                self.assertTrue(resources.monitoring())
                with self.assertRaisesRegex(SystemExit, "Cannot verify"):
                    resources.check_pressure()
                (root / "meminfo").write_text("MemAvailable:   600000 kB\n")
                (root / "vmstat").write_text("pswpout 123\n")
                resources.check_pressure()
                (root / "vmstat").write_text("pswpout 124\n")
                with self.assertRaisesRegex(resources.MemoryPressure, "Swap"):
                    resources.check_pressure()
                (root / "vmstat").write_text("pswpout 123\n")
                (root / "pressure").mkdir()
                psi = root / "pressure/memory"
                psi.write_text("some avg10=0.40 total=12\nfull avg10=1.20 total=1\n")
                with self.assertRaisesRegex(resources.MemoryPressure, "stalls"):
                    resources.check_pressure()
                psi.write_text("some avg10=0.40 total=12\nfull avg10=0.00 total=1\n")
                (root / "memory.max").write_text(str(512 * 2**20))
                (root / "memory.current").write_text(str(500 * 2**20))
                (root / "memory.stat").write_text(f"inactive_file {256 * 2**20}\n")
                resources.check_pressure()
                (root / "memory.stat").write_text("inactive_file 0\n")
                with self.assertRaisesRegex(resources.MemoryPressure, "container"):
                    resources.check_pressure()
                (root / "memory.max").write_text("max\n")
                resources.check_pressure()
                (root / "meminfo").write_text("MemAvailable:   10 kB\n")
                with self.assertRaisesRegex(resources.MemoryPressure, "available"):
                    resources.check_pressure()
                (root / "meminfo").write_text("MemAvailable: unknown\n")
                with self.assertRaisesRegex(SystemExit, "Cannot verify"):
                    resources.check_pressure()

    def test_optional_mac_guard_stops_on_swap_or_changing_reserves(self):
        from research import resources

        with (
            patch("research.resources.sys.platform", "darwin"),
            patch.dict(os.environ, {"ANONYMINI_MONITOR_SWAP": "1"}),
            patch("research.resources.subprocess.check_output", return_value=b"2\n") as status,
            patch("research.resources._vm_stats", return_value=(123, 13 * 2**30)) as stats,
            patch("research.resources._initial_swapouts", None),
            patch("research.resources.time.sleep"),
        ):
            resources.check_pressure()
            stats.return_value = (123, 11 * 2**30)
            with self.assertRaises(resources.MemoryPressure):
                resources.check_pressure()
            status.return_value = b"1\n"
            resources.check_pressure()
            stats.return_value = (124, 15 * 2**30)
            with self.assertRaises(resources.MemoryPressure):
                resources.check_pressure()
            stats.return_value = (123, 15 * 2**30)
            status.return_value = b"4\n"
            with self.assertRaises(resources.MemoryPressure):
                resources.check_pressure()
            status.return_value = b"unknown\n"
            with self.assertRaisesRegex(SystemExit, "Cannot verify") as error:
                resources.check_pressure()
            self.assertNotIsInstance(error.exception, resources.MemoryPressure)

    def test_vm_stat_uses_reported_host_page_size(self):
        from research.resources import _vm_stats

        counters = b"Pages inactive: 300.\nFile-backed pages: 202.\nSwapouts: 45.\n"
        with patch("research.resources.subprocess.check_output") as read:
            for size in (4096, 16384):
                header = f"Mach Virtual Memory Statistics: (page size of {size} bytes)\n".encode()
                read.return_value = header + counters
                self.assertEqual(_vm_stats(), (45, 202 * size))
            for bad in (counters, header, header.replace(b"16384", b"0") + counters):
                read.return_value = bad
                with self.assertRaisesRegex(SystemExit, "Cannot verify"):
                    _vm_stats()

    def test_explicit_disk_reserve_has_a_floor(self):
        from research.resources import disk_reserve

        for value in ("11", "19.5", "garbage", "0"):
            with (
                patch.dict(os.environ, {"ANONYMINI_RESERVE_GIB": value}),
                self.assertRaises(SystemExit),
            ):
                disk_reserve(20)
        with patch.dict(os.environ, {"ANONYMINI_RESERVE_GIB": "16"}):
            self.assertEqual(disk_reserve(20), 16)
        with patch.dict(os.environ, {"ANONYMINI_RESERVE_GIB": "12"}):
            self.assertEqual(disk_reserve(20), 12)

    def test_exclusive_experiment_guard(self):
        with (
            patch.dict(os.environ, dict.fromkeys(THREADS, "1")),
            patch("os.getpriority", return_value=LOWEST),
        ):
            with single_job(), self.assertRaisesRegex(SystemExit, "already running"), single_job():
                self.fail("two concurrent workers entered")
        with (
            patch.dict(os.environ, {"OMP_NUM_THREADS": "8"}),
            self.assertRaisesRegex(SystemExit, "thread limits"),
            single_job(),
        ):
            self.fail("unbounded threads")


@unittest.skipUnless(HAS_MODEL, "optional model dependencies")
class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from evaluation.pairs import existing

        cls.earlier = existing(None, lambda: None)

    def header(self, size, seed=1729, supplement=False):
        from anonymini.model import RANK, runtime
        from research.corpus import digest
        from research.expanded import SIZES
        from research.supplement import lineage
        from research.train import BATCH, expanded_code, recipe

        limits = {
            "threads": dict.fromkeys(THREADS, "1"),
            "device": "cpu",
            "nice": 20,
            "monitor_swap": True,
            "reserve_override_gib": 12,
        }
        model = {"size": size}
        if size != "rules":

            def metrics(n):
                return {
                    "tp": n,
                    "fp": 0,
                    "fn": 0,
                    "paragraphs": n,
                    "exact": n,
                    "overredacted": 0,
                    "unchanged": 0,
                    "f2": 1.0,
                }

            validation = {
                **metrics(207),
                "macro_f2": 1.0,
                "languages": {"en": metrics(71), "sv": metrics(68), "es": metrics(68)},
            }
            backbone = SIZES[size]
            model.update(
                validation_sha256=self.earlier["validation_sha256"],
                train_sha256=digest(["expanded" if supplement else "base"]),
                validation_review_sha256="b" * 64,
                review_sha256="c" * 64,
                adapter_sha256=digest([size, seed, supplement]),
                validation=validation,
                base=backbone.base,
                revision=backbone.revision,
                tap=backbone.tap,
                lora_targets=backbone.targets,
                rank=RANK,
                threads=1,
                parameters=123,
                batch_size=BATCH,
                seed=seed,
                epoch=1,
                runtime=runtime(),
                limits=limits,
                fit_limits=limits,
                recipe=recipe(),
            )
            if supplement:
                model.update(
                    supplement=lineage(),
                    training_rows=12906,
                    expanded_code=expanded_code(backbone.base),
                )
        return {
            "model": model,
            "implementation": {"sha256": "test"},
            "limits": limits,
            "hardware": {"system": "darwin", "machine": "arm64", "cpu_sha256": "f" * 64},
            "python": [3, 11, 12],
            "pyarrow": "25.0.0",
        }

    def test_only_checked_metadata_can_reach_the_public_report(self):
        from evaluation.compare import check_header

        valid = self.header("270m", supplement=True)
        check_header(valid)
        for invalid in (
            {**valid, "name": "secret"},
            {**valid, "pyarrow": "private"},
            {**valid, "hardware": {**valid["hardware"], "host": "secret"}},
            {**valid, "limits": {**valid["limits"], "path": 1}},
        ):
            with self.assertRaises(ValueError):
                check_header(invalid)
        meta = valid["model"]
        for change in (
            {"name": "secret"},
            {"epoch": "1"},
            {"limits": {**meta["limits"], "nice": 20.0}},
            {"base": "untrusted"},
            {"recipe": {}},
            {"runtime": {"tokenizers": "secret"}},
            {"adapter_sha256": "unknown"},
            {"validation": {**meta["validation"], "text": "secret"}},
            {"validation": {**meta["validation"], "macro_f2": float("nan")}},
        ):
            with self.assertRaises(ValueError):
                check_header({**valid, "model": {**meta, **change}})

    def test_stratified_challenger_metadata_requires_pinned_code_and_expanded_data(self):
        from evaluation.compare import check_header
        from research import mbert, qwen
        from research.train import expanded_code

        for name, backbone, module in (
            ("mbert", mbert.Multilingual, mbert),
            ("qwen2b", qwen.Qwen, qwen),
        ):
            header = self.header("270m", supplement=True)
            model = header["model"]
            model.update(
                size=name,
                base=backbone.base,
                revision=backbone.revision,
                tap=backbone.tap,
                lora_targets=backbone.targets,
                expanded_code=expanded_code(backbone.base),
                challenger_code=module.implementation(),
            )
            check_header(header, sample=True)
            with self.assertRaises(ValueError):
                check_header(header)
            for bad in (
                dict(model, challenger_code={}),
                dict(model, revision="different"),
                {
                    k: v
                    for k, v in model.items()
                    if k not in ("expanded_code", "supplement", "training_rows")
                },
            ):
                with self.assertRaises(ValueError):
                    check_header(dict(header, model=bad), sample=True)

    def test_early_platform_checks_and_linux_report(self):
        from evaluation.compare import check_header
        from evaluation.hardware import hardware, python_version

        for target, value in (
            ("sys.version_info", (3, 12, 0)),
            ("unicodedata.unidata_version", "15.0.0"),
        ):
            with patch(target, value), self.assertRaisesRegex(ValueError, "Unicode"):
                python_version()
        with (
            patch("platform.machine", return_value="other"),
            self.assertRaisesRegex(ValueError, "CPU"),
        ):
            hardware()
        with (
            patch("platform.machine", return_value="aarch64"),
            patch("sys.platform", "linux"),
            patch.object(
                Path,
                "read_text",
                return_value="model name : \nCPU part : 0x111\nCPU implementer : 1",
            ) as desc,
        ):
            cpu = hardware()
            self.assertEqual(cpu["machine"], "aarch64")
            desc.side_effect = OSError
            with self.assertRaisesRegex(ValueError, "cannot read"):
                hardware()
        header = self.header("rules")
        header["hardware"] = cpu
        header["limits"]["nice"] = 19
        check_header(header)
        header["limits"]["monitor_swap"] = False
        with self.assertRaises(ValueError):
            check_header(header)
        with self.assertRaises(ValueError):
            check_header(self.header("e2b"))
        for change in (
            {"hardware": None},
            {"model": []},
            {"pyarrow": 3},
            {"hardware": {**cpu, "cpu_sha256": 42}},
        ):
            with self.assertRaises(ValueError):
                check_header({**self.header("rules"), **change})

    def test_staging_refuses_coercion_and_checks_every_epoch(self):
        from research.pack import clean_progress, transfer_counts
        from research.train import BATCH

        metrics = self.header("270m")["model"]["validation"]
        first = {**metrics, "epoch": 1, "loss": 0.5}
        second = {**first, "epoch": 2}
        fit = {
            "history": [first, second],
            "seed": 1729,
            "threads": 1,
            "batch_size": BATCH,
            "selected_epoch": 1,
        }
        self.assertEqual(clean_progress(fit), fit)
        for change in (
            {"threads": True},
            {"threads": 3},
            {"batch_size": 1},
            {"batch_size": str(BATCH)},
            {"seed": 1750},
            {"selected_epoch": True},
            {"selected_epoch": 2},
            {"history": None},
            {"history": [first, {**second, "loss": float("nan")}]},
            {"history": [first, {**second, "macro_f2": 0.0}]},
            {"history": [first, {**second, "exact": "207"}]},
            {"history": [first, {**second, "extra": 1}]},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                clean_progress({**fit, **change})
        for row in ({"abstained": 90}, {"returned_eligible": 72}):
            result = transfer_counts(row)
            for key in ("abstained", "returned_eligible", "returned_probe_cases"):
                self.assertEqual(result[key], row.get(key, 0))

    def test_score_rejects_overcount_and_cannot_award_refusal(self):
        from evaluation.compare import check_row, compare_row, rates

        doc = Document("presidio", "en", "Mira waits.", "group", (Mark(0, 4, "PERSON"),))
        model = Mock()
        model.detect.return_value = [Span(0, 4, "PERSON")]
        c, k, r, t = measure(doc, model)
        row = ["presidio", "en", 0, c, k, r, t]
        self.assertEqual(check_row(row)["full"], 1)
        self.assertEqual(c["raw_typed_matches"], 1)
        self.assertEqual(k["PERSON"]["raw_covered"], 1)
        model.detect.side_effect = Reject("size")
        d, j, s, u = measure(doc, model)
        rejected = check_row(["presidio", "en", 0, d, j, s, u])
        self.assertEqual(rates(rejected)["full_per_positive"], 0)
        self.assertIsNone(rates(rejected)["full_per_positive_returned"])
        self.assertEqual(compare_row(c, d)["full_losses"], 1)
        self.assertEqual(compare_row(d, c)["full_gains"], 1)
        self.assertEqual(compare_row(d, c)["both_returned"], 0)
        c["covered"] += 1
        with self.assertRaisesRegex(ValueError, "accounting"):
            check_row(row)

    def test_unparsed_views_are_never_in_the_single_paragraph_slice(self):
        from evaluation.compare import groups

        for n, label in [(0, "unparsed"), (1, "one_turn"), (2, "multi_turn")]:
            row = Counter(paragraphs=n, targets=5)
            self.assertEqual(groups("finance", "sv", row)[-2:], (label, "five_plus_targets"))

    def test_stratified_intervals_condition_on_clusters(self):
        from evaluation.compare import interval

        old = {"set-a": {1: [6, 3, 3], 2: [6, 3, 0]}, "set-b": {3: [3, 0, 0]}}
        more = {
            name: {k: [3 * x for x in row] for k, row in data.items()} for name, data in old.items()
        }
        result = interval(old)
        self.assertEqual(result, interval(more))
        self.assertEqual(result["groups"], 3)
        self.assertTrue(result["few_or_dominant_groups"])
        self.assertEqual(result["full"], {"difference": 0.4, "percentile_95": [0.4, 0.4]})
        self.assertEqual(result["full_no_probe"]["difference"], 0.2)

    def test_intervals_have_width_and_do_not_depend_on_group_iteration(self):
        from evaluation.compare import interval

        values = {10: [3, 1, 0], 3: [9, -6, 0], 1: [6, 3, -6], 8: [3, -1, 0]}
        report = interval({"set-a": values})
        self.assertEqual(report, interval({"set-a": dict(reversed(values.items()))}))
        lo, hi = report["full"]["percentile_95"]
        self.assertLess(lo, 0)
        self.assertGreater(hi, 0)

    def test_pair_negatives_check_text_and_count_overredaction_on_common_returns(self):
        from evaluation.compare import check_row, compare_row

        doc = Document("presidio", "en", "Ready now.", "test", ())
        model = Mock()
        model.detect.return_value = []
        row = ["presidio", "en", 0, *measure(doc, model)]
        saved = check_row(row)
        self.assertEqual(saved["negative_untouched"], 1)
        other = Counter(saved, raw_predictions=1)
        paired = compare_row(saved, other)
        self.assertEqual(
            (paired["both_negative_raw"], paired["right_negative_predictions"]), (1, 1)
        )
        changed = Counter({**saved, "negative_untouched": 0, "extra_characters": 4})
        self.assertEqual(compare_row(saved, changed)["negative_losses"], 1)
        changed["unlabelled_characters"] += 1
        with self.assertRaisesRegex(ValueError, "unpaired"):
            compare_row(saved, changed)
        for key in ("raw_covered", "with_probe", "returned_keep", "unmapped", "extra_characters"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "accounting"):
                check_row([*row[:3], Counter(saved, **{key: 1}), *row[4:]])
        with self.assertRaisesRegex(ValueError, "accounting"):
            check_row([*row[:4], {"PERSON": {"targets": -1}}, *row[5:]])

    def test_missed_negatives_and_malformed_measurements(self):
        from evaluation.compare import check_row, compare_row, rates
        from evaluation.experiment import read

        doc = Document("presidio", "en", "We could meet later.", "group", ())
        row = ["presidio", "en", 0, *measure(doc, None)]
        kept = check_row(row)
        held = Counter(documents=1, positive=0, parsed=1, paragraphs=1, screen_passed=1)
        self.assertEqual(compare_row(kept, held)["negative_returned_losses"], 1)
        self.assertEqual(compare_row(held, kept)["negative_untouched_gains"], 1)
        self.assertEqual(rates(kept + held)["unchanged_per_negative"], 0.5)
        self.assertEqual(rates(kept + held)["negative_return_rate"], 0.5)
        self.assertEqual(rates(kept + held)["unchanged_per_returned_negative"], 1.0)
        for bad in (
            {"unexpected": 0},
            {"raw_predictions": 1},
            {"unlabelled_characters": 5},
            {"raw_complete": 1},
        ):
            with self.assertRaisesRegex(ValueError, "accounting"):
                check_row([*row[:3], dict(held, **bad), {}, "size", 1])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.json"
            for raw in ('{"a":0,"a":1}', '{"a":NaN}'):
                path.write_text(raw)
                with self.assertRaisesRegex(ValueError, "invalid results"):
                    read(path)

    def test_paired_unconditional_failures_and_different_tokenizer_limits(self):
        from evaluation.compare import compare_row, interval, rates

        gold = Counter(positive=1, targets=4, screen_passed=1, documents=1)
        failed = gold + Counter(detector_failed=1)
        leaked = gold + Counter(
            returned=1,
            positive_returned=1,
            raw_complete=1,
            raw_targets=4,
            raw_covered=2,
            with_probe=1,
        )
        forward, reverse = compare_row(failed, leaked), compare_row(leaked, failed)
        for key in (
            "raw_complete_gains",
            "left_detector_failed",
            "new_incomplete",
            "abstain_to_incomplete",
            "new_probe_return",
            "abstain_to_probe_return",
        ):
            self.assertEqual(forward[key], 1, key)
        for key in (
            "raw_complete_losses",
            "right_detector_failed",
            "resolved_incomplete",
            "incomplete_to_abstain",
            "resolved_probe_return",
            "probe_return_to_abstain",
        ):
            self.assertEqual(reverse[key], 1, key)
        self.assertEqual(forward["both_raw"] + forward["both_returned"], 0)
        summary = rates(failed + leaked)
        self.assertEqual(summary["incomplete_per_positive"], 0.5)
        self.assertEqual(summary["with_probe_per_positive"], 0.5)
        self.assertEqual(summary["raw_covered_per_raw_target"], 0.5)
        self.assertEqual(summary["raw_covered_per_target"], 0.25)
        self.assertIsNone(rates(failed, rules=True)["raw_covered_per_target"])
        ci = interval({"s": {0: [2, 0, 0, 1, 1]}}, ("full", "full_no_probe", "incomplete", "probe"))
        self.assertEqual(ci["incomplete"]["difference"], 0.5)
        self.assertEqual(ci["probe"]["difference"], 0.5)
        for k in (failed, leaked):
            k["positive"] = 0
            k["targets"] = 0
        self.assertEqual(compare_row(leaked, failed)["raw_complete_losses"], 1)

    def test_previous_count_changes_keep_direction_language_and_sparse_fields(self):
        from evaluation.compare import previous_deltas

        def earlier(totals, en, sv):
            report = {
                "transfer": totals,
                "language": {"transfer": {"en": en, "sv": sv}},
            }
            return Mock(pair={"earlier": report})

        left = earlier({"exact": 2, "unsafe_return": 1}, {"unsafe_return": 1}, {"exact": 2})
        right = earlier({"exact": 3, "exposed": 1}, {"exact": 2}, {"exact": 1, "exposed": 1})
        change = previous_deltas(left, right)["transfer"]
        self.assertEqual(change["all"], {"exact": 1, "exposed": 1, "unsafe_return": -1})
        self.assertEqual(change["en"], {"exact": 2, "unsafe_return": -1})
        self.assertEqual(change["sv"], {"exact": -1, "exposed": 1})

    def test_safety_and_usefulness_transitions_are_not_netted_together(self):
        from evaluation import compare, pairs

        data = [
            {"id": "one", "target": ["word"], "language": "en"},
            {"id": "two", "target": None, "language": "en"},
        ]

        def example(a, b, safety):
            counts = {"eligible_exact": a, "withheld_as_expected": b, "unsafe_return": safety}
            return Mock(
                pair={
                    "pairs": {
                        "metrics": {"en": counts, "all": counts},
                        "outcomes": {"one": a, "two": b},
                    }
                }
            )

        with patch.object(pairs, "cases", return_value=data):
            events = compare.dialogue_changes(example(0, 1, 0), example(1, 0, 1))
        self.assertEqual(events["paired_exact"]["en"]["eligible_gains"], 1)
        self.assertEqual(events["paired_exact"]["all"]["must_withhold_losses"], 1)
        self.assertEqual(events["net_counts"]["en"]["unsafe_return"], 1)
        latency = compare.common_latency([(1000, 2000), (1000, 3000), (2000, 5000)])
        self.assertEqual(latency["reference_p95_ms"], 2)
        self.assertEqual(latency["candidate_seconds"], 0.01)

    def test_common_returned_and_raw_denominators(self):
        from evaluation.compare import compare_row

        gold = Counter(
            positive=1,
            targets=4,
            returned=1,
            raw_complete=1,
            raw_targets=4,
            raw_typed=3,
            unlabelled_characters=24,
        )
        left = gold + Counter(covered=2, raw_covered=1, raw_typed_matches=1)
        right = gold + Counter(covered=4, raw_covered=3, raw_typed_matches=2, full=1)
        result = compare_row(left, right)
        self.assertEqual(result["both_targets"], 4)
        self.assertEqual(result["raw_typed"], 3)
        self.assertEqual(result["right_matches"], 2)
        left["targets"] += 1
        with self.assertRaisesRegex(ValueError, "unpaired"):
            compare_row(left, right)

    @patch("research.scale.disk_reserve", lambda default: default)
    def test_experiment_does_not_relax_resource_limits(self):
        from research.resources import MemoryPressure
        from research.scale import budget

        with (
            patch("research.scale.shutil.disk_usage", return_value=Mock(free=19 * 2**30)),
            self.assertRaisesRegex(MemoryPressure, "Low space"),
        ):
            budget(Path("."), "1b")
        with (
            patch("research.scale.shutil.disk_usage", return_value=Mock(free=18 * 2**30)),
            self.assertRaisesRegex(SystemExit, "resource limit"),
        ):
            budget(Path("."), "1b")
        with (
            patch("research.scale.resource.getrusage", return_value=Mock(ru_maxrss=9 * 2**30)),
            self.assertRaisesRegex(SystemExit, "resource limit"),
        ):
            budget(Path("."), "1b")

    def test_pressure_check_requires_readable_normal_state(self):
        from research.resources import check_pressure

        with (
            patch("research.resources.sys.platform", "darwin"),
            patch.dict(os.environ, {"ANONYMINI_MONITOR_SWAP": "0"}),
        ):
            with (
                patch("research.resources.subprocess.check_output", return_value=b"2"),
                self.assertRaisesRegex(SystemExit, "pressure elevated"),
            ):
                check_pressure()
            with (
                patch("research.resources.subprocess.check_output", side_effect=OSError),
                self.assertRaisesRegex(SystemExit, "verify memory pressure"),
            ):
                check_pressure()
            with patch("research.resources.subprocess.check_output", return_value=b"1\n"):
                check_pressure()

    def test_fit_metadata_tracks_training_sources_and_settings(self):
        from research.train import recipe

        current = recipe()
        self.assertEqual(current["padding_side"], "left")
        self.assertIn("anonymini/model.py", current["code"])
        self.assertIn("research/scale.py", current["code"])
        with patch("research.train.ADAPTER_LR", 0.01):
            self.assertNotEqual(recipe(), current)
        with patch("research.train.checksum", return_value="0" * 64):
            self.assertNotEqual(recipe(), current)

    def test_mismatched_or_missing_1b_digest_stops_before_model_load(self):
        from research.scale import load_experiment

        with self.assertRaisesRegex(Reject, "incompatible_adapter"):
            load_experiment("1b", Path("."), None)

    def test_block_digest_covers_metrics_and_writes_are_atomic(self):
        from evaluation.experiment import block_signature, save, verify_block

        usage = {"peak_mib": 320, "free_gib": 32.1}
        sig = block_signature({}, "order", [[1]], usage)
        self.assertNotEqual(sig, block_signature({}, "order", [[2]], usage))
        block = {"signature": sig, "budget": usage, "order": "order", "rows": [[1]]}
        self.assertEqual(verify_block(block, {}, order="order", length=1), [[1]])
        for changed in (
            dict(block, budget={**usage, "peak_mib": 100}),
            dict(block, budget={**usage, "free_gib": "wrong"}),
            dict(block, budget={**usage, "peak_mib": True}),
            dict(block, order="another"),
            dict(block, rows=[[2]]),
            dict(block, extra=True),
        ):
            with self.assertRaisesRegex(ValueError, "numeric block"):
                verify_block(changed, {}, order="order", length=1)
        with self.assertRaisesRegex(ValueError, "numeric block"):
            verify_block(block, {}, length=4)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.json"
            with self.assertRaises(ValueError):
                save(path, {"bad": float("nan")})
            with (
                patch("evaluation.experiment.os.replace", side_effect=OSError),
                self.assertRaises(OSError),
            ):
                save(path, {"row": 1})
            self.assertEqual(list(path.parent.iterdir()), [])

    def test_paired_report_rejects_mismatched_inputs_or_outcomes(self):
        self._check_paired_report(expanded=False)

    def test_supplement_report_compares_both_larger_sizes_to_one_matched_270m(self):
        self._check_paired_report(expanded=True)

    def _check_paired_report(self, *, expanded):
        from anonymini.model import checksum
        from evaluation import compare, pairs, stress
        from evaluation.experiment import block_signature, read, save
        from research.corpus import digest

        # Model-only coverage is needed here. "Can Mira call?" now has a
        # deterministic actor cue, so an empty detector also protects the name.
        passage = "The note mentions Mira."
        start = passage.index("Mira")
        person = Span(start, start + len("Mira"), "PERSON")
        doc = Document("presidio", "en", passage, "g", (Mark(person.start, person.end, "PERSON"),))
        negative = Document("presidio", "en", "Ready now.", "g", ())
        fixtures = [
            {"id": "a", "language": "en", "target": ["ok"], "mentions": []},
            {"id": "b", "language": "en", "target": None},
        ]
        totals = {
            "cases": 2,
            "exact": 1,
            "eligible": 1,
            "must_withhold": 1,
            "eligible_exact": 1,
            "wording_exact": 1,
            "unchanged": 1,
            "untouched": 1,
            "withheld_as_expected": 0,
            "returned": 1,
        }
        cases = {
            "outcomes": {"a": 1, "b": 0},
            "metrics": {"all": totals, "en": totals},
            "withheld": {"all": {"size": 1}, "en": {"size": 1}},
        }
        impl = {"sha256": "test"}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(compare, "provenance", return_value=impl),
            patch.object(pairs, "cases", return_value=fixtures),
            patch.object(stress, "cases", return_value=fixtures),
            patch.object(compare, "SAMPLES", 20),
            patch.object(compare, "SOURCES", {"presidio": {"rows": 2}}),
        ):
            root = Path(tmp)
            (root / "pairs").mkdir()
            (root / "stress").mkdir()
            sizes = ("270m", "1b", "e2b") if expanded else ("270m", "1b")
            seeds = compare.SEEDS[:1] if expanded else compare.SEEDS
            keys = ["rules"] + [f"{s}-{seed}" for seed in seeds for s in sizes]
            original = root / "baseline"
            if expanded:
                (original / "pairs").mkdir(parents=True)
                (original / "stress").mkdir()
            jobs = [(root, key) for key in keys]
            if expanded:
                jobs.extend((original, key) for key in keys[1:3])
            for directory, key in jobs:
                path = directory / key
                path.mkdir()
                model = None
                if key != "rules":
                    size, seed = key.split("-")
                    model = Mock()
                    model.detect.side_effect = [[] if size == "e2b" else [person], []]
                    header = self.header(size, int(seed), supplement=directory == root and expanded)
                else:
                    header = self.header("rules")
                meta = header["model"]
                save(path / "run.json", header)
                rows = [["presidio", "en", 0, *measure(d, model)] for d in (doc, negative)]
                if key != "rules":
                    self.assertEqual(rows[0][3]["positive_returned"], 1)
                    self.assertEqual(rows[0][3]["full_no_probe"], int(size != "e2b"))
                if key == "rules":
                    # Initial screening passed but the rules withheld the draft
                    # before returning text. This cannot serve as a latency control.
                    with patch("evaluation.field._trace_draft", side_effect=Reject("ambiguous")):
                        rows[0] = ["presidio", "en", 0, *measure(doc, None)]
                usage = {"peak_mib": 2, "free_gib": 25.0}
                save(
                    path / "0000.json.gz",
                    {
                        "signature": block_signature(header, "order", rows, usage),
                        "rows": rows,
                        "order": "order",
                        "budget": usage,
                    },
                )
                totals = Counter(rows[0][3])
                totals.update(rows[1][3])
                save(
                    path / "complete.json",
                    {
                        "run_sha256": checksum(path / "run.json"),
                        "files": {"0000.json.gz": checksum(path / "0000.json.gz")},
                        "totals": totals,
                        "groups": 1,
                        "authored_texts_checked": 2,
                        "audit": {"presidio": {"selected": 2, "targets": 1, "rows": 2}},
                    },
                )
                settings = {
                    "implementation": "test",
                    "limits": header["limits"],
                    "model": meta,
                    "hardware": header["hardware"],
                    "python": header["python"],
                    "pair_scorer": checksum(Path(pairs.__file__)),
                    "dialogues": pairs.PIN,
                }
                save(
                    directory / "pairs" / (key + ".json"),
                    {
                        **settings,
                        "pairs": cases,
                        "earlier": self.earlier,
                    },
                )
                save(
                    directory / "stress" / (key + ".json"),
                    {
                        **settings,
                        **cases,
                        "stress_scorer": checksum(Path(stress.__file__)),
                        "inputs": digest(fixtures),
                    },
                )
            if not expanded:
                with self.assertRaisesRegex(ValueError, "only with"):
                    compare.comparisons(root, original=original)
            report = compare.comparisons(root, expanded=expanded)
            checkfile = root / "rules" / "complete.json"
            valid = read(checkfile)
            for broken in ({"authored_texts_checked": "private"}, {"files": {"0001.json.gz": "x"}}):
                save(checkfile, {**valid, **broken})
                with self.assertRaisesRegex(ValueError, "incomplete inputs"):
                    compare.comparisons(root, expanded=expanded)
                save(checkfile, valid)
            for name in ("files", "audit"):
                save(checkfile, {**valid, name: {}})
                with self.assertRaisesRegex(ValueError, "incomplete inputs"):
                    compare.comparisons(root, expanded=expanded)
                save(checkfile, valid)
            self.assertEqual(report["expanded"], expanded)
            self.assertEqual(report["seeds"], list(seeds))
            self.assertEqual(set(report["size"]), set(sizes))
            self.assertEqual(set(report["runs"]), set(keys))
            if expanded:
                self.assertNotIn("bootstrap", report)
                paired = compare.comparisons(root, expanded=True, original=original)
                self.assertIn("paired_e2b_vs_1b", paired)
                stats = paired["paired_e2b_vs_1b"]["e2b-1729"]
                self.assertEqual(stats["documents"]["all"]["new_incomplete"], 1)
                self.assertEqual(stats["documents"]["screen_passed"]["full_losses"], 1)
                self.assertEqual(
                    paired["bootstrap_e2b"]["all"]["incomplete_per_positive"]["difference"], 1
                )
                self.assertEqual(len(stats["previous_net_counts"]), 10)
                self.assertEqual(stats["previous_net_counts"]["transfer"]["all"], {})
                self.assertEqual(paired["size"]["e2b"]["stress_passes"]["cases"], 2)
                self.assertEqual(
                    paired["paired_1b_vs_original"]["1b-1729"]["reference"], "original_1b-1729"
                )
                self.assertEqual(paired["paired_e2b_vs_1b"]["e2b-1729"]["common_latency"]["n"], 2)
                self.assertEqual(paired["bootstrap_e2b_vs_rules"]["all"]["groups"], 1)
                for size in sizes[1:]:
                    self.assertEqual(report["bootstrap_" + size]["all"]["groups"], 1)
                    self.assertEqual(list(report[f"paired_{size}_vs_270m"]), [f"{size}-{seeds[0]}"])
                # Even with a matching seed count, the two training sets cannot mix.
                with (
                    patch.object(compare, "SEEDS", seeds),
                    self.assertRaisesRegex(ValueError, "wrong training edition"),
                ):
                    compare.comparisons(root)
            else:
                self.assertEqual(report["bootstrap"]["all"]["groups"], 1)
            self.assertIsNone(report["runs"]["rules"]["overall"]["raw_completion_after_screen"])
            self.assertEqual(report["runs"]["rules"]["resource"]["screen_passed"]["n"], 2)
            self.assertEqual(report["paired_270m_vs_rules"]["270m-1729"]["common_latency"]["n"], 1)
            self.assertEqual(report["size"]["1b"]["pooled"]["full_per_positive"], 1)
            for item in report["paired_1b_vs_270m"].values():
                self.assertEqual(item["documents"]["all"]["both_negative_returned"], 1)
                self.assertEqual(item["dialogues"]["gains"], 0)
            target = root / "stress" / (keys[-1] + ".json")
            content = read(target)
            save(target, dict(content, python=[3, 11, 11]))
            with self.assertRaisesRegex(ValueError, "mismatched provenance"):
                compare.comparisons(root, expanded=expanded)
            save(target, dict(content, python=[3, 12, 0]))
            with self.assertRaisesRegex(ValueError, "mismatched provenance"):
                compare.comparisons(root, expanded=expanded)
            save(target, dict(content, limits={"nice": 0}))
            with self.assertRaisesRegex(ValueError, "mismatched provenance"):
                compare.comparisons(root, expanded=expanded)
            save(target, dict(content, outcomes={"a": 0, "b": 0}))
            with self.assertRaisesRegex(ValueError, "inconsistent dialogue"):
                compare.comparisons(root, expanded=expanded)

    def test_dialogue_subgroups_and_link_denominators_are_verified(self):
        from evaluation.compare import check_cases

        rows = [
            {
                "id": s,
                "target": ["ok"],
                "language": "sv",
                "family": "bag",
                "task": "object",
                "mentions": [[0, 0, 1, "[SUITCASE_1]"], [1, 0, 1, "[SUITCASE_1]"]],
            }
            for s in ("a", "b")
        ]
        valid = {
            "cases": 2,
            "eligible": 2,
            "returned": 2,
            "exact": 1,
            "eligible_exact": 1,
            "wording_exact": 1,
            "pairs": 1,
            "both_exact": 0,
            "marked": 2,
            "label_cases": 2,
            "marked_returned": 2,
            "link_cases": 2,
            "same": 2,
            "same_aligned": 1,
            "same_right": 1,
        }
        for change in (
            {},
            {"free-form": 1},
            {"both_exact": 1},
            {"groups": 8, "group_pass": 4},
            {"same_right": 2},
            {"same": 0, "same_aligned": 0, "same_right": 0, "link_cases": 0},
            {"same": True},
            {"label_cases": 999},
            {"marked_returned": 0, "labels_exact": 2},
            {"ambiguous": 2},
            {"link_cases_right": None},
            {"unchanged": 2},
        ):
            data = {
                "metrics": {k: {**valid, **change} for k in ("all", "sv", "object")},
                "withheld": {k: {} for k in ("all", "sv", "object")},
                "outcomes": {"a": 1, "b": 0},
            }
            if change:
                with self.assertRaisesRegex(ValueError, "dialogue"):
                    check_cases(data, rows)
            else:
                check_cases(data, rows)

        for field in ("metrics", "withheld"):
            with self.assertRaisesRegex(ValueError, "dialogue"):
                check_cases({**data, field: {k: [] for k in data[field]}}, rows)

    def test_no_link_opportunities_in_a_safety_only_group(self):
        from evaluation.compare import check_denominators

        check_denominators(Counter(), [], {})
        with self.assertRaisesRegex(ValueError, "denominators"):
            check_denominators(Counter(distinct=1), [], {})

    def test_selection_rejects_unaccounted_rows_and_unknown_keys(self):
        from evaluation import compare

        valid = {"rows": 3, "selected": 1, "targets": 2, "duplicate": 1, "out_of_scope": 1}
        with patch.object(compare, "SOURCES", {"fixed": {"rows": 3}}):
            compare.check_selection({"fixed": valid})
            for change in ({"note": 1}, {"duplicate": 2}, {"targets": "private"}, {"multiline": 2}):
                with self.assertRaises(ValueError):
                    compare.check_selection({"fixed": {**valid, **change}})

    def test_only_known_numeric_legacy_metrics_can_be_exported(self):
        from evaluation.compare import check_previous

        valid = self.earlier
        check_previous(valid)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            check_previous({k: v for k, v in valid.items() if k != "transfer"})
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            check_previous({**valid, "coreference": {**valid["coreference"], "cases": 1}})
        for change in (
            {"extra": 1},
            {"transfer": {"cases": "text"}},
            {"utility": {"cases": True}},
            {"validation_sha256": "wrong"},
        ):
            with self.assertRaises(ValueError):
                check_previous({**valid, **change})

        from copy import deepcopy

        for name in ("coreference", "validation", "generalization", "utility"):
            bad = deepcopy(valid)
            bad["language"][name] = {"en": bad[name], "sv": {}, "es": {}}
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "inconsistent"):
                check_previous(bad)
        for path, value in (
            (("paired_readings", "transfer"), {}),
            (("paired_readings", "transfer", "initial", "pairs"), 11),
            (("audits", "transfer", "all"), {}),
            (("audits", "transfer", "en", "submitted"), 99),
            (("transfer", "eligible"), {}),
            (("transfer", "language"), {}),
            (("language", "transfer", "en", "returned_eligible"), "not a count"),
        ):
            bad = deepcopy(valid)
            target = bad
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                check_previous(bad)
        bad = deepcopy(valid)
        for group in (bad["transfer"], bad["language"]["transfer"]["en"]):
            group["unsafe_return"] = group.get("unsafe_return", 0) + 1
        with self.assertRaises(ValueError):
            check_previous(bad)

    def test_incomplete_block_cannot_enter_report(self):
        from evaluation.compare import Run
        from evaluation.experiment import read, save

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "0000.json.gz"
            save(p, {"n": 1})
            self.assertEqual(read(p), {"n": 1})
            with self.assertRaisesRegex(ValueError, "block changed"):
                Run.block(Mock(path=p.parent, checks={"files": {p.name: "0" * 64}}), 0)


@unittest.skipUnless(os.environ.get("ANONYMINI_TEST_1B"), "provide the offline 1B adapter")
class IsolationTests(unittest.TestCase):
    def test_1b_is_not_a_cli_checkpoint(self):
        from anonymini.model import checksum, load
        from research.scale import load_experiment

        directory = Path(os.environ["ANONYMINI_TEST_1B"])
        sha = checksum(directory / "adapter.safetensors")
        with self.assertRaisesRegex(Reject, "incompatible_adapter"):
            load(directory, expected_sha256=sha)
        with self.assertRaisesRegex(Reject, "incompatible_adapter"):
            load_experiment("1b", directory, "0" * 64)
