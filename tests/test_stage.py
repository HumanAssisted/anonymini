import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from anonymini.audit import residual
from evaluation.score import SUITES, anchored, blind_prompt, fixtures, request
from research.corpus import paragraphs
from research.pack import stage
from research.review import TRAIN_REVIEW, VALIDATION_REVIEW, decisions, reviewed


class DistributionTests(unittest.TestCase):
    def test_stage_requires_independent_digest_only_for_model(self):
        from anonymini.schema import Reject

        with tempfile.TemporaryDirectory() as base:
            target = Path(base) / "bundle"
            for pin in (None, 42, "", "a" * 63, "F" * 64):
                with self.subTest(pin=pin), self.assertRaisesRegex(Reject, "incompatible_adapter"):
                    stage(target, Path(base) / "model", expected_sha256=pin)
            with self.assertRaisesRegex(Reject, "unexpected_digest"):
                stage(target, expected_sha256="a" * 64)
            self.assertFalse(target.exists())

    def test_dataset_links_use_only_the_clean_packaging_revision(self):
        from unittest.mock import patch

        from anonymini.schema import Reject
        from research.pack import card, source_version

        fields = {"edition": "test", "train": 2, "validation": 1, "reviewed": 3, "disagreements": 1}
        plain = card("dataset", **fields)
        self.assertIn("Release on hold", plain)
        self.assertIn("Gemini 4 Neon XHigh", plain)
        self.assertIn("edition 1, edition 2 and edition 3", plain)
        self.assertNotIn("github.com/HumanAssisted/anonymini/", plain)
        pin = "e" * 40
        stamped = card("dataset", code=pin, **fields)
        self.assertIn("tree/" + pin + "/research", stamped)
        self.assertIn("blob/" + pin + "/research/actor-rechecks.jsonl", stamped)
        self.assertIn("blob/" + pin + "/research/dispute-frames.jsonl", stamped)
        self.assertNotIn("{{", stamped)
        with self.assertRaisesRegex(Reject, "source_changed"):
            card("dataset", code="main", **fields)
        with (
            tempfile.TemporaryDirectory() as root,
            patch("research.pack.ROOT", Path(root)),
            patch("research.release.revision", side_effect=[pin, Reject("source_changed")]),
        ):
            self.assertIsNone(source_version())
            (Path(root) / ".git").touch()
            self.assertEqual(source_version(), pin)
            self.assertIsNone(source_version())

    def test_every_model_card_requires_a_pinned_revision(self):
        from anonymini.schema import Reject
        from research import pack

        for code in (None, "main", "G" * 40, False):
            for name in ("model", "model-mbert", "model-gemma4"):
                with self.assertRaisesRegex(Reject, "source_changed"):
                    pack.card(name, code=code)
            with self.assertRaisesRegex(Reject, "source_changed"):
                pack.model(Path("unused"), Path("unused"), {}, expected_sha256="b" * 64, code=code)

    def test_model_stamps_the_same_revision_on_card_and_report(self):
        import os
        import sys
        from unittest.mock import Mock, patch

        from research import pack

        version = "a" * 40
        pin = "b" * 64
        ids = {"train": "c" * 64, "validation": "d" * 64}
        source = {
            "review_sha256": hashlib.sha256(TRAIN_REVIEW.read_bytes()).hexdigest(),
            "validation_review_sha256": hashlib.sha256(VALIDATION_REVIEW.read_bytes()).hexdigest(),
            "train_sha256": ids["train"],
            "validation_sha256": ids["validation"],
        }
        clean = {"history": [{}], "selected_epoch": 1, "threads": 1}
        report = {
            "adapter_sha256": pin,
            "implementation": {"sha256": "e" * 64},
            "inputs": {"train": 4, "validation": 2},
            "transfer": {
                "gemma": {"metrics": {"all": {"total": 4, "eligible": 3, "must_reject": 1}}}
            },
            "utility": {"gemma": {"metrics": {"all": {"exact": 70, "reference_labels_exact": 27}}}},
            "coreference": {"gemma": {"metrics": {"all": {"exact": 21, "labels_exact": 22}}}},
        }
        tagger = Mock()
        tagger.adapter.return_value = {}
        loader = Mock()
        loader.checksum.side_effect = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        loader.load_with_manifest.side_effect = [
            (tagger, {"experiment": source}),
            (tagger, {"experiment": clean | source}),
        ]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ),
            patch.dict(sys.modules, {"anonymini.model": loader}),
            patch.object(pack, "clean_progress", return_value=dict(clean)),
            patch.object(pack, "clean_recipe", return_value={}),
            patch.object(pack, "comparison", return_value="test replay"),
            patch("evaluation.report.replay", return_value=report),
        ):
            path = Path(tmp)
            pack.model(path, path / "in", ids, expected_sha256=pin, code=version)
            self.assertEqual(
                json.loads((path / "evaluation.json").read_bytes())["code_revision"], version
            )
            self.assertIn("tree/" + version, (path / "README.md").read_text())
            self.assertEqual(loader.load_with_manifest.call_count, 2)

    def test_links_to_readme_headings_resolve(self):
        import re

        from research.pack import ROOT

        readme = ROOT / "README.md"
        headings = {
            re.sub(r"[^\w -]", "", s.lower()).replace(" ", "-")
            for s in re.findall(r"^#+ (.+)$", readme.read_text(), re.M)
        }
        for file in (readme, *(ROOT / "cards").glob("*.md")):
            for name in re.findall(
                r"\]\((?:https://github\.com/HumanAssisted/anonymini/tree/\{\{code\}\})?#([\w-]+)\)",
                file.read_text(),
            ):
                self.assertIn(name, headings, file.name)

    def test_pack_rejects_duplicate_selectors_and_overlapping_sources(self):
        from unittest.mock import patch

        from anonymini.schema import Reject
        from research import pack

        for key in ("--output", "--adapter", "--expected-sha256"):
            with (
                patch("sys.argv", ["pack", key, "first", key, "second"]),
                self.assertRaisesRegex(Reject, "arguments"),
            ):
                pack.main()
        with tempfile.TemporaryDirectory() as td, patch.object(pack, "staging") as staging:
            root = Path(td)
            adapter = root / "in"
            adapter.mkdir()
            link = root / "link"
            link.symlink_to(adapter, target_is_directory=True)
            for path in (adapter, link):
                with self.assertRaisesRegex(Reject, "overlapping_paths"):
                    stage(str(path / "draft"), str(adapter), expected_sha256="e" * 64)
            staging.assert_not_called()
            self.assertEqual(list(adapter.iterdir()), [])

    def test_pack_card_revision_is_validated_and_only_for_dataset_archives(self):
        from unittest.mock import patch

        from anonymini.schema import Reject
        from research import pack

        pin = "4" * 40
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(pack, "dataset") as build,
            patch.object(pack, "checksums"),
        ):
            root = Path(tmp)
            for value in ("main", "F" * 40, "1" * 41, False):
                with self.assertRaisesRegex(Reject, "source_changed"):
                    stage(root / "invalid", card_revision=value)
            with self.assertRaisesRegex(Reject, "source_changed"):
                stage(root / "model", root / "in", expected_sha256="a" * 64, card_revision=pin)

            def make_dataset(target, *, supplement, code):
                self.assertEqual(code, pin)
                target.mkdir(parents=True)
                return {"train": "ok"}

            build.side_effect = make_dataset
            with patch.object(pack, "ROOT", root):
                self.assertEqual(stage(root / "archive", card_revision=pin), {"train": "ok"})
                (root / ".git").touch()
                for dirty in ("2" * 40, None):
                    with (
                        patch.object(pack, "source_version", return_value=dirty),
                        self.assertRaisesRegex(Reject, "source_changed"),
                    ):
                        stage(root / "wrong", card_revision=pin)
                with (
                    patch.object(pack, "source_version", side_effect=[pin, None]),
                    self.assertRaisesRegex(Reject, "source_changed"),
                ):
                    stage(root / "stale")
            self.assertFalse((root / "stale").exists())
            self.assertTrue((root / "archive/dataset").is_dir())
            self.assertEqual(build.call_count, 2)

    def test_model_staging_binds_the_packaging_revision_and_requires_clean_sources(self):
        from unittest.mock import patch

        from anonymini.schema import Reject
        from research import pack

        version = "b" * 40
        ids = {"train": "d" * 64, "validation": "e" * 64}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(pack, "staging") as staging,
            patch.object(pack, "dataset", return_value=ids) as build,
            patch.object(pack, "model") as model,
        ):
            root = Path(tmp)
            output = root / "out"
            adapter = root / "fit"
            staging.return_value.__enter__.return_value = output
            with (
                patch.object(pack, "source_version", return_value=None),
                self.assertRaisesRegex(Reject, "source_changed"),
            ):
                stage(output, adapter, expected_sha256="a" * 64)
            build.assert_not_called()
            staging.assert_not_called()
            model.assert_not_called()

            def make_dataset(target, **kwargs):
                target.mkdir(parents=True)
                (target / "review.json").write_text("reviewed")
                return ids

            build.side_effect = make_dataset
            model.side_effect = lambda path, *args, **kwargs: path.mkdir()
            with patch.object(pack, "source_version", return_value=version):
                self.assertEqual(stage(output, adapter, expected_sha256="a" * 64), ids)
            model.assert_called_once_with(
                output / "model", adapter, ids, expected_sha256="a" * 64, code=version
            )
            self.assertEqual(
                json.loads((output / "model/dataset.json").read_bytes()),
                pack.dataset_binding(output / "dataset", ids),
            )
            self.assertIn("dataset.json", (output / "model/SHA256SUMS").read_text())

    def test_replaced_receipts_discard_the_draft_even_if_the_rows_did_not_change(self):
        from unittest.mock import patch

        from anonymini.schema import Reject
        from research import pack

        with (
            tempfile.TemporaryDirectory() as base,
            patch.object(pack, "review_manifest", side_effect=[{"v": 1}, {"v": 2}]),
            patch.object(pack, "reviewed", return_value=[]),
            patch.object(pack, "decisions", return_value={}),
            patch.object(pack, "contrast_data"),
            patch.object(pack, "reviewed_dialogues", return_value={}),
        ):
            target = Path(base) / "out"
            with self.assertRaisesRegex(Reject, "review_stale"):
                stage(target)
            self.assertFalse(target.exists())
            self.assertEqual(list(Path(base).iterdir()), [])

    def test_readme_offline_reader_covers_all_card_configurations(self):
        import ast
        import re

        from research.pack import ROOT

        front = (ROOT / "cards/dataset.md").read_text().split("---")[1]
        tables = re.findall(r"^- config_name: (\w+)", front, re.M)
        paths = re.findall(r"^    path: (\S+)", front, re.M)
        text = (ROOT / "README.md").read_text().split("## Stage Hugging Face drafts")[1]
        self.assertIn("cache_dir=cache", text)
        self.assertIn("TemporaryDirectory() as cache", text)
        source = text.split("tables = ", 1)[1].split("with TemporaryDirectory", 1)[0]
        rows = ast.literal_eval(source.strip())
        self.assertEqual([name for name, folder, counts in rows], tables)
        self.assertEqual(
            [
                f"{folder}/{split}.jsonl"
                for name, folder, counts in rows
                for split in ("train", "validation")[: len(counts)]
            ],
            paths,
        )
        self.assertEqual(sum(sum(counts) for _, _, counts in rows), 25185)

    def test_reviews_bind_every_paragraph_and_template(self):
        for split, ledger, count, families in (
            ("train", TRAIN_REVIEW, 6426, 1080),
            ("validation", VALIDATION_REVIEW, 207, 132),
        ):
            rows = reviewed(split, ledger, require_all=True)
            self.assertEqual(len(rows), count)
            self.assertEqual(len({r["family"] for r in rows}), families)
            self.assertEqual({r["id"] for r in rows}, set(decisions(ledger)))

    def test_card_example_replays_a_contextual_correction(self):
        from research.pack import card
        from research.review import ticket

        note = card("dataset", edition="test", train=2, validation=1, reviewed=3, disagreements=1)
        row = next(r for r in paragraphs("train") if r["id"] == "950b506f93d20c4b7ba31118")
        review = ticket(row)
        self.assertEqual(review["seed"], [])
        self.assertTrue(review["disagreement"])
        (span,) = row["spans"]
        self.assertEqual(span["kind"], "DETAIL")
        self.assertIn(row["id"], note)
        self.assertIn(row["text"], note)
        self.assertIn(json.dumps(row["spans"], separators=(",", ":")), note)
        self.assertIn(review["target"], note.replace("`", ""))
        self.assertIn("I need the deposit back.", review["target"])

    def test_failed_overlap_check_discards_partial_draft(self):
        from unittest.mock import patch

        from evaluation import role_overlap

        with tempfile.TemporaryDirectory() as base:
            root = Path(base)
            other = root / "keep"
            other.write_text("unrelated", encoding="utf-8")
            target = root / "draft"
            with patch.object(
                role_overlap, "complete", side_effect=ValueError("overlap")
            ) as screen:
                with self.assertRaisesRegex(ValueError, "overlap"):
                    stage(target)
            screen.assert_called_once()
            self.assertFalse(target.exists())
            self.assertEqual(list(root.iterdir()), [other])
            self.assertEqual(other.read_text(encoding="utf-8"), "unrelated")

    def test_no_holdout_or_extra_content_is_staged(self):
        with tempfile.TemporaryDirectory() as base:
            target = Path(base) / "bundle"
            (Path(base) / "private.txt").write_text("canary")
            from unittest.mock import patch

            from evaluation import role_overlap

            with patch.object(role_overlap, "complete", wraps=role_overlap.complete) as screen:
                stage(target)
                screen.assert_called_once()
                _, expanded, validation, items, previous = screen.call_args.args
                self.assertEqual(
                    (len(expanded), len(validation), len(items), len(previous["train"])),
                    (12906, 207, 192, 2880),
                )
            with self.assertRaises(FileExistsError):
                stage(target)
            files = {str(p.relative_to(target)) for p in target.rglob("*") if p.is_file()}
            self.assertEqual(
                files,
                {
                    "dataset/README.md",
                    "dataset/LICENSE",
                    "dataset/SHA256SUMS",
                    "dataset/data/train.jsonl",
                    "dataset/data/validation.jsonl",
                    "dataset/coreference/train.jsonl",
                    "dataset/coreference/validation.jsonl",
                    "dataset/privacy/train.jsonl",
                    "dataset/privacy/validation.jsonl",
                    "dataset/objects/train.jsonl",
                    "dataset/roles/train.jsonl",
                    "dataset/roles/validation.jsonl",
                    "dataset/bindings/train.jsonl",
                    "dataset/bindings/validation.jsonl",
                    "dataset/disputes/train.jsonl",
                    "dataset/disputes/validation.jsonl",
                    "dataset/review.json",
                },
            )
            ds = target / "dataset"
            self.assertEqual(
                hashlib.sha256((ds / "LICENSE").read_bytes()).hexdigest(),
                "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
            )
            for line in (ds / "SHA256SUMS").read_text().splitlines():
                expected, name = line.split("  ")
                self.assertEqual(hashlib.sha256((ds / name).read_bytes()).hexdigest(), expected)
            from research import bindings, disputes, edge, privacy, review, roles
            from research.corpus import digest

            manifest = json.loads((ds / "review.json").read_bytes())
            self.assertEqual(manifest["version"], 1)
            self.assertEqual(manifest["receipts"][review._RECHECKS.name], review._RECHECK_SHA256)
            self.assertEqual(manifest["receipts"][review._ACTOR_FILE.name], review._ACTOR_SHA256)
            self.assertEqual(manifest["receipts"][bindings.LEDGER.name], bindings.LEDGER_SHA256)
            self.assertEqual(manifest["receipts"][disputes.LEDGER.name], disputes.LEDGER_SHA256)
            for name, sha in manifest["receipts"].items():
                self.assertEqual(
                    hashlib.sha256(Path(review.__file__).with_name(name).read_bytes()).hexdigest(),
                    sha,
                )
            self.assertEqual(manifest["changes"]["actors"], digest(review._ACTOR_SEEDS))
            self.assertEqual(manifest["changes"]["locations"], digest(review._rechecks()))
            self.assertEqual(manifest["changes"]["places"], digest(review._PLACE_TARGETS))
            self.assertEqual(manifest["changes"]["exhibitions"], digest(review._EXHIBITS))
            self.assertEqual(manifest["changes"]["time_clauses"], digest(review._SEED_REVIEWS))
            self.assertEqual(manifest["changes"]["identity_outcomes"], bindings.IDENTITY_POLICY)
            from research.review import ticket

            holdouts = {t for suite in SUITES for case, _ in fixtures(suite) for t in case["turns"]}
            counts = Counter()
            context = privacy.reviewed()
            role_rows = roles.reviewed()
            # Reconstruct the frame binding independently of the export path.
            by_row = {}
            for items in roles.proposals():
                frame = roles.review_frame(items)["id"]
                for row, _ in items:
                    by_row[row["id"]] = frame
            self.assertEqual((len(set(by_row.values())), len(by_row)), (312, 2832))
            binding_rows = bindings.reviewed()
            for group in bindings.proposals():
                frame = bindings.review_frame(group)["id"]
                for row, _ in group:
                    self.assertNotIn(row["id"], by_row)
                    by_row[row["id"]] = frame
            self.assertEqual((len(set(by_row.values())), len(by_row)), (312 + 432, 2832 + 2880))
            dispute_rows = disputes.reviewed()
            for group in disputes.proposals():
                frame = disputes.review_frame(group)["id"]
                for row, _ in group:
                    self.assertNotIn(row["id"], by_row)
                    by_row[row["id"]] = frame
            self.assertEqual(
                (len(set(by_row.values())), len(by_row)), (312 + 432 * 2, 2832 + 2880 * 2)
            )
            scope_counts = Counter()
            suggestions = Counter()
            for config, split, module, expected in (
                ("privacy", "train", privacy, context["train"]),
                ("privacy", "validation", privacy, context["validation"]),
                ("objects", "train", edge, edge.reviewed_rows()),
                ("roles", "train", roles, role_rows["train"]),
                ("roles", "validation", roles, role_rows["validation"]),
                ("bindings", "train", bindings, binding_rows["train"]),
                ("bindings", "validation", bindings, binding_rows["validation"]),
                ("disputes", "train", disputes, dispute_rows["train"]),
                ("disputes", "validation", disputes, dispute_rows["validation"]),
            ):
                approvals = decisions(module.LEDGER)
                path = ds / config / (split + ".jsonl")
                with path.open(encoding="utf-8") as stream:
                    for line, row in zip(stream, expected, strict=True):
                        record = json.loads(line)
                        self.assertNotIn(row["text"], holdouts)
                        proposal = ticket(row)
                        self.assertEqual(
                            record,
                            {
                                **row,
                                **(
                                    {"frame_receipt": by_row[row["id"]]}
                                    if module in (roles, bindings, disputes)
                                    else {}
                                ),
                                "review": approvals[by_row.get(row["id"], row["id"])]["reviewer"],
                                "source": module.EDITION,
                                "seed_spans": proposal["seed"],
                                "replacements": proposal["replacements"],
                                "target": proposal["target"],
                            },
                        )
                        if module is bindings:
                            scope_counts[split, record["scope"]] += 1
                            self.assertEqual(len(record["focuses"]), 2)
                            self.assertEqual(record["seed_spans"], [])
                            if record["scope"] == "detector_only":
                                self.assertEqual(record["topic"], "identity")
                                self.assertIn("[ETHNICITY_1]", record["target"])
                        if module is disputes:
                            seeds = proposal["seed"]
                            if not row["spans"]:
                                self.assertFalse(seeds)
                                suggestions[split, "ordinary"] += 1
                            else:
                                suggestions[
                                    split,
                                    "all" if seeds == row["spans"] else "some" if seeds else "none",
                                ] += 1
                        counts[config, record["review"]] += 1
                        counts[config, split] += int(proposal["disagreement"])
            self.assertEqual(
                counts,
                {
                    ("privacy", "frontier"): 2928,
                    ("privacy", "codex"): 192,
                    ("objects", "codex"): 192,
                    ("privacy", "train"): 1366,
                    ("privacy", "validation"): 116,
                    ("objects", "train"): 93,
                    ("roles", "codex"): 2832,
                    ("roles", "train"): 1632,
                    ("roles", "validation"): 288,
                    ("bindings", "codex"): 2880,
                    ("bindings", "train"): 2304,
                    ("bindings", "validation"): 576,
                    ("disputes", "codex"): 2880,
                    ("disputes", "train"): 1561,
                    ("disputes", "validation"): 406,
                },
            )
            self.assertEqual(
                suggestions,
                {
                    ("train", "all"): 287,
                    ("validation", "all"): 50,
                    ("train", "some"): 266,
                    ("validation", "some"): 78,
                    ("train", "none"): 1295,
                    ("validation", "none"): 328,
                    ("train", "ordinary"): 456,
                    ("validation", "ordinary"): 120,
                },
            )
            text = (ds / "README.md").read_text()
            for label, bucket in (
                ("All intended spans", "all"),
                ("Some intended spans", "some"),
                ("No intended spans found", "none"),
                ("Ordinary paragraph left intact", "ordinary"),
            ):
                self.assertIn(
                    f"| {label} | {suggestions['train', bucket]:,} | {suggestions['validation', bucket]:,} |",
                    text,
                )
            self.assertEqual(
                scope_counts,
                {
                    ("train", "pipeline"): 1920,
                    ("train", "detector_only"): 384,
                    ("validation", "pipeline"): 480,
                    ("validation", "detector_only"): 96,
                },
            )
            for split in ("train", "validation"):
                from research.dialogues import reviewed as verified_dialogues

                dialogues = (ds / "coreference" / (split + ".jsonl")).read_text().splitlines()
                self.assertEqual(
                    [json.loads(line) for line in dialogues], verified_dialogues()[split]
                )
                lines = (ds / "data" / (split + ".jsonl")).read_text().splitlines()
                for line, source in zip(lines, paragraphs(split), strict=True):
                    item = json.loads(line)
                    self.assertEqual(item["text"], source["text"])
                    self.assertEqual(item["spans"], source["spans"])
                    pieces = []
                    cursor = 0
                    self.assertEqual(item["render_spans"], ticket(source)["proposed"])
                    for span in item["spans"]:
                        self.assertIn(span, item["render_spans"])
                    for span, replacement in zip(
                        item["render_spans"], item["replacements"], strict=True
                    ):
                        pieces.extend((item["text"][cursor : span["start"]], replacement))
                        cursor = span["end"]
                    pieces.append(item["text"][cursor:])
                    self.assertEqual("".join(pieces), item["target"])
                    self.assertNotRegex(item["target"], r"\[(?:MONEY|DETAIL)_\d+\]")
                    self.assertFalse(residual([item["target"]]))
                    self.assertEqual(item["review"], "codex")
                    self.assertTrue(
                        all(
                            any(
                                a["start"] <= b["start"] < b["end"] <= a["end"]
                                for a in item["render_spans"]
                            )
                            for b in item["seed_spans"]
                        )
                    )
                    self.assertNotIn(item["text"], holdouts)
                    self.assertNotIn("canary", line)

    def test_independent_suite_has_coverage_in_each_language(self):
        rows = list(fixtures("blind"))
        self.assertEqual(len(rows), 24)
        self.assertEqual(len(blind_prompt("blind").splitlines()), 25)
        for lang in ("en", "sv", "es"):
            part = [case for case, _ in rows if case["language"] == lang]
            self.assertEqual(len(part), 8)
            self.assertEqual({r["expect"] for r in part}, {"same", "reject", "rewrite"})
            for r in part:
                if r["expect"] != "reject":
                    self.assertEqual(len(r["anchors"]), len(r["turns"]))

    def test_fresh_challenge_is_disjoint_and_reference_has_no_answer_key(self):
        for suite, rewrites in (("replication", 6), ("confirmation", 8), ("challenge", 24)):
            with self.subTest(suite=suite):
                self.check_new_suite(suite, rewrites)

    def check_new_suite(self, suite, rewrites):
        data = list(fixtures(suite))
        prompt = blind_prompt(suite).splitlines()[1:]
        controls = 6 if suite == "challenge" else 2
        self.assertEqual(len(data), (rewrites + 2 * controls) * 3)
        old = {
            t.casefold()
            for name in SUITES
            if name != suite
            for row, _ in fixtures(name)
            for t in row["turns"]
        }
        old.update(r["text"].casefold() for s in ("train", "validation") for r in paragraphs(s))
        for language in ("en", "sv", "es"):
            part = [case for case, _ in data if case["language"] == language]
            self.assertEqual(
                Counter(r["expect"] for r in part),
                {"same": controls, "rewrite": rewrites, "reject": controls},
            )
            if suite == "challenge":
                expected = [r for r in part if r["people"]]
                self.assertEqual(len(expected), 8)
                self.assertTrue(all(len(r["people"]) == len(r["turns"]) for r in expected))
                for r in expected:
                    self.assertRegex("".join(r["people"]), r"^a[ab]+$")
                    self.assertGreaterEqual(sum(bool(s) for s in r["people"]), 2)
                reference_requests = {
                    "en": "52c2b83a30d4fd0d3b337bf38acfa0b0317fafb277a137587240fa0ee77d6032",
                    "sv": "273262c787fa54c0bccf67f4be3e7610f1c73b5f36dc95e73d91577a34bcb293",
                    "es": "cd64dfa365a942d3c566c06363c1ccafd8f5b03be021cfa3574bf6faac497aa5",
                }
                sent = blind_prompt(suite, language)
                self.assertEqual(
                    hashlib.sha256(sent.encode()).hexdigest(), reference_requests[language]
                )
                one_language = sent.splitlines()[1:]
                self.assertEqual(
                    [json.loads(line) for line in one_language],
                    [[r["id"], language, r["turns"]] for r in part],
                )
        seen = set()
        for (case, _), line in zip(data, prompt, strict=True):
            self.assertEqual(case["source"], suite)
            self.assertEqual(json.loads(line), [case["id"], case["language"], case["turns"]])
            request(case)
            for text in case["turns"]:
                self.assertTrue(text.casefold() not in old and text.casefold() not in seen)
                seen.add(text.casefold())
            if case["expect"] == "reject":
                self.assertFalse(case["anchors"])
                self.assertFalse(case["probes"])
                continue
            self.assertEqual(bool(case["probes"]), case["expect"] == "rewrite")
            for p in case["probes"]:
                self.assertTrue(any(p.casefold() in t.casefold() for t in case["turns"]))
            for turn, phrases in zip(case["turns"], case["anchors"], strict=True):
                self.assertTrue(phrases and anchored(turn, phrases))

    def test_matched_readings_require_both_results_in_the_same_language(self):
        from evaluation.score import reading_pairs

        measurements = [
            ("sv", "Frost", "initial", "rewrite", True),
            ("sv", "Frost", "ordinary", "same", False),
            ("en", "Frost", "medial", "rewrite", True),
            ("en", "Frost", "ordinary", "same", True),
            ("en", "River", "initial", "rewrite", False),
            ("en", "River", "ordinary", "same", True),
        ]
        summary = reading_pairs(measurements)
        self.assertEqual(
            summary["all"],
            {
                "pairs": 3,
                "name_case_pass": 2,
                "ordinary_unchanged": 2,
                "both_pass": 1,
            },
        )
        self.assertEqual(summary["en"]["both_pass"], 1)
        self.assertEqual(summary["sv"]["both_pass"], 0)
        self.assertEqual(summary["initial"]["pairs"], 2)
        self.assertEqual(summary["medial"]["both_pass"], 1)
        for bad in (measurements[:-1], measurements + [measurements[0]]):
            with self.assertRaises(ValueError):
                reading_pairs(bad)

    def test_transfer_comparisons_do_not_receive_the_paired_readings(self):
        from research.readings import READINGS

        sent_digests = {
            "en": "48221b393a91966b6e825b2c2304b6834189db93f1e1b1d4afa6dc0f34129155",
            "sv": "3da3d8c36311ea7ad8998bd08e4d47ac96d1128518ad5ee392f35a6f358191d4",
            "es": "17044103dc121df7c3a69bfb7ce5a27f46408226540726d7cc85b9e895f74886",
        }
        rows = [r for r, _ in fixtures("transfer")]
        self.assertEqual(len(rows), 90)
        for lang, digest in sent_digests.items():
            part = [r for r in rows if r["language"] == lang]
            self.assertEqual(len(part), 30)
            sent = blind_prompt("transfer", lang)
            self.assertEqual(hashlib.sha256(sent.encode()).hexdigest(), digest)
            self.assertEqual(
                [json.loads(line) for line in sent.splitlines()[1:]],
                [[c["id"], lang, c["turns"]] for c in part],
            )
            self.assertEqual(
                Counter(r["slice"] for r in part),
                {"initial": 4, "medial": 4, "ordinary": 8, "rare": 4, "boundary": 4, "override": 6},
            )
            pairs = {r["focus"] for r in part[:8]}
            seen = {line.split()[0].casefold() for line in READINGS[lang].strip().splitlines()}
            self.assertEqual(len(pairs), 8)
            self.assertTrue({p.casefold() for p in pairs}.isdisjoint(seen))
            for j, c in enumerate(part):
                self.assertEqual(len(c["turns"]), 2)
                self.assertEqual(c["source"], "transfer")
                self.assertEqual(
                    c["expect"],
                    "rewrite" if j < 8 or 16 <= j < 24 else "same" if j < 16 else "reject",
                )
                focus = c["focus"]
                if j < 8:
                    self.assertEqual(c["people"], ["a", "a"])
                    self.assertIn(focus, c["probes"])
                    self.assertEqual(c["turns"][0].startswith(focus + " "), j < 4)
                    self.assertTrue(all(focus in t for t in c["turns"]))
                elif j < 16:
                    self.assertEqual(c["focus"], part[j - 8]["focus"])
                    self.assertTrue(c["turns"][0].startswith(focus + " "))
                else:
                    self.assertEqual(focus, "")
                if j >= 8:
                    self.assertEqual(c["people"], [])
                request(c)
                self.assertEqual(bool(c["probes"]), c["expect"] == "rewrite")
                for p in c["probes"]:
                    self.assertTrue(any(p.casefold() in t.casefold() for t in c["turns"]))
                if c["expect"] == "reject":
                    self.assertEqual(c["anchors"], [])
                else:
                    for text, anchors in zip(c["turns"], c["anchors"], strict=True):
                        self.assertTrue(anchors and anchored(text, anchors))

    def test_comparison_uses_all_eligible_cases_and_does_not_publish_drafts(self):
        from research.pack import comparison

        counts = {
            "eligible": 20,
            "returned_eligible": 17,
            "returned_probe_cases": 8,
            "exposed_cases": 2,
            "alias_cases": 4,
            "consistent_aliases": 3,
            "anchor_error": 5,
            "must_reject": 2,
            "correct_reject": 1,
            "passed_probes_and_anchors": 13,
            "text": "private canary",
        }
        results = {
            name: {"metrics": dict.fromkeys(("all", "en", "sv", "es"), counts)}
            for name in ("rules", "mask", "gemma", "reference")
        }
        table = comparison(results)
        self.assertIn("| Rules + Gemma | 17/20 | 2/8 | 5/17 | 3/4 | 1/2 | 13/20 |", table)
        self.assertNotIn("canary", table)
        self.assertEqual(table.count("17/20"), 7)

    def test_packed_cards_parse_locally_when_hub_tools_are_available(self):
        try:
            from huggingface_hub import DatasetCard, ModelCard
        except ImportError:
            self.skipTest("optional Hugging Face Hub library is not installed")

        from research.pack import card

        data = DatasetCard(
            card("dataset", edition="test", train=2, validation=1, reviewed=3, disagreements=1)
        )
        self.assertEqual(data.data.license, "apache-2.0")
        self.assertEqual(set(data.data.language), {"en", "sv", "es"})
        configs = {c["config_name"]: c["data_files"] for c in data.data.configs}
        self.assertEqual(
            set(configs),
            {"default", "coreference", "privacy", "objects", "roles", "bindings", "disputes"},
        )
        self.assertEqual(
            [v["path"] for v in configs["privacy"]],
            ["privacy/train.jsonl", "privacy/validation.jsonl"],
        )
        self.assertEqual(
            configs["roles"],
            [{"split": s, "path": f"roles/{s}.jsonl"} for s in ("train", "validation")],
        )
        self.assertEqual(
            configs["bindings"],
            [{"split": s, "path": f"bindings/{s}.jsonl"} for s in ("train", "validation")],
        )
        self.assertEqual(
            configs["disputes"],
            [{"split": s, "path": f"disputes/{s}.jsonl"} for s in ("train", "validation")],
        )
        self.assertEqual(configs["objects"], [{"split": "train", "path": "objects/train.jsonl"}])
        files = data.data.configs[0]["data_files"]
        self.assertEqual({f["path"] for f in files}, {"data/train.jsonl", "data/validation.jsonl"})
        model = ModelCard(
            card(
                "model",
                code="c" * 40,
                parameters=10,
                epochs=1,
                selected=1,
                threads=1,
                artifact="0" * 64,
                implementation="1" * 64,
                training_count=5,
                validation_count=2,
                comparison="test replay",
                utility_exact=70,
                reference_exact=27,
                dialogue_exact=21,
                dialogue_labels=22,
                total=4,
                returned_eligible=2,
                eligible=3,
                abstained=2,
                returned_probe_cases=1,
                exposed_cases=0,
                anchor_error=0,
                must_reject=1,
                correct_reject=1,
                unsafe_return=0,
            )
        )
        self.assertEqual(model.data.license, "gemma")
        self.assertEqual(model.data.base_model, "google/gemma-3-270m")
        for measure in ("70/72", "27/30", "21/24", "22/24"):
            self.assertIn(measure, model.text)
