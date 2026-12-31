"""Stage two local Hugging Face drafts from closed, synthetic-only sources."""

import argparse
import gc
import hashlib
import math
import os
import re
import subprocess
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from anonymini.__main__ import _Once
from anonymini.schema import Reject

from .corpus import EDITION, SPLITS, digest, serialized
from .dialogues import reviewed as reviewed_dialogues
from .review import TRAIN_REVIEW, VALIDATION_REVIEW, decisions, reviewed, ticket

ROOT = Path(__file__).resolve().parent.parent


def require_revision(code):
    if not isinstance(code, str) or not re.fullmatch(r"[0-9a-f]{40}", code):
        raise Reject("source_changed")


def card(name, **fields):
    result = (ROOT / "cards" / f"{name}.md").read_text(encoding="utf-8")
    if name in {"dataset", "model", "model-gemma4", "model-mbert"}:
        code = fields.get("code")
        if name == "dataset" and code is None:
            # An unpacked source archive or dirty research tree has no verified
            # checkout to link to. Keep the description without repository URLs.
            fields.pop("code", None)
            result = re.sub(
                r"\[([^\]]+)\]\(https://github\.com/HumanAssisted/anonymini/(?:blob|tree)/(?:\{\{code\}\}|[0-9a-f]{40})[^)]*\)",
                r"\1",
                result,
            )
        else:
            require_revision(code)
    for key, value in fields.items():
        result = result.replace("{{" + key + "}}", str(value))
    if "{{" in result:
        raise ValueError("unfilled template")
    return result


def write_text(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as file:
        file.write(value)


def contrast_data(root, base, validation, *, supplement):
    """Additional Hub configurations never change the default detector splits."""
    from evaluation.binding_overlap import audit
    from evaluation.dispute_overlap import audit as audit_disputes
    from evaluation.role_overlap import complete

    from . import bindings, disputes, edge, privacy, roles
    from .supplement import reviewed_rows as extension

    context = privacy.reviewed()
    objects = edge.reviewed_rows()
    extra = [*context["train"], *context["validation"], *objects]
    role_rows, frames = roles.reviewed_by_frame()
    binding_rows, binding_frames = bindings.reviewed_by_frame()
    dispute_rows, dispute_frames = disputes.reviewed_by_frame()
    # Check against all the approved material even in a smaller default draft.
    expanded = base if supplement else [*base, *extension()]
    all_rows = [
        *expanded,
        *validation,
        *extra,
        *role_rows["train"],
        *role_rows["validation"],
        *binding_rows["train"],
        *binding_rows["validation"],
        *dispute_rows["train"],
        *dispute_rows["validation"],
    ]
    if (
        (len(context["train"]), len(context["validation"]), len(objects)) != (2880, 240, 192)
        or len({r["id"] for r in all_rows}) != len(all_rows)
        or len({privacy.phrase_key(r["text"]) for r in all_rows}) != len(all_rows)
    ):
        raise Reject("contrast_inventory")
    # Apply the same exclusions as training, even to the smaller edition.
    # No reserved inputs or answers are copied to a draft.
    complete(role_rows, expanded, validation, objects, context)
    earlier = {
        "train": [*expanded, *objects, *context["train"]],
        "validation": [*validation, *context["validation"]],
    }
    audit(binding_rows, earlier, role_rows)
    audit_disputes(dispute_rows, earlier, role_rows, binding_rows)
    framed = {roles: frames, bindings: binding_frames, disputes: dispute_frames}
    for name, module, splits in (
        ("privacy", privacy, context),
        ("objects", edge, {"train": objects}),
        ("roles", roles, role_rows),
        ("bindings", bindings, binding_rows),
        ("disputes", disputes, dispute_rows),
    ):
        approved = (
            framed[module]
            if module in framed
            else decisions(module.LEDGER, expected_sha256=module.LEDGER_SHA256)
        )
        folder = root / name
        folder.mkdir()
        for split, rows in splits.items():
            with (folder / f"{split}.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
                for row in rows:
                    receipt = approved.pop(row["id"])
                    info = ticket(row)
                    # Each framed receipt binds a complete family of readings.
                    # The other ledgers bind one proposal each.
                    if receipt["decision"] != "approve" or (
                        module not in framed and receipt["binding"] != info["binding"]
                    ):
                        raise Reject("contrast_review")
                    payload = {
                        **row,
                        **({"frame_receipt": receipt["id"]} if module in framed else {}),
                        "source": module.EDITION,
                        "review": receipt["reviewer"],
                        "seed_spans": info["seed"],
                        "target": info["target"],
                        "replacements": info["replacements"],
                    }
                    stream.write(serialized(payload) + "\n")
        if approved:
            raise Reject("review_unmatched")


def review_manifest():
    """Pin both the original receipts and rendering changes separately from model fits."""
    from . import bindings, dialogues, disputes, edge, privacy, review, roles, supplement

    if review._actor_rechecks() != review._ACTOR_SEEDS:
        raise Reject("review_stale")
    receipts = [
        TRAIN_REVIEW,
        VALIDATION_REVIEW,
        supplement.LEDGER,
        dialogues.LEDGER,
        roles.LEDGER,
        privacy.LEDGER,
        edge.LEDGER,
        bindings.LEDGER,
        disputes.LEDGER,
        review._RECHECKS,
        review._ACTOR_FILE,
    ]
    return {
        "version": 1,
        "receipts": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in receipts},
        "changes": {
            "actors": digest(review._ACTOR_SEEDS),
            "locations": digest(review._rechecks()),
            "places": digest(review._PLACE_TARGETS),
            "exhibitions": digest(review._EXHIBITS),
            "time_clauses": digest(review._SEED_REVIEWS),
            "identity_outcomes": dict(bindings.IDENTITY_POLICY),
        },
    }


def dataset_binding(ds, ids):
    """Compute the link from locally regenerated files, never from a downloaded inventory."""
    return {
        "version": 1,
        "default_fit": {
            "train_sha256": ids["train"],
            "validation_sha256": ids["validation"],
        },
        "inventory_sha256": hashlib.sha256((ds / "SHA256SUMS").read_bytes()).hexdigest(),
        "review_sha256": hashlib.sha256((ds / "review.json").read_bytes()).hexdigest(),
    }


def bind_dataset(root, ids):
    """Link a model draft to every exported split and decision via its sibling inventory."""
    data = dataset_binding(root / "dataset", ids)
    write_text(root / "model" / "dataset.json", serialized(data) + "\n")


def dataset(root, *, supplement=False, code=None):
    decision_snapshot = review_manifest()
    edition = EDITION
    extra = {}
    if supplement:
        from . import supplement as extension

        edition += " + " + extension.EDITION
        extra = decisions(extension.LEDGER)
    (root / "data").mkdir(parents=True)
    ledgers = {"train": TRAIN_REVIEW, "validation": VALIDATION_REVIEW}
    disagreements = 0
    ids = {}
    counts = {}
    exported = {}
    for split in SPLITS:
        ledger = ledgers[split]
        rows = reviewed(split, ledger, require_all=True)
        reviewed_by = decisions(ledger)
        if split == "train" and supplement:
            rows.extend(extension.reviewed_rows())
            if set(reviewed_by) & set(extra) or len({r["id"] for r in rows}) != len(rows):
                raise Reject("duplicate")
            reviewed_by.update(extra)
        exported[split] = rows
        ids[split] = digest(rows)
        counts[split] = len(rows)
        with (root / "data" / f"{split}.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                item = ticket(row)
                disagreements += int(item["disagreement"])
                export = {
                    **row,
                    "target": item["target"],
                    "render_spans": item["proposed"],
                    "replacements": item["replacements"],
                    "seed_spans": item["seed"],
                    "source": extension.EDITION if row["id"] in extra else EDITION,
                    "review": reviewed_by[row["id"]]["reviewer"],
                }
                stream.write(serialized(export) + "\n")
    contrast_data(root, exported["train"], exported["validation"], supplement=supplement)
    # Dialogue references are distinct supervision, never BIO training rows.
    dialogue_root = root / "coreference"
    dialogue_root.mkdir()
    for split, records in reviewed_dialogues().items():
        write_text(
            dialogue_root / f"{split}.jsonl",
            "".join(serialized(record) + "\n" for record in records),
        )
    write_text(
        root / "README.md",
        card(
            "dataset",
            code=code,
            **counts,
            reviewed=sum(counts.values()),
            disagreements=disagreements,
            edition=edition,
        ),
    )
    write_text(root / "LICENSE", (ROOT / "LICENSE").read_text(encoding="utf-8"))
    if decision_snapshot != review_manifest():
        raise Reject("review_stale")
    write_text(root / "review.json", serialized(decision_snapshot) + "\n")
    return ids


def comparison(suite):
    """Render only numeric fields of a locally replayed report, never example text."""
    headings = (
        "| Method | Eligible returned | Clues left | Wording lost | People consistent | "
        "Required refusals | Joint pass |\n"
        "|---|---:|---:|---:|---:|---:|---:|"
    )
    lines = [headings]
    for title, method, group in (
        ("Simple mask", "mask", "all"),
        ("Rules", "rules", "all"),
        ("Rules + Gemma", "gemma", "all"),
        ("Gemma with rules, English", "gemma", "en"),
        ("Gemma with rules, Swedish", "gemma", "sv"),
        ("Gemma with rules, Spanish", "gemma", "es"),
        ("Neon XHigh reference", "reference", "all"),
    ):
        counts = suite[method]["metrics"][group]
        cells = [title]
        for key, total in (
            ("returned_eligible", "eligible"),
            ("exposed_cases", "returned_probe_cases"),
            ("anchor_error", "returned_eligible"),
            ("consistent_aliases", "alias_cases"),
            ("correct_reject", "must_reject"),
            ("passed_probes_and_anchors", "eligible"),
        ):
            n = int(counts.get(total, 0))
            cells.append(f"{int(counts.get(key, 0))}/{n}" if n else "—")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def clean_recipe(meta):
    """Reconstruct the trusted parts of a fit without exporting free-form metadata."""
    from .train import expanded_code, recipe

    if not isinstance(meta, dict) or not isinstance(meta.get("experiment"), dict):
        raise Reject("invalid_fit")
    exp = meta["experiment"]
    expected = clean_limits(exp.get("fit_limits"))
    original = recipe()
    if exp.get("recipe") != original:
        raise Reject("recipe_mismatch")
    result = {"recipe": original, "fit_limits": expected}
    if "supplement" in exp:
        from .supplement import lineage

        source = lineage()
        if exp["supplement"] != source or type(exp.get("training_rows")) is not int:
            raise Reject("supplement_mismatch")
        if not isinstance(meta.get("base"), str):
            raise Reject("invalid_fit")
        code = expanded_code(meta["base"])
        if exp.get("expanded_code") != code:
            raise Reject("recipe_mismatch")
        result.update(supplement=source, training_rows=exp["training_rows"], expanded_code=code)
    return result


def clean_limits(limits):
    """Accept only non-identifying CPU settings used by these experiments."""
    from .resources import MIN_RESERVE_GIB, THREADS

    if not isinstance(limits, dict):
        raise Reject("fit_limits")
    expected = {
        "threads": dict.fromkeys(THREADS, "1"),
        "device": "cpu",
        "nice": limits.get("nice"),
        "monitor_swap": limits.get("monitor_swap"),
        "reserve_override_gib": limits.get("reserve_override_gib"),
    }
    reserve = expected["reserve_override_gib"]
    if (
        reserve is not None
        and (type(reserve) is not int or not MIN_RESERVE_GIB <= reserve <= 9999)
        or type(expected["nice"]) is not int
        or expected["nice"] not in (19, 20)
        or type(expected["monitor_swap"]) is not bool
        or expected["nice"] == 19
        and not expected["monitor_swap"]
        or limits != expected
    ):
        raise Reject("fit_limits")
    return expected


def clean_progress(exp):
    """Only stage or replay complete, internally consistent validation records."""
    from evaluation.validation import check_validation

    from .scale import SEEDS
    from .train import BATCH

    fixed = ("seed", "threads", "batch_size", "selected_epoch")
    if (
        not isinstance(exp, dict)
        or any(type(exp.get(k)) is not int for k in fixed)
        or exp["batch_size"] != BATCH
        or exp["threads"] not in (1, 2)
        or exp["seed"] not in SEEDS
        or "supplement" in exp
        and (exp["seed"] != SEEDS[0] or exp["threads"] != 1)
        or not isinstance(exp.get("history"), list)
        or not 1 <= len(exp["history"]) <= 12
    ):
        raise Reject("invalid_fit")
    history = []
    for epoch, item in enumerate(exp["history"], 1):
        if (
            not isinstance(item, dict)
            or type(item.get("epoch")) is not int
            or item["epoch"] != epoch
            or type(item.get("loss")) is not float
            or not math.isfinite(item["loss"])
            or item["loss"] < 0
        ):
            raise Reject("invalid_epoch")
        counts = {k: v for k, v in item.items() if k not in ("loss", "epoch")}
        try:
            check_validation(counts)
        except ValueError:
            raise Reject("invalid_epoch") from None
        history.append({"epoch": epoch, "loss": item["loss"], **counts})
    selected = max(history, key=lambda r: (r["macro_f2"], -r["overredacted"]))
    if selected["epoch"] != exp["selected_epoch"]:
        raise Reject("inconsistent model selection")
    return {k: exp[k] for k in fixed} | {"history": history}


def transfer_counts(counts):
    """A zero can be absent when every transfer case took the same branch."""
    return dict.fromkeys(
        (
            "exposed_cases",
            "anchor_error",
            "unsafe_return",
            "correct_reject",
            "overredacted",
            "abstained",
            "returned_eligible",
            "returned_probe_cases",
        ),
        0,
    ) | dict(counts)


def offline():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"


def require_digest(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise Reject("incompatible_adapter")


def vacant(path):
    if path.exists() or path.is_symlink():
        raise FileExistsError("choose a new draft directory")


def model(root, adapter, ids, *, expected_sha256, code=None):
    require_digest(expected_sha256)
    require_revision(code)
    offline()
    from anonymini.model import checksum, load_with_manifest
    from evaluation.hardware import python_version
    from evaluation.report import replay

    python_version()
    instance, meta = load_with_manifest(adapter, expected_sha256=expected_sha256)
    exp = meta.get("experiment")
    clean_exp = clean_progress(exp)
    if (
        exp.get("review_sha256") != checksum(TRAIN_REVIEW)
        or exp.get("validation_review_sha256") != checksum(VALIDATION_REVIEW)
        or any(exp.get(f"{name}_sha256") != value for name, value in ids.items())
    ):
        raise Reject("dataset_mismatch")
    # Re-encode the known parameters to avoid copying arbitrary adjacent files,
    # extra safetensors metadata or text fields supplied in an experiment log.
    clean_exp.update(
        review_sha256=checksum(TRAIN_REVIEW),
        validation_review_sha256=checksum(VALIDATION_REVIEW),
        train_sha256=ids["train"],
        validation_sha256=ids["validation"],
    )
    clean_exp.update(clean_recipe(meta))
    instance.save(root, clean_exp)
    # Keep one base resident. Verify and evaluate the actual staged bytes.
    del instance
    gc.collect()
    instance, final = load_with_manifest(root, expected_sha256=expected_sha256)
    if final.get("experiment") != clean_exp:
        raise Reject("checkpoint_changed")
    report = replay(instance, final)
    if report["adapter_sha256"] != expected_sha256:
        raise Reject("checkpoint_changed")
    write_text(root / "evaluation.json", serialized({**report, "code_revision": code}) + "\n")
    write_text(
        root / "README.md",
        card(
            "model",
            code=code,
            epochs=len(clean_exp["history"]),
            selected=clean_exp["selected_epoch"],
            parameters=sum(p.numel() for p in instance.adapter().values()),
            threads=clean_exp["threads"],
            artifact=report["adapter_sha256"],
            implementation=report["implementation"]["sha256"],
            training_count=report["inputs"]["train"],
            validation_count=report["inputs"]["validation"],
            comparison=comparison(report["transfer"]),
            utility_exact=report["utility"]["gemma"]["metrics"]["all"]["exact"],
            reference_exact=report["utility"]["gemma"]["metrics"]["all"]["reference_labels_exact"],
            dialogue_exact=report["coreference"]["gemma"]["metrics"]["all"]["exact"],
            dialogue_labels=report["coreference"]["gemma"]["metrics"]["all"]["labels_exact"],
            **transfer_counts(report["transfer"]["gemma"]["metrics"]["all"]),
        ),
    )
    write_text(
        root / "Notice",
        "Gemma is provided under and subject to the Gemma Terms of Use found at gemma.ai/resources/terms\n",
    )


def checksums(path):
    files = sorted(p for p in path.rglob("*") if p.is_file())
    write_text(
        path / "SHA256SUMS",
        "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(path)}\n" for p in files
        ),
    )


@contextmanager
def staging(output, *, with_model, size="270m"):
    """Reserve the experiment slot before importing model dependencies."""
    vacant(output)
    if with_model:
        from evaluation.diagnostics import budget

        from .resources import single_job

    with single_job() if with_model else nullcontext():
        if with_model:
            volume = next(p for p in output.parents if p.is_dir())
            budget(volume, size)
            offline()
            from evaluation.report import pin_replay

            pin_replay()
            budget(volume, size)
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as tmp:
            root = Path(tmp) / "draft"
            yield root
            if with_model:
                budget(volume, size)
            vacant(output)
            root.rename(output)


def source_version():
    """Use the same card as the paired Apache drafts in a clean checkout."""
    if (ROOT / ".git").exists():
        from .release import revision

        try:
            return revision()
        except (OSError, subprocess.SubprocessError, Reject):
            pass
    return None


def stage(output, adapter=None, *, supplement=False, expected_sha256=None, card_revision=None):
    from evaluation.hardware import python_version

    python_version()
    output = Path(output)
    if adapter is not None:
        require_digest(expected_sha256)
        adapter = Path(adapter)
        vacant(output)
        if output.resolve().is_relative_to(adapter.resolve()):
            raise Reject("overlapping_paths")
    elif expected_sha256 is not None:
        raise Reject("unexpected_digest")
    if card_revision is not None:
        require_revision(card_revision)
        if adapter is not None:
            raise Reject("source_changed")
    checkout = source_version()
    if adapter is not None:
        require_revision(checkout)
    # A source archive can reproduce the card of a known clean revision.
    # Never override a different or dirty checkout, or stamp a model this way.
    if card_revision is not None and (ROOT / ".git").exists() and checkout != card_revision:
        raise Reject("source_changed")
    with staging(output, with_model=adapter is not None) as root:
        ids = dataset(root / "dataset", supplement=supplement, code=checkout or card_revision)
        checksums(root / "dataset")
        if adapter is not None:
            model(root / "model", adapter, ids, expected_sha256=expected_sha256, code=checkout)
            bind_dataset(root, ids)
            checksums(root / "model")
        if source_version() != checkout:
            raise Reject("source_changed")
    return ids


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument(
        "--expected-sha256", action=_Once, help="independent trusted digest for --adapter"
    )
    parser.add_argument("--output", action=_Once, type=Path, required=True)
    parser.add_argument("--adapter", action=_Once, type=Path)
    parser.add_argument(
        "--supplement", action="store_true", help="include the reviewed extra train split"
    )
    args = parser.parse_args()
    if (args.adapter is None) != (args.expected_sha256 is None):
        parser.error("--adapter and --expected-sha256 must be used together")
    stage(
        args.output, args.adapter, supplement=args.supplement, expected_sha256=args.expected_sha256
    )


if __name__ == "__main__":
    main()
