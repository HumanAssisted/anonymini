"""Stage two local Hugging Face drafts from closed, synthetic-only sources."""

import argparse
import gc
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from anonymini.schema import Reject

from .corpus import EDITION, SPLITS, digest, serialized
from .dialogues import reviewed as reviewed_dialogues
from .review import TRAIN_REVIEW, VALIDATION_REVIEW, decisions, reviewed, ticket

ROOT = Path(__file__).resolve().parent.parent


def card(name, **fields):
    result = (ROOT / "cards" / f"{name}.md").read_text(encoding="utf-8")
    for key, value in fields.items():
        result = result.replace("{{" + key + "}}", str(value))
    if "{{" in result:
        raise ValueError("unfilled template")
    return result


def write_text(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as file:
        file.write(value)


def dataset(root):
    (root / "data").mkdir(parents=True)
    ledgers = {"train": TRAIN_REVIEW, "validation": VALIDATION_REVIEW}
    disagreements = 0
    ids = {}
    counts = {}
    for split in SPLITS:
        ledger = ledgers[split]
        rows = reviewed(split, ledger, require_all=True)
        reviewed_by = decisions(ledger)
        ids[split] = digest(rows)
        counts[split] = len(rows)
        with (root / "data" / f"{split}.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                item = ticket(row)
                disagreements += int(item["disagreement"])
                export = {
                    **row,
                    "target": item["target"],
                    "replacements": item["replacements"],
                    "seed_spans": item["seed"],
                    "source": EDITION,
                    "review": reviewed_by[row["id"]]["reviewer"],
                }
                stream.write(serialized(export) + "\n")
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
            **counts,
            reviewed=sum(counts.values()),
            disagreements=disagreements,
            edition=EDITION,
        ),
    )
    write_text(root / "LICENSE", (ROOT / "LICENSE").read_text(encoding="utf-8"))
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


def model(root, adapter, ids):
    from anonymini.model import checksum, load_with_manifest
    from evaluation.report import replay

    instance, meta = load_with_manifest(adapter)
    exp = meta["experiment"]
    if (
        exp.get("review_sha256") != checksum(TRAIN_REVIEW)
        or exp.get("validation_review_sha256") != checksum(VALIDATION_REVIEW)
        or any(exp[f"{name}_sha256"] != value for name, value in ids.items())
    ):
        raise Reject("dataset_mismatch")
    # Re-encode the known parameters to avoid copying arbitrary adjacent files,
    # extra safetensors metadata or text fields supplied in an experiment log.
    history = []
    for row in exp["history"]:

        def numeric(record):
            return {
                k: int(record[k])
                for k in ("tp", "fp", "fn", "exact", "paragraphs", "unchanged", "overredacted")
            } | {"f2": float(record["f2"])}

        history.append(
            numeric(row)
            | {
                "epoch": int(row["epoch"]),
                "loss": float(row["loss"]),
                "macro_f2": float(row["macro_f2"]),
                "languages": {lang: numeric(row["languages"][lang]) for lang in ("en", "sv", "es")},
            }
        )
    clean_exp = {key: int(exp[key]) for key in ("seed", "threads", "batch_size", "selected_epoch")}
    clean_exp.update(
        history=history,
        review_sha256=checksum(TRAIN_REVIEW),
        validation_review_sha256=checksum(VALIDATION_REVIEW),
        train_sha256=ids["train"],
        validation_sha256=ids["validation"],
    )
    instance.save(root, clean_exp)
    # Keep one base resident. Verify and evaluate the actual staged bytes.
    del instance
    gc.collect()
    instance, final = load_with_manifest(root, expected_sha256=meta["sha256"])
    report = replay(instance, final)
    if report["adapter_sha256"] != meta["sha256"]:
        raise Reject("checkpoint_changed")
    write_text(root / "evaluation.json", serialized(report) + "\n")
    write_text(
        root / "README.md",
        card(
            "model",
            epochs=len(history),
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
            **{
                "exposed_cases": 0,
                "anchor_error": 0,
                "unsafe_return": 0,
                "correct_reject": 0,
                "overredacted": 0,
                **report["transfer"]["gemma"]["metrics"]["all"],
            },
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


def stage(output, adapter=None):
    if output.exists() or output.is_symlink():
        raise FileExistsError("choose a new draft directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "draft"
        ids = dataset(root / "dataset")
        checksums(root / "dataset")
        if adapter is not None:
            model(root / "model", adapter, ids)
            checksums(root / "model")
        root.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    stage(args.output, args.adapter)
