"""Evaluate one fixed CPU detector at a time. Restartable, aggregate-only local records."""

import argparse
import gzip
import itertools
import json
import math
import os
import time
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from anonymini.model import RANK, checksum
from anonymini.schema import MAX_CHARS, Reject, clean, strict_json
from research.corpus import digest, serialized
from research.pack import clean_progress, clean_recipe
from research.resources import runtime_limits, single_job
from research.review import TRAIN_REVIEW, VALIDATION_REVIEW, reviewed
from research.scale import SEEDS, SIZES, budget, load_experiment
from research.train import BATCH, EPOCHS, prepare, recipe, validate

from .field import BREAK, measure, paragraphs
from .hardware import hardware, python_version
from .report import experiment_provenance as provenance
from .sources import documents, fingerprint

BLOCK = 256


def run_budget(volume, size, supplement=False):
    if not supplement and size == "e2b":
        raise ValueError("Gemma 4 requires the supplemental experiment")
    return budget(volume, size)


def detector(size, adapter, expected, *, check=None, supplement=False):
    if size == "rules":
        if adapter or expected:
            raise ValueError("rules take no adapter")
        return None, {"size": size}
    if adapter is None or not expected:
        raise ValueError("provide the adapter and its trusted digest")
    if size in {"mbert", "qwen2b"}:
        if not supplement:
            raise ValueError("challengers require the supplemental experiment")
        from research import mbert, qwen

        module = mbert if size == "mbert" else qwen
        model, manifest = module.load(adapter, expected)
    else:
        if supplement:
            from research.expanded import load_experiment as load
        else:
            if size not in SIZES:
                raise ValueError("Gemma 4 requires the supplemental experiment")
            load = load_experiment
        model, manifest = load(size, adapter, expected)
    try:
        return verified_detector(size, expected, check, supplement, model, manifest)
    except BaseException:
        if size in {"e2b", "qwen2b"}:
            model.close()
        raise


def verified_detector(size, expected, check, supplement, model, manifest):
    if any(p.device.type != "cpu" for p in model.parameters()):
        raise SystemExit("Only CPU evaluation is supported.")
    if check is not None:
        check()
    try:
        fit = clean_recipe(manifest)
        exp = manifest["experiment"]
        clean_progress(exp)
    except Reject as exc:
        raise ValueError("invalid training recipe") from exc
    if not fit or ("supplement" in fit) != supplement:
        raise ValueError("mismatched training edition")
    training, train_id = prepare("train", TRAIN_REVIEW, True, supplement=supplement)
    validation, val_id = prepare("validation")
    inputs = {
        "train_sha256": train_id,
        "validation_sha256": val_id,
        "review_sha256": checksum(TRAIN_REVIEW),
        "validation_review_sha256": checksum(VALIDATION_REVIEW),
        "threads": 1,
        "recipe": recipe(),
        # Training may be on another OS. Validate its CPU settings using
        # clean_recipe, then compare evaluation conditions across runs.
        "fit_limits": fit["fit_limits"],
        "batch_size": BATCH,
    }
    allowed = SEEDS
    if supplement:
        inputs.update(
            supplement=fit["supplement"],
            expanded_code=fit["expanded_code"],
            training_rows=len(training),
        )
        allowed = SEEDS[:1]
    if any(exp.get(k) != v for k, v in inputs.items()) or exp["seed"] not in allowed:
        raise ValueError("mismatched experiment")
    history = exp["history"]
    if [h["epoch"] for h in history] != list(range(1, EPOCHS + 1)):
        raise ValueError("incomplete fit")
    selected = max(history, key=lambda x: (x["macro_f2"], -x["overredacted"]))
    validation = validate(model, validation, check=check)
    if exp["selected_epoch"] != selected["epoch"] or any(
        selected[k] != v for k, v in validation.items()
    ):
        raise ValueError("model selection replay failed")
    return model, {
        **inputs,
        **({"challenger_code": exp["challenger_code"]} if size in {"mbert", "qwen2b"} else {}),
        "size": size,
        "base": model.base,
        "tap": model.tap,
        "lora_targets": model.targets,
        "rank": RANK,
        "limits": runtime_limits(),
        "revision": model.revision,
        "parameters": sum(p.numel() for p in model.adapter().values()),
        "adapter_sha256": expected,
        "seed": int(exp["seed"]),
        "epoch": int(exp["selected_epoch"]),
        "runtime": manifest["runtime"],
        "validation": validation,
    }


def save(path, value):
    raw = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    if path.suffix == ".gz":
        raw = gzip.compress(raw, compresslevel=3, mtime=0)
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            tmp.write(raw)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("invalid results path")
    try:
        with gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb") as f:
            data = f.read(8 * 2**20 + 1)
        if len(data) > 8 * 2**20:
            raise ValueError("results block exceeds limit")
        return strict_json(data)
    except Reject as exc:
        raise ValueError("invalid results file") from exc


def blocks(iterator):
    while part := list(itertools.islice(iterator, BLOCK)):
        yield part


def text_key(text):
    return fingerprint(" ".join(clean(text).split()))


def authored_keys():
    from research.supplement import reviewed_rows

    return {text_key(row["text"]) for row in reviewed_rows()} | {
        text_key(row["text"])
        for split, ledger in (("train", TRAIN_REVIEW), ("validation", VALIDATION_REVIEW))
        for row in reviewed(split, ledger, require_all=True)
    }


def dialogue_keys():
    from research.dialogues import reviewed as dialogue_rows
    from research.dialogues import view

    return {
        text_key(t.text)
        for rows in dialogue_rows().values()
        for row in rows
        for t in view(row).turns
    }


def check_overlap(text, authored):
    if text_key(text) in authored or any(
        text_key(text[a:b]) in authored for a, b in paragraphs(text)
    ):
        raise ValueError("external document or paragraph matches authored split")
    # Inference packs short sentences. Check the original boundaries too,
    # including multi-sentence examples surrounded by unrelated text.
    boundaries = [0, *(b.end() for b in BREAK.finditer(text)), len(text)]
    for i, start in enumerate(boundaries[:-1]):
        for j in range(i + 1, min(i + 9, len(boundaries))):
            end = boundaries[j]
            if end - start > MAX_CHARS + 2 and j > i + 1:
                break
            if text_key(text[start:end]) in authored:
                raise ValueError("external sentence range matches authored split")


def block_signature(header, order, rows, usage):
    """Detect accidental corruption of metrics, resource samples or order."""
    return digest([header, order, rows, usage])


def verify_block(block, header, *, order=None, length=None):
    if not isinstance(block, dict) or set(block) != {"signature", "order", "rows", "budget"}:
        raise ValueError("invalid numeric block")
    sample = block["budget"]
    if (
        not isinstance(sample, dict)
        or set(sample) != {"peak_mib", "free_gib"}
        or type(sample["peak_mib"]) is not int
        or sample["peak_mib"] <= 0
        or type(sample["free_gib"]) not in (float, int)
        or not math.isfinite(sample["free_gib"])
        or sample["free_gib"] <= 0
        or not isinstance(block["rows"], list)
        or not 0 < len(block["rows"]) <= BLOCK
        or length is not None
        and len(block["rows"]) != length
        or order is not None
        and block["order"] != order
        or block["signature"] != block_signature(header, block["order"], block["rows"], sample)
    ):
        raise ValueError("invalid or corrupted numeric block")
    return block["rows"]


def run(data, output, size, adapter, expected, resume=False, *, supplement=False):
    version = python_version()
    cpu = hardware()
    import pyarrow
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if output.is_symlink():
        raise ValueError("unsafe results directory")
    output.mkdir(mode=0o700, parents=True, exist_ok=resume)

    def budget(volume, name):
        return run_budget(volume, name, supplement)

    budget(output, size)
    budget(data, size)
    initial = provenance()
    model, meta = detector(
        size, adapter, expected, check=lambda: budget(output, size), supplement=supplement
    )
    budget(output, size)
    header = {
        "model": meta,
        "implementation": initial,
        "python": version,
        "pyarrow": pyarrow.__version__,
        "hardware": cpu,
        "limits": runtime_limits(),
    }
    from .compare import check_header

    check_header(header)
    head = output / "run.json"
    if head.exists() and read(head) != header:
        raise ValueError("incompatible run directory")
    if (output / "complete.json").exists():
        raise ValueError("already complete")
    save(head, header)
    groups = {}
    files = {}
    audit = {}
    totals = Counter()
    authored = authored_keys() | dialogue_keys()
    start = time.monotonic()
    for index, part in enumerate(blocks(documents(data, audit))):
        path = output / f"{index:04d}.json.gz"
        identity = []
        for doc in part:
            check_overlap(doc.text, authored)
            group = groups.setdefault((doc.source, doc.group), len(groups))
            identity.append([doc.source, doc.language, group, fingerprint(doc.text)])
        ordered = digest(identity)
        if path.exists():
            block = read(path)
            if not resume:
                raise ValueError("incompatible block")
            result = verify_block(block, header, order=ordered, length=len(part))
            budget(output, size)
        else:
            result = []
            for i, doc in enumerate(part):
                if i % 32 == 0:
                    budget(output, size)
                counts, kinds, reason, micros = measure(doc, model)
                result.append([*identity[i][:3], counts, kinds, reason, micros])
            usage = budget(output, size)
            save(
                path,
                {
                    "signature": block_signature(header, ordered, result, usage),
                    "order": ordered,
                    "rows": result,
                    "budget": usage,
                },
            )
        files[path.name] = checksum(path)
        for item in result:
            totals.update(item[3])
        if index % 4 == 0:
            print(
                serialized(
                    {
                        "size": size,
                        "documents": totals["documents"],
                        "returned": totals["returned"],
                        "full": totals["full"],
                        "elapsed_s": round(time.monotonic() - start),
                        **budget(output, size),
                    }
                ),
                flush=True,
            )
    if header["implementation"] != provenance():
        raise ValueError("implementation changed during evaluation")
    checks = {
        "run_sha256": checksum(head),
        "files": files,
        "audit": audit,
        "authored_texts_checked": len(authored),
        "groups": len(groups),
        "totals": totals,
    }
    save(output / "complete.json", checks)
    print(serialized({"total": totals, "groups": len(groups), **budget(output, size)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", choices=["rules", *SIZES, "e2b"], required=True)
    parser.add_argument("--supplement", action="store_true")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    with single_job():
        run(
            args.data,
            args.output,
            args.size,
            args.adapter,
            args.expected_sha256,
            args.resume,
            supplement=args.supplement,
        )
