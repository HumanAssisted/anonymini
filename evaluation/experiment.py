"""Evaluate one fixed CPU detector at a time. Restartable, aggregate-only local records."""

import argparse
import gzip
import itertools
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from anonymini.model import checksum
from research.corpus import digest, serialized
from research.review import TRAIN_REVIEW, VALIDATION_REVIEW, reviewed
from research.scale import SEEDS, SIZES, budget, load_experiment
from research.train import BATCH, EPOCHS, prepare, validate

from .field import measure
from .report import code_provenance
from .sources import documents, fingerprint

BLOCK = 256
ROOT = Path(__file__).resolve().parents[1]


def provenance():
    files = code_provenance()["files"]
    files.update(
        (name, checksum(ROOT / name))
        for name in (
            "research/scale.py",
            "evaluation/field.py",
            "evaluation/experiment.py",
            "evaluation/sources.py",
            "evaluation/sources.json",
        )
    )
    return {"sha256": digest(files), "files": files}


def detector(size, adapter, expected):
    if size == "rules":
        if adapter or expected:
            raise ValueError("rules take no adapter")
        return None, {"size": size}
    if adapter is None or not expected:
        raise ValueError("provide the adapter and its trusted digest")
    model, manifest = load_experiment(size, adapter, expected)
    exp = manifest["experiment"]
    _, train_id = prepare("train", TRAIN_REVIEW, True)
    validation, val_id = prepare("validation")
    inputs = {
        "train_sha256": train_id,
        "validation_sha256": val_id,
        "review_sha256": checksum(TRAIN_REVIEW),
        "validation_review_sha256": checksum(VALIDATION_REVIEW),
        "threads": 1,
        "batch_size": BATCH,
    }
    if any(exp.get(k) != v for k, v in inputs.items()) or exp["seed"] not in SEEDS:
        raise ValueError("mismatched experiment")
    history = exp["history"]
    if [h["epoch"] for h in history] != list(range(1, EPOCHS + 1)):
        raise ValueError("incomplete fit")
    selected = max(history, key=lambda x: (x["macro_f2"], -x["overredacted"]))
    validation = validate(model, validation)
    if exp["selected_epoch"] != selected["epoch"] or any(
        selected[k] != v for k, v in validation.items()
    ):
        raise ValueError("model selection replay failed")
    return model, {
        **inputs,
        "size": size,
        "base": model.base,
        "revision": model.revision,
        "parameters": sum(p.numel() for p in model.adapter().values()),
        "adapter_sha256": expected,
        "seed": int(exp["seed"]),
        "epoch": int(exp["selected_epoch"]),
        "runtime": manifest["runtime"],
        "validation": validation,
    }


def save(path, value):
    raw = serialized(value).encode()
    if path.suffix == ".gz":
        raw = gzip.compress(raw, compresslevel=3, mtime=0)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(raw)
    os.replace(tmp.name, path)


def read(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as f:
            return json.load(f)
    return json.loads(path.read_bytes())


def blocks(iterator):
    while part := list(itertools.islice(iterator, BLOCK)):
        yield part


def text_key(text):
    return fingerprint(" ".join(text.casefold().split()))


def authored_keys():
    return {
        text_key(row["text"])
        for split, ledger in (("train", TRAIN_REVIEW), ("validation", VALIDATION_REVIEW))
        for row in reviewed(split, ledger, require_all=True)
    }


def run(data, output, size, adapter, expected, resume=False):
    import pyarrow
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    output.mkdir(mode=0o700, parents=True, exist_ok=resume)
    budget(output, size)
    budget(data, size)
    model, meta = detector(size, adapter, expected)
    header = {
        "model": meta,
        "implementation": provenance(),
        "python": list(sys.version_info[:3]),
        "pyarrow": pyarrow.__version__,
    }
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
    authored = authored_keys()
    start = time.monotonic()
    for index, part in enumerate(blocks(documents(data, audit))):
        path = output / f"{index:04d}.json.gz"
        identity = []
        for doc in part:
            if text_key(doc.text) in authored:
                raise ValueError("external document matches authored split")
            group = groups.setdefault((doc.source, doc.group), len(groups))
            identity.append([doc.source, doc.language, group, fingerprint(doc.text)])
        ordered = digest(identity)
        signature = digest([header, ordered])
        if path.exists():
            block = read(path)
            if (
                not resume
                or block["signature"] != signature
                or block["order"] != ordered
                or len(block["rows"]) != len(part)
            ):
                raise ValueError("incompatible block")
            result = block["rows"]
        else:
            result = []
            for i, doc in enumerate(part):
                if i % 32 == 0:
                    budget(output, size)
                counts, kinds, reason, micros = measure(doc, model)
                result.append([*identity[i][:3], counts, kinds, reason, micros])
            save(
                path,
                {
                    "signature": signature,
                    "order": ordered,
                    "rows": result,
                    "budget": budget(output, size),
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
    parser.add_argument("--size", choices=["rules", *SIZES], required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.data, args.output, args.size, args.adapter, args.expected_sha256, args.resume)
