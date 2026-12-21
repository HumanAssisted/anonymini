"""Small, bounded CPU fit. Only the authored synthetic split can enter training."""

import argparse
import json
import random
import resource
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch import nn

from anonymini.model import (
    LABELS,
    PADDING_SIDE,
    Tagger,
    checksum,
    decode_labels,
    encode_labels,
    runtime,
)
from anonymini.schema import clean

from . import recovery
from .corpus import SEED, annotations, digest
from .resources import MemoryPressure, check_pressure, disk_reserve, runtime_limits, single_job
from .review import TRAIN_REVIEW, VALIDATION_REVIEW, reviewed

BATCH = 8
EPOCHS = 4
MIN_DISK_GIB = 12
MAX_RSS_MIB = 4096


ADAPTER_LR = 0.0003
HEAD_LR = 0.002
ORDINARY_WEIGHT = 0.45
MAX_GRAD_NORM = 1.0


def recipe():
    """Bind both comparisons to the actual training implementation."""
    root = Path(__file__).resolve().parents[1]
    return {
        "code": {
            name: checksum(root / name)
            for name in (
                "anonymini/model.py",
                "anonymini/schema.py",
                "anonymini/characters.py",
                "research/train.py",
                "research/scale.py",
                "research/resources.py",
                "research/recovery.py",
            )
        },
        "optimizer": "AdamW",
        "schedule": "CosineAnnealingLR",
        "adapter_lr": ADAPTER_LR,
        "head_lr": HEAD_LR,
        "ordinary_weight": ORDINARY_WEIGHT,
        "max_grad_norm": MAX_GRAD_NORM,
        "padding_side": PADDING_SIDE,
    }


def expanded_code(base):
    """Bind only the extra runner files used for this backbone."""
    files = ["expanded.py"]
    if base == "google/gemma-4-E2B-it":
        files.append("gemma4.py")
    return {name: checksum(Path(__file__).with_name(name)) for name in files}


def budget(volume=Path(".")):
    free = shutil.disk_usage(volume).free / 2**30
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak /= 2**20 if sys.platform == "darwin" else 1024
    if free < disk_reserve(MIN_DISK_GIB) or peak > MAX_RSS_MIB:
        raise SystemExit("Resource budget reached. No adapter written.")
    check_pressure()
    return {"free_gib": round(free, 1), "peak_mib": round(peak)}


def prepare(split, decisions=None, require_all=False, *, supplement=False):
    if split == "validation":
        decisions, require_all = VALIDATION_REVIEW, True
    rows = reviewed(split, decisions, require_all=require_all)
    if supplement:
        if split != "train" or not require_all or decisions != TRAIN_REVIEW:
            raise ValueError("only supplement a fully reviewed training split")
        from .supplement import reviewed_rows

        rows.extend(reviewed_rows())
        if len({clean(r["text"]) for r in rows}) != len(rows):
            raise ValueError("repeated training text")
    revision = digest(rows)
    for row in rows:
        spans = annotations(row)
        labels = encode_labels(row["text"], spans)
        if decode_labels(row["text"], labels) != spans:
            raise ValueError("span alignment")
        row["labels"] = labels
    return rows, revision


def batches(rows, shuffle=False):
    ordered = sorted(rows, key=lambda r: len(r["text"]) + (random.random() * 30 if shuffle else 0))
    result = [ordered[i : i + BATCH] for i in range(0, len(rows), BATCH)]
    if shuffle:
        random.shuffle(result)
    return result


@torch.inference_mode()
def validate(model, rows, *, check=None):
    model.eval()
    groups = defaultdict(Counter)
    for i, batch in enumerate(batches(rows)):
        if check is not None and i % 8 == 0:
            check()
        pred = model([r["text"] for r in batch]).argmax(-1).tolist()
        for row, tags in zip(batch, pred, strict=True):
            spans = set(decode_labels(row["text"], tags[: len(row["labels"])]))
            gold = set(annotations(row))
            for group in ("all", row["language"]):
                groups[group].update(
                    tp=len(spans & gold),
                    fp=len(spans - gold),
                    fn=len(gold - spans),
                    exact=int(spans == gold),
                    unchanged=int(not gold),
                    overredacted=int(bool(spans) and not gold),
                    paragraphs=1,
                )
    for counts in groups.values():
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        counts["f2"] = round(5 * tp / max(5 * tp + 4 * fn + fp, 1), 5)
    overall = groups.pop("all")
    # Count each language equally. Break ties in favor of less collateral editing.
    overall["macro_f2"] = round(sum(c["f2"] for c in groups.values()) / len(groups), 5)
    return {**overall, "languages": dict(groups)}


def train(output: Path, epochs: int = EPOCHS, decisions=None, require_all=False, threads=1):
    _fit(output, epochs, decisions, require_all, threads, Tagger, SEED, budget)


def _fit(
    output,
    epochs,
    decisions,
    require_all,
    threads,
    tagger,
    seed,
    budget,
    *,
    on_pressure=None,
    resume_from=None,
    resume_sha256=None,
    supplement=False,
):
    """Run the same optimizer, data checks and selection for each fixed backbone."""
    if output.exists() or output.is_symlink() or not 1 <= epochs <= 12:
        raise SystemExit("Choose a new directory and 1 to 12 epochs.")
    if type(threads) is not int or threads not in (1, 2):
        raise SystemExit("Choose one or two CPU threads.")
    volume = next(p for p in output.parents if p.exists())
    torch.set_num_threads(threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    random.seed(seed)
    torch.manual_seed(seed)
    print(
        json.dumps({"device": "cpu", "threads": torch.get_num_threads(), **budget(volume)}),
        flush=True,
    )
    if decisions is None:
        decisions, require_all = TRAIN_REVIEW, True
    initial_recipe = recipe()
    fit_limits = runtime_limits()
    review_sha = checksum(decisions)
    val_review_sha = checksum(VALIDATION_REVIEW)
    if supplement:
        from .supplement import lineage

        extension = lineage()
        extra_code = expanded_code(tagger.base)
    train_rows, train_id = prepare("train", decisions, require_all, supplement=supplement)
    val_rows, val_id = prepare("validation")

    def entities(rows):
        return {clean(s.source(row["text"])) for row in rows for s in annotations(row)}

    if not entities(train_rows).isdisjoint(entities(val_rows)) or any(
        {clean(row[key]) for row in train_rows} & {clean(row[key]) for row in val_rows}
        for key in ("family", "text")
    ):
        raise ValueError("split overlap")
    fit = {
        "seed": seed,
        "recipe": initial_recipe,
        "fit_limits": fit_limits,
        "threads": threads,
        "validation_review_sha256": val_review_sha,
        "batch_size": BATCH,
        "train_sha256": train_id,
        "validation_sha256": val_id,
        "review_sha256": review_sha,
    }
    if supplement:
        fit["supplement"] = extension
        fit["expanded_code"] = extra_code
        fit["training_rows"] = len(train_rows)
    binding = digest([fit, tagger.base, tagger.revision, epochs, runtime()])
    if (resume_from is None) != (resume_sha256 is None):
        raise ValueError("supply both a fit checkpoint and its independent SHA-256")
    if on_pressure and (
        on_pressure.exists() or on_pressure.is_symlink() or not on_pressure.parent.is_dir()
    ):
        raise ValueError("supply a fresh recovery file inside an existing directory")
    if on_pressure:
        budget(on_pressure.parent)
        if on_pressure.parent.stat().st_dev != volume.stat().st_dev:
            raise ValueError("recovery file must be on the training volume")
    snapshot = recovery.read(resume_from, resume_sha256, binding) if resume_from else None
    budget(volume)
    model = tagger()
    if any(p.device.type != "cpu" for p in model.parameters()):
        raise SystemExit("Only CPU training is supported.")
    budget(volume)
    params = model.adapter()
    adapter = [v for k, v in params.items() if k.startswith("encoder.")]
    head = [v for k, v in params.items() if not k.startswith("encoder.")]
    opt = torch.optim.AdamW(
        [{"params": adapter, "lr": ADAPTER_LR}, {"params": head, "lr": HEAD_LR}]
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    weights = torch.ones(len(LABELS))
    # More weight on ordinary text keeps proposals and conditions readable.
    weights[0] = ORDINARY_WEIGHT
    criterion = nn.CrossEntropyLoss(weight=weights)
    progress = (
        recovery.restore(snapshot, params, opt, schedule) if snapshot else recovery.Progress()
    )

    def check():
        try:
            return budget(volume)
        except MemoryPressure:
            # This is an actual stop. Drop the model and exit after saving
            # only the small trainable state, and only if work has begun.
            if on_pressure and (progress.history or progress.next_batch):
                pin = recovery.write(on_pressure, binding, progress, params, opt, schedule)
                print(
                    json.dumps(
                        {
                            "resume_sha256": pin,
                            "epochs": len(progress.history),
                            "next_batch": progress.next_batch,
                        }
                    ),
                    flush=True,
                )
            raise

    started = time.monotonic()
    for epoch in range(len(progress.history) + 1, epochs + 1):
        model.train()
        random.setstate(progress.shuffle)
        chunks = batches(train_rows, shuffle=True)
        if not 0 <= progress.next_batch <= len(chunks):
            raise ValueError("invalid checkpoint position")
        start = progress.next_batch
        if schedule.last_epoch != epoch - 1 + int(start == len(chunks)):
            raise ValueError("checkpoint schedule and progress disagree")
        for i in range(start, len(chunks)):
            if i % 8 == 0:
                check()
            batch = chunks[i]
            opt.zero_grad(set_to_none=True)
            logits = model([r["text"] for r in batch])
            target = nn.utils.rnn.pad_sequence(
                [torch.tensor(r["labels"]) for r in batch], batch_first=True, padding_value=-100
            )
            loss = criterion(logits.transpose(1, 2), target)
            loss.backward()
            nn.utils.clip_grad_norm_(params.values(), MAX_GRAD_NORM, error_if_nonfinite=True)
            opt.step()
            progress.loss_sum += loss.item()
            progress.next_batch = i + 1
        # A checkpoint at len(chunks) is in validation. Advance exactly
        # once, before the first pressure check that can save that state.
        if start < len(chunks):
            schedule.step()
        result = validate(model, val_rows, check=check)
        progress.finish(
            dict(epoch=epoch, loss=round(progress.loss_sum / len(chunks), 5), **result), params
        )
        print(
            json.dumps(
                {
                    **{k: v for k, v in progress.history[-1].items() if k != "languages"},
                    "elapsed_s": round(time.monotonic() - started),
                    **check(),
                }
            ),
            flush=True,
        )
    best, history, best_epoch = progress.best, progress.history, progress.best_epoch
    if not all(p.abs().max() > 0 for k, p in best.items() if "lora_B" in k):
        raise ValueError("LoRA update missing")
    with torch.no_grad():
        for k, p in params.items():
            p.copy_(best[k])
    replay = validate(model, val_rows, check=check)
    if any(history[best_epoch - 1].get(k) != v for k, v in replay.items()):
        raise ValueError("validation replay failed")
    if recipe() != initial_recipe or runtime_limits() != fit_limits:
        raise ValueError("training conditions changed during fit")
    check()
    if checksum(VALIDATION_REVIEW) != val_review_sha or checksum(decisions) != review_sha:
        raise ValueError("review changed during fit")
    if supplement and (extension != lineage() or extra_code != expanded_code(tagger.base)):
        raise ValueError("supplement changed during fit")
    model.save(output, {**fit, "selected_epoch": best_epoch, "history": history})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--decisions", type=Path)
    parser.add_argument("--require-all", action="store_true")
    parser.add_argument("--threads", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    with single_job():
        train(args.output, args.epochs, args.decisions, args.require_all, args.threads)
