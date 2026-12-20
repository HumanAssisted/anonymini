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

from anonymini.model import LABELS, Tagger, checksum, decode_labels, encode_labels
from anonymini.schema import clean

from .corpus import SEED, annotations, digest
from .review import TRAIN_REVIEW, VALIDATION_REVIEW, reviewed

BATCH = 8
EPOCHS = 4
MIN_DISK_GIB = 12
MAX_RSS_MIB = 4096


def budget(volume=Path(".")):
    free = shutil.disk_usage(volume).free / 2**30
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak /= 2**20 if sys.platform == "darwin" else 1024
    if free < MIN_DISK_GIB or peak > MAX_RSS_MIB:
        raise SystemExit("Resource budget reached. No adapter written.")
    return {"free_gib": round(free, 1), "peak_mib": round(peak)}


def prepare(split, decisions=None, require_all=False):
    if split == "validation":
        decisions, require_all = VALIDATION_REVIEW, True
    rows = reviewed(split, decisions, require_all=require_all)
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
def validate(model, rows):
    model.eval()
    groups = defaultdict(Counter)
    for batch in batches(rows):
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


def _fit(output, epochs, decisions, require_all, threads, tagger, seed, budget):
    """Run the same optimizer, data checks and selection for each fixed backbone."""
    if output.exists() or not 1 <= epochs <= 12:
        raise SystemExit("Choose a new directory and 1 to 12 epochs.")
    if type(threads) is not int or threads not in (1, 2):
        raise SystemExit("Choose one or two CPU threads.")
    volume = next(p for p in output.parents if p.exists())
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    random.seed(seed)
    torch.manual_seed(seed)
    print(
        json.dumps({"device": "cpu", "threads": torch.get_num_threads(), **budget(volume)}),
        flush=True,
    )
    if decisions is None:
        decisions, require_all = TRAIN_REVIEW, True
    review_sha = checksum(decisions)
    val_review_sha = checksum(VALIDATION_REVIEW)
    train_rows, train_id = prepare("train", decisions, require_all)
    val_rows, val_id = prepare("validation")

    def entities(rows):
        return {clean(s.source(row["text"])) for row in rows for s in annotations(row)}

    if not entities(train_rows).isdisjoint(entities(val_rows)) or any(
        {clean(row[key]) for row in train_rows} & {clean(row[key]) for row in val_rows}
        for key in ("family", "text")
    ):
        raise ValueError("split overlap")
    model = tagger()
    if any(p.device.type != "cpu" for p in model.parameters()):
        raise SystemExit("Only CPU training is supported.")
    budget(volume)
    params = model.adapter()
    adapter = [v for k, v in params.items() if k.startswith("encoder.")]
    head = [v for k, v in params.items() if not k.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": adapter, "lr": 0.0003}, {"params": head, "lr": 0.002}])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    weights = torch.ones(len(LABELS))
    # More weight on ordinary text keeps proposals and conditions readable.
    weights[0] = 0.45
    criterion = nn.CrossEntropyLoss(weight=weights)
    best_score = (-1, -1)
    history = []
    started = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0
        chunks = batches(train_rows, shuffle=True)
        for i, batch in enumerate(chunks):
            if i % 32 == 0:
                budget(volume)
            opt.zero_grad(set_to_none=True)
            logits = model([r["text"] for r in batch])
            target = nn.utils.rnn.pad_sequence(
                [torch.tensor(r["labels"]) for r in batch], batch_first=True, padding_value=-100
            )
            loss = criterion(logits.transpose(1, 2), target)
            loss.backward()
            nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
            opt.step()
            loss_sum += loss.item()
        schedule.step()
        result = validate(model, val_rows)
        history.append(dict(epoch=epoch, loss=round(loss_sum / len(chunks), 5), **result))
        print(
            json.dumps(
                {
                    **{k: v for k, v in history[-1].items() if k != "languages"},
                    "elapsed_s": round(time.monotonic() - started),
                    **budget(volume),
                }
            ),
            flush=True,
        )
        score = (result["macro_f2"], -result["overredacted"])
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best = {k: p.detach().clone() for k, p in params.items()}
    if not all(p.abs().max() > 0 for k, p in best.items() if "lora_B" in k):
        raise ValueError("LoRA update missing")
    with torch.no_grad():
        for k, p in params.items():
            p.copy_(best[k])
    if validate(model, val_rows)["macro_f2"] != best_score[0]:
        raise ValueError("validation replay failed")
    budget(volume)
    if checksum(VALIDATION_REVIEW) != val_review_sha or checksum(decisions) != review_sha:
        raise ValueError("review changed during fit")
    model.save(
        output,
        {
            "seed": seed,
            "threads": threads,
            "validation_review_sha256": val_review_sha,
            "batch_size": BATCH,
            "selected_epoch": best_epoch,
            "history": history,
            "train_sha256": train_id,
            "validation_sha256": val_id,
            "review_sha256": review_sha,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--decisions", type=Path)
    parser.add_argument("--require-all", action="store_true")
    parser.add_argument("--threads", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    train(args.output, args.epochs, args.decisions, args.require_all, args.threads)
