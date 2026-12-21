"""One short, matched continuation of a pinned expanded adapter. Development only."""

import argparse
import json
import random
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.diagnostics import development_model, vacant, write_new

from . import blend, edge
from .corpus import SEED, annotations, digest
from .infer import model_arguments, validate_arguments
from .resources import MemoryPressure
from .review import TRAIN_REVIEW, VALIDATION_REVIEW


def inputs(arm, selection, check):
    from anonymini.model import decode_labels, encode_labels

    from .train import BATCH, prepare

    if not selection["supplement"]:
        raise ValueError("expected an expanded parent")
    base, train_id = prepare("train", TRAIN_REVIEW, True, supplement=True)
    check()
    val, val_id = prepare("validation")
    if train_id != selection["train_sha256"] or val_id != selection["validation_sha256"]:
        raise ValueError("parent data changed")
    extra = edge.reviewed_rows()
    extra_id = digest(extra)
    if len(extra) != 192 or len(base) != 12906 or len(val) != 207:
        raise ValueError("incomplete development inputs")
    blend.validate_splits(base, extra, val)
    for row in extra:
        spans = annotations(row)
        labels = encode_labels(row["text"], spans)
        if decode_labels(row["text"], labels) != spans:
            raise ValueError("edge span alignment")
        row["labels"] = labels
    batches, weights, design = blend.schedule(base, extra, arm, seed=SEED, batch_size=BATCH)
    check()
    return batches, weights, val, dict(design, edge_sha256=extra_id)


def recipe(args, selection, design):
    from anonymini.model import checksum, runtime
    from evaluation import attribution

    from .train import ADAPTER_LR, HEAD_LR, MAX_GRAD_NORM, ORDINARY_WEIGHT

    root = Path(__file__).resolve().parent
    files = [
        TRAIN_REVIEW,
        VALIDATION_REVIEW,
        edge.LEDGER,
        edge.DATA,
        *(
            root / name
            for name in (
                "adaptation.py",
                "blend.py",
                "edge.py",
                "train.py",
                "recovery.py",
                "resources.py",
                "expanded.py",
                "gemma4.py",
                "scale.py",
                "supplement.py",
                "pack.py",
                "infer.py",
            )
        ),
    ]
    return {
        "scope": "development-continuation-v1",
        "size": args.size,
        "parent_sha256": args.expected_sha256,
        "selection": selection,
        "schedule": design,
        "seed": SEED,
        "runtime": runtime(),
        "python": sys.version.split()[0],
        "adapter_lr": ADAPTER_LR / 5,
        "head_lr": HEAD_LR / 5,
        "ordinary_weight": ORDINARY_WEIGHT,
        "max_grad_norm": MAX_GRAD_NORM,
        "implementation_sha256": digest(
            [attribution.implementation(), *[checksum(p) for p in files]]
        ),
    }


def weighted_loss(logits, labels, weights, ordinary):
    """Weight only supervised words. Padding has zero numerator and denominator."""
    import torch
    from torch import nn

    if logits.ndim != 3 or len(labels) != len(weights) or logits.shape[0] != len(weights):
        raise ValueError("batch shape")
    target = nn.utils.rnn.pad_sequence(
        [torch.tensor(y, dtype=torch.long) for y in labels], batch_first=True, padding_value=-100
    )
    if target.shape != logits.shape[:2] or any(not y for y in labels):
        raise ValueError("word alignment")
    row = logits.new_tensor(weights).unsqueeze(1)
    if not torch.isfinite(row).all() or (row <= 0).any() or not 0 < ordinary <= 1:
        raise ValueError("invalid loss weight")
    scale = row * torch.where(target == 0, ordinary, 1.0) * (target != -100)
    losses = nn.functional.cross_entropy(logits.transpose(1, 2), target, reduction="none")
    return (losses * scale).sum() / scale.sum()


def continuation(model, batches, weights, plan, check, args, evaluate):
    """Checkpoint only trainable tensors and optimizer state on an actual pressure stop."""
    import torch

    from . import recovery

    random.seed(plan["seed"])
    torch.manual_seed(plan["seed"])
    if any(p.device.type != "cpu" for p in model.parameters()) or torch.get_num_threads() != 1:
        raise ValueError("single CPU thread required")
    params = model.adapter()
    adapter = [v for k, v in params.items() if k.startswith("encoder.")]
    head = [v for k, v in params.items() if not k.startswith("encoder.")]
    if (
        not adapter
        or not head
        or {id(v) for v in params.values()}
        != {id(p) for p in model.parameters() if p.requires_grad}
    ):
        raise ValueError("unexpected trainable parameters")
    opt = torch.optim.AdamW(
        [{"params": adapter, "lr": plan["adapter_lr"]}, {"params": head, "lr": plan["head_lr"]}]
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=len(batches))
    binding = digest(plan)
    progress = recovery.Progress()
    if args.resume_from:
        snapshot = recovery.read(args.resume_from, args.resume_sha256, binding)
        progress = recovery.restore(snapshot, params, opt, schedule)
        if (
            progress.history
            or not 0 < progress.next_batch <= len(batches)
            or schedule.last_epoch != progress.next_batch
            or schedule.T_max != len(batches)
        ):
            raise ValueError("inconsistent continuation position")
    try:
        check()
        model.train()
        for i in range(progress.next_batch, len(batches)):
            if i % 8 == 0:
                check()
            batch = batches[i]
            opt.zero_grad(set_to_none=True)
            logits = model([r["text"] for r in batch])
            loss = weighted_loss(
                logits,
                [r["labels"] for r in batch],
                [weights[r["id"]] for r in batch],
                plan["ordinary_weight"],
            )
            if not torch.isfinite(loss):
                raise ValueError("nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                params.values(), plan["max_grad_norm"], error_if_nonfinite=True
            )
            opt.step()
            schedule.step()
            progress.loss_sum += loss.item()
            progress.next_batch = i + 1
            if progress.next_batch % 48 == 0 or progress.next_batch == len(batches):
                print(json.dumps({"batches": progress.next_batch, "of": len(batches)}), flush=True)
        opt.zero_grad(set_to_none=True)
        check()
        model.eval()
        metrics = evaluate()
        check()
        return {"mean_batch_loss": round(progress.loss_sum / len(batches), 7), **metrics}
    except MemoryPressure:
        if args.on_pressure and progress.next_batch:
            pin = recovery.write(args.on_pressure, binding, progress, params, opt, schedule)
            print(json.dumps({"resume_sha256": pin, "next_batch": progress.next_batch}), flush=True)
        raise


def run(args):
    validate_arguments(args)
    vacant(args.output)
    if args.on_pressure is not None:
        vacant(args.on_pressure)
        if args.output.resolve() == args.on_pressure.resolve():
            raise ValueError("use distinct checkpoint and output paths")
    if bool(args.resume_from) != bool(args.resume_sha256):
        raise ValueError("resume requires both a snapshot and its digest")
    with development_model(args) as (model, selection, check):
        from anonymini.model import checksum
        from evaluation import attribution

        from .train import validate

        batches, weights, val, design = inputs(args.arm, selection, check)
        plan = recipe(args, selection, design)
        plan_id = digest(plan)
        print(json.dumps({"plan_sha256": plan_id, "schedule": design}), flush=True)

        def evaluate():
            return {
                "validation": validate(model, val, check=check),
                "development": attribution.compare(model, check),
            }

        started = time.monotonic()
        metrics = continuation(model, batches, weights, plan, check, args, evaluate)
        elapsed = time.monotonic() - started
        if digest(recipe(args, selection, design)) != plan_id:
            raise ValueError("continuation inputs changed")
        with TemporaryDirectory(dir=args.output.parent) as temp:
            ready = Path(temp) / "result"
            model.save(ready, {"adaptation": plan, "binding": plan_id})
            sha = checksum(ready / "adapter.safetensors")
            report = {
                "plan": plan,
                "binding": plan_id,
                "adapter_sha256": sha,
                **metrics,
                "peak_mib": check(),
                "last_segment_seconds": round(elapsed, 2),
                "resumed": args.resume_from is not None,
            }
            write_new(ready / "report.json", report)
            vacant(args.output)
            ready.rename(args.output)
            print(
                json.dumps(
                    {
                        "adapter_sha256": sha,
                        "peak_mib": report["peak_mib"],
                        "validation": metrics["validation"],
                    }
                ),
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    model_arguments(parser)
    parser.add_argument("--arm", choices=blend.ARMS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--on-pressure", type=Path)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--resume-sha256")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
