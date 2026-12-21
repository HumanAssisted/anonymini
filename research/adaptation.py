"""One short, matched continuation of a pinned expanded adapter. Development only."""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from anonymini.__main__ import _Once
from evaluation.diagnostics import development_model, vacant, write_new

from . import blend, edge
from .corpus import SEED, annotations, digest
from .infer import model_arguments, validate_arguments
from .resources import MemoryPressure, runtime_limits
from .review import _RECHECKS, TRAIN_REVIEW, VALIDATION_REVIEW


def inputs(arm, selection, check):
    from anonymini.model import decode_labels, encode_labels
    from evaluation.objects import cases as objects

    from .dialogues import reviewed as dialogues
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
    turns = (t["text"] for rows in dialogues().values() for row in rows for t in row["turns"])
    blend.validate_development(extra, val, turns, objects())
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
        _RECHECKS,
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
        "scope": "development-continuation-v2",
        "limits": runtime_limits(),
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


def weighted_loss(logits, labels, weights, ordinary, *, by_row=False):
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
    scale = torch.where(target == 0, ordinary, 1.0) * (target != -100)
    losses = nn.functional.cross_entropy(logits.transpose(1, 2), target, reduction="none")
    if by_row:
        # Balance one normalized supervised row at a time. Keep the divisor
        # independent of the chosen families and of the current minibatch.
        mean = (losses * scale).sum(1) / scale.sum(1)
        return (mean * row[:, 0]).mean()
    return (losses * scale * row).sum() / (scale * row).sum()


def continuation(model, batches, weights, plan, check, args, evaluate, finalize=None):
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
                by_row=True,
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
        result = {"mean_batch_loss": round(progress.loss_sum / len(batches), 7), **metrics}
        if finalize is not None:
            finalize(result)
        return result
    except MemoryPressure:
        if args.on_pressure and progress.next_batch:
            pin = recovery.write(args.on_pressure, binding, progress, params, opt, schedule)
            print(json.dumps({"resume_sha256": pin, "next_batch": progress.next_batch}), flush=True)
        raise


def score(model, val, check):
    """Each paragraph gets the same context and padding as a standalone request."""
    import torch

    from evaluation import attribution

    from .train import validate

    class Serial:
        def eval(self):
            model.eval()

        def __call__(self, texts):
            rows = []
            for text in texts:
                check()
                predictions = model([text])
                if (
                    predictions.ndim != 3
                    or predictions.shape[0] != 1
                    or not torch.isfinite(predictions).all()
                ):
                    raise ValueError("invalid validation scores")
                rows.append(predictions[0])
            return torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)

    return {
        "validation": validate(Serial(), sorted(val, key=lambda r: r["id"]), check=check),
        "development": attribution.compare(model, check),
    }


def destinations(args):
    validate_arguments(args)
    if bool(args.resume_from) != bool(args.resume_sha256):
        raise ValueError("resume requires both a snapshot and its digest")
    if args.score_only and (
        args.on_pressure is not None or args.resume_from is not None or args.arm
    ):
        raise ValueError("evaluation takes only a pinned adapter and fresh report path")
    if not args.score_only and args.arm not in blend.ARMS:
        raise ValueError("select an adaptation arm")
    targets = [args.output]
    if args.on_pressure:
        targets.append(args.on_pressure)
    resolved = [p.resolve() for p in targets]
    if len(set(resolved)) != len(resolved) or any(
        p.is_relative_to(args.adapter.resolve()) for p in resolved
    ):
        raise ValueError("output and recovery must be distinct and outside the parent adapter")
    for p in targets:
        vacant(p)


def publish(ready, destination):
    """Exclusively create the result directory. The manifest commits the result."""
    destination.mkdir(mode=0o700)
    # Until the manifest is present the adapter is unreadable. Files are
    # linked only from this run's private staging directory on this volume.
    linked = []
    try:
        for name in ("adapter.safetensors", "report.json", "adapter.json"):
            os.link(ready / name, destination / name)
            linked.append(name)
    except OSError:
        for name in linked:
            if (destination / name).samefile(ready / name):
                (destination / name).unlink()
        if not any(destination.iterdir()):
            destination.rmdir()
        raise


def score_only(args):
    """Recheck a development adapter without trusting any self-reported training results."""
    from evaluation import attribution

    from .infer import model_session
    from .resources import check_pressure

    check_pressure()
    with model_session(args) as (model, check):
        from .train import prepare

        val, validation_id = prepare("validation")
        before = attribution.implementation()
        result = score(model, val, check)
        check()
        if before != attribution.implementation():
            raise ValueError("diagnostic code changed")
    write_new(
        args.output,
        {
            "scope": "independent-adapter-evaluation",
            "size": args.size,
            "adapter_sha256": args.expected_sha256,
            "validation_sha256": validation_id,
            "implementation": before,
            **result,
        },
    )


def run(args):
    destinations(args)
    if args.score_only:
        return score_only(args)
    with development_model(args, training=True) as (model, selection, check):
        from anonymini.model import checksum

        batches, weights, val, design = inputs(args.arm, selection, check)
        plan = recipe(args, selection, design)
        plan_id = digest(plan)
        print(json.dumps({"plan_sha256": plan_id, "schedule": design}), flush=True)
        started = time.monotonic()

        def finalize(metrics):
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
                    "last_segment_seconds": round(time.monotonic() - started, 2),
                    "resumed": args.resume_from is not None,
                }
                write_new(ready / "report.json", report)
                check()
                publish(ready, args.output)
                print(
                    json.dumps(
                        {key: report[key] for key in ("adapter_sha256", "peak_mib", "validation")}
                    ),
                    flush=True,
                )

        continuation(
            model, batches, weights, plan, check, args, lambda: score(model, val, check), finalize
        )


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    model_arguments(parser, gemma_only=True)
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--arm", action=_Once, choices=blend.ARMS)
    parser.add_argument("--output", action=_Once, type=Path, required=True)
    parser.add_argument("--on-pressure", action=_Once, type=Path)
    parser.add_argument("--resume-from", action=_Once, type=Path)
    parser.add_argument("--resume-sha256", action=_Once)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
