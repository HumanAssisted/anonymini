"""One short, matched continuation of a pinned expanded adapter. Development only."""

import argparse
import json
import os
import random
import re
import sys
import time
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

from anonymini.__main__ import _Once
from evaluation.diagnostics import budget, development_model, vacant, write_new
from evaluation.hardware import hardware

from . import (
    binding_training,
    bindings,
    blend,
    disputes,
    edge,
    privacy,
    reasons,
    role_training,
    roles,
)
from .corpus import SEED, annotations, digest
from .infer import model_arguments, validate_arguments
from .resources import MemoryPressure, runtime_limits
from .review import _RECHECKS, TRAIN_REVIEW, VALIDATION_REVIEW

CONTEXT_ARMS = (*role_training.ARMS, *binding_training.ALL_ARMS)
ARMS = (*blend.ARMS, *reasons.ARMS, *CONTEXT_ARMS)


def inputs(arm, selection, check):
    from anonymini.model import decode_labels, encode_labels
    from evaluation.attribution import examples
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
    if arm in binding_training.ALL_ARMS:
        return binding_training.inputs(base, val, arm, check)
    if arm in role_training.ARMS:
        return role_training.inputs(base, val, arm, check)
    if arm in reasons.ARMS:
        return reasons.inputs(base, val, arm, check)
    extra = edge.reviewed_rows()
    extra_id = digest(extra)
    if len(extra) != 192 or len(base) != 12906 or len(val) != 207:
        raise ValueError("incomplete development inputs")
    blend.validate_splits(base, extra, val)
    turns = (t["text"] for rows in dialogues().values() for row in rows for t in row["turns"])
    clues = (s for _, probe in examples(validation_only=True) for s in probe.clues)
    overlap = blend.validate_development(extra, val, turns, objects(), held_out_clues=clues)
    from evaluation.overlap import evidence

    assessed = privacy.reviewed()["validation"]
    privacy.separate(extra, assessed, base=base, original_validation=val)
    reference_check = evidence({"edge": extra})
    check()
    for row in extra:
        spans = annotations(row)
        labels = encode_labels(row["text"], spans)
        if decode_labels(row["text"], labels) != spans:
            raise ValueError("edge span alignment")
        row["labels"] = labels
    batches, weights, design = blend.schedule(base, extra, arm, seed=SEED, batch_size=BATCH)
    check()
    return (
        batches,
        weights,
        val,
        dict(
            design,
            edge_sha256=extra_id,
            dialogue_four_word_overlaps=overlap,
            overlap=reference_check,
        ),
    )


def recipe(args, selection, design):
    from anonymini.model import checksum, runtime
    from evaluation import attribution

    from .contextual import CONFIG
    from .supplement import LEDGER
    from .train import ADAPTER_LR, HEAD_LR, MAX_GRAD_NORM, ORDINARY_WEIGHT

    root = Path(__file__).resolve().parent
    files = [
        TRAIN_REVIEW,
        VALIDATION_REVIEW,
        _RECHECKS,
        LEDGER,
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
    if args.arm in blend.ARMS:
        files.extend([edge.LEDGER, edge.DATA])
    files.extend(
        [
            root / "reasons.py",
            root / "privacy.py",
            privacy.DATA,
            privacy.LEDGER,
            *(
                root.parent / "evaluation" / f
                for f in (
                    "diagnostics.py",
                    "report.py",
                    "overlap.py",
                    "ownership.py",
                    "objects.py",
                    "stress.py",
                )
            ),
        ]
    )
    if args.size == "mbert":
        files.append(root / "mbert.py")
    paired = args.arm in binding_training.ALL_ARMS
    if paired:
        files.extend(
            [
                root / "bindings.py",
                root / "binding_training.py",
                bindings.DATA,
                bindings.LEDGER,
                root.parent / "evaluation" / "binding_overlap.py",
            ]
        )
    if args.arm in binding_training.DISPUTE_ARMS:
        files.extend(
            [
                root / "disputes.py",
                disputes.DATA,
                disputes.LEDGER,
                root.parent / "evaluation" / "dispute_overlap.py",
            ]
        )
    is_role = args.arm in CONTEXT_ARMS
    if is_role:
        files.extend(
            [
                root / "roles.py",
                root / "role_training.py",
                roles.DATA,
                roles.LEDGER,
                edge.LEDGER,
                edge.DATA,
                root.parent / "evaluation" / "role_overlap.py",
            ]
        )
    return {
        "scope": "development-disputes-v1"
        if args.arm in binding_training.DISPUTE_ARMS
        else "development-bindings-v1"
        if paired
        else "development-roles-v1"
        if is_role
        else "development-continuation-v5",
        "context_edition": privacy.lineage() if is_role or args.arm in reasons.ARMS else None,
        "hardware": hardware(),
        "decoder": CONFIG,
        "limits": runtime_limits(),
        "size": args.size,
        "parent_sha256": args.expected_sha256,
        "selection": selection,
        "schedule": design,
        "seed": SEED,
        "runtime": runtime(),
        "python": sys.version.split()[0],
        "adapter_lr": binding_training.PEAK_RATE if args.arm == "bindings_rate" else ADAPTER_LR / 5,
        "head_lr": HEAD_LR / 5,
        "ordinary_weight": ORDINARY_WEIGHT,
        "max_grad_norm": MAX_GRAD_NORM,
        "implementation_sha256": digest(
            [attribution.implementation(), *[checksum(p) for p in files]]
        ),
    }


def weighted_loss(logits, labels, weights, ordinary, *, by_row=False):
    """Skip padding. Row normalization gives all-ordinary rows their full row weight."""
    import torch
    from torch import nn

    if (
        not labels
        or logits.ndim != 3
        or len(labels) != len(weights)
        or logits.shape[0] != len(weights)
    ):
        raise ValueError("batch shape")
    if any(type(i) is not int or not 0 <= i < logits.shape[2] for y in labels for i in y):
        raise ValueError("invalid loss target")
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


def continuation(
    model, batches, weights, plan, check, args, evaluate, finalize=None, *, snapshot=None
):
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
    reason = None
    arm = plan.get("schedule", {}).get("arm")
    by_row = True
    context_weight = 0.0
    focus_weight = 0.0
    if arm in CONTEXT_ARMS:
        trial = binding_training if arm in binding_training.ALL_ARMS else role_training
        settings = trial.objective(arm)
        if plan["schedule"].get("objective") != settings:
            raise ValueError("inconsistent role objective")
        by_row = settings["normalization"] == "row"
        context_weight = settings["context_weight"]
        focus_weight = settings.get("focus_weight", 0.0)
        if context_weight and focus_weight:
            raise ValueError("conflicting auxiliary objectives")
        if arm == "bindings_rate" and plan["adapter_lr"] != settings["adapter_lr"]:
            raise ValueError("inconsistent warmup rate")
    main_parameters = list(params.values())
    if plan.get("schedule", {}).get("arm") in {"replay_reason", "pairs_reason"}:
        settings = plan["schedule"]
        coefficient = settings.get("auxiliary_weight")
        warmup = settings.get("warmup_batches")
        if (
            type(coefficient) is not float
            or not 0.0 < coefficient <= 1.0
            or type(warmup) is not int
            or not 0 <= warmup < len(batches)
        ):
            raise ValueError("invalid reason schedule")
        reason = reasons.ReasonLoss(plan["seed"])
        auxiliary = reason.parameters()
        if auxiliary.keys() & params.keys():
            raise ValueError("auxiliary parameter collision")
        params = {**params, **auxiliary}
        head.extend(auxiliary.values())
    opt = torch.optim.AdamW(
        [{"params": adapter, "lr": plan["adapter_lr"]}, {"params": head, "lr": plan["head_lr"]}]
    )
    schedule = (
        binding_training.rate_schedule(opt, len(batches))
        if arm == "bindings_rate"
        else torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=len(batches))
    )
    binding = digest(plan)
    progress = recovery.Progress()
    if args.resume_from:
        if snapshot is None:
            snapshot = recovery.read(args.resume_from, args.resume_sha256, binding)
        elif snapshot[0]["binding"] != binding:
            raise ValueError("checkpoint training inputs changed")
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
            texts = [r["text"] for r in batch]
            if reason is None:
                logits, auxiliary_loss = model(texts), 0.0
            else:
                logits, auxiliary_loss = reason.forward(
                    model, texts, batch, plan["ordinary_weight"], weighted_loss, warmup=i < warmup
                )
                auxiliary_loss = auxiliary_loss * coefficient
            loss = weighted_loss(
                logits,
                [r["labels"] for r in batch],
                [weights[r["id"]] for r in batch],
                plan["ordinary_weight"],
                by_row=by_row,
            )
            if context_weight:
                auxiliary_loss = context_weight * trial.context_loss(logits, batch)
            if focus_weight:
                auxiliary_loss = focus_weight * binding_training.focus_loss(logits, batch)
            bio_loss = loss
            loss = bio_loss + auxiliary_loss
            if not torch.isfinite(loss):
                raise ValueError("nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                main_parameters, plan["max_grad_norm"], error_if_nonfinite=True
            )
            if reason is not None:
                torch.nn.utils.clip_grad_norm_(
                    auxiliary.values(), plan["max_grad_norm"], error_if_nonfinite=True
                )
            opt.step()
            schedule.step()
            progress.loss_sum += loss.item()
            progress.next_batch = i + 1
            if progress.next_batch % 48 == 0 or progress.next_batch == len(batches):
                print(
                    json.dumps(
                        {
                            "batches": progress.next_batch,
                            "of": len(batches),
                            "bio_loss": round(bio_loss.item(), 6),
                            (
                                "weighted_focus_loss"
                                if focus_weight
                                else "weighted_context_loss"
                                if arm in CONTEXT_ARMS
                                else "weighted_reason_loss"
                            ): round(
                                float(auxiliary_loss.detach())
                                if reason is not None or context_weight or focus_weight
                                else 0.0,
                                6,
                            ),
                        }
                    ),
                    flush=True,
                )
        opt.zero_grad(set_to_none=True)
        check()
        model.eval()
        metrics = evaluate()
        check()
        # This is the optimizer objective, including the weighted temporary
        # reason heads when enabled. Compare systems on common validation metrics.
        result = {
            "mean_batch_loss": round(progress.loss_sum / len(batches), 7),
            "loss_objective": "bio_token_plus_focus"
            if focus_weight
            else "bio_token_plus_context"
            if context_weight
            else ("bio_row" if by_row else "bio_token")
            if arm in CONTEXT_ARMS
            else "bio_plus_weighted_reason"
            if reason is not None
            else "bio",
            **metrics,
        }
        if finalize is not None:
            finalize(result)
        return result
    except MemoryPressure:
        if args.on_pressure and progress.next_batch:
            pin = recovery.write(args.on_pressure, binding, progress, params, opt, schedule)
            print(json.dumps({"resume_sha256": pin, "next_batch": progress.next_batch}), flush=True)
        raise


def score(model, val, check, *, exploratory=False):
    """Each paragraph gets the same context and padding as a standalone request."""
    import torch

    from anonymini.model import LABELS, words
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
                    predictions.shape != (1, len(words(text)), len(LABELS))
                    or not torch.isfinite(predictions).all()
                ):
                    raise ValueError("invalid validation scores")
                rows.append(predictions[0])
            return torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)

    return {
        "validation": validate(Serial(), sorted(val, key=lambda r: r["id"]), check=check),
        "exploratory" if exploratory else "dialogue_validation": attribution.compare(
            model, check, validation_only=not exploratory
        ),
    }


def destinations(args):
    from .infer import CONTINUATIONS

    validate_arguments(args)
    if args.size not in CONTINUATIONS or (
        getattr(args, "exploratory", False) and not args.score_only
    ):
        raise ValueError("exploration requires a separate evaluation")
    if bool(args.resume_from) != bool(args.resume_sha256):
        raise ValueError("resume requires both a snapshot and its digest")
    if args.resume_from is not None and (
        not isinstance(args.resume_sha256, str)
        or not re.fullmatch("[a-f0-9]{64}", args.resume_sha256)
        or not args.resume_from.is_file()
        or args.resume_from.is_symlink()
    ):
        raise ValueError("invalid resume snapshot or digest")
    if args.score_only and (
        args.on_pressure is not None or args.resume_from is not None or args.arm
    ):
        raise ValueError("evaluation takes only a pinned adapter and fresh report path")
    if not args.score_only and args.arm not in ARMS:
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
    if (
        args.on_pressure
        and args.on_pressure.parent.stat().st_dev != args.output.parent.stat().st_dev
    ):
        raise ValueError("recovery requires the output volume")


def publish(ready, destination):
    """Exclusively create the result directory. The manifest commits the result."""
    destination.mkdir(mode=0o700)
    # Until the manifest is present the adapter is unreadable. Files are
    # linked only from this run's private staging directory on this volume.
    linked = []
    try:
        for name in ("adapter.safetensors", "report.json", "adapter.json"):
            if name != "report.json":
                with (ready / name).open("rb") as file:
                    os.fsync(file.fileno())
            os.link(ready / name, destination / name)
            linked.append(name)
    except OSError:
        for name in reversed(linked):
            with suppress(OSError):
                if (destination / name).samefile(ready / name):
                    (destination / name).unlink()
        with suppress(OSError):
            destination.rmdir()
        raise


def score_only(args):
    """Recheck a development adapter without trusting any self-reported training results."""
    from evaluation import attribution
    from evaluation.report import pin_replay

    from .infer import DISK_BACKED, load_pinned
    from .pack import offline
    from .resources import single_job

    def check():
        return budget(args.output.parent, args.size)

    with single_job():
        offline()
        check()
        pin_replay()
        from anonymini.model import checksum, runtime

        from .contextual import CONFIG
        from .train import prepare

        def implementation():
            return digest(
                [
                    attribution.implementation(),
                    *[
                        checksum(Path(__file__).with_name(f))
                        for f in (
                            "adaptation.py",
                            "reasons.py",
                            "mbert.py",
                            "train.py",
                            "infer.py",
                            "expanded.py",
                            "gemma4.py",
                            "resources.py",
                            "scale.py",
                            "pack.py",
                        )
                    ],
                ]
            )

        before = implementation()
        val, validation_id = prepare("validation")
        check()
        model, _ = load_pinned(args)
        try:
            check()
            result = score(model, val, check, exploratory=args.exploratory)
            if before != implementation():
                raise ValueError("diagnostic code changed")
            report = {
                "scope": "exploratory-including-training"
                if args.exploratory
                else "development-validation",
                "size": args.size,
                "adapter_sha256": args.expected_sha256,
                "validation_sha256": validation_id,
                "validation_review_sha256": checksum(VALIDATION_REVIEW),
                "implementation": before,
                "base": model.base,
                "base_revision": model.revision,
                "decoder": CONFIG,
                "limits": runtime_limits(),
                "runtime": runtime(),
                "hardware": hardware(),
                "python": sys.version.split()[0],
                "peak_mib": check(),
                **result,
            }
        finally:
            if args.size in DISK_BACKED:
                model.close()
        check()
        write_new(args.output, report)


def run(args):
    destinations(args)
    if args.score_only:
        return score_only(args)
    prepared = None

    def resume(selection, check):
        """Verify the external pin before batching and the full plan before model allocation."""
        import hashlib

        from . import recovery
        from .infer import regular_bytes

        nonlocal prepared
        try:
            payload = regular_bytes(args.resume_from, recovery.MAX_BYTES)
        except (ValueError, OSError):
            raise ValueError("invalid fit checkpoint") from None
        if hashlib.sha256(payload).hexdigest() != args.resume_sha256:
            raise ValueError("wrong fit checkpoint")
        check()
        with TemporaryDirectory() as root:
            source = Path(root) / "resume.safetensors"
            source.write_bytes(payload)
            del payload
            data = inputs(args.arm, selection, check)
            plan = recipe(args, selection, data[3])
            snapshot = recovery.read(source, args.resume_sha256, digest(plan))
            meta = snapshot[0]
            sched = meta["schedule"]
            if (
                meta["history"]
                or not 0 < meta["next_batch"] <= len(data[0])
                or type(sched.get("last_epoch")) is not int
                or sched["last_epoch"] != meta["next_batch"]
                or type(sched.get("T_max")) is not int
                or sched["T_max"] != len(data[0])
            ):
                raise ValueError("inconsistent continuation position")
        prepared = data, plan, snapshot

    before = resume if args.resume_from else None
    with development_model(args, training=True, prepare_resume=before) as (model, selection, check):
        from anonymini.model import checksum

        if prepared is None:
            if before is not None:
                raise ValueError("missing resume preflight")
            batches, weights, val, design = inputs(args.arm, selection, check)
            plan = recipe(args, selection, design)
            snapshot = None
        else:
            (batches, weights, val, design), plan, snapshot = prepared
            prepared = None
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
                    "base": model.base,
                    "base_revision": model.revision,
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
            model,
            batches,
            weights,
            plan,
            check,
            args,
            lambda: score(model, val, check),
            finalize,
            snapshot=snapshot,
        )


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    model_arguments(parser, continuation=True)
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument(
        "--exploratory",
        action="store_true",
        help="Only with --score-only after selection. Includes training and object probes.",
    )
    parser.add_argument("--arm", action=_Once, choices=ARMS)
    parser.add_argument("--output", action=_Once, type=Path, required=True)
    parser.add_argument("--on-pressure", action=_Once, type=Path)
    parser.add_argument("--resume-from", action=_Once, type=Path)
    parser.add_argument("--resume-sha256", action=_Once)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
