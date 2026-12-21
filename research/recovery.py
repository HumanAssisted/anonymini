"""Optional CPU fit recovery. Never put optimizer snapshots in model packages."""

import hashlib
import json
import math
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from safetensors.torch import load, save

# Two small adapters (current and best) plus AdamW state. No frozen weights,
# source text, examples, batches, file paths or Python object serialization.
MAX_BYTES = 24 * 2**20


@dataclass
class Progress:
    history: list = field(default_factory=list)
    best: dict = field(default_factory=dict)
    shuffle: tuple = field(default_factory=random.getstate)
    next_batch: int = 0
    loss_sum: float = 0.0

    @property
    def best_epoch(self):
        return max(self.history, key=lambda h: (h["macro_f2"], -h["overredacted"]))["epoch"]

    def finish(self, metrics, params):
        self.history.append(metrics)
        if self.best_epoch == metrics["epoch"]:
            self.best = {name: p.detach().clone() for name, p in params.items()}
        self.next_batch = 0
        self.loss_sum = 0.0
        self.shuffle = random.getstate()


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, binding, progress, params, opt, schedule):
    """Save only at a safe batch boundary on a memory-pressure stop."""
    meta = {
        "binding": binding,
        "history": progress.history,
        "shuffle": progress.shuffle,
        "next_batch": progress.next_batch,
        "loss_sum": progress.loss_sum,
        "schedule": schedule.state_dict(),
        "rates": [g["lr"] for g in opt.param_groups],
    }
    encoded = json.dumps(meta, allow_nan=False, separators=(",", ":")).encode()
    tensors = {
        "meta": torch.tensor(list(encoded), dtype=torch.uint8),
        "rng": torch.get_rng_state(),
    }
    for name, p in params.items():
        tensors["p." + name] = p.detach().contiguous()
        if progress.best:
            tensors["best." + name] = progress.best[name].contiguous()
        for moment in ("step", "exp_avg", "exp_avg_sq"):
            tensors[moment + "." + name] = opt.state[p][moment].contiguous()
    data = save(tensors)
    if len(data) > MAX_BYTES:
        raise ValueError("excessive checkpoint size")
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        # Never replace another checkpoint, even after a concurrent create.
        os.link(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return _digest(data)


def read(path, expected, binding):
    """Check an independent pin before decoding a bounded local snapshot."""
    if not path.is_file() or path.is_symlink():
        raise ValueError("invalid fit checkpoint")
    with path.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES or _digest(data) != expected:
        raise ValueError("wrong fit checkpoint")
    from safetensors import SafetensorError

    try:
        tensors = load(data)
        encoded = tensors.pop("meta")
        if encoded.dtype != torch.uint8 or encoded.ndim != 1 or encoded.numel() > 1_000_000:
            raise ValueError
        meta = json.loads(bytes(encoded.tolist()))
        if (
            not isinstance(meta, dict)
            or set(meta)
            != {"binding", "history", "shuffle", "next_batch", "loss_sum", "schedule", "rates"}
            or not isinstance(meta["history"], list)
            or len(meta["history"]) > 12
            or not isinstance(meta["schedule"], dict)
            or not isinstance(meta["rates"], list)
            or type(meta["next_batch"]) is not int
            or meta["next_batch"] < 0
            or not isinstance(meta["loss_sum"], float)
            or not math.isfinite(meta["loss_sum"])
            or not all(
                type(rate) is float and math.isfinite(rate) and rate >= 0 for rate in meta["rates"]
            )
            or any(
                not isinstance(h, dict) or h.get("epoch") != i
                for i, h in enumerate(meta["history"], 1)
            )
        ):
            raise ValueError
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError, SafetensorError):
        raise ValueError("invalid fit checkpoint") from None
    if meta["binding"] != binding:
        raise ValueError("checkpoint training inputs changed")
    return meta, tensors


@torch.no_grad()
def restore(snapshot, params, opt, schedule):
    meta, tensors = snapshot
    try:
        version, state, gaussian = meta["shuffle"]
        random.Random(0).setstate((version, tuple(state), gaussian))
    except (TypeError, ValueError, OverflowError):
        raise ValueError("invalid shuffle state") from None
    if len(meta["history"]) > schedule.T_max or (
        len(meta["history"]) == schedule.T_max and meta["next_batch"]
    ):
        raise ValueError("incompatible training progress")
    progress = Progress(
        history=meta["history"],
        next_batch=meta["next_batch"],
        loss_sum=meta["loss_sum"],
        shuffle=(version, tuple(state), gaussian),
    )

    def take(key, like):
        value = tensors.pop(key, None)
        if (
            value is None
            or value.shape != like.shape
            or value.dtype != like.dtype
            or not torch.isfinite(value).all()
        ):
            raise ValueError("invalid training tensor")
        return value

    for name, p in params.items():
        p.copy_(take("p." + name, p))
        if progress.history:
            progress.best[name] = take("best." + name, p)
        opt.state[p] = {
            "step": take("step." + name, torch.zeros(())),
            "exp_avg": take("exp_avg." + name, p),
            "exp_avg_sq": take("exp_avg_sq." + name, p),
        }
    for group, rate in zip(opt.param_groups, meta["rates"], strict=True):
        group["lr"] = rate
    if meta["schedule"].keys() != schedule.state_dict().keys():
        raise ValueError("incompatible schedule")
    schedule.load_state_dict(meta["schedule"])
    rng = take("rng", torch.get_rng_state())
    if tensors:
        raise ValueError("unexpected checkpoint tensor")
    torch.set_rng_state(rng)
    return progress
