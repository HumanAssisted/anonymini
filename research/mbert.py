"""Pinned offline multilingual BERT comparison with the same word-level supervision."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import torch
from safetensors.torch import load as tensors
from tokenizers import Tokenizer
from torch import nn
from transformers import BertConfig, BertModel

from anonymini.model import PADDING_SIDE, Tagger, _load_checked, _read, checksum
from anonymini.schema import Reject, strict_json

from .corpus import SEED, digest
from .gemma4 import TextTokenizer
from .resources import check_pressure, monitoring, single_job
from .scale import budget
from .train import EPOCHS, _fit

BASE = "google-bert/bert-base-multilingual-cased"
REVISION = "3f076fdb1ab68d5b2880cb87a0886f315b8146f8"
FILES = {
    "config.json": (625, "4d10c2021c6b5fbe8b70698abc6ccc6691dc28d1bae9732f7fa1087782feba7e"),
    "tokenizer.json": (1961828, "f4a4d5bf7301717e261fafbe26e1eb967f6ba4cb3ae0ab7a29f4642ec229f386"),
    "model.safetensors": (
        714290682,
        "876f584f15ebf14887dec17539c114bb99a032e96b9e72507a51c41e205337fc",
    ),
}


def read(name):
    """Use the same bounded, verified bytes for parsing. No pickle or remote code."""
    from huggingface_hub.constants import HF_HUB_CACHE

    default = Path(HF_HUB_CACHE) / ("models--" + BASE.replace("/", "--")) / "snapshots" / REVISION
    root = Path(os.environ.get("ANONYMINI_BASE_MBERT", default))
    size, pin = FILES[name]
    try:
        raw = _read(root / name, size)
    except (OSError, Reject):
        raise Reject("base_checkpoint") from None
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != pin:
        raise Reject("base_checkpoint")
    return raw


class Pieces(TextTokenizer):
    """Keep CLS and SEP. Absolute positions count real tokens even with left padding."""

    def __init__(self):
        self.tokenizer = Tokenizer.from_buffer(read("tokenizer.json"))
        if self.tokenizer.get_vocab_size() != 119547 or [
            self.tokenizer.token_to_id(name) for name in ("[PAD]", "[UNK]", "[CLS]", "[SEP]")
        ] != [0, 100, 101, 102]:
            raise Reject("base_checkpoint")
        self.tokenizer.no_truncation()
        self.tokenizer.enable_padding(direction=PADDING_SIDE, pad_id=0, pad_token="[PAD]")

    def __call__(self, texts, **options):
        batch = super().__call__(texts, **options)
        batch["position_ids"] = (batch["attention_mask"].cumsum(dim=1) - 1).clamp_min_(0)
        return batch


def encoder(config, weights):
    """Load all embeddings and encoder layers, excluding the pooler and pretraining heads."""
    states = {}
    for key, tensor in weights.items():
        if not key.startswith(("bert.embeddings.", "bert.encoder.")):
            continue
        name = (
            key.removeprefix("bert.")
            .replace(".LayerNorm.gamma", ".LayerNorm.weight")
            .replace(".LayerNorm.beta", ".LayerNorm.bias")
        )
        if name in states or tensor.dtype != torch.float32:
            raise Reject("base_checkpoint")
        states[name] = tensor
    model = BertModel(config, add_pooling_layer=False)
    try:
        model.load_state_dict(states, strict=True)
    except RuntimeError:
        raise Reject("base_checkpoint") from None
    return model.requires_grad_(False)


def implementation():
    return {f: checksum(Path(__file__).with_name(f)) for f in ("mbert.py", "gemma4.py")}


class Multilingual(Tagger):
    """LoRA on Q and V in the last three blocks, with the existing bidirectional head."""

    base = BASE
    adapter_format = "anonymini-mbert-cased-bio-v1"
    revision = REVISION
    parameter_count = 177_262_848
    width = 768
    tap = 7
    targets = r"encoder\.layer\.(?:9|10|11)\.attention\.self\.(?:query|value)"

    def __init__(self):
        nn.Module.__init__(self)
        torch.set_num_threads(1)
        self.code = implementation()
        check_pressure()
        self.tokenizer = Pieces()
        config = BertConfig.from_dict(strict_json(read("config.json")))
        backbone = encoder(config, tensors(read("model.safetensors")))
        check_pressure()
        if (
            config.is_decoder
            or sum(p.numel() for p in backbone.parameters()) != self.parameter_count
        ):
            raise Reject("base_checkpoint")
        self._attach(backbone)

    def save(self, directory, experiment):
        if self.code != implementation():
            raise ValueError("challenger implementation changed during fit")
        super().save(directory, {**experiment, "challenger_code": self.code})


class Trial:
    """Bind recovery to both the fixed upstream revision and this implementation."""

    base = BASE

    def __init__(self):
        self.code = implementation()
        self.revision = digest([REVISION, self.code])

    def __call__(self):
        model = Multilingual()
        if model.code != self.code:
            raise ValueError("implementation changed during initialization")
        return model


def load(directory, expected):
    if not expected:
        raise Reject("incompatible_adapter")
    model, meta = _load_checked(directory, expected, Multilingual)
    exp = meta.get("experiment")
    if not isinstance(exp, dict) or exp.get("challenger_code") != model.code:
        raise Reject("incompatible_adapter")
    return model, meta


def fit(output, **recovery):
    if sys.platform == "darwin" and not monitoring():
        raise SystemExit("Set ANONYMINI_MONITOR_SWAP=1 before fitting mBERT on macOS.")
    _fit(
        output,
        EPOCHS,
        None,
        True,
        1,
        Trial(),
        SEED,
        lambda volume: budget(volume, "270m"),
        supplement=True,
        **recovery,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--on-pressure", type=Path)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--resume-sha256")
    args = parser.parse_args()
    with single_job():
        print(
            json.dumps({"base": BASE, "revision": REVISION, "code": implementation()}), flush=True
        )
        fit(**vars(args))


if __name__ == "__main__":
    main()
