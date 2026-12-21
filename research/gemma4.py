"""Offline research-only Gemma 4 E2B-it text tagger.

The original checkpoint has about 5.1B stored parameters. The two immutable
embedding tables alone occupy 5.125 GiB in BF16. Load only requested rows
and the text decoder. Never initialize the other modalities or a generator.
"""

import fcntl
import hashlib
import math
import os
import sys
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

# Set before importing tokenizers or transformers even on a direct import.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import torch
from tokenizers import Tokenizer, processors
from torch import nn
from transformers import Gemma4TextConfig, Gemma4TextModel
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding

from anonymini.model import PADDING_SIDE, Tagger, verified_base
from anonymini.schema import MAX_TOKENS, Reject, strict_json

from .resources import check_pressure

BASE = "google/gemma-4-E2B-it"
REVISION = "3e22461f65e89153144f8adb70e3b8c2cc9845a7"
FILES = {
    "config.json": "1b28f3d2c3100f6c594754b81107428bd7b822a7f48272ca681dae9d2ec38330",
    "model.safetensors": "2db5482b20d746879bb3ef79b5203e9075a2e2b98f54ec7c2f281c1477ddc550",
    "tokenizer.json": "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f",
    "tokenizer_config.json": "9f4fec4b1dc6ecddf8f4a92e9caea5971c0e67d81309f3f9066a2bee8c362633",
}
WEIGHTS = "model.safetensors"
PREFIX = "model.language_model."
GROUPS = {
    "model.language_model": 600,
    "model.audio_tower": 751,
    "model.embed_audio": 1,
    "model.vision_tower": 658,
    "model.embed_vision": 1,
}
TABLES = {"embed_tokens": (262144, 1536), "embed_tokens_per_layer": (262144, 8960)}
# These 20 layers reuse K,V from earlier layers. Transformers has no such
# parameters in them. Only these 60 specific text tensors may be ignored.
SHARED = {
    f"layers.{i}.self_attn.{name}.weight"
    for i in range(15, 35)
    for name in ("k_proj", "v_proj", "k_norm")
}
DENSE_ELEMENTS = 1_877_105_955


@dataclass(frozen=True)
class Tensor:
    offset: int
    shape: tuple[int, ...]

    @property
    def size(self):
        return math.prod(self.shape) * 2


def fingerprint(stream):
    stat = os.fstat(stream.fileno())
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def verify_stream(stream, expected):
    """Hash the same descriptor that serves frozen weights and embedding rows."""
    try:
        return _verify_stream(stream, expected)
    except (OSError, ValueError):
        raise Reject("base_checkpoint") from None


def _verify_stream(stream, expected):
    initial = fingerprint(stream)
    stream.seek(0)
    digest = hashlib.sha256()
    buffer = bytearray(4 * 2**20)
    # Sequentially hashing 9.54 GiB on every guarded restart should not
    # displace the host's hot file cache. Enable caching again for training.
    uncached = sys.platform == "darwin" and hasattr(fcntl, "F_NOCACHE")
    # Prefer a non-evicting hint over purging pages another reader could use.
    hint = (
        sys.platform == "linux"
        and hasattr(os, "posix_fadvise")
        and hasattr(os, "POSIX_FADV_NOREUSE")
    )
    if hint:
        os.posix_fadvise(stream.fileno(), 0, initial[2], os.POSIX_FADV_NOREUSE)
    if uncached:
        fcntl.fcntl(stream, fcntl.F_NOCACHE, 1)
    try:
        remaining = initial[2]
        next_check = 0
        while remaining:
            if initial[2] - remaining >= next_check:
                check_pressure()
                next_check += 256 * 2**20
            count = stream.readinto(memoryview(buffer)[:remaining])
            if not count:
                raise Reject("base_checkpoint")
            digest.update(memoryview(buffer)[:count])
            remaining -= count
    finally:
        if uncached and not stream.closed:
            fcntl.fcntl(stream, fcntl.F_NOCACHE, 0)
        if hint and not stream.closed:
            os.posix_fadvise(stream.fileno(), 0, initial[2], os.POSIX_FADV_NORMAL)
    if digest.hexdigest() != expected or initial != fingerprint(stream):
        raise Reject("base_checkpoint")
    return initial


def text_header(stream):
    """Reject missing, overlapping, unexpected or malformed records before allocation."""
    if sys.byteorder != "little":
        raise Reject("base_checkpoint")
    stream.seek(0)
    length = int.from_bytes(stream.read(8), "little")
    if not 0 < length <= 1024 * 1024 or length % 8:
        raise Reject("base_checkpoint")
    try:
        records = strict_json(stream.read(length))
    except Reject as exc:
        raise Reject("base_checkpoint") from exc
    if not isinstance(records, dict):
        raise Reject("base_checkpoint")
    records.pop("__metadata__", None)
    if any(key.count(".") < 2 or not all(key.split(".")) for key in records):
        raise Reject("base_checkpoint")
    if Counter(".".join(key.split(".")[:2]) for key in records) != GROUPS:
        raise Reject("base_checkpoint")
    for record in records.values():
        if not isinstance(record, dict) or set(record) != {"data_offsets", "shape", "dtype"}:
            raise Reject("base_checkpoint")
        positions, shape = record["data_offsets"], record["shape"]
        if (
            not isinstance(positions, list)
            or len(positions) != 2
            or any(type(x) is not int for x in positions)
            or not isinstance(shape, list)
            or len(shape) > 8
        ):
            raise Reject("base_checkpoint")
    offset = 0
    text = {}
    for key, value in sorted(records.items(), key=lambda item: item[1]["data_offsets"][0]):
        dims = tuple(value["shape"])
        field = Tensor(8 + length + offset, dims)
        if (
            value["dtype"] != "BF16"
            or any(type(n) is not int or n <= 0 for n in dims)
            or value["data_offsets"] != [offset, offset + field.size]
        ):
            raise Reject("base_checkpoint")
        offset += field.size
        if key.startswith(PREFIX):
            text[key.removeprefix(PREFIX)] = field
    if 8 + length + offset != fingerprint(stream)[2]:
        raise Reject("base_checkpoint")
    return text


def read_dense(stream, field):
    """One small exact tensor at a time, with no second checkpoint or mmap."""
    if not 0 < field.size <= 40 * 2**20:
        raise Reject("base_checkpoint")
    raw = torch.empty(field.size, dtype=torch.uint8, device="cpu")
    dest = memoryview(raw.numpy())
    try:
        stream.seek(field.offset)
        while dest:
            n = stream.readinto(dest)
            if not n:
                raise Reject("base_checkpoint")
            dest = dest[n:]
    except (OSError, ValueError):
        raise Reject("base_checkpoint") from None
    return raw.view(torch.bfloat16).view(field.shape).float()


class FrozenProjection(nn.Module):
    """Upcast a frozen matrix per use. No disk copy or untrusted memory mapping."""

    def __init__(self, stream, identity, field, lock=None):
        super().__init__()
        if len(field.shape) != 2 or min(field.shape) <= 0 or field.size > 40 * 2**20:
            raise Reject("base_checkpoint")
        self.stream, self.identity, self.field = stream, identity, field
        self.lock = lock or threading.Lock()
        self.out_features, self.in_features = field.shape

    def forward(self, x):
        # Retaining matrices for gradients defeats streaming. Only a frozen
        # prefix with no incoming gradient can use these modules.
        if (
            x.requires_grad
            or x.device.type != "cpu"
            or x.dtype != torch.float32
            or x.ndim < 2
            or x.size(-1) != self.in_features
        ):
            raise Reject("model")
        try:
            with self.lock:
                if fingerprint(self.stream) != self.identity:
                    raise Reject("base_checkpoint")
                weight = read_dense(self.stream, self.field)
                if fingerprint(self.stream) != self.identity:
                    raise Reject("base_checkpoint")
        except (OSError, ValueError):
            raise Reject("base_checkpoint") from None
        return nn.functional.linear(x, weight)


class RowLookup(nn.Module):
    """The two immutable scaled Gemma embedding tables, read only by row ID."""

    def __init__(self, stream, identity, field, scale):
        super().__init__()
        self.stream = stream
        self.identity = identity
        self.offset = field.offset
        self.num_embeddings, self.embedding_dim = field.shape
        self.scale = scale

    def forward(self, input_ids):
        try:
            return self._load_rows(input_ids)
        except Reject:
            raise
        except (OSError, ValueError):
            raise Reject("base_checkpoint") from None

    def _load_rows(self, input_ids):
        if (
            input_ids.device.type != "cpu"
            or input_ids.dtype != torch.long
            or input_ids.ndim != 2
            or not 1 <= input_ids.size(0) <= 8
            or not 1 <= input_ids.size(1) <= MAX_TOKENS
        ):
            raise Reject("size")
        indices, restore = input_ids.flatten().unique(sorted=True, return_inverse=True)
        if indices[0] < 0 or indices[-1] >= self.num_embeddings:
            raise Reject("base_checkpoint")
        width = self.embedding_dim * 2
        if fingerprint(self.stream) != self.identity:
            raise Reject("base_checkpoint")
        rows = bytearray()
        for i in indices.tolist():
            consumed = 0
            while consumed < width:
                row = os.pread(
                    self.stream.fileno(), width - consumed, self.offset + i * width + consumed
                )
                if not row:
                    raise Reject("base_checkpoint")
                rows.extend(row)
                consumed += len(row)
        if fingerprint(self.stream) != self.identity:
            raise Reject("base_checkpoint")
        matrix = torch.frombuffer(rows, dtype=torch.bfloat16).reshape(-1, self.embedding_dim)
        selected = matrix.index_select(0, restore)
        return selected.view(*input_ids.shape, self.embedding_dim).float() * self.scale


def blueprint(config):
    config.use_cache = False
    config._attn_implementation = "sdpa"
    # Build only shapes first. The rotary frequencies are nonpersistent buffers,
    # so initialize them explicitly on the CPU after leaving the meta device.
    with torch.device("meta"):
        model = Gemma4TextModel(config)
    model.rotary_emb = Gemma4TextRotaryEmbedding(config, device="cpu")
    return model


def decoder(config, stream, identity, fields, *, stream_prefix=True):
    """All E2B runs use the streamed prefix. The dense path is a tiny test oracle."""
    model = blueprint(config)
    for name, shape in TABLES.items():
        embedding = getattr(model, name)
        field = fields.get(name + ".weight")
        if field is None or tuple(embedding.weight.shape) != shape or field.shape != shape:
            raise Reject("base_checkpoint")
        setattr(model, name, RowLookup(stream, identity, field, embedding.scalar_embed_scale))
    shapes = model.state_dict()
    if (
        fields.keys() != set(shapes) | SHARED | {k + ".weight" for k in TABLES}
        or any(fields[name].shape != tuple(tensor.shape) for name, tensor in shapes.items())
        or sum(t.numel() for t in shapes.values()) != DENSE_ELEMENTS
    ):
        raise Reject("base_checkpoint")
    # The final three layers contain all LoRA targets. Keep them resident
    # and leave PEFT's parameter layout, precision and gradients untouched.
    if stream_prefix:
        if len(model.layers) <= 3:
            raise Reject("base_checkpoint")
        lock = threading.Lock()
        for i, layer in enumerate(model.layers[:-3]):
            for name, module in list(layer.named_modules()):
                if type(module) is nn.Linear and module.bias is None:
                    key = f"layers.{i}.{name}.weight"
                    layer.set_submodule(
                        name, FrozenProjection(stream, identity, fields[key], lock), strict=True
                    )
                    del shapes[key]
    loaded = {}
    for i, name in enumerate(shapes):
        if i % 16 == 0:
            check_pressure()
        loaded[name] = read_dense(stream, fields[name])
    model.load_state_dict(loaded, assign=True, strict=True)
    if identity != fingerprint(stream) or any(
        t.device.type != "cpu" for t in (*model.parameters(), *model.buffers())
    ):
        raise Reject("base_checkpoint")
    return model.requires_grad_(False)


class TextTokenizer:
    """Use the pinned vocabulary with one BOS and no instruction or response template."""

    padding_side = PADDING_SIDE

    def __init__(self, path: Path):
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        if (
            self.tokenizer.get_vocab_size() != TABLES["embed_tokens"][0]
            or self.tokenizer.token_to_id("<bos>") != 2
            or self.tokenizer.token_to_id("<pad>") != 0
        ):
            raise Reject("base_checkpoint")
        self.tokenizer.no_truncation()
        self.tokenizer.post_processor = processors.TemplateProcessing(
            single="<bos> $A", special_tokens=[("<bos>", 2)]
        )
        self.tokenizer.enable_padding(direction=PADDING_SIDE, pad_id=0, pad_token="<pad>")

    def __call__(self, texts, *, padding, truncation, return_offsets_mapping, return_tensors):
        if (padding, truncation, return_offsets_mapping, return_tensors) != (
            True,
            False,
            True,
            "pt",
        ):
            raise Reject("model")
        encoded = self.tokenizer.encode_batch(texts)
        if not encoded or len(encoded[0].ids) > MAX_TOKENS:
            raise Reject("size")
        return {
            "input_ids": torch.tensor([item.ids for item in encoded]),
            "attention_mask": torch.tensor([item.attention_mask for item in encoded]),
            "offset_mapping": torch.tensor([item.offsets for item in encoded]),
        }


class E2B(Tagger):
    """LoRA on Q/O in the top three KV-sharing layers. Preserves the BIO head."""

    base = BASE
    adapter_format = "anonymini-gemma4-e2b-bio-v1"
    revision = REVISION
    parameter_count = 4_647_449_891  # text tensors in the original file, including redundant KV
    width = 1536
    tap = 19
    targets = r"layers\.(32|33|34)\.self_attn\.[qo]_proj"

    @staticmethod
    def resolve():
        return verified_base(
            BASE, REVISION, {k: v for k, v in FILES.items() if k != WEIGHTS}, "ANONYMINI_BASE_E2B"
        )

    def __init__(self):
        nn.Module.__init__(self)
        torch.set_num_threads(1)
        check_pressure()
        path = self.resolve()
        if not (path / WEIGHTS).is_file():
            raise Reject("base_checkpoint")
        self.tokenizer = TextTokenizer(path)
        config = Gemma4TextConfig.from_dict(
            strict_json((path / "config.json").read_bytes())["text_config"]
        )
        try:
            stream = (path / WEIGHTS).open("rb")
        except OSError:
            raise Reject("base_checkpoint") from None
        try:
            if fingerprint(stream)[2] != 10_246_621_918:
                raise Reject("base_checkpoint")
            identity = verify_stream(stream, FILES[WEIGHTS])
            fields = text_header(stream)
            if sum(f.size for f in fields.values()) != 2 * self.parameter_count:
                raise Reject("base_checkpoint")
            backbone = decoder(config, stream, identity, fields)
            if (
                len(backbone.layers) != 35
                or sum(p.numel() for p in backbone.parameters()) > 260_000_000
            ):
                raise Reject("base_checkpoint")
            self._attach(backbone)
            self._stream = stream
        except BaseException:
            stream.close()
            raise

    def close(self):
        self._stream.close()

    def __del__(self):
        if (stream := self.__dict__.get("_stream")) is not None:
            stream.close()
