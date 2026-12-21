"""One offline Qwen3.5 text comparison with the expanded Gemma training recipe.

Research only. Read the exact cached upstream weights, skip vision and
multi-token prediction, and keep the billion-byte token table on disk.
"""

import argparse
import fcntl
import hashlib
import json
import math
import os
import resource
import sys
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import torch
from tokenizers import Tokenizer
from torch import nn
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5TextConfig,
    Qwen3_5TextModel,
    Qwen3_5TextRotaryEmbedding,
)

from anonymini.model import PADDING_SIDE, Tagger, _load_checked, _read, checksum
from anonymini.schema import Reject, strict_json

from .corpus import SEED, digest
from .gemma4 import (
    RowLookup,
    Tensor,
    TextTokenizer,
    fingerprint,
    read_dense,
    verify_stream,
)
from .resources import check_pressure, monitoring, single_job
from .scale import budget
from .train import EPOCHS, _fit

BASE = "Qwen/Qwen3.5-2B-Base"
REVISION = "b1485b2fa6dfa1287294f269f5fb618e03d52d7c"
WEIGHTS = "model.safetensors-00001-of-00001.safetensors"
# Pin the published SHA-256 of file contents. The Hub cache also uses a distinct Xet hash.
WEIGHT_SHA = "928acbf11878c32185bbd863514d191769285065ab9ea14fbfe431303f5fdf2d"
HEADER_SHA = "ccba2c1f645fe59268f89ee7ea552e02ce6bf0c8a087bf332fb0e3bd99bfee9d"
PREFIX = "model.language_model."
ELEMENTS = 1_881_825_088
BYTES = 4_548_221_488
FILES = {
    "config.json": (2908, "ed1c1723241f23f7f4e23430759cbd7dcfb4103cbdfe052bfe7626b57c2615b4"),
    "tokenizer.json": (
        12807196,
        "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927",
    ),
}


def settings():
    from huggingface_hub.constants import HF_HUB_CACHE

    default = Path(HF_HUB_CACHE) / ("models--" + BASE.replace("/", "--")) / "snapshots" / REVISION
    root = Path(os.environ.get("ANONYMINI_BASE_QWEN", default))
    data = {}
    try:
        for name, (size, pin) in FILES.items():
            if not (root / name).is_file():
                raise Reject("base_checkpoint")
            with (root / name).open("rb") as stream:
                raw = stream.read(size + 1)
            if len(raw) != size or hashlib.sha256(raw).hexdigest() != pin:
                raise Reject("base_checkpoint")
            data[name] = raw
    except OSError:
        raise Reject("base_checkpoint") from None
    return root, data


class QwenTokenizer(TextTokenizer):
    """Use untemplated text and the base tokenizer's native offsets. No BOS."""

    def __init__(self, raw):
        self.tokenizer = Tokenizer.from_str(raw.decode("utf-8"))
        if (
            self.tokenizer.get_vocab_size() != 248066
            or self.tokenizer.token_to_id("<|endoftext|>") != 248044
        ):
            raise Reject("base_checkpoint")
        self.tokenizer.no_truncation()
        self.tokenizer.enable_padding(
            direction=PADDING_SIDE, pad_id=248044, pad_token="<|endoftext|>"
        )

    def __call__(self, texts, **options):
        if not texts or any(not text for text in texts):
            raise Reject("size")
        batch = super().__call__(texts, **options)
        if any(len(row) == 0 for row in batch["offset_mapping"]):
            raise Reject("size")
        # Byte-level tokens can report the same final character twice. The
        # causal head must see the last byte before it classifies that word.
        offsets = batch["offset_mapping"]
        ends = offsets[:, :-1, 1]
        ends.copy_(torch.minimum(ends, offsets[:, 1:, 0]))
        return batch


def fields(stream):
    """Only the pinned mixed-precision tensor layout may drive reads or allocations."""
    stream.seek(0)
    if sys.byteorder != "little" or int.from_bytes(stream.read(8), "little") != 76648:
        raise Reject("base_checkpoint")
    raw = stream.read(76648)
    if hashlib.sha256(raw).hexdigest() != HEADER_SHA:
        raise Reject("base_checkpoint")
    result = {}
    for key, entry in strict_json(raw).items():
        if key.startswith(PREFIX):
            start, stop = entry["data_offsets"]
            dims = tuple(entry["shape"])
            dtype = entry["dtype"]
            size = {"BF16": 2, "F32": 4}[dtype] * math.prod(dims)
            if stop - start != size or start < 0 or stop + 76656 > BYTES:
                raise Reject("base_checkpoint")
            result[key.removeprefix(PREFIX)] = (Tensor(76656 + start, dims), dtype)
    if len(result) != 320 or sum(math.prod(t.shape) for t, _ in result.values()) != ELEMENTS:
        raise Reject("base_checkpoint")
    return result


def read_tensor(stream, field, dtype):
    if dtype == "BF16":
        return read_dense(stream, field)
    # The original delta-rule log decay and norm vectors are FP32.
    if dtype != "F32" or len(field.shape) != 1 or not 1 <= field.shape[0] <= 128:
        raise Reject("base_checkpoint")
    remaining = 4 * field.shape[0]
    raw = bytearray()
    try:
        while remaining:
            part = os.pread(stream.fileno(), remaining, field.offset + len(raw))
            if not part:
                raise Reject("base_checkpoint")
            raw.extend(part)
            remaining -= len(part)
    except (OSError, ValueError):
        raise Reject("base_checkpoint") from None
    return torch.frombuffer(raw, dtype=torch.float32).reshape(field.shape)


@contextmanager
def one_pass(stream):
    """Read decoder matrices once, then restore caching for embedding lookups."""
    mac = sys.platform == "darwin" and hasattr(fcntl, "F_NOCACHE")
    if mac:
        fcntl.fcntl(stream.fileno(), fcntl.F_NOCACHE, 1)
    elif (
        sys.platform == "linux"
        and hasattr(os, "posix_fadvise")
        and hasattr(os, "POSIX_FADV_NOREUSE")
    ):
        os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_NOREUSE)
    try:
        yield
    finally:
        if mac:
            fcntl.fcntl(stream.fileno(), fcntl.F_NOCACHE, 0)
        elif (
            sys.platform == "linux"
            and hasattr(os, "posix_fadvise")
            and hasattr(os, "POSIX_FADV_NOREUSE")
        ):
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_NORMAL)


def check_load():
    """Check RAM during tensor conversion. The operation's caller owns its output disk."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if peak / (2**20 if sys.platform == "darwin" else 1024) > 9216:
        raise SystemExit("Qwen load exceeds the memory budget")
    check_pressure()


def decoder(config, stream, identity, tensors):
    config.use_cache = False
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Qwen3_5TextModel(config)
    model.rotary_emb = Qwen3_5TextRotaryEmbedding(config=config)
    shapes = model.state_dict()
    if shapes.keys() != tensors.keys() or any(
        tensors[k][0].shape != tuple(v.shape) for k, v in shapes.items()
    ):
        raise Reject("base_checkpoint")
    table, dtype = tensors["embed_tokens.weight"]
    if dtype != "BF16":
        raise Reject("base_checkpoint")
    model.embed_tokens = RowLookup(stream, identity, table, 1.0)
    # Convert one matrix at a time. Only 1.37B decoder elements stay resident.
    loaded = {}
    for index, name in enumerate(model.state_dict()):
        if index % 12 == 0:
            check_load()
        loaded[name] = read_tensor(stream, *tensors[name])
    model.load_state_dict(loaded, assign=True, strict=True)
    if fingerprint(stream) != identity or any(
        p.device.type != "cpu" for p in (*model.parameters(), *model.buffers())
    ):
        raise Reject("base_checkpoint")
    return model.requires_grad_(False)


def implementation():
    return {f: checksum(Path(__file__).with_name(f)) for f in ("qwen.py", "gemma4.py")}


class Qwen(Tagger):
    """LoRA on attention input/output in the last three hybrid blocks."""

    base = BASE
    adapter_format = "anonymini-qwen35-2b-bio-v1"
    revision = REVISION
    parameter_count = ELEMENTS
    width = 2048
    tap = 13
    targets = (
        r"layers\.(?:2[12]\.linear_attn\.(?:in_proj_qkv|out_proj)"
        r"|23\.self_attn\.[qo]_proj)"
    )

    def __init__(self):
        nn.Module.__init__(self)
        torch.set_num_threads(1)
        self.code = implementation()
        check_pressure()
        root, data = settings()
        self.tokenizer = QwenTokenizer(data["tokenizer.json"])
        config = Qwen3_5TextConfig.from_dict(strict_json(data["config.json"])["text_config"])
        try:
            if not (root / WEIGHTS).is_file():
                raise Reject("base_checkpoint")
            stream = (root / WEIGHTS).open("rb")
        except OSError:
            raise Reject("base_checkpoint") from None
        try:
            if fingerprint(stream)[2] != BYTES:
                raise Reject("base_checkpoint")
            identity = verify_stream(stream, WEIGHT_SHA)
            with one_pass(stream):
                backbone = decoder(config, stream, identity, fields(stream))
            if (
                len(backbone.layers) != 24
                or sum(p.numel() for p in backbone.parameters()) != 1_373_265_728
            ):
                raise Reject("base_checkpoint")
            self._attach(backbone)
            self._stream = stream
        except OSError:
            stream.close()
            raise Reject("base_checkpoint") from None
        except BaseException:
            stream.close()
            raise

    def save(self, directory, experiment):
        if self.code != implementation():
            raise ValueError("challenger implementation changed during fit")
        super().save(directory, {**experiment, "challenger_code": self.code})

    def close(self):
        self._stream.close()

    def __del__(self):
        if (stream := self.__dict__.get("_stream")) is not None:
            stream.close()


class Trial:
    """Include the two additional files in the shared fit's recovery identity.

    The original recipe also binds expanded.py for every extended-data fit.
    Keep that file unchanged through recovery even for the Qwen comparison.
    """

    base = BASE
    adapter_format = Qwen.adapter_format

    def __init__(self, *, loading=False):
        self.code = implementation()
        self.revision = REVISION if loading else digest([REVISION, self.code])
        self.model = None

    def close(self):
        if self.model is not None:
            self.model.close()
            self.model = None

    def __call__(self):
        model = Qwen()
        if model.code != self.code:
            model.close()
            raise ValueError("implementation changed during initialization")
        self.model = model
        return model


def compatible(meta, code):
    exp = meta.get("experiment") if isinstance(meta, dict) else None
    return isinstance(exp, dict) and exp.get("challenger_code") == code


def load(directory, expected):
    if not expected:
        raise Reject("incompatible_adapter")
    try:
        meta = strict_json(_read(Path(directory) / "adapter.json", 65536))
    except (OSError, Reject):
        raise Reject("incompatible_adapter") from None
    if not compatible(meta, implementation()):
        raise Reject("incompatible_adapter")
    trial = Trial(loading=True)
    try:
        model, meta = _load_checked(directory, expected, trial)
    except BaseException:
        trial.close()
        raise
    if not compatible(meta, model.code):
        model.close()
        raise Reject("incompatible_adapter")
    return model, meta


def fit(output, **recovery):
    if sys.platform == "darwin" and not monitoring():
        raise SystemExit("Set ANONYMINI_MONITOR_SWAP=1 before fitting Qwen on macOS.")
    trial = Trial()
    try:
        # Share the original 11 GiB training cap and output volume check.
        # Do not change the code pinned by the other four-epoch runs.
        _fit(
            output,
            EPOCHS,
            None,
            True,
            1,
            trial,
            SEED,
            lambda volume: budget(volume, "e2b"),
            supplement=True,
            **recovery,
        )
    finally:
        trial.close()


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
