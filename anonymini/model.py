"""A local-only Gemma 3 word tagger. It cannot generate any replacement text."""

import hashlib
import importlib.metadata
import os
import re
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load as read_tensors
from safetensors.torch import save_file
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer

from .schema import KINDS, MAX_TOKENS, Reject, Span, checked, strict_json

BASE = "google/gemma-3-270m"
REVISION = "9b0cfec892e2bc2afd938c98eabe4e4a7b1e0ca1"
FORMAT = "anonymini-gemma3-bio-v1"
LABELS = ["O"] + [f"{prefix}-{kind}" for kind in KINDS for prefix in ("B", "I")]
WORD = re.compile(r"\w+|[^\w\s]")
RANK = 8
PADDING_SIDE = "left"
# Names and digests of the local files consumed by the loader. No pickle,
# remote implementation, unpinned auto-download, or resized embeddings.
FILES = {
    "model.safetensors": "abb58eb73aece5163624090d5383c59cbcdb9e9539ec84cb864f74386c4b21d5",
    "config.json": "8983343e5bfbf8e336d222a522a1d781443491e9de2d081b8856f8fd26ab6046",
    "tokenizer.json": "7d4046bf0505a327dd5a0abbb427ecd4fc82f99c2ceaa170bc61ecde12809b0c",
    "tokenizer_config.json": "94b03056ec5831e9021c3e3fe9db682778c4f2d081c4188f1fcb8b90541cf1cf",
    "tokenizer.model": "1299c11d7cf632ef3b4e11937501358ada021bbdf7c47638d13c0ee982f2e79c",
    "added_tokens.json": "50b2f405ba56a26d4913fd772089992252d7f942123cc0a034d96424221ba946",
    "special_tokens_map.json": "2f7b0adf4fb469770bb1490e3e35df87b1dc578246c5e7e6fc76ecf33213a397",
    "generation_config.json": "5f5e01a065c3a4efb169a97bc13dbe5d62031f40a3e7004323daaaff348ec420",
}


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_base(name, revision, files, variable) -> Path:
    from huggingface_hub.constants import HF_HUB_CACHE

    cached = Path(HF_HUB_CACHE) / ("models--" + name.replace("/", "--")) / "snapshots" / revision
    path = Path(os.environ.get(variable, cached))
    if any(not (path / k).is_file() or checksum(path / k) != v for k, v in files.items()) or any(
        (path / x).exists() for x in ("adapter_config.json", "model.safetensors.index.json")
    ):
        raise Reject("base_checkpoint")
    return path


def base_path() -> Path:
    return verified_base(BASE, REVISION, FILES, "ANONYMINI_BASE")


def runtime():
    versions = {
        name: importlib.metadata.version(name)
        for name in ("torch", "transformers", "safetensors", "peft", "tokenizers")
    }
    # CPU wheels may add a local build suffix on Linux.
    versions["torch"] = versions["torch"].removesuffix("+cpu")
    return versions


def words(text):
    return [m.span() for m in WORD.finditer(text)]


def encode_labels(text, spans):
    """Word indices keep a tokenizer piece such as ' €.' from eating the period."""
    labels = []
    offsets = words(text)
    starts = {a for a, _ in offsets}
    ends = {b for _, b in offsets}
    if any(s.start not in starts or s.end not in ends for s in checked(text, spans)):
        raise Reject("alignment")
    for a, _ in offsets:
        entity = next((s for s in spans if s.start <= a < s.end), None)
        tag = "O" if entity is None else ("B-" if a == entity.start else "I-") + entity.kind
        labels.append(LABELS.index(tag))
    return labels


def decode_labels(text, labels):
    offsets = words(text)
    result = []
    previous = "O"
    for (a, b), index in zip(offsets, labels, strict=True):
        tag = LABELS[index]
        if tag != "O":
            kind = tag[2:]
            if tag.startswith("I-") and result and result[-1].kind == kind and previous != "O":
                a = result.pop().start
            result.append(Span(a, b, kind))
        previous = tag
    return checked(text, result)


class Tagger(nn.Module):
    """Adapt the top Q/V projections, then combine mid and late states in both directions."""

    base = BASE
    adapter_format = FORMAT
    revision = REVISION
    parameter_count = 268098176
    width = 640
    tap = 10
    targets = r"layers\.(15|16|17)\.self_attn\.[qv]_proj"
    resolve = staticmethod(base_path)

    def __init__(self):
        super().__init__()
        torch.set_num_threads(min(2, torch.get_num_threads()))
        path = self.resolve()
        options = {"local_files_only": True, "trust_remote_code": False}
        self.tokenizer = AutoTokenizer.from_pretrained(path, **options)
        # Match the 270M recipe explicitly. The 1B config omits padding_side.
        self.tokenizer.padding_side = PADDING_SIDE
        # The text checkpoint carries the "model." prefix. Never silently train
        # a freshly initialized base after a Transformers naming mismatch.
        causal, info = AutoModelForCausalLM.from_pretrained(
            path, use_safetensors=True, dtype=torch.float32, output_loading_info=True, **options
        )
        if (
            any(info.values())
            or sum(p.numel() for p in causal.model.parameters()) != self.parameter_count
        ):
            raise Reject("base_checkpoint")
        self._attach(causal.model)

    def _attach(self, backbone):
        """Share exactly the same trainable head across fixed text backbones."""
        config = LoraConfig(
            r=RANK,
            lora_alpha=16,
            target_modules=self.targets,
            lora_dropout=0.05,
            bias="none",
        )
        self.encoder = get_peft_model(backbone, config)
        if sum(p.requires_grad for p in self.encoder.parameters()) != 12:
            raise Reject("adapter_layers")
        self.project = nn.Sequential(
            nn.Dropout(0.12), nn.Linear(2 * self.width + 5, 160), nn.GELU()
        )
        self.context = nn.GRU(160, 96, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.12), nn.Linear(192, len(LABELS)))

    def forward(self, texts):
        inputs = self.tokenizer(
            texts, padding=True, truncation=False, return_offsets_mapping=True, return_tensors="pt"
        )
        if inputs["input_ids"].shape[1] > MAX_TOKENS:
            raise Reject("size")
        pieces = inputs.pop("offset_mapping").tolist()
        lengths = [len(words(t)) for t in texts]
        if not lengths or min(lengths) == 0 or max(lengths) > MAX_TOKENS:
            raise Reject("size")
        columns = torch.zeros(len(texts), max(lengths), dtype=torch.long)
        shape = torch.zeros(len(texts), max(lengths), 5)
        for i, text in enumerate(texts):
            j = 0
            for k, (a, b) in enumerate(words(text)):
                while j < len(pieces[i]) and pieces[i][j][1] < b:
                    j += 1
                if j >= len(pieces[i]) or pieces[i][j][0] >= b:
                    raise Reject("alignment")
                columns[i, k] = j
                part = text[a:b]
                shape[i, k] = torch.tensor(
                    [
                        part.isupper(),
                        part.istitle(),
                        part.isdigit(),
                        part.isalpha(),
                        a == 0 or text[a - 1].isspace(),
                    ]
                )
        output = self.encoder(**inputs, use_cache=False, output_hidden_states=True)
        parts = []
        for layer in (output.hidden_states[self.tap], output.last_hidden_state):
            features = layer[torch.arange(len(texts)).unsqueeze(1), columns]
            parts.append(nn.functional.layer_norm(features, (self.width,)))
        values = self.project(torch.cat([*parts, shape], dim=-1))
        packed = pack_padded_sequence(values, lengths, batch_first=True, enforce_sorted=False)
        hidden, _ = self.context(packed)
        return self.head(pad_packed_sequence(hidden, batch_first=True)[0])

    @torch.inference_mode()
    def detect(self, text):
        if self.training:
            raise Reject("model")
        logits = self([text])[0]
        if not torch.isfinite(logits).all():
            raise Reject("model")
        return decode_labels(text, logits.argmax(-1).tolist())

    def adapter(self):
        return {name: p for name, p in self.named_parameters() if p.requires_grad}

    def save(self, directory: Path, experiment: dict):
        """Publish the manifest and weights together after both writes succeed."""
        from tempfile import TemporaryDirectory

        directory.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory.parent) as tmp:
            ready = Path(tmp) / "adapter"
            ready.mkdir()
            self._write_adapter(ready, experiment)
            if directory.exists() or directory.is_symlink():
                raise FileExistsError("choose a fresh adapter directory")
            ready.rename(directory)

    def _write_adapter(self, directory: Path, experiment: dict):
        import json

        path = directory / "adapter.safetensors"
        state = {k: v.detach().contiguous() for k, v in self.adapter().items()}
        if not all(torch.isfinite(t).all() for t in state.values()):
            raise Reject("model")
        save_file(state, path)
        manifest = {
            "format": self.adapter_format,
            "base": self.base,
            "revision": self.revision,
            "labels": LABELS,
            "sha256": checksum(path),
            "runtime": runtime(),
            "experiment": experiment,
            "parameters": sum(t.numel() for t in state.values()),
        }
        (directory / "adapter.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n"
        )


def load(directory, *, expected_sha256=None):
    """Only a verified, complete set of trainable tensors can become a detector."""
    return load_with_manifest(directory, expected_sha256=expected_sha256)[0]


def load_with_manifest(directory, *, expected_sha256=None):
    """Return the same bounded manifest used to verify the actual weights."""
    return _load_checked(directory, expected_sha256, Tagger)


def _load_checked(directory, expected_sha256, tagger):
    # Caller selects a fixed implementation. Untrusted metadata cannot select a base.
    root = Path(directory)
    from safetensors import SafetensorError

    try:
        return _load(root, expected_sha256, tagger)
    except Reject:
        raise
    except (KeyError, ValueError, TypeError, OSError, SafetensorError):
        raise Reject("incompatible_adapter") from None


def _read(path: Path, limit: int):
    if not path.is_file() or path.stat().st_size > limit:
        raise Reject("incompatible_adapter")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise Reject("incompatible_adapter")
    return data


def _load(root, expected_sha256, tagger):
    path = root / "adapter.safetensors"
    manifest = root / "adapter.json"
    try:
        meta = strict_json(_read(manifest, 65536))
    except Reject:
        raise Reject("incompatible_adapter") from None
    # Decode the same bounded bytes whose digest was verified, even if a
    # different experiment replaces the directory while Gemma is loading.
    data = _read(path, 16_000_000)
    actual = hashlib.sha256(data).hexdigest()
    if (
        not isinstance(meta, dict)
        or meta["format"] != tagger.adapter_format
        or meta["labels"] != LABELS
        or meta["base"] != tagger.base
        or meta["revision"] != tagger.revision
        or meta["sha256"] != actual
        or (expected_sha256 is not None and expected_sha256 != actual)
        or meta["runtime"] != runtime()
    ):
        raise Reject("incompatible_adapter")
    tensors = read_tensors(data)
    model = tagger()
    params = model.adapter()
    if tensors.keys() != params.keys() or meta["parameters"] != sum(
        p.numel() for p in params.values()
    ):
        raise Reject("incompatible_adapter")
    with torch.no_grad():
        for key, p in params.items():
            value = tensors[key]
            if value.shape != p.shape or value.dtype != p.dtype or not torch.isfinite(value).all():
                raise Reject("incompatible_adapter")
            p.copy_(value)
    return model.eval(), meta
