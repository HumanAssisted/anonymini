"""One fictional view through a pinned local research adapter. Run from the checkout."""

import io
import json
import os
import re
import stat
import sys
from contextlib import contextmanager
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory

from anonymini.__main__ import _Once, _Parser, _quiet_dependencies, _text_view
from anonymini.pipeline import draft
from anonymini.rules import screen_view
from anonymini.schema import LANGUAGES, MAX_BYTES, Reject, parse, strict_json
from evaluation.hardware import python_version


def directory(text):
    if not text.strip():
        raise Reject("arguments")
    return Path(text)


def write_result(result):
    """A single UTF-8 line even in a C locale. A broken pipe is a delivery failure."""
    line = json.dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n"
    if isinstance(sys.stdout, io.StringIO):
        sys.stdout.write(line)
        return
    raw = memoryview(line.encode())
    fd = sys.stdout.fileno()
    while raw:
        n = os.write(fd, raw)
        if not n:
            raise OSError("output closed")
        raw = raw[n:]


GEMMA = ("270m", "1b", "e2b")
MODELS = (*GEMMA, "qwen2b", "mbert")
CONTINUATIONS = (*GEMMA, "mbert")
DISK_BACKED = ("e2b", "qwen2b")


def model_arguments(parser, *, continuation=False):
    parser.add_argument("--size", action=_Once, choices=CONTINUATIONS if continuation else MODELS)
    parser.add_argument("--adapter", type=directory, action=_Once, help="local adapter directory")
    parser.add_argument("--expected-sha256", action=_Once, help="trusted adapter digest")


def validate_arguments(args, *, optional=False):
    fields = (args.adapter, args.size, args.expected_sha256)
    if optional and all(v is None for v in fields):
        return
    if (
        not isinstance(args.adapter, Path)
        or args.size not in MODELS
        or not isinstance(args.expected_sha256, str)
        or not re.fullmatch("[0-9a-f]{64}", args.expected_sha256)
    ):
        raise Reject("arguments")


# Use an opened directory for every component below the selected root.
# A local Hub checkout must materialize the model payload as regular files.
READ_FLAGS = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | getattr(os, "O_NOCTTY", 0)


@contextmanager
def open_directory(name, *, parent=None):
    fd = os.open(name, READ_FLAGS | os.O_DIRECTORY, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def regular_bytes(name, limit, *, parent=None):
    fd = os.open(name, READ_FLAGS, dir_fd=parent)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
            raise ValueError("expected bounded regular file")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            data = stream.read(info.st_size + 1)
        if len(data) != info.st_size or os.fstat(fd).st_size != info.st_size:
            raise ValueError("file changed")
        return data
    finally:
        os.close(fd)


def _snapshot(source, destination, *, paired=False):
    """Copy one complete, bounded adapter out of the same directory descriptor."""
    files = [("adapter.json", 65536), ("adapter.safetensors", 16_000_000)]
    if paired:
        files.append(("dataset.json", 4096))
    try:
        with open_directory(source) as parent:
            for name, limit in files:
                data = regular_bytes(name, limit, parent=parent)
                with (destination / name).open("xb") as out:
                    out.write(data)
    except (OSError, ValueError):
        raise Reject("incompatible_adapter") from None


@contextmanager
def adapter_files(source, *, paired=False):
    """Bind the manifest and weights before validating or reopening either file."""
    with TemporaryDirectory(prefix="anonymini-check-") as root:
        directory = Path(root)
        _snapshot(source, directory, paired=paired)
        yield directory


def _match_fit(meta, expected):
    fit = meta.get("experiment") if isinstance(meta, dict) else None
    if not isinstance(fit, dict) or any(fit.get(key) != value for key, value in expected.items()):
        raise Reject("dataset_mismatch")
    return fit


def load_pinned(args, *, regular_files=True, expected_fit=None):
    """Only the operator may select the model. Never dispatch from file content."""
    validate_arguments(args)
    if regular_files is not True:
        raise Reject("arguments")
    with adapter_files(args.adapter) as directory:
        local = copy(args)
        local.adapter = directory
        if expected_fit is not None:
            from .pack import clean_progress, clean_recipe

            meta = strict_json((directory / "adapter.json").read_bytes())
            fit = _match_fit(meta, expected_fit)
            clean_recipe(meta)
            clean_progress(fit)
        return _load(local)


def _load(args):
    if args.size == "qwen2b":
        from .qwen import check_load, load

        model, meta = load(args.adapter, args.expected_sha256)
        try:
            check_load()
        except BaseException:
            model.close()
            raise
        return model, meta

    if args.size == "mbert":
        from anonymini.model import _read

        from .mbert import implementation, load

        # Reject stale training code before allocating the encoder. The
        # loader also rechecks the exact manifest used to decode the weights.
        try:
            meta = strict_json(_read(args.adapter / "adapter.json", 65536))
        except (Reject, OSError):
            raise Reject("incompatible_adapter") from None
        fit = meta.get("experiment") if isinstance(meta, dict) else None
        if not isinstance(fit, dict) or fit.get("challenger_code") != implementation():
            raise Reject("incompatible_adapter")
        return load(args.adapter, args.expected_sha256)

    from .expanded import load_experiment

    return load_experiment(args.size, args.adapter, args.expected_sha256)


@contextmanager
def model_session(args, *, expected_fit=None, regular_files=True):
    """For a standalone CLI process. Do not mutate BLAS settings in an embedding host."""
    validate_arguments(args)
    if expected_fit is not None:
        from .supplement import lineage

        source = lineage()
        keys = {"train_sha256", "validation_sha256", "review_sha256", "validation_review_sha256"}
        if (
            not isinstance(expected_fit, dict)
            or expected_fit.keys() != keys | {"supplement"}
            or expected_fit["supplement"] != source
            or not all(
                isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)
                for value in (expected_fit[key] for key in keys)
            )
        ):
            raise Reject("dataset_mismatch")
        expected_fit = {**expected_fit, "supplement": source}
    python_version()
    from .resources import THREADS, check_pressure, single_job

    for name in THREADS:
        os.environ[name] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    with _quiet_dependencies(), single_job():
        from evaluation.report import pin_replay

        pin_replay()
        # Unlike a fit, replay does not reserve any checkpoint space.
        check_pressure()
        instance, meta = load_pinned(args, regular_files=regular_files, expected_fit=expected_fit)
        try:
            if expected_fit is not None:
                # Check the very same manifest decoded with the pinned weights.
                _match_fit(meta, expected_fit)
            check_pressure()
            yield instance, check_pressure
            check_pressure()
        finally:
            if args.size in DISK_BACKED:
                instance.close()


class Monitored:
    """Stop between turns on resource pressure, without returning a partial view."""

    def __init__(self, detector, check):
        self.detector, self.check = detector, check

    def detect(self, text):
        self.check()
        return self.detector.detect(text)


def input_options(args):
    python_version()
    validate_arguments(args)
    if args.text is not None and args.text not in LANGUAGES:
        raise Reject("language")


def response(args, raw):
    input_options(args)
    if len(raw) > MAX_BYTES:
        raise Reject("size")
    view = _text_view(raw, args.text) if args.text is not None else parse(strict_json(raw))
    screen_view(view)
    with model_session(args) as (detector, check):
        return draft(view, Monitored(detector, check))


def main():
    parser = _Parser(prog="python -m research.infer", allow_abbrev=False)
    model_arguments(parser)
    parser.add_argument(
        "--text", action=_Once, metavar="en|sv|es", help="one speaker, LF paragraphs"
    )
    try:
        try:
            args = parser.parse_args()
        except SystemExit as exc:
            return 0 if exc.code == 0 else 2
        input_options(args)
        result = response(args, sys.stdin.buffer.read(MAX_BYTES + 1))
    except Reject as exc:
        result = {"status": "abstain", "reason": str(exc)}
    except (Exception, SystemExit):
        result = {"status": "abstain", "reason": "unavailable"}
    try:
        write_result(result)
    except (OSError, AttributeError, UnicodeError, ValueError):
        return 2
    return 0 if result["status"] == "review" else 2


if __name__ == "__main__":
    raise SystemExit(main())
