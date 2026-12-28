"""Replay public fixtures offline. Only pinned fictional text can be displayed."""

import hashlib
import os
from contextlib import nullcontext
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory

from anonymini.__main__ import _Once, _Parser
from anonymini.audit import validate_envelope
from anonymini.pipeline import draft
from anonymini.schema import MAX_BYTES, Reject, parse, strict_json
from evaluation.hardware import python_version

from .infer import (
    adapter_files,
    directory,
    model_arguments,
    model_session,
    open_directory,
    regular_bytes,
    validate_arguments,
    write_result,
)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = "4fdbb3ea94110f3cf8c5935ba1fb9b14b56ecb704e6c055c886f07324b82bf99"


def checked(path, expected, limit=MAX_BYTES, *, parent=None):
    try:
        data = regular_bytes(path, limit, parent=parent)
    except (OSError, ValueError):
        raise ValueError("unreadable fixture") from None
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("fixture changed")
    return data


def _verify_tree(expected, directory, *, root=True):
    """Walk the rebuilt inventory and open each child relative to its checked parent."""
    allowed = {p.name for p in expected.iterdir()}
    if root:
        allowed.update({".cache", ".git", ".gitattributes"})
    if any(entry not in allowed for entry in os.listdir(directory)):
        raise ValueError("unexpected dataset layout")
    for p in expected.iterdir():
        if p.is_dir():
            with open_directory(p.name, parent=directory) as child:
                _verify_tree(p, child, root=False)
        else:
            checked(
                p.name,
                hashlib.sha256(p.read_bytes()).hexdigest(),
                p.stat().st_size,
                parent=directory,
            )


def examples(root=ROOT):
    cases = strict_json(checked(root / "research/verification.json", EXAMPLES))
    for name, expected in cases.items():
        if "input" in expected:
            data = expected["input"]
        else:
            path = root / "examples" / f"{name}.json"
            data = strict_json(checked(path, expected["sha256"]))
        yield name, data, parse(data), expected


def replay(detector=None, *, show=False, root=ROOT, check=lambda: None):
    return _replay(list(examples(root)), detector, show, check)


def _replay(cases, detector, show, check):
    """Compare exact text or an exact refusal, allowing only speaker IDs to vary."""
    mismatches = []
    count = 0
    speakers = set()
    for name, data, view, expected in cases:
        if detector is None and "validation_id" in expected:
            continue
        check()
        count += 1
        try:
            result = draft(view, detector)
        except Reject as exc:
            if str(exc) not in {
                "age",
                "ambiguous",
                "amount",
                "conflict",
                "date",
                "ineligible",
                "instruction",
                "meaning",
                "obfuscated",
                "recognition",
                "residual",
                "unsafe_markup",
                "unsafe_unicode",
                "unsupported_detail",
            }:
                raise
            match = str(exc) == expected.get("withhold")
        else:
            texts = validate_envelope(view, result)
            current = {t["speaker"] for t in result["turns"]}
            if speakers & current:
                raise ValueError("speaker ID reused")
            speakers.update(current)
            match = texts == expected.get("turns")
        if not match:
            mismatches.append(name)
        if show:
            # Never echo the result on a mismatch or print a value from an unchecked file.
            target = expected.get("turns") or {"withhold": expected["withhold"]}
            write_result({"example": name, "input": data, "expected": target, "matched": match})
    return {"matched": count - len(mismatches), "total": count, "mismatches": mismatches}


def verify_dataset(directory, *, code_revision=None, adapter=None):
    """Independently rebuild every published split and its card. Ignore local Hub metadata."""
    from . import supplement
    from .corpus import serialized
    from .pack import dataset_binding, stage
    from .review import TRAIN_REVIEW, VALIDATION_REVIEW

    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("missing dataset")
    if adapter is not None:
        if adapter.is_symlink() or not adapter.is_dir():
            raise ValueError("missing adapter")
        for name in ("dataset.json", "adapter.json", "adapter.safetensors"):
            item = adapter / name
            if item.is_symlink() or not item.is_file():
                raise ValueError("missing or non-regular adapter file")
    with TemporaryDirectory() as root:
        output = Path(root) / "expanded"
        options = {} if code_revision is None else {"card_revision": code_revision}
        ids = stage(output, supplement=True, **options)
        dataset = output / "dataset"
        # A Hub checkout can add its own local version-control and cache metadata.
        # Only matching payload files are verified. Unknown paths never get opened.
        try:
            with open_directory(directory) as parent:
                _verify_tree(dataset, parent)
        except OSError:
            raise ValueError("unexpected dataset layout") from None
        if adapter is not None:
            reference = dataset_binding(dataset, ids)
            payload = (serialized(reference) + "\n").encode()
            try:
                with open_directory(adapter) as model:
                    checked(
                        "dataset.json",
                        hashlib.sha256(payload).hexdigest(),
                        len(payload),
                        parent=model,
                    )
            except OSError:
                raise ValueError("unreadable dataset link") from None
            # The expanded default split also includes 6,480 paragraphs
            # reviewed separately from the original training material.
            receipts = strict_json((dataset / "review.json").read_bytes())["receipts"]
            source = supplement.lineage()
            if receipts.get(supplement.LEDGER.name) != source["files"][supplement.LEDGER.name]:
                raise ValueError("supplement review mismatch")
            return {
                **reference["default_fit"],
                "supplement": source,
                "review_sha256": receipts[TRAIN_REVIEW.name],
                "validation_review_sha256": receipts[VALIDATION_REVIEW.name],
            }
    return None


def verify(args):
    python_version()
    validate_arguments(args, optional=True)
    code_revision = getattr(args, "code_revision", None)
    if code_revision is not None and args.dataset is None:
        raise Reject("arguments")
    cases = list(examples())
    paired = args.adapter is not None and args.dataset is not None
    source = adapter_files(args.adapter, paired=True) if paired else nullcontext(args.adapter)
    with source as adapter:
        expected_fit = None
        if args.dataset is not None:
            expected_fit = verify_dataset(
                args.dataset, code_revision=code_revision, adapter=adapter
            )
        if adapter is None:
            result = _replay(cases, None, args.show, lambda: None)
        else:
            local = copy(args)
            local.adapter = adapter
            with model_session(local, expected_fit=expected_fit, regular_files=True) as (
                detector,
                check,
            ):
                result = _replay(cases, detector, args.show, check)
    result["method"] = args.size or "rules"
    result["dataset_verified"] = args.dataset is not None
    return result


def main():
    parser = _Parser(prog="python -m research.verify", allow_abbrev=False)
    model_arguments(parser)
    parser.add_argument(
        "--show", action="store_true", help="show fixed fictional inputs and targets"
    )
    parser.add_argument(
        "--dataset", type=directory, action=_Once, help="check expanded dataset directory"
    )
    parser.add_argument(
        "--code-revision",
        action=_Once,
        help="trusted source commit for dataset links in a source archive",
    )
    try:
        try:
            args = parser.parse_args()
        except SystemExit as exc:
            return 0 if exc.code == 0 else 2
        result = verify(args)
    except (Exception, SystemExit):
        result = {"status": "verification_failed"}
    try:
        write_result(result)
    except (OSError, AttributeError, UnicodeError, ValueError):
        return 2
    if "mismatches" not in result:
        return 2
    return 1 if result["mismatches"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
