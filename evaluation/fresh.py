"""Second, separately frozen fictional comparison after the original 240 retired.

The primary contrast is multilingual BERT, paired examples plus reason supervision,
vs. one isolated Gemini 4 Neon XHigh response per view. Use seed 1729, the final
matched continuation and the standard greedy pipeline. All other arms are
descriptive. Require the lower two-sided 95% paired cluster bound on joint
success to exceed zero and no additional observed violations for a win here.
This is a challenge sample, not a population privacy or reidentification estimate.
"""

import argparse
import re
from pathlib import Path

from anonymini.__main__ import _Once
from anonymini.schema import LANGUAGES, strict_json
from research.infer import CONTINUATIONS, model_arguments, validate_arguments

from . import challengers, frontier
from .diagnostics import result_path, write_new

DATA = Path(__file__).with_name("fresh-contrast.jsonl")
DATA_SHA = "46538f51313ffae9f105c4f5cc475c85c602cea9240fd4317d221f327cfb3649"
REFERENCE = frontier.HERE.parent / "artifacts" / "fresh" / "answers.jsonl"
PRIMARY = "mbert/pairs_reason"
PRIMARY_PARENT = "cf688a69de8e276c7f82f3824cc09041d2acbd253d9914cf49e22ae02551a64f"
TOPICS = 24


def cases():
    """One pair per topic per language. Translations share a sampling cluster."""
    data = frontier.pinned(DATA, DATA_SHA)
    rows = [frontier.parse_case(strict_json(line)) for line in data.splitlines()]
    ids = [
        f"{lang}{i:02d}{x}"
        for lang in sorted(LANGUAGES)
        for i in range(1, TOPICS + 1)
        for x in "ab"
    ]
    if [r.id for r in rows] != ids or len({tuple(r.turns) for r in rows}) != len(ids):
        raise ValueError("changed comparison cases")
    if len({r.task for r in rows}) != TOPICS or any(
        len({r.task for r in rows if int(r.id[2:4]) == n}) != 1 for n in range(1, TOPICS + 1)
    ):
        raise ValueError("incomplete topic")
    return rows


def fingerprint():
    """Pin collection, scoring, policy and all model-loading paths."""
    return {
        "data": DATA_SHA,
        "prompt": frontier.PROMPT_SHA,
        "protocol": frontier.sha(Path(__file__).read_bytes()),
        "learned": challengers.code(False),
        "rules": challengers.code(True),
    }


def evaluate(args):
    validate_arguments(args, optional=True)
    if (args.size is None) == (args.baseline is None):
        raise ValueError("choose one baseline or a pinned adapter")
    if args.plan_sha256 is not None and (
        args.size not in CONTINUATIONS or not re.fullmatch("[a-f0-9]{64}", args.plan_sha256)
    ):
        raise ValueError("a plan requires a supported adapter")
    result_path(args)
    rows = cases()
    before = fingerprint()
    system = args.size or args.baseline
    meta = {}
    # No text supplied by a caller. The only inputs are frozen synthetic cases.
    if system == "neon":
        raw = REFERENCE.read_bytes()
        answers = frontier.reference_answers(rows, raw)
        meta = {"reference_sha256": frontier.sha(raw), "model": frontier.MODEL}
        records = frontier.run_records("neon", rows, reference=answers)
    else:
        with challengers.participant(args) as (model, choice, check):
            if model is not None:
                if choice["seed"] != 1729 or not choice.get("supplement"):
                    raise ValueError("expected expanded seed 1729")
                meta = {
                    "adapter_sha256": args.expected_sha256,
                    "base": model.base,
                    "base_revision": model.revision,
                }
                if args.plan_sha256 is not None:
                    system += "/" + choice["arm"]
                    meta.update(parent=choice["parent"], plan_sha256=args.plan_sha256)
                if system == PRIMARY and meta.get("parent") != PRIMARY_PARENT:
                    raise ValueError("wrong primary parent")
            records = frontier.run_records(system, rows, model=model, check=check)
            check()
    if before != fingerprint():
        raise ValueError("implementation changed during comparison")
    write_new(args.output, {"binding": before, "system": system, "meta": meta, "cases": records})


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    model_arguments(parser)
    parser.add_argument("--plan-sha256", action=_Once)
    parser.add_argument("--baseline", choices=("neon", "rules", "mask"), action=_Once)
    parser.add_argument("--output", type=Path, action=_Once, required=True)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
