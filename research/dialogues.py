"""Build annotated shared views from closed fictional sources and verify their review."""

import argparse
import re
from pathlib import Path

from anonymini.audit import LABEL, residual, validate_envelope
from anonymini.pipeline import draft
from anonymini.schema import LANGUAGES, Reject, parse

from .corpus import SPLITS, digest, serialized
from .dialogue_frames import TRAIN, VALIDATION, variations
from .review import decisions

LEDGER = Path(__file__).with_name("dialogue-review.jsonl")
EDITION = "fiction-coreference-v1"
MENTION = re.compile(r"\[(=?)([A-Z0-9_,]+)\|([^\[\]|]+)\]")


def _turn(source, speaker, known):
    text = ""
    target = ""
    mentions = []
    end = 0
    for match in MENTION.finditer(source):
        keep, names, words = match.groups()
        labels = [f"[{name}]" for name in names.split(",")]
        if len(set(labels)) != len(labels) or any(not LABEL.fullmatch(t) for t in labels):
            raise Reject("reference_label")
        if keep:
            if not set(labels) <= known:
                raise Reject("reference_order")
        elif len(labels) == 1:
            known.update(labels)
        else:
            raise Reject("reference_ambiguous")
        literal = source[end : match.start()]
        text += literal
        mentions.append(
            {
                "start": len(text),
                "end": len(text) + len(words),
                "action": "preserve" if keep else "replace",
                "referents": labels,
            }
        )
        text += words
        target += literal + (words if keep else labels[0])
        end = match.end()
    text += source[end:]
    target += source[end:]
    if residual([target]):
        raise Reject("reference_residual")
    return {"speaker": speaker, "text": text, "target": target, "mentions": mentions}


def view(row):
    return parse(
        {
            "language": row["language"],
            "view": "shared",
            "turns": [{"speaker": t["speaker"], "text": t["text"]} for t in row["turns"]],
        }
    )


def conversations(split):
    if split not in SPLITS:
        raise ValueError("unknown split")
    seen = set()
    for language in LANGUAGES:
        frames = TRAIN if split == "train" else VALIDATION
        for i, frame in enumerate(frames[language].strip().splitlines()):
            family = digest([language, frame])[:16]
            for values in variations(language, i) if split == "train" else [{}]:
                known = set()
                turns = [
                    _turn(s, "AB"[j % 2], known)
                    for j, s in enumerate(frame.format_map(values).split(" / "))
                ]
                key = digest([EDITION, language, [t["text"] for t in turns]])[:24]
                if key in seen or not known:
                    raise Reject("reference_duplicate")
                seen.add(key)
                row = {
                    "id": key,
                    "family": family,
                    "language": language,
                    "source": EDITION,
                    "turns": turns,
                }
                view(row)
                yield row


def ticket(row):
    """Include only stable draft text. Speaker nonces are never training targets."""
    request = view(row)
    try:
        seed = validate_envelope(request, draft(request))
    except Reject:
        seed = None
    return {
        "id": row["id"],
        "binding": digest([row, seed]),
        "seed": seed,
        "record": row,
        "disagreement": seed != [t["target"] for t in row["turns"]],
    }


def reviewed(path=LEDGER):
    """Dialogue corrections live in the frames, never in untrusted review data."""
    approvals = decisions(path)
    result = {}
    for split in SPLITS:
        result[split] = []
        for row in conversations(split):
            outcome = approvals.pop(row["id"], None)
            if outcome is None or outcome["binding"] != ticket(row)["binding"]:
                raise Reject("reference_review")
            if outcome["decision"] == "exclude":
                continue
            if outcome["decision"] != "approve":
                raise Reject("reference_review")
            result[split].append(dict(row, review=outcome["reviewer"]))
        if not result[split]:
            raise Reject("reference_review")
    if approvals:
        raise Reject("review_unmatched")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("queue", "check"))
    parser.add_argument("--split", choices=SPLITS, default="train")
    args = parser.parse_args()
    if args.mode == "queue":
        for row in conversations(args.split):
            print(serialized(ticket(row)))
    else:
        for split, rows in reviewed().items():
            print(split, len(rows), digest(rows))
