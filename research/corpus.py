"""Compile authored markup into code point spans, without reading external text."""

import hashlib
import json
import random
from dataclasses import asdict
from string import Formatter

from anonymini.schema import LANGUAGES, Span, checked

from .context import EXTRA, NARRATIVES
from .frames import TRAIN, VALIDATION
from .lexicon import COMMON, DISTINCTIVE, EXTRA_VALUES, LOCAL
from .mixed import MIXED, MIXED_VALUES
from .ordinary import CONTRASTS, FOLLOWUPS, ORDINARY

# Keep IDs and corresponding approvals stable for unchanged fictional rows.
ID_NAMESPACE = "fiction-v4"
EDITION = "fiction-v6"
SEED = 1729
SPLITS = ("train", "validation")


def serialized(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value) -> str:
    return hashlib.sha256(serialized(value).encode()).hexdigest()


def paragraphs(split: str):
    """Keep whole templates and value pools disjoint, including across languages."""
    if split not in SPLITS:
        raise ValueError("unknown split")
    seen = set()
    for language in LANGUAGES:
        templates = (
            TRAIN[language].strip() + "\n" + EXTRA[language].strip()
            if split == "train"
            else VALIDATION[language]
        )
        pool = COMMON | LOCAL[language] | DISTINCTIVE[language]
        standard = [(f, 16 if split == "train" else 4) for f in templates.strip().splitlines()]
        if split == "train":
            standard.extend((f, 6) for f in MIXED[language].strip().splitlines())
        for frame, samples in standard:
            family = digest([language, frame])[:16]
            for sample in range(samples if "{" in frame else 1):
                text = ""
                spans = []
                for literal, slot, _, _ in Formatter().parse(frame):
                    text += literal
                    if slot is None:
                        continue
                    special = slot in MIXED_VALUES[language] and split == "train"
                    kind, raw = MIXED_VALUES[language][slot] if special else pool[slot]
                    choices = raw.split("|")
                    if len(choices) < 4 or len(set(choices)) != len(choices):
                        raise ValueError("a slot needs four or more distinct values")
                    cut = len(choices) * 3 // 4
                    values = (
                        choices if special else choices[:cut] if split == "train" else choices[cut:]
                    )
                    if split == "train" and slot in EXTRA_VALUES:
                        values.extend(EXTRA_VALUES[slot].split("|"))
                    # Shuffle each slot and cycle independently. Two slots of
                    # equal size must not imply a fixed name/amount pairing.
                    cycle, position = divmod(sample, len(values))
                    rng = random.Random(digest([SEED, split, family, slot, cycle]))
                    rng.shuffle(values)
                    value = values[position]
                    spans.append(Span(len(text), len(text) + len(value), kind))
                    text += value
                if text in seen:
                    continue
                seen.add(text)
                yield {
                    "id": digest([ID_NAMESPACE, language, text])[:24],
                    "family": family,
                    "language": language,
                    "text": text,
                    "spans": [asdict(s) for s in checked(text, spans)],
                }

    if split == "train":
        for language in LANGUAGES:
            for premise in ORDINARY[language].strip().splitlines():
                for ending in FOLLOWUPS[language]:
                    text = premise + ending
                    if text in seen:
                        raise ValueError("duplicate ordinary text")
                    seen.add(text)
                    yield {
                        "id": digest([ID_NAMESPACE, language, text])[:24],
                        "family": digest([language, premise])[:16],
                        "language": language,
                        "text": text,
                        "spans": [],
                    }
            for frame in (
                NARRATIVES[language].strip() + "\n" + CONTRASTS[language].strip()
            ).splitlines():
                text = ""
                spans = []
                for literal, kind, original, _ in Formatter().parse(frame):
                    text += literal
                    if kind:
                        spans.append(Span(len(text), len(text) + len(original), kind))
                        text += original
                if text in seen:
                    raise ValueError("duplicate narrative")
                seen.add(text)
                yield {
                    "id": digest([ID_NAMESPACE, language, text])[:24],
                    "family": digest([language, frame])[:16],
                    "language": language,
                    "text": text,
                    "spans": [asdict(s) for s in checked(text, spans)],
                }


def annotations(row):
    return checked(row["text"], [Span(**s) for s in row["spans"]])


if __name__ == "__main__":
    from collections import Counter

    for split in SPLITS:
        rows = list(paragraphs(split))
        print(split, len(rows), digest(rows), Counter(x["language"] for x in rows))
        print(Counter(s.kind for row in rows for s in annotations(row)))
