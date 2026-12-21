"""Compile authored markup into code point spans, without reading external text."""

import hashlib
import json
import random
from dataclasses import asdict
from string import Formatter

from anonymini.schema import LANGUAGES, Span, checked

from .context import EXTRA, NARRATIVES
from .contrast import AMBIGUOUS, CHECKS, SCENES, SLOTS
from .frames import TRAIN, VALIDATION
from .lexicon import COMMON, DISTINCTIVE, EXTRA_VALUES, LOCAL
from .meaning import PARAGRAPHS
from .meaning import SCENES as MEANING_SCENES
from .meaning import VALUES as MEANING_VALUES
from .mixed import MIXED, MIXED_VALUES
from .ordinary import CONTRASTS, FOLLOWUPS, ORDINARY
from .readings import SCENES as ROLE_SCENES
from .readings import VALUES as ROLE_VALUES
from .readings import readings

# Keep IDs and corresponding approvals stable for unchanged fictional rows.
ID_NAMESPACE = "fiction-v4"
EDITION = "fiction-v10"
SEED = 1729
SPLITS = ("train", "validation")


def serialized(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value) -> str:
    return hashlib.sha256(serialized(value).encode()).hexdigest()


def slot_boundary(language, prefix, value):
    """Keep Spanish al / del in the literal text, outside the marked noun."""
    if language == "es" and value.startswith("el "):
        # Authored slots use the lowercase article, never an El in a name.
        before = prefix[:-1].rsplit(" ", 1)[-1] if prefix.endswith(" ") else ""
        if before.lstrip("¿¡(«“‘\"'") in {"a", "de", "A", "De"}:
            return prefix[:-1] + "l ", value[3:]
    return prefix, value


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
        extra = (
            (
                MIXED_VALUES[language]
                | SLOTS[language]
                | ROLE_VALUES[language]
                | MEANING_VALUES[language]
            )
            if split == "train"
            else {}
        )
        standard = [(f, 16 if split == "train" else 4) for f in templates.strip().splitlines()]
        if split == "train":
            for batch in (MIXED, SCENES, ROLE_SCENES, MEANING_SCENES):
                standard.extend((f, 6) for f in batch[language].strip().splitlines())
        for frame, samples in standard:
            family = digest([language, frame])[:16]
            for sample in range(samples if "{" in frame else 1):
                text = ""
                spans = []
                for literal, slot, _, _ in Formatter().parse(frame):
                    text += literal
                    if slot is None:
                        continue
                    special = slot in extra
                    kind, raw = extra[slot] if special else pool[slot]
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
                    text, value = slot_boundary(language, text, values[position])
                    if kind is not None:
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

    for language in LANGUAGES:
        if split == "train":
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
        manual = (
            "\n".join(
                source[language].strip()
                for source in (NARRATIVES, CONTRASTS, AMBIGUOUS, PARAGRAPHS)
            )
            if split == "train"
            else CHECKS[language].strip()
        )
        examples = [(frame, frame) for frame in manual.splitlines()]
        if split == "train":
            examples.extend(readings(language))
        for key, frame in examples:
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
                "family": digest([language, key])[:16],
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
