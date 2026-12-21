"""Matched training schedules for development only. No evaluated outcomes are read."""

import random
import re
from collections import Counter, defaultdict
from math import sqrt

from anonymini.schema import LANGUAGES, clean

from .corpus import SEED, digest

PER_LANGUAGE = 512
ARMS = ("matched", "balanced", "diverse", "diverse_balanced")


def stratum(row):
    # Word-level loss positions, including punctuation, before padding.
    return (
        row["language"],
        len(row["labels"]),
        tuple(span["kind"] for span in row["spans"]),
        sum(label != 0 for label in row["labels"]),
    )


def control_pairs(base, extra, randomizer):
    """Reserve distinct original-corpus controls for all 192 new paragraphs."""
    available = defaultdict(list)
    pool = list(base)
    randomizer.shuffle(pool)
    for row in pool:
        available[stratum(row)].append(row)
    controls = []
    for item in extra:
        matches = available[stratum(item)]
        if not matches:
            raise ValueError("no exact language, length, span kind and entity word match")
        controls.append(matches.pop())
    reserved = {r["id"] for r in controls}
    remaining = [r for r in pool if r["id"] not in reserved]
    return controls, remaining


def validate_splits(base, extra, validation):
    """No exact example, family or annotated training phrase may cross validation."""
    seen = set()
    seen_ids = set()
    known_families = set()
    known_values = set()
    for group in (validation, base, extra):
        families = set()
        values = set()
        for row in group:
            text = clean(row["text"])
            if not text or text in seen or row["id"] in seen_ids:
                raise ValueError("repeated example")
            seen_ids.add(row["id"])
            seen.add(text)
            families.add(row["family"])
            for span in row["spans"]:
                values.add(clean(row["text"][span["start"] : span["end"]]))
        if families & known_families or values & known_values:
            raise ValueError("reused family or phrase")
        known_families.update(families)
        known_values.update(values)


def validate_development(extra, validation, dialogues, objects, *, held_out_clues=()):
    """Reject reused development wording before constructing any adaptation schedule.

    Controls and positive examples share vocabulary by design. Compare short
    normalized phrases, including marked probe fragments inside longer turns.
    """

    def words(text):
        return tuple(re.findall(r"[^\W_]+", clean(text)))

    def grams(texts, n):
        for text in texts:
            tokens = words(text)
            for i in range(len(tokens) + 1 - n):
                yield tokens[i : i + n]

    passages = [r["text"] for r in extra]
    combined = "\n".join(" " + " ".join(words(t)) + " " for t in passages)

    def contains(fragment):
        tokens = words(fragment)
        return bool(tokens) and " " + " ".join(tokens) + " " in combined

    four = set(grams(passages, 4))
    if four.intersection(grams((r["text"] for r in validation), 4)):
        raise ValueError("reused validation wording")
    # Four-word fragments such as 'the backpack with a' also occur in generic
    # descriptions. Report those overlaps and enforce five words or any
    # distinguishing clue in the validation dialogues, even a single noun.
    dialogues = list(dialogues)
    if any(contains(s) for s in held_out_clues):
        raise ValueError("reused dialogue clue")
    if set(grams(passages, 5)).intersection(grams(dialogues, 5)):
        raise ValueError("reused dialogue wording")
    for row, anchors in objects:
        if four.intersection(grams(row["turns"], 4)):
            raise ValueError("reused object wording")
        for text, group in zip(row["turns"], anchors, strict=True):
            if any(contains(s.source(text)) for s in group):
                raise ValueError("reused object anchor")
        markers = row["probes"] if "probes" in row else row["initial_probes"]
        if any(contains(s) for s in markers):
            raise ValueError("reused object probe")
    return len(four.intersection(grams(dialogues, 4)))


def schedule(base, extra, arm, *, per_language=PER_LANGUAGE, seed=SEED, batch_size=8):
    """All arms use the same number and order of annotated words in each batch."""
    if arm not in ARMS or not base or not extra or per_language < 1 or batch_size < 1:
        raise ValueError("invalid adaptation schedule")
    randomizer = random.Random(seed)
    controls, remaining = control_pairs(base, extra, randomizer)
    replay = []
    for lang in LANGUAGES:
        candidates = [row for row in remaining if row["language"] == lang]
        if len(candidates) < per_language:
            raise ValueError("insufficient replay")
        replay.extend(candidates[:per_language])
    swap = extra if arm.startswith("diverse") else controls
    selected = replay + swap
    if len(selected) % batch_size or len({r["id"] for r in selected}) != len(selected):
        raise ValueError("incomplete adaptation batches")
    # Jitter and sorting depend only on lengths and positions, never content.
    selected.sort(key=lambda row: len(row["labels"]) + randomizer.random() * 6)
    batches = [selected[i : i + batch_size] for i in range(0, len(selected), batch_size)]
    randomizer.shuffle(batches)
    # One factor swaps the 192 examples, the other reweights the common
    # replay pool. Both swaps have exactly the same weight in every arm.
    weights = row_weights(base, replay, balanced=arm.endswith("balanced"))
    weights.update({r["id"]: 1.0 for r in swap})
    metadata = {
        "arm": arm,
        "replay": len(replay),
        "new": len(extra) if arm.startswith("diverse") else 0,
        "controls": 0 if arm.startswith("diverse") else len(controls),
        "detail_control_matches": sum(stratum(r)[2] == ("DETAIL",) for r in controls),
        "swap_entity_words": sum(stratum(r)[3] for r in swap),
        "swap_words": sum(len(r["labels"]) for r in swap),
        "swap_weight_sum": sum(weights[r["id"]] for r in swap),
        "replay_weight_sum": round(sum(weights[r["id"]] for r in replay), 9),
        "replay_weights_sha256": digest([[r["id"], weights[r["id"]]] for r in replay]),
        "reduction": "weighted mean per row then fixed row count per step. All-ordinary rows retain full row weight.",
        "batches": len(batches),
        "batch_size": batch_size,
        "words": sum(len(r["labels"]) for r in selected),
        "languages": dict(Counter(r["language"] for r in selected)),
        "families": len({r["family"] for r in selected}),
        "schedule_sha256": digest([[r["id"] for r in b] for b in batches]),
        "match_sha256": digest([[stratum(r) for r in b] for b in batches]),
        "weights_sha256": digest(weights),
    }
    return batches, weights, metadata


def row_weights(population, selected, *, balanced):
    """Inverse square-root family frequency, with equal total row weight by language."""
    if not balanced:
        return {r["id"]: 1.0 for r in selected}
    counts = Counter((r["language"], r["family"]) for r in population)
    mass = Counter()
    raw = {}
    for row in selected:
        language = row["language"]
        weight = 1 / sqrt(counts[language, row["family"]])
        mass[language] += weight
        raw[row["id"]] = weight
    share = len(selected) / len(mass)
    return {r["id"]: raw[r["id"]] * share / mass[r["language"]] for r in selected}
