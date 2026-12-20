"""Independent, aggregate-only checks. Never authorize a record for release."""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from .schema import LANGUAGES, Reject, View

LABEL = re.compile(
    r"\[(?:ADULT|AGE_(?:18-29|30-49|50-69|70\+)|"
    r"(?:PERSON|CONTACT|MONEY|ACCOUNT|ETHNICITY|ORG|ADDRESS|ID|PLACE|JOB|EVENT|DETAIL|"
    r"DATE_(?:JAN_APR|MAY_AUG|SEP_DEC|TIME|DAY|YEAR|ORDER)|"
    r"DURATION_(?:MINUTES|HOURS|DAYS|WEEKS|MONTHS|YEARS|INTERVAL))_[1-9]\d*)\]"
)
IDENTIFIER = re.compile(
    r"\d|@|://|www\.|[$€£¥₹]|(?:\b(?:at|arroba|snabel-a)\b.{0,40}\b(?:dot|punto|punkt)\b)",
    re.IGNORECASE,
)


def validate_envelope(view, result):
    if (
        not isinstance(result, dict)
        or set(result) != {"status", "turns"}
        or result["status"] != "review"
        or not isinstance(result["turns"], list)
        or len(view.turns) != len(result["turns"])
    ):
        raise Reject("metadata")
    speakers = {}
    texts = []
    for src, out in zip(view.turns, result["turns"], strict=True):
        if (
            not isinstance(out, dict)
            or set(out) != {"speaker", "text"}
            or not isinstance(out["text"], str)
            or not out["text"].strip()
            or not isinstance(out["speaker"], str)
            or not re.fullmatch(r"Speaker [0-9a-f]{24}", out["speaker"])
            or speakers.setdefault(src.speaker, out["speaker"]) != out["speaker"]
        ):
            raise Reject("metadata")
        texts.append(out["text"])
    if len(set(speakers.values())) != len(speakers):
        raise Reject("metadata")
    return texts


def fold(value):
    return "".join(c for c in unicodedata.normalize("NFKD", value).casefold() if c.isalnum())


def residual(texts):
    """Use separate cues, never count an allowed placeholder as source PII."""
    for t in texts:
        outside = LABEL.sub(" ", t)
        if IDENTIFIER.search(outside) or "[" in outside or "]" in outside:
            return True
    return False


@dataclass(frozen=True)
class AuditCase:
    view: View
    result: dict
    clues: tuple[str, ...]


def audit_cohort(cases, minimum=3):
    """One independent conversation per case. Return counts only, by language.

    Recognition probes are supplied by the independent assessor. Detect exact
    shared six-word strings across cases, and rare combinations of marker
    types and speaker order. These tests miss paraphrase and external knowledge.
    """
    if type(minimum) is not int or minimum < 2:
        raise ValueError("minimum cohort size must be at least two")
    groups = {lang: Counter() for lang in LANGUAGES}
    records = []
    features = Counter()
    profiles = Counter()
    speaker_labels = Counter()
    for case in cases:
        lang = case.view.language
        counts = groups[lang]
        counts["submitted"] += 1
        try:
            texts = validate_envelope(case.view, case.result)
        except Reject:
            counts["metadata"] += 1
            continue
        labels = {turn["speaker"] for turn in case.result["turns"]}
        speaker_labels.update(labels)
        counts["residual"] += int(residual(texts))
        joined = " ".join(texts)
        plain = fold(LABEL.sub(" ", joined))
        counts["recognition"] += int(any(fold(c) and fold(c) in plain for c in case.clues))
        without_places = re.sub(
            r"\ba larger city in the (?:uk|us)\b", " ", joined, flags=re.IGNORECASE
        )
        words = re.findall(r"[^\W\d_]+", LABEL.sub(" ", without_places).casefold())
        phrases = {tuple(words[i : i + 6]) for i in range(len(words) - 5)}
        features.update(phrases)
        kinds = tuple(sorted({re.sub(r"_\d+\]$", "]", t) for t in LABEL.findall(joined)}))
        sequence = tuple(t.speaker == case.view.turns[0].speaker for t in case.view.turns)
        profile = (lang, case.view.view, sequence, kinds)
        profiles[profile] += 1
        records.append((lang, phrases, profile, labels))
    for lang, phrases, profile, labels in records:
        counts = groups[lang]
        counts["shared_phrase"] += int(any(features[p] > 1 for p in phrases))
        counts["rare_profile"] += int(profiles[profile] < minimum)
        counts["reused_speaker"] += int(any(speaker_labels[x] > 1 for x in labels))
    return {lang: dict(c) for lang, c in groups.items() if c}
