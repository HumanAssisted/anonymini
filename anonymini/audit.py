"""Independent, aggregate-only checks. Never authorize a record for release."""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from .amounts import AMOUNT_LABEL
from .descriptions import DETAIL_LABEL
from .schema import LANGUAGES, Reject, View

LABEL = re.compile(
    rf"\[(?:{AMOUNT_LABEL}|{DETAIL_LABEL}|ADULT|AGE_(?:18-29|30-49|50-69|70\+)|"
    r"(?:PERSON|GROUP|CONTACT|MONEY|ACCOUNT|ETHNICITY|ORG|ADDRESS|ID|PLACE|CITY|DISTRICT|JOB|EVENT|"
    r"DATE_(?:JAN_APR|MAY_AUG|SEP_DEC|TIME|DAY|YEAR|ORDER)|"
    r"DURATION_(?:SECONDS|MINUTES|HOURS|DAYS|WEEKS|MONTHS|YEARS|INTERVAL))_[1-9]\d*)\]"
)
# Reject inline edits even if a caller rewraps their turns as a review.
_INLINE = re.compile(r"\[(?:=|[^\[\]|]+\|)")
IDENTIFIER = re.compile(
    r"\d|@|://|www\.|[$€£¥₹]|(?:\b(?:at|arroba|snabel-a)\b.{0,40}\b(?:dot|punto|punkt)\b)",
    re.IGNORECASE,
)


# Broad locations remain visible even without a bracketed tag. Keep them in
# the rarity profile and omit their stock wording from the phrase comparison.
GEOGRAPHY = re.compile(
    r"\b(?:(?:a larger city in|a district in|en större stad i|en stadsdel i|"
    r"una ciudad grande de(?:l)?|un barrio de) (?:the (?:US|UK)|USA|Estados Unidos|"
    r"New York|Nueva York|Reino Unido|[A-ZÀ-Þ][a-zà-ÿ]+)|a city|an urban district|"
    r"en stad|en stadsdel|una ciudad|un barrio urbano)\b"
)


def shared_features(texts):
    """Never splice words across speakers, replacements, or distinct turns."""
    phrases = set()
    locations = set()
    for text in texts:
        locations.update(m.group().casefold() for m in GEOGRAPHY.finditer(text))
        for part in LABEL.sub("\x00", GEOGRAPHY.sub("\x00", text)).split("\x00"):
            words = re.findall(r"[^\W\d_]+", part.casefold())
            phrases.update(tuple(words[i : i + 6]) for i in range(len(words) - 5))
    return phrases, tuple(sorted(locations))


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
            or _INLINE.search(out["text"])
            or not isinstance(out["speaker"], str)
            or not re.fullmatch(r"Speaker [0-9a-f]{24}", out["speaker"])
            or speakers.setdefault(src.speaker, out["speaker"]) != out["speaker"]
        ):
            raise Reject("metadata")
        texts.append(out["text"])
    if len(set(speakers.values())) != len(speakers):
        raise Reject("metadata")
    return texts


PARTICLES = {
    "el",
    "the",
    "den",
    "det",
    "da",
    "de",
    "del",
    "der",
    "di",
    "dos",
    "la",
    "las",
    "los",
    "van",
    "von",
}
COARSE_AGE = re.compile(r"\[AGE: *(?:18-29|30-49|50-69|70\+)\]")


def _tokens(value):
    # Preserve outer word boundaries. Combining marks do not split an accented name.
    plain = "".join(
        c
        for c in unicodedata.normalize("NFKD", value).casefold()
        if unicodedata.category(c) != "Mn"
    )
    return re.findall(r"[^\W\d_]+|\d+", plain)


def _probe_terms(clue):
    terms = [clue]
    terms.extend(re.findall(r"\b(?:19|20)\d{2}\b", clue))
    parts = clue.split()
    if len(parts) > 1 and all(
        p.casefold() in PARTICLES or p[0].isupper() and re.fullmatch(r"[^\W\d_][-'.’\w]*", p)
        for p in parts
    ):
        terms.extend(p for p in parts if len(p) > 1 and p.casefold() not in PARTICLES)
    # Catch an amount that loses its currency, or a surviving numeric account fragment.
    terms.extend(re.findall(r"(?<!\d)\d{3,}(?!\d)", clue))
    return {"".join(_tokens(term)) for term in terms} - {""}


def probe_hits(texts, clues):
    """Count literal clues, including selected fragments, at most once each.

    A clue can be respaced or punctuated, but must start and end on token
    boundaries in one turn. Never join partial strings across placeholders.
    Do not trust arbitrary bracketed output from a comparison model.
    """
    terms = [_probe_terms(clue) for clue in clues]
    wanted = set().union(*terms)
    if not wanted:
        return 0
    max_length = max(map(len, wanted))
    hits = set()
    label_count = sum(len(LABEL.findall(t)) for t in texts)

    def replace_label(m):
        suffix = re.search(r"_(\d+)\]$", m.group())
        # An impossible ordinal can itself encode the literal being tested.
        if suffix and (len(suffix[1]) > 6 or int(suffix[1]) > label_count):
            return m.group()
        return "\x00"

    for text in texts:
        plain = LABEL.sub(replace_label, COARSE_AGE.sub("\x00", text))
        for part in plain.split("\x00"):
            tokens = _tokens(part)
            for start in range(len(tokens)):
                candidate = ""
                for end in range(start, len(tokens)):
                    candidate += tokens[end]
                    if len(candidate) > max_length:
                        break
                    if candidate in wanted:
                        hits.add(candidate)
    return sum(bool(hits & group) for group in terms)


def residual(texts):
    """Use separate cues, never count an allowed placeholder as source PII."""
    # Iterating an envelope would check only its keys, missing all original text.
    if isinstance(texts, dict):
        return True
    for t in texts:
        if not isinstance(t, str):
            return True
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
        counts["recognition"] += int(probe_hits(texts, case.clues) > 0)
        phrases, locations = shared_features(texts)
        features.update(phrases)
        kinds = tuple(sorted({re.sub(r"_\d+\]$", "]", t) for t in LABEL.findall(joined)}))
        sequence = tuple(t.speaker == case.view.turns[0].speaker for t in case.view.turns)
        profile = (lang, case.view.view, sequence, kinds, locations)
        profiles[profile] += 1
        records.append((lang, phrases, profile, labels))
    for lang, phrases, profile, labels in records:
        counts = groups[lang]
        counts["shared_phrase"] += int(any(features[p] > 1 for p in phrases))
        counts["rare_profile"] += int(profiles[profile] < minimum)
        counts["reused_speaker"] += int(any(speaker_labels[x] > 1 for x in labels))
    return {lang: dict(c) for lang, c in groups.items() if c}
