"""A narrow contract check at the HAI preparation boundary, without network I/O.

The app owns eligibility, speaker permutation, independent grounding, review
and cohort checks. The free-text preview can never enter this typed channel.
"""

from .rules import screen_view
from .schema import MAX_BYTES, Reject, parse, strict_json

FIELDS = {
    "act": "description capability request clarification proposal conditional_proposal commitment "
    "objection refusal withdrawal acceptance conditional_acceptance correction permission denial",
    "subject": "delivery schedule payment responsibility quality communication access property expenses "
    "work boundary draft review",
    "age": "18-29 30-49 50-69 70+",
    "timing": "same_day days weeks months years jan_apr may_aug sep_dec",
    "region": "africa asia europe north_america south_america oceania",
    "amount": "under_100 100_to_999 1000_to_9999 10000_plus",
}
VALUES = {key: frozenset(text.split()) for key, text in FIELDS.items()}


def typed_candidate(source: bytes, candidate: bytes, *, view: str, language: str):
    """Validate shape only, fail closed. Pass on for separate grounding and grading."""
    refused = {"reject": True}
    try:
        if language != "en" or len(source) > MAX_BYTES or len(candidate) > MAX_BYTES:
            return refused
        decoded = strict_json(source)
        reply = strict_json(candidate)
        if (
            not isinstance(decoded, dict)
            or set(decoded) != {"turns"}
            or not isinstance(reply, dict)
            or set(reply) != {"turns"}
            or not isinstance(reply["turns"], list)
        ):
            return refused
        original = parse(dict(decoded, language=language, view=view))
        if len(original.turns) > 12 or len(reply["turns"]) != len(original.turns):
            return refused
        screen_view(original)
        details = 0
        for before, after in zip(original.turns, reply["turns"], strict=True):
            if (
                view == "private"
                and before.speaker != "A"
                or len(before.text.encode()) > 4096
                or not isinstance(after, dict)
                or not {"speaker", "act", "subject"} <= after.keys()
                or after["speaker"] != before.speaker
            ):
                return refused
            for key, value in after.items():
                if key != "speaker" and (
                    key not in VALUES or not isinstance(value, str) or value not in VALUES[key]
                ):
                    return refused
            details += len({"region", "amount", "age"} & after.keys())
        return reply if details <= 1 else refused
    except (Reject, TypeError, ValueError):
        return refused
