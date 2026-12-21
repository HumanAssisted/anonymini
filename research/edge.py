"""Handwritten object contrasts for separate, optional adaptation experiments."""

import argparse
import re
from collections import Counter
from pathlib import Path

from anonymini.descriptions import NOUNS
from anonymini.schema import LANGUAGES, Reject, clean, strict_json

from .corpus import digest, serialized
from .review import decisions, ticket, validate_policy

EDITION = "fiction-edge-v2"
DATA = Path(__file__).with_name("edge-contrasts.jsonl")
LEDGER = Path(__file__).with_name("edge-review.jsonl")
LEDGER_SHA256 = "4fe2f95a1afb3d375a6c71ccc47feada3cbdf2a3ce2729fb8a045696740f2f68"


# These are annotation constraints, independent of the runtime being evaluated.
# A complete span must keep any possessive in its expected rewrite. A
# combination the live renderer cannot preserve fails the queue's target check.
_POSSESSIVE = {
    "en": "my|your|his|her|our|their",
    "sv": "min|mitt|mina|din|ditt|dina|vår|vårt|våra|hans|hennes|deras|sin|sitt|sina|er|ert|era",
    "es": "mis?|tus?|sus?|nuestr[oa]s?|vuestr[oa]s?",
}
_INDIRECT = {
    "en": ("her", re.compile(r"^(?:the|an?|this|that) +", re.I)),
    "sv": ("er", re.compile(r"^(?:den|det|de|en|ett) +", re.I)),
}


def pair(record):
    """One distinctive description and a comparable complaint to preserve."""
    if (
        not isinstance(record, dict)
        or record.keys() != {"category", "language", "described", "plain"}
        or any(not isinstance(s, str) or not s.strip() for s in record.values())
        or record["category"] not in NOUNS
        or record["language"] not in LANGUAGES
    ):
        raise Reject("edge_schema")
    lang, category = record["language"], record["category"]
    marked, ordinary = record["described"], record["plain"]
    if marked.count("{") != 1 or marked.count("}") != 1 or any(c in ordinary for c in "{}"):
        raise Reject("edge_markup")
    start, end = marked.index("{"), marked.index("}") - 1
    if start >= end or marked[start + 1 : end + 1].strip() != marked[start + 1 : end + 1]:
        raise Reject("edge_markup")
    prefix, suffix = marked[:start], marked[end + 2 :]
    description = marked[start + 1 : end + 1]
    # Mark the same complete noun phrase used in the original training
    # examples. Possessive words survive in the replacement.
    owner = _POSSESSIVE[lang]
    lead = re.match(rf"^(?:{owner}) +", description, re.I)
    tail = re.search(rf"\b({owner}) +$", prefix, re.I)
    if not lead and tail:
        indirect = _INDIRECT.get(lang)
        if not (indirect and clean(tail[1]) == indirect[0] and indirect[1].match(description)):
            raise Reject("edge_owner")
    target = prefix + (lead[0] if lead else "") + "[" + category + "_1]" + suffix
    family = digest([EDITION, record])[:16]
    for text, spans, expected in (
        (prefix + description + suffix, [{"start": start, "end": end, "kind": "DETAIL"}], target),
        (ordinary, [], ordinary),
    ):
        yield (
            {
                "id": digest([EDITION, lang, text])[:24],
                "language": lang,
                "family": family,
                "text": text,
                "spans": spans,
            },
            expected,
        )


def queue(data=DATA):
    examples = set()
    inventory = Counter()
    for line in data.read_text(encoding="utf-8").splitlines():
        record = strict_json(line)
        for row, expected in pair(record):
            inventory[row["language"], record["category"]] += 1
            text = clean(row["text"])
            if text in examples:
                raise Reject("duplicate")
            examples.add(text)
            proposal = ticket(row)
            if proposal["target"] != expected:
                raise Reject("edge_noun")
            validate_policy(row, expected)
            yield row, proposal
    if (
        len(inventory) != 32 * len(LANGUAGES)
        or set(inventory.values()) != {2}
        or len({category for _, category in inventory}) != 32
    ):
        raise Reject("edge_inventory")


def reviewed_rows(path=LEDGER):
    """No rule can certify its own output. Require a decision per paragraph."""
    approved = decisions(path, expected_sha256=LEDGER_SHA256)
    result = []
    for row, proposal in queue():
        item = approved.pop(row["id"], None)
        if not item or item["decision"] != "approve" or item["binding"] != proposal["binding"]:
            raise Reject("edge_review")
        result.append(row)
    if approved:
        raise Reject("review_unmatched")
    return result


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("action", choices=("check", "queue"))
    args = parser.parse_args()
    if args.action == "queue":
        for _, proposal in queue():
            print(serialized(proposal))
    else:
        rows = reviewed_rows()
        print(serialized({"rows": len(rows), "sha256": digest(rows)}))


if __name__ == "__main__":
    main()
