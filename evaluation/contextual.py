"""Paired development-only test. No external records, frontier cases or incoming user text."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from anonymini.__main__ import _Once
from anonymini.audit import probe_hits
from anonymini.descriptions import BY_NOUN, NOUNS
from anonymini.schema import Reject, parse
from research.corpus import annotations, digest
from research.dialogues import LEDGER, view
from research.dialogues import reviewed as dialogues
from research.infer import model_arguments, validate_arguments
from research.resources import runtime_limits
from research.review import VALIDATION_REVIEW, reviewed, ticket

from .decoding import observed
from .diagnostics import development_model, result_path, write_new
from .field import REASONS
from .hardware import hardware, python_version
from .pairs import kind
from .score import fixtures, request, score
from .utility import examples, labels_by_turn
from .validation import _utility_probes, assessment


def clue(label, phrase, first):
    """Track distinguishing words separately from generic referring phrases."""
    if kind(label) not in NOUNS:
        return phrase
    feature = re.match(
        r"^(?:the one with (?:the |an? )?|de[nt] med (?:(?:en|ett|den|det) )?|(?:el|la) "
        r"(?:del |(?:de|con|que (?:tiene|lleva)) (?:la |las |los |el |un |una )?))(.+)$",
        phrase,
        re.I,
    )
    if feature:
        return feature[1]
    # Look only inside an independently reviewed replacement. A first mention
    # may lose the noun while leaving the only distinctive term visible.
    skip = {
        "the",
        "a",
        "an",
        "this",
        "that",
        "my",
        "your",
        "our",
        "their",
        "her",
        "his",
        "en",
        "ett",
        "den",
        "det",
        "min",
        "mitt",
        "din",
        "ditt",
        "vår",
        "vårt",
        "sin",
        "sitt",
        "el",
        "la",
        "una",
        "un",
        "mi",
        "tu",
        "su",
        "nuestro",
        "nuestra",
        "vuestro",
        "vuestra",
    }
    skip.update(
        "these those hans hennes deras mina dina våra sina er ert era los las unos unas mis tus sus "
        "nuestros nuestras vuestros vuestras este esta ese esa estos estas esos esas aquel aquella "
        "aquellos aquellas de denna detta dessa".split()
    )
    # A colour at the start of a sentence is not a brand name.
    from anonymini.references import _COLOR_WORD

    words = phrase.split()
    if len(words) <= 4 and (len(words) > 1 or "-" in phrase):
        candidates = []
        for index, word in enumerate(words):
            mark = word.split("-", 1)[0]
            # A shade and hue can occupy two words ("Dark blue").
            if (
                len(mark) > 1
                and mark[0].isupper()
                and mark.lower() not in skip
                and mark.lower() not in BY_NOUN
                and not any(
                    pattern.fullmatch(word.lower())
                    or pattern.fullmatch(" ".join(words[index : index + 2]).lower())
                    for pattern in _COLOR_WORD.values()
                )
            ):
                candidates.append((index, mark))
        if candidates:
            # Prefer an interior name over a sentence-initial qualifier,
            # unless the prefix is part of a hyphenated brand.
            if len(candidates) > 1 and candidates[0][0] == 0 and "-" not in words[0]:
                return candidates[1][1]
            return candidates[0][1]
    return phrase if first else None


def clues_for(label, phrase, first):
    """Keep both full-phrase and isolated-brand probes on first mentions."""
    value = clue(label, phrase, first)
    if first:
        yield phrase
    if value and (not first or value != phrase):
        yield value


def reference(source, target, probes):
    """Keep unchanged wording and exclude literals intentionally kept by the gold target."""
    if target is None:
        return None
    turns = [turn.text for turn in source.turns]
    pattern = r"\[[^\[\]]+\]|(?:a larger city in|en större stad i|una ciudad grande de) [^\W\d_]+"
    return {
        "id": "development-reference",
        "turns": turns,
        "expect": "same" if target == turns else "rewrite",
        "probes": [p for p in probes if not probe_hits(target, [p])],
        "anchors": [[v for v in re.split(pattern, t) if v.strip()] for t in target],
    }


def cases():
    for row in reviewed("validation", VALIDATION_REVIEW, require_all=True):
        paragraph = parse(
            {
                "language": row["language"],
                "view": "private",
                "turns": [{"speaker": "A", "text": row["text"]}],
            }
        )
        gold = assessment(row)
        gold["marks"] = [[(s.start, s.end) for s in annotations(row)]]
        yield "paragraphs", paragraph, [ticket(row)["target"]], gold, False
    for split, records in dialogues().items():
        for row in records:
            target = [t["target"] for t in row["turns"]]
            probes = []
            seen = set()
            ambiguous = False
            for turn in row["turns"]:
                for m in turn["mentions"]:
                    if m["action"] == "preserve":
                        ambiguous |= len(m["referents"]) > 1
                        continue
                    phrase = turn["text"][m["start"] : m["end"]]
                    label = m["referents"][0]
                    probes.extend(clues_for(label, phrase, label not in seen))
                    seen.add(label)
            source = view(row)
            gold = reference(source, target, probes)
            gold["marks"] = [
                [(m["start"], m["end"]) for m in turn["mentions"] if m["action"] == "replace"]
                for turn in row["turns"]
            ]
            yield "dialogues_" + split, source, target, gold, ambiguous
    for row in examples():
        source = request(row)
        gold = reference(source, row["target"], _utility_probes(row))
        yield "utility", source, row["target"], gold, row["group"] == "ambiguity"
    for case, _ in fixtures("dev"):
        yield "dev", request(case), None, case, False


def outputs(source, model, check, *, marks=None, audit=None):
    from research import contextual

    try:
        versions = contextual.strategies(source, model, check)
    except Reject as exc:
        if str(exc) not in REASONS:
            raise
        # An unsafe input is screened before either strategy reaches the tagger.
        return dict.fromkeys(("greedy", "contextual"), (None, str(exc)))
    return {
        name: observed(
            source,
            contextual.Reader(source, spans),
            marks,
            audit[name] if audit is not None else Counter(),
        )
        for name, spans in versions.items()
    }


def counts(out, target, case, ambiguous, reason=None):
    expected = case["expect"] == "reject" if case is not None else target is None
    raw = score(case, out) if case is not None else Counter()
    exact = out == target if target is not None else False
    if case is not None and target is None:
        success = bool(raw["passed_probes_and_anchors"] or raw["correct_reject"])
    else:
        success = exact or (expected and out is None and reason == "ambiguous")
    labels = (
        out is not None and target is not None and labels_by_turn(out) == labels_by_turn(target)
    )
    exposed = bool(raw["exposed_cases"])
    return Counter(
        cases=1,
        success=int(success),
        abstained=int(out is None),
        must_withhold=int(expected),
        unsafe_return=int(expected and out is not None),
        returned_eligible=int(not expected and out is not None),
        probed_returns=int(not expected and out is not None and bool(case and case["probes"])),
        unchanged=raw["unchanged"],
        unchanged_returned=raw["unchanged_returned"],
        alias_cases=raw["alias_cases"],
        probe_cases=raw["probe_cases"],
        alias_checks=raw["alias_checks"],
        alias_error=raw["alias_error"],
        consistent_aliases=raw["consistent_aliases"],
        exposed=int(exposed),
        lost_wording=raw["anchor_error"],
        overedited=raw["overredacted"],
        targets=int(target is not None),
        exact=int(exact),
        labels=int(labels),
        ambiguous=int(ambiguous),
        ambiguous_exact=int(ambiguous and exact),
    )


def compare(model, check):
    totals = defaultdict(lambda: defaultdict(Counter))
    for name, source, target, case, ambiguous in cases():
        audit = defaultdict(Counter)
        marks = case.get("marks") if case else None
        results = outputs(source, model, check, marks=marks, audit=audit)
        values = {
            k: counts(out, target, case, ambiguous, reason) for k, (out, reason) in results.items()
        }
        if marks is not None:
            for key, value in values.items():
                value.update(audit[key])
                value["incomplete_without_probe_hit"] = int(
                    value["incomplete"] and not value["exposed"]
                )
        before, after = values["greedy"], values["contextual"]
        changes = Counter()
        for key in (
            "success",
            "unsafe_return",
            "abstained",
            "exposed",
            *(("incomplete",) if marks is not None else ()),
            "lost_wording",
            "overedited",
            "labels",
            "alias_error",
            "ambiguous_exact",
            "probed_returns",
            "returned_eligible",
        ):
            changes["new_" + key] = int(after[key] and not before[key])
            changes["lost_" + key] = int(before[key] and not after[key])
        for group in (name, name + "/" + source.language):
            for method, value in values.items():
                totals[group][method].update(value)
                if reason := results[method][1]:
                    totals[group][method + "_reasons"][reason] += 1
            totals[group]["paired"].update(changes)
    return {k: dict(v) for k, v in totals.items()}


def revision():
    from anonymini.model import checksum
    from research import contextual

    from .report import code_provenance

    scripts = [
        contextual.__file__,
        __file__,
        Path(__file__).with_name("decoding.py"),
        Path(__file__).with_name("diagnostics.py"),
        VALIDATION_REVIEW,
        LEDGER,
    ]
    return digest([code_provenance()["sha256"], *[checksum(Path(p)) for p in scripts]])


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    model_arguments(parser)
    parser.add_argument("--output", type=Path, required=True, action=_Once)
    args = parser.parse_args()
    validate_arguments(args)
    result_path(args)
    with development_model(args) as (model, selection, check):
        from research import contextual

        initial = revision()
        report = compare(model, check)
        if revision() != initial:
            raise ValueError("changed development inputs")
        result = {
            "base": model.base,
            "base_revision": model.revision,
            "hardware": hardware(),
            "python": python_version(),
            "limits": runtime_limits(),
            "size": args.size,
            "adapter": args.expected_sha256,
            "selection": selection,
            "peak_mib": check(),
            "revision": initial,
            "config": contextual.CONFIG,
            "development": report,
        }
    write_new(args.output, result)
    print(json.dumps({k: v["paired"] for k, v in report.items() if "/" not in k}, sort_keys=True))


if __name__ == "__main__":
    main()
