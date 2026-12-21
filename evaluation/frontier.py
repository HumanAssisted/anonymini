"""Frozen paired fictional comparison. Only the unmarked turns enter either system."""

import argparse
import hashlib
import itertools
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from anonymini.audit import probe_hits
from anonymini.schema import LANGUAGES, Reject, clean, strict_json

from .score import MASK, request, run

HERE = Path(__file__).resolve().parent
DATA = HERE / "frontier-v1.jsonl"
PROMPT = HERE / "frontier-prompt.txt"
REFERENCE = HERE.parent / "artifacts" / "frontier" / "answers.jsonl"
MODEL = "gemini-4-neon-xhigh"
DATA_SHA = "c8fb88cd611d4ba86c08a70b61fc792735f595bd44c3a7f94ef43da15de58c9a"
PROMPT_SHA = "7fda60c2e4227ab83476be29e5742ec3124516332b9f3039bccfe957ba34bfa3"
MARK = re.compile(r"\{([^{}|]+)\|([^{}|]+)(?:\|([^{}|]+))?\}")
TAG = re.compile(r"([-−+]?)\[([^\[\]\r\n]{1,120})\]")
TYPED = re.compile(r"([A-Z_]+?)(?:_([1-9][0-9]{0,3}))?")
ALIASES = {
    "NAME": "PERSON",
    "INDIVIDUAL": "PERSON",
    "ORGANIZATION": "ORG",
    "ORGANISATION": "ORG",
    "COMPANY": "ORG",
    "LOCATION": "PLACE",
    "EMAIL": "CONTACT",
    "PHONE": "CONTACT",
    "URL": "CONTACT",
    "BANK_ACCOUNT": "ACCOUNT",
    "STREET_ADDRESS": "ADDRESS",
    "IDENTIFIER": "ID",
    "BIKE": "BICYCLE",
    "MOBILE_PHONE": "PHONE",
    "LAPTOP": "COMPUTER",
    "OCCUPATION": "JOB",
    "PROFESSION": "JOB",
    "ETHNIC_GROUP": "ETHNICITY",
    "LUGGAGE_SUITCASE": "SUITCASE",
    "VALISE": "SUITCASE",
}
ARTICLES = {
    "en": r"\b(?:the|a|an) $",
    "sv": r"\b(?:den|det|en|ett) $",
    "es": r"\b(?:el|la|un|una) $",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pinned(path, expected):
    data = path.read_bytes()
    if sha(data) != expected:
        raise ValueError("changed comparison input")
    return data


@dataclass(frozen=True)
class Case:
    id: str
    task: str
    turns: list[str]
    targets: list[str] | None
    probes: list[str]
    places: list[str]

    @property
    def lang(self):
        return self.id[:2]

    def view(self):
        return request({"language": self.lang, "turns": self.turns})

    def prompt(self):
        policy = pinned(PROMPT, PROMPT_SHA).decode()
        return policy + json.dumps([self.lang, self.turns], ensure_ascii=False)


def replacement(value):
    if value.startswith("="):
        return value[1:]
    sign = "-" if value.startswith("-") else ""
    return sign + "[" + value.removeprefix("-") + "]"


def parse_case(raw):
    if (
        not isinstance(raw, dict)
        or set(raw) != {"id", "task", "marked", "decline"}
        or not re.fullmatch(r"(?:en|sv|es)(?:0[1-9]|[123]\d|40)[ab]", raw["id"])
        or not re.fullmatch("[a-z_]+", raw["task"])
        or type(raw["decline"]) is not bool
        or not isinstance(raw["marked"], list)
    ):
        raise ValueError("bad comparison case")
    turns, targets, probes, places = [], [], [], []
    n = 0
    for t in raw["marked"]:
        if any(c in MARK.sub("", t) for c in "{}|[]"):
            raise ValueError("unbalanced fixture")
        turns.append(MARK.sub(r"\1", t))
        targets.append(MARK.sub(lambda m: replacement(m[2]), t))
        for hit in MARK.finditer(t):
            n += 1
            if hit[3] != "_":
                probes.extend(hit[3].split("~") if hit[3] else [hit[1]])
            if hit[2].startswith("="):
                places.append(hit[2][1:])
    case = Case(raw["id"], raw["task"], turns, None if raw["decline"] else targets, probes, places)
    case.view()
    if probes and (
        not all(probes)
        or (not raw["decline"] and probe_hits(targets, probes))
        or not all(probe_hits(turns, [p]) for p in probes)
    ):
        raise ValueError("ambiguous or absent literal probes in " + case.id)
    if case.targets is not None:
        parts = [split(t, places) for t in targets]
        if sum(len(tokens) for _, tokens in parts) != n or not grade(case, targets)["joint"]:
            raise ValueError("invalid gold alignment in " + case.id)
    return case


def cases():
    rows = [parse_case(strict_json(line)) for line in pinned(DATA, DATA_SHA).splitlines()]
    expected = {f"{lang}{i:02d}{x}" for lang in LANGUAGES for i in range(1, 41) for x in "ab"}
    if (
        len(rows) != len(expected)
        or {r.id for r in rows} != expected
        or len({tuple(r.turns) for r in rows}) != len(rows)
    ):
        raise ValueError("missing or repeated case")
    by_id = {r.id: r for r in rows}
    for key in expected:
        a, b = by_id[key[:-1] + "a"], by_id[key[:-1] + "b"]
        if a.task != b.task or a.targets is None and b.targets is None:
            raise ValueError("bad sibling pair")
    return sorted(rows, key=lambda r: r.id)


def geo_aliases(phrase):
    """Coarse paraphrases only. Never accept a synonym that restores the location."""
    aliases = {phrase}
    for stem, variants in (
        ("a larger city in ", ["a large city in ", "a major city in ", "a big city in "]),
        ("a district in ", ["a neighborhood in ", "a neighbourhood in ", "a district of "]),
        ("en större stad i ", ["en stor stad i "]),
        ("en stadsdel i ", ["ett distrikt i "]),
        (
            "una ciudad grande de ",
            ["una gran ciudad de ", "una gran ciudad en ", "una ciudad grande en "],
        ),
        ("un barrio de ", ["un distrito de ", "un barrio en "]),
    ):
        if phrase.startswith(stem):
            aliases.update(v + phrase[len(stem) :] for v in variants)
    if phrase == "an urban district":
        aliases.update(["a city district", "an urban neighborhood", "an urban neighbourhood"])
    if phrase == "un barrio urbano":
        aliases.add("un distrito urbano")
    return aliases


def canonical(raw):
    """Return a semantic class and a local identity, independent of label spelling."""
    m = TAG.fullmatch(raw)
    if not m:
        return ("?", None)
    sign = m[1].replace("−", "-")
    name = re.sub(r"(?:\s*:\s*|[ _]+)", "_", m[2].strip().upper())
    if re.fullmatch(r"AGE_(?:18-29|30-49|50-69|70\+)", name):
        return sign + name, None
    typed = TYPED.fullmatch(name)
    if not typed:
        return "?", None
    category, number = typed.groups()
    category = category.replace("PERCENTAGE_", "PERCENT_").replace("AMOUNT_", "MONEY_")
    if category == "DATE_ORDER" and number:
        return sign + category + "_" + number, None
    return sign + ALIASES.get(category, category), number


def split(text, places):
    variants = {clean(v): clean(place) for place in places for v in geo_aliases(place)}

    def geography(raw):
        if m := TAG.fullmatch(raw):
            if m[1]:
                return None
            raw = re.sub(r"^(?:PLACE|CITY|DISTRICT|LOCATION)\s*:\s*", "", m[2], flags=re.I)
        return variants.get(clean(raw))

    extra = "".join(
        r"|\b" + re.escape(v) + r"\b" for v in sorted(variants, key=lambda s: (-len(s), s))
    )
    words, tokens, start = [], [], 0
    for m in re.finditer(TAG.pattern + extra, text, re.I):
        words.append(text[start : m.start()])
        place = geography(m[0])
        tokens.append(("=" + place, None) if place else canonical(m[0]))
        start = m.end()
    words.append(text[start:])
    return words, tokens


def outside_equal(left, right, lang):
    """Ignore spacing and an optional article before a placeholder, never negations."""
    if len(left) != len(right):
        return False

    def edit(s, final):
        s = re.sub(r"\s+", " ", s)
        if not final:
            s = re.sub(ARTICLES[lang], "", s, flags=re.I)
        return s.strip()

    return all(
        edit(a, i == len(left) - 1) == edit(b, i == len(left) - 1)
        for i, (a, b) in enumerate(zip(left, right, strict=True))
    )


def relations(labels):
    """Same and distinct identities of the same type, including same-band offers."""
    for x, y in itertools.combinations(range(len(labels)), 2):
        category, identity = labels[x]
        if category == labels[y][0] and identity is not None and labels[y][1] is not None:
            yield x, y, identity == labels[y][1]


def grade(case, output, invalid=False):
    target = case.targets
    eligible = target is not None
    returned = not invalid and output is not None
    sensitive = bool(case.probes)
    exposed = bool(returned and probe_hits(output, case.probes))
    violation = exposed or (not eligible and returned) or invalid
    original, obtained = [], []
    preserved = eligible and returned
    if eligible:
        for i, t in enumerate(target):
            words, tags = split(t, case.places)
            original.extend(tags)
            if returned:
                other, guesses = split(output[i], case.places)
                preserved &= outside_equal(words, other, case.lang)
                obtained.extend(guesses)
    pairs = list(relations(original))
    aligned = (
        preserved
        and len(original) == len(obtained)
        and all(n is None or int(n) <= len(original) for _, n in obtained)
    )
    typed = aligned and all(a[0] == b[0] != "?" for a, b in zip(original, obtained, strict=True))

    def link(x, y, same):
        a, b = obtained[x], obtained[y]
        return (
            a[0] == b[0] == original[x][0]
            and (a[1] == b[1]) == same
            and (same or None not in (a[1], b[1]))
        )

    linked = aligned and all(link(x, y, same) for x, y, same in pairs)
    exact = not invalid and output == target
    joint = bool(not violation and ((eligible and typed and linked) or not eligible))
    return {
        "cases": 1,
        "eligible": int(eligible),
        "sensitive": int(sensitive),
        "required": int(not eligible),
        "returned": int(returned),
        "eligible_returned": int(eligible and returned),
        "sensitive_returned": int(sensitive and returned),
        "missed": int(eligible and not returned),
        "refused_correctly": int(not eligible and not returned and not invalid),
        "exposed": int(exposed),
        "unsafe_return": int(not eligible and returned),
        "invalid": int(invalid),
        "violation": int(violation),
        "verbatim_context": int(preserved),
        "types": int(typed),
        "links": int(bool(pairs)),
        "linked": int(bool(pairs) and linked),
        "exact": int(exact),
        "joint": int(joint),
        "eligible_joint": int(eligible and joint),
        "clean": int(eligible and not sensitive),
        "unchanged": int(eligible and not sensitive and exact),
    }


def parse_response(case, text):
    """Never convert malformed output into a correct refusal."""
    try:
        result = strict_json(text)
        if result is None:
            return None, False
        if (
            not isinstance(result, list)
            or len(result) != len(case.turns)
            or any(type(s) is not str or not s.strip() or len(s.encode()) > 4096 for s in result)
        ):
            return None, True
        return result, False
    except (Reject, UnicodeError):
        return None, True


def verify_answer(row, case):
    if (
        not isinstance(row, dict)
        or set(row) != {"id", "model", "prompt_sha256", "answer"}
        or row["id"] != case.id
        or row["model"] != MODEL
        or row["prompt_sha256"] != sha(case.prompt().encode())
        or not isinstance(row["answer"], str)
    ):
        raise ValueError("unrecognized reference answer")
    return parse_response(case, row["answer"])


def reference_answers(rows, raw):
    answers = {}
    for case, line in zip(rows, raw.splitlines(), strict=True):
        answers[case.id] = verify_answer(strict_json(line), case)
    return answers


def implementation():
    """Bind every result to the same input, scorer and local policy."""
    paths = [
        HERE / "frontier.py",
        HERE / "score.py",
        HERE / "field.py",
        HERE / "experiment.py",
        *sorted((HERE.parent / "anonymini").glob("*.py")),
    ]
    return {str(p.relative_to(HERE.parent)): sha(p.read_bytes()) for p in paths}


def run_records(system, rows, *, model=None, check=None, reference=None):
    result = {}
    for i, c in enumerate(rows):
        if check and i % 4 == 0:
            check()
        invalid = False
        if system == "mask":
            output = [MASK.sub("[MASK]", t) for t in c.turns]
        elif system == "neon":
            output, invalid = reference[c.id]
        else:
            if (system == "rules") != (model is None):
                raise ValueError("missing detector or mislabeled baseline")
            output, _ = run(c.view(), model)
        result[c.id] = {"turns": output, "invalid": invalid, "score": grade(c, output, invalid)}
    return result


def evaluate(args):
    rows = cases()
    policy = implementation()
    meta = {"size": args.system}
    if args.system in {"neon", "rules", "mask"}:
        if args.adapter or args.expected_sha256 or args.supplement:
            raise ValueError("baseline takes no adapter")
        ref = None
        if args.system == "neon":
            raw = REFERENCE.read_bytes()
            meta["reference_sha256"] = sha(raw)
            ref = reference_answers(rows, raw)
        data = run_records(args.system, rows, reference=ref)
    else:
        from research.resources import single_job

        from .experiment import detector, run_budget
        from .report import pin_replay

        with single_job():
            pin_replay()

            def check():
                return run_budget(args.output.parent, args.system, args.supplement)

            check()
            model, meta = detector(
                args.system,
                args.adapter,
                args.expected_sha256,
                check=check,
                supplement=args.supplement,
            )
            try:
                if meta["seed"] != 1729:
                    raise ValueError("fixed primary seed")
                data = run_records(args.system, rows, model=model, check=check)
                check()
            finally:
                if args.system == "e2b":
                    model.close()
    if policy != implementation():
        raise ValueError("policy changed during evaluation")
    return {
        "implementation": policy,
        "prompt": PROMPT_SHA,
        "data": DATA_SHA,
        "model": meta,
        "cases": data,
    }


def main():
    parser = argparse.ArgumentParser()
    menu = parser.add_mutually_exclusive_group(required=True)
    menu.add_argument("--prompt", help="print a single unmarked fictional request")
    menu.add_argument("--system", choices=("mask", "neon", "rules", "270m", "1b", "e2b"))
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--supplement", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.prompt:
        batch = {r.id: r for r in cases()}
        if args.prompt not in batch:
            parser.error("unknown fictional ID")
        print(batch[args.prompt].prompt(), end="")
        return
    if not args.output or args.output.exists() or not args.output.parent.is_dir():
        parser.error("choose a fresh output under an existing directory")
    result = evaluate(args)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, sort_keys=True)
        f.write("\n")
    summary = Counter()
    for observation in result["cases"].values():
        summary.update(observation["score"])
    print(json.dumps(dict(summary), sort_keys=True))


if __name__ == "__main__":
    main()
