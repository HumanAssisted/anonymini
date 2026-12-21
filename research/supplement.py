"""Additional fictional paragraphs. Only approved content can enter an extended fit."""

import argparse
import hashlib
import random
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from string import Formatter

from anonymini.audit import LABEL, probe_hits, residual
from anonymini.schema import LANGUAGES, Reject, Span, checked, clean

from . import supplement_frames as frames
from .corpus import digest, serialized, slot_boundary
from .review import decisions, ticket, validate_policy

EDITION = "fiction-supplement-v1"
LEDGER = Path(__file__).with_name("supplement-review.jsonl")
PER_FRAME = 32
# Thirty-two adults in four bands. Exclude all validation slot values.
AGES = (
    18,
    19,
    20,
    22,
    24,
    26,
    28,
    29,
    30,
    33,
    35,
    38,
    41,
    44,
    47,
    49,
    50,
    52,
    54,
    55,
    58,
    61,
    63,
    68,
    71,
    72,
    74,
    75,
    77,
    78,
    79,
    81,
)
MONTHS = {
    "en": "January February March April May June July August September October November December".split(),
    "sv": "januari februari mars april maj juni juli augusti september oktober november december".split(),
    "es": "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre".split(),
}
PERIODS = {
    "en": ("hours", "days", "weeks", "months"),
    "sv": ("timmar", "dagar", "veckor", "månader"),
    "es": ("horas", "días", "semanas", "meses"),
}
STREETS = {
    "en": ("Rainchime Road", "Bluefern Lane", "Tideglass Street", "Velvetmill Avenue"),
    "sv": ("Regnklocksvägen", "Blåormbunkegränd", "Timglasgatan", "Sammetskvarnsvägen"),
    "es": (
        "Calle del Campanario Azul",
        "Calle de la Pluma Dorada",
        "Calle del Nido de Cobre",
        "Calle del Reloj de Seda",
    ),
}


@dataclass(frozen=True)
class Slot:
    text: str
    kind: str
    category: str = ""


def order(family, key):
    values = list(range(PER_FRAME))
    random.Random(digest([EDITION, family, key])).shuffle(values)
    return values


def price(language, i, counter=False):
    # An independent integer oracle. Three quarters of counteroffers
    # share a band and need numeric references. The rest cross a band.
    names = (
        "UNITS",
        "TENS",
        "HUNDREDS",
        "THOUSANDS",
        "TENS_OF_THOUSANDS",
        "HUNDREDS_OF_THOUSANDS",
        "MILLIONS",
        "THOUSANDS",
    )
    column, variant = i % 8, i // 8
    scale = min(column, 6) if column != 7 else 3
    units = (2 + variant) * (10**scale) + (13 if scale >= 2 else 0)
    if column == 7:
        units += 173
    if counter:
        units += 1 + units // 10
        if variant in (1, 3) and column in (1, 2, 3, 5):
            column += 1
            units *= 10
    value = f"{units:,}"
    fraction = ""
    if variant == 2:
        fraction = ("." if language == "en" else ",") + ("75" if counter else "50")
    if language == "en":
        source = ("£" if variant % 2 else "$") + value + fraction
    elif language == "sv":
        source = value.replace(",", " ") + fraction + " kr"
    else:
        source = value.replace(",", ".") + fraction + " €"
    return Slot(source, "MONEY", "MONEY_" + names[column])


def slots(lang, family, frame):
    keys = "name surname company cost age percent wait object place identity job event code date".split()
    deck = {key: order(family, key) for key in keys}
    for index in range(PER_FRAME):
        draw = {k: col[index] for k, col in deck.items()}
        # Eight roles and eight events give 64 pairings. Draw a balanced
        # half of them without repeating a pair in the same family.
        if "{job}" in frame and "{event}" in frame:
            draw["event"] = (draw["job"] % 8 + draw["job"] // 8) % 8
        name, last = draw["name"], draw["surname"]
        first = frames.FIRST[name]
        surname = frames.LAST[last]
        other = frames.FIRST[(name + 13) % 32] + " " + frames.LAST[(last + 7) % 32]
        mail = f"{first}.{surname}.{index + 10}@example.invalid".lower()
        # One of eight ordinary object categories, each with four
        # identifying embellishments. Keep the category when linking.
        mark, item = divmod(draw["object"], len(frames.TYPES))
        short = frames.ITEMS[lang][item]
        long = short + " " + frames.MARKS[lang][mark]
        brand = frames.BRANDS[draw["company"]]
        chosen = draw["object"] % 3
        again = frames.ITEMS[lang][chosen]
        branded = {
            "en": f"the {brand} {again.removeprefix('the ')}",
            "sv": f"en {brand}-" + ("resväska", "ryggsäck", "cykel")[chosen],
            "es": f"{again} {brand}",
        }[lang]
        code = draw["code"] + 101
        street = STREETS[lang][draw["code"] % 4]
        street = f"{code} {street}" if lang == "en" else f"{street} {code}"
        date = draw["date"]
        year = 2021 + date // 8
        period = ("JAN_APR", "MAY_AUG", "SEP_DEC")[(date % 12) // 4]
        day = 1 + date * 5 % 28
        month = MONTHS[lang][date % 12]
        date = {
            "en": f"{month} {day}, {year}",
            "sv": f"{day} {month} {year}",
            "es": f"{day} de {month} de {year}",
        }[lang]
        unit, duration = divmod(draw["wait"], 8)
        wait = f"{2 + duration} {PERIODS[lang][unit]}"
        duration_label = "DURATION_" + PERIODS["en"][unit].upper()
        percent = draw["percent"]
        if percent < 4:
            percentage = f"0{'.' if lang == 'en' else ','}{2 * percent + 1}%"
            category = "PERCENT_SUBUNIT"
        elif percent < 12:
            percentage = f"{percent - 2}%"
            category = "PERCENT_UNITS"
        else:
            percentage = f"{10 + 3 * (percent - 12)}%"
            category = "PERCENT_TENS"
        reference = ("FRD", "JOB", "RTN", "COVE")[draw["code"] % 4]
        account = ("TEST-AC", "FAKE-AC", "AC-TEST", "TEST")[draw["code"] % 4]
        identity = Slot(frames.IDENTITIES[lang][draw["identity"] % 8], "ETHNICITY")
        yield {
            "person": Slot(first + " " + surname, "PERSON"),
            "first": Slot(first, "PERSON"),
            "family": Slot(surname, "PERSON"),
            "other": Slot(other, "PERSON"),
            "price": price(lang, draw["cost"]),
            "second_price": price(lang, draw["cost"], counter=True),
            "percent": Slot(percentage, "MONEY", category),
            "age": Slot(str(AGES[draw["age"]]), "AGE"),
            "wait": Slot(wait, "DURATION", duration_label),
            "date": Slot(date, "DATE", "DATE_" + period),
            "mail": Slot(mail, "CONTACT"),
            "code": Slot(f"{reference}-{42000 + code}", "ID"),
            "account": Slot(f"{account}-{71000 + code}", "ACCOUNT"),
            "street": Slot(street, "ADDRESS"),
            "city": Slot(frames.CITIES[lang].split("|")[draw["place"] % 8], "PLACE"),
            "district": Slot(frames.DISTRICTS[draw["place"] % 8], "PLACE"),
            "identity": identity,
            "identity_person": identity,
            "job": Slot(frames.ROLES[lang][draw["job"] % 8], "JOB"),
            "company": Slot(frames.BRANDS[draw["company"]], "ORG"),
            "event": Slot(frames.EVENTS[lang][draw["event"] % 8], "EVENT"),
            "object": Slot(long, "DETAIL", frames.TYPES[item]),
            "branded": Slot(branded, "DETAIL", frames.TYPES[chosen]),
            "item_again": Slot(again, "DETAIL", frames.TYPES[chosen]),
            "short_object": Slot(short, "DETAIL", frames.TYPES[item]),
        }


def proposals():
    for lang in LANGUAGES:
        for frame in frames.PARAGRAPHS[lang].strip().splitlines():
            family = digest([lang, frame])[:16]
            for values in slots(lang, family, frame):
                source = ""
                spans = []
                ordered = []
                for literal, key, spec, convert in Formatter().parse(frame):
                    if spec or convert:
                        raise Reject("template")
                    source += literal
                    if key:
                        slot = values[key]
                        source, text = slot_boundary(lang, source, slot.text)
                        if text != slot.text:
                            slot = replace(slot, text=text)
                        ordered.append((key, slot))
                        spans.append(Span(len(source), len(source) + len(slot.text), slot.kind))
                        source += slot.text
                yield row(lang, family, source, spans), ordered
        for plain in frames.ORDINARY[lang].strip().splitlines():
            family = digest([lang, plain])[:16]
            for ending in frames.QUALIFIERS[lang]:
                yield row(lang, family, plain + ending, []), []


def row(lang, family, source, spans):
    return {
        "id": digest([EDITION, lang, source])[:24],
        "family": family,
        "language": lang,
        "text": source,
        "spans": [asdict(s) for s in checked(source, spans)],
    }


# Independent expected targets for these specific fictional families. Unknown
# place names are not accepted here, even if generic PLACE would be legal.
_CITY_REGIONS = {
    "en": (
        "in Sweden",
        "in Sweden",
        "in France",
        "in Spain",
        "in Norway",
        "in Finland",
        "in the UK",
        "in the US",
    ),
    "sv": (
        "i Sverige",
        "i Sverige",
        "i Frankrike",
        "i Spanien",
        "i Norge",
        "i Finland",
        "i Storbritannien",
        "i USA",
    ),
    "es": (
        "de Suecia",
        "de Suecia",
        "de Francia",
        "de España",
        "de Noruega",
        "de Finlandia",
        "del Reino Unido",
        "de Estados Unidos",
    ),
}
_CITY = {"en": "a larger city", "sv": "en större stad", "es": "una ciudad grande"}
_DISTRICT = {
    "en": ("an urban district", "a district in Stockholm", "a district in New York"),
    "sv": ("en stadsdel", "en stadsdel i Stockholm", "en stadsdel i New York"),
    "es": ("un barrio urbano", "un barrio de Estocolmo", "un barrio de Nueva York"),
}
_ROLES = {"first": "person", "family": "person", "short_object": "object", "item_again": "branded"}


def validate_targets(record, ordered, review):
    """Check slot semantics, repeated mentions and all unchanged characters."""
    links = {}
    categories = {}
    numbering = {}
    prices = {key: s.category for key, s in ordered if key in {"price", "second_price"}}
    same_band = len(prices) == 2 and len(set(prices.values())) == 1
    # Independent expectations. Keep the risk set explicit so a renderer
    # regression cannot silently change what this check accepts.
    risks = {s.kind for _, s in ordered} & {
        "JOB",
        "DETAIL",
        "EVENT",
        "ETHNICITY",
        "AGE",
        "ORG",
        "ADDRESS",
    }
    broaden = bool(risks) or len({s.text for _, s in ordered if s.kind == "PLACE"}) > 1
    lang = record["language"]
    pieces = []
    end = 0
    for (name, slot), value, span in zip(
        ordered, review["replacements"], record["spans"], strict=True
    ):
        if record["text"][span["start"] : span["end"]] != slot.text or span["kind"] != slot.kind:
            raise Reject("slot_alignment")
        pieces.extend([record["text"][end : span["start"]], value])
        end = span["end"]
        role = _ROLES.get(name, name)
        if slot.kind != "PLACE" and not LABEL.fullmatch(value):
            raise Reject("label")
        if slot.kind == "AGE":
            age = int(slot.text)
            band = (
                "18-29" if age <= 29 else "30-49" if age <= 49 else "50-69" if age <= 69 else "70+"
            )
            expected = "[ADULT]" if len(risks) > 1 else f"[AGE_{band}]"
        elif name == "city":
            index = frames.CITIES[lang].split("|").index(slot.text)
            expected = (
                {"en": "a city", "sv": "en stad", "es": "una ciudad"}[lang]
                if broaden
                else _CITY[lang] + " " + _CITY_REGIONS[lang][index]
            )
        elif name == "district":
            nyc = slot.text in {"Queens", "Brooklyn", "Manhattan"}
            expected = _DISTRICT[lang][0 if broaden else 2 if nyc else 1]
        elif slot.kind == "MONEY":
            numbered = name in prices and same_band
            suffix = ("_2" if name == "second_price" else "_1") if numbered else ""
            expected = f"[{slot.category}{suffix}]"
        else:
            category = slot.category or slot.kind
            table = numbering.setdefault(category, {})
            number = table.setdefault(role, len(table) + 1)
            expected = f"[{category}_{number}]"
        if value != expected:
            raise Reject("category")
        if links.setdefault(role, value) != value:
            raise Reject("reference_split")
        if categories.setdefault(value, role) != role:
            raise Reject("reference_merge")
        if slot.kind in {
            "PERSON",
            "ORG",
            "CONTACT",
            "ID",
            "ACCOUNT",
            "ADDRESS",
            "ETHNICITY",
            "DETAIL",
            "JOB",
            "EVENT",
        }:
            if clean(slot.text) in clean(LABEL.sub("", review["target"])):
                raise Reject("residual")
    pieces.append(record["text"][end:])
    if "".join(pieces) != review["target"]:
        raise Reject("literal")
    if residual([review["target"]]) or probe_hits([review["target"]], [s.text for _, s in ordered]):
        raise Reject("residual")
    if not ordered and record["text"] != review["target"]:
        raise Reject("negative")


def queue():
    from .corpus import annotations, paragraphs

    seen = {clean(r["text"]) for split in ("train", "validation") for r in paragraphs(split)}
    validation = list(paragraphs("validation"))
    families = {r["family"] for r in validation}
    values = {clean(s.source(r["text"])) for r in validation for s in annotations(r)}
    for record, ordered in proposals():
        if record["family"] in families or any(clean(s.text) in values for _, s in ordered):
            raise Reject("split_overlap")
        if clean(record["text"]) in seen:
            raise Reject("duplicate")
        seen.add(clean(record["text"]))
        review = ticket(record)
        validate_targets(record, ordered, review)
        validate_policy(record, review["target"])
        yield record, review


def reviewed_rows(path=LEDGER):
    approved = decisions(path)
    result = []
    for record, check in queue():
        item = approved.pop(record["id"], None)
        if item is None or item["decision"] != "approve" or item["binding"] != check["binding"]:
            raise Reject("supplement_review")
        result.append(record)
    if approved or not result:
        raise Reject("supplement_review")
    return result


def lineage():
    root = Path(__file__).parent
    return {
        "edition": EDITION,
        "files": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in (
                "supplement.py",
                "supplement_frames.py",
                LEDGER.name,
            )
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["queue", "check"])
    args = parser.parse_args()
    if args.action == "queue":
        for _, item in queue():
            print(serialized(item))
    else:
        records = reviewed_rows()
        print(
            serialized(
                {
                    "rows": len(records),
                    "languages": Counter(r["language"] for r in records),
                    "sha256": digest(records),
                }
            )
        )
