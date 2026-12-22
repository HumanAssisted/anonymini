"""Order of magnitude for a whole financial mention. Never serialize parsed values."""

import re
from collections import defaultdict
from dataclasses import dataclass, replace
from decimal import Decimal, localcontext

from .schema import Reject, Span, checked, clean

BANDS = (
    "UNITS",
    "TENS",
    "HUNDREDS",
    "THOUSANDS",
    "TENS_OF_THOUSANDS",
    "HUNDREDS_OF_THOUSANDS",
    "MILLIONS",
    "TENS_OF_MILLIONS",
    "HUNDREDS_OF_MILLIONS",
    "BILLIONS_OR_MORE",
)
AMOUNT_LABEL = r"(?:MONEY|PERCENT)_(?:ZERO|SUBUNIT|" + "|".join(BANDS) + r")(?:_[1-9]\d*)?"

# Use only unambiguous aliases when testing whether two offers are the same.
# In particular an unspecified dollar or krona need not denote USD or SEK.
_UNITS = {
    "peso": "peso pesos",
    "dollar": "$ dollar dollars dólar dólares buck bucks",
    "eur": "€ eur euro euros",
    "gbp": "£ gbp pound pounds libra libras",
    "krona": "kr krona kronor",
    "percent": "% percent procent",
    "cent": "cent cents céntimo céntimos",
    "ore": "öre",
}
_UNITS_BY_NAME = {name: key for key, names in _UNITS.items() for name in names.split()}
_UNITS_BY_NAME["por ciento"] = "percent"
_UNITS_BY_NAME["per cent"] = "percent"
_UNITS_BY_NAME.update({key: key for key in "¥ ₹ usd sek nok dkk chf cad aud".split()})
_FAMILIES = {"dollar": {"usd", "aud", "cad"}, "krona": {"sek", "nok", "dkk"}}
_SCALES = {
    "hundred": 100,
    "hundra": 100,
    "k": 1000,
    "grand": 1000,
    "thousand": 1000,
    "mil": 1000,
    "tusen": 1000,
    "m": 10**6,
    "million": 10**6,
    "miljon": 10**6,
    "miljoner": 10**6,
    "millón": 10**6,
    "millones": 10**6,
    "bn": 10**9,
    "billion": 10**9,
    "miljard": 10**9,
    "miljarder": 10**9,
}


def _alternatives(parts):
    return "(?:" + "|".join(re.escape(s) for s in sorted(parts, key=lambda s: (-len(s), s))) + ")"


def _word_table():
    words = {}
    for labels in (
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen",
        "noll ett två tre fyra fem sex sju åtta nio tio elva tolv tretton fjorton femton sexton sjutton arton nitton",
        "cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince dieciséis diecisiete dieciocho diecinueve veinte veintiuno veintidós veintitrés veinticuatro veinticinco veintiséis veintisiete veintiocho veintinueve",
    ):
        words.update({label: i for i, label in enumerate(labels.split())})
    for decades in (
        "twenty thirty forty fifty sixty seventy eighty ninety",
        "tjugo trettio fyrtio femtio sextio sjuttio åttio nittio",
        "veinte treinta cuarenta cincuenta sesenta setenta ochenta noventa",
    ):
        for i, label in enumerate(decades.split(), start=2):
            words[label] = i * 10
            if decades.startswith("tjugo"):
                for n, digit in enumerate("ett två tre fyra fem sex sju åtta nio".split(), 1):
                    words[label + digit] = i * 10 + n
    for i, label in enumerate(
        "ciento doscientos trescientos cuatrocientos quinientos seiscientos setecientos ochocientos novecientos".split(),
        1,
    ):
        words[label] = 100 * i
    words.update({"un": 1, "una": 1, "cien": 100, "dieciseis": 16, "veintiún": 21})
    return words


_WORDS = _word_table()
CURRENCY = _alternatives(_UNITS_BY_NAME)
SCALE = _alternatives(_SCALES)
NUMBER = r"(?:\d{1,3}(?:[., ]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?|[.,]\d+)"
# The unit of speed in “m/s” and the words “grand total” are not
# multipliers. Use the same decision before and after a currency.
NON_SCALE = r"(?:[km][./-][^\W\d_]|grand +totals?\b)"
# A detector may stop right before the slash in "500m/s". Check the
# original text across the proposed end before interpreting a multiplier.
_UNIT_TAIL = re.compile(
    r"^ *(?:[km][./-][^\W\d_]|(?:mm|cm|dm|km|kg|mg|ml|cl|dl|ms|mph|kph|kwh|kw|"
    r"ma|mah|amp|amps|kwp|mw|hz|khz|mhz|ghz|gb|tb|mb|kb|lbs?|oz|ft|yd|mi|miles?|kilomet(?:er|re)s?|kilómetros?|"
    r"meters?|metres?|metros?|kilos?|kilograms?|kilogramos?|liters?|litres?|litros?)\b)",
    re.I,
)
# A compact salary or rent may end in a scale followed by a billing
# period. Require currency before the number. Bare m/år can be a speed.
_RATE_CURRENCY = _alternatives(
    k for k, v in _UNITS_BY_NAME.items() if v not in ("percent", "cent", "ore")
)
_MONETARY_RATE = re.compile(
    rf"[+−-]?{_RATE_CURRENCY} *[+−-]?{NUMBER} *[km]"
    r"(?=(?:/|-(?:an?|per)-)(?:years?|yrs?|months?|mos?|weeks?|wks?|days?|hours?|hrs?|"
    r"år|mån(?:ad)?|vecka|dag|tim(?:me)?|año|mes|semana|día|hora)\b)",
    re.I,
)
_FALSE_SCALE = re.compile(rf"(?:\b|(?<=\d)){NON_SCALE}", re.I)
NUMBER_WITH_SCALE = rf"{NUMBER}(?: *(?!{NON_SCALE})(?:{SCALE})(?!\w))?"
MONEY_WORDS = (
    r"(?:(?:hundred|thousand|million|billion)(?: and)?|"
    r"(?:en +)?(?:miljon(?:er)?|miljard(?:er)?)|"
    rf"(?:{_alternatives(_WORDS)})?(?:hundra|tusen)(?: och)?|"
    r"(?:treinta|cuarenta|cincuenta|sesenta|setenta|ochenta|noventa) y|"
    r"mil|millón|millones|" + _alternatives(_WORDS) + ")"
)
WRITTEN = rf"(?:{MONEY_WORDS}[ -]){{0,13}}{MONEY_WORDS}"
# Keep unit and scale in the same span. The sign may precede or follow a currency.
# After a suffix symbol preserve the original separator (10%-20% or
# 10%−20%, 100€+100€) verbatim. Never turn subtraction into a hyphenated range.
# A leading sign or a sign inside a currency prefix stays explicit.
# In the percentage convention, 10%+20% proposes a signed change (+20%).
NUMERIC_MONEY = (
    rf"(?<!\w)(?:{_MONETARY_RATE.pattern}|"
    r"(?:(?<![%$€£¥₹])[+−-]|(?<=%)\+)?"
    rf"(?:{CURRENCY} *[+−-]?{NUMBER_WITH_SCALE}(?: +{CURRENCY}(?! *\d))?(?!\w|[.,]\d)|"
    rf"{NUMBER_WITH_SCALE} *(?:de +)?{CURRENCY}(?!\w)))"
)
# Spanish "un veinte por ciento" has an article before the number.
WRITTEN_MONEY = (
    rf"\b(?!una? +(?!(?:mil|millón|{CURRENCY})\b))(?!one +grand +totals?\b)"
    rf"(?:a +(?=hundred|thousand|million|billion))?{WRITTEN}"
    rf"(?:(?= +grand +total\b)| +(?:de +)?(?:{CURRENCY}|grand(?! +totals?\b))(?!\w))"
)
_PREFIX = re.compile(rf"(?P<sign>[+−-])?(?:(?P<unit>{CURRENCY}) *(?P<inner>[+−-])?(?=\d|[.,]\d))?")
_SUFFIX = re.compile(rf"(?: +de)? *(?P<unit>{CURRENCY})$")
_NUMERIC = re.compile(rf"(?P<digits>{NUMBER})(?: *(?P<scale>{SCALE}))?")


_GROUPS = re.compile(r"\d{1,3}([., ])\d{3}(?:\1\d{3})*")


def _digits(raw, *, percentage, scaled):
    """Treat a single three-digit tail as grouping only for unscaled money."""
    if raw.isdecimal():
        return Decimal(raw)
    if re.fullmatch(r"\d*[.,]\d+", raw):
        integer, fraction = re.split("[.,]", raw)
        if percentage or not integer.strip("0") or len(fraction) != 3:
            return Decimal(f"{integer or '0'}.{fraction}")
        if scaled:
            raise Reject("amount")
    if _GROUPS.fullmatch(raw):
        return Decimal(re.sub(r"\D", "", raw))
    decimal = re.search(r"[.,](\d+)$", raw)
    if decimal:
        head = raw[: decimal.start()]
        if (groups := _GROUPS.fullmatch(head)) and groups[1] != decimal[0][0]:
            return Decimal(re.sub(r"\D", "", head) + "." + decimal[1])
    raise Reject("amount")


def _written(raw):
    """Parse supported number words, including compounded Swedish multipliers."""
    words = re.split("[ -]+", raw.removeprefix("a "))
    tokens = []
    for word in words:
        if word in {"and", "och", "y"}:
            if word in {words[0], words[-1]}:
                raise Reject("amount")
            continue
        if word == "en":
            word = "ett"
        compound = re.fullmatch(r"(.+?)(hundra|tusen)", word)
        tokens.extend(compound.groups() if compound else (word,))
    if not tokens or len(tokens) > 28:
        raise Reject("amount")
    total, part, previous, largest = 0, 0, None, 10**10
    for word in tokens:
        if word in _WORDS:
            n = _WORDS[word]
            if previous is not None and not (
                (previous >= 100 and n < 100)
                or (20 <= previous < 100 and previous % 10 == 0 and 0 < n < 10)
            ):
                raise Reject("amount")
            part += n
            previous = n
        elif word in _SCALES and word not in {"k", "m", "bn"}:
            if previous == 0:
                raise Reject("amount")
            factor = _SCALES[word]
            if factor == 100:
                if part >= 100:
                    raise Reject("amount")
                part = (part or 1) * factor
                previous = part
            else:
                if factor >= largest:
                    raise Reject("amount")
                total += (part or 1) * factor
                largest, part, previous = factor, 0, None
        else:
            raise Reject("amount")
    return Decimal(total + part)


@dataclass(frozen=True, repr=False)
class Amount:
    label: str
    sign: str
    unit: str
    value: Decimal


def amount(source: str) -> Amount:
    """Exact values live only in the current view's local comparison table."""
    text = " ".join(clean(source).split())
    prefix = _PREFIX.match(text)
    if prefix["sign"] and prefix["inner"]:
        raise Reject("amount")
    sign = prefix["sign"] or prefix["inner"] or ""
    text = text[prefix.end() :].strip()
    unit = prefix["unit"]
    suffix = _SUFFIX.search(text)
    key = _UNITS_BY_NAME.get(unit, "")
    if suffix:
        other = _UNITS_BY_NAME[suffix["unit"]]
        text = text[: suffix.start()].strip()
        if not key or key == other:
            key = other
        elif other in _FAMILIES.get(key, set()):
            key = other
        elif key in _FAMILIES.get(other, set()):
            pass
        else:
            raise Reject("amount")
    with localcontext() as context:
        context.prec = max(len(text) + 12, 32)
        if match := _NUMERIC.fullmatch(text):
            value = _digits(
                match["digits"], percentage=key == "percent", scaled=bool(match["scale"])
            ) * _SCALES.get(match["scale"], 1)
        else:
            value = _written(text)
        if key in {"cent", "ore"}:
            value /= 100
    if not value:
        band = "ZERO"
    elif value < 1:
        band = "SUBUNIT"
    else:
        band = BANDS[min(value.adjusted(), len(BANDS) - 1)]
    kind = "PERCENT" if key == "percent" else "MONEY"
    return Amount(f"{kind}_{band}", sign.replace("−", "-"), key, value)


# A single unit may govern both ends of an interval. Keep the connector.
# A shared multiplier ("3–5 million") is ambiguous and stays unsupported.
_SCALE_TERM = rf"(?:{SCALE}|hundreds|thousands|millions|billions)"
_TRAILING_SCALE = re.compile(rf"^ *(?!{NON_SCALE}){_SCALE_TERM}\b", re.I)
RANGE_CONNECTOR = r"(?: *[-–—] *| +(?:to|or|till|eller|a|o) +)"
_RANGE = re.compile(
    rf"(?<![\w.,])(?<!\w-)(?P<left>(?:(?P<prefix>{CURRENCY}) *)?{NUMBER})"
    rf"{RANGE_CONNECTOR}"
    rf"(?P<right>{NUMBER}(?: *(?P<suffix>{CURRENCY}))?)(?!\w|[.,]\d)"
    rf"(?! +(?:(?!{NON_SCALE}){_SCALE_TERM}|days?|months?|years?|dagar|år|días?|meses|años?)\b)",
    re.I,
)


def ranges(text):
    for match in _RANGE.finditer(text):
        if bool(match["prefix"]) != bool(match["suffix"]):
            main, bare = ("left", "right") if match["prefix"] else ("right", "left")
            yield (
                Span(*match.span(main), "MONEY"),
                Span(*match.span(bare), "MONEY"),
                match["prefix"] or match["suffix"],
            )


_PARTIAL = re.compile(
    r"\b(?:half|half a|quarter|medio|media|halv|halva|hundred and|thousand and|ciento y|"
    r"point|punto|komma|miljoner och|tusen och) +$",
    re.I,
)


_RANGE_LINK = re.compile(r" *(?:[-–—]|to|till|a|or|eller|o) *", re.I)
_MULTIPLIER = re.compile(rf"(?:\b|(?<=\d)){SCALE}\b|(?:hundra|tusen)\b", re.I)


def _resolve_units(items):
    explicit = {item.unit for item in items.values()} - {""}
    has_fractional = bool(explicit & {"cent", "ore"})
    choices = dict(_FAMILIES)
    choices["ore"] = _FAMILIES["krona"] | {"krona"}
    choices["cent"] = _FAMILIES["dollar"] | {"dollar", "eur"}
    # Resolve generic dollar/krona first, then their fractional units.
    for generic, compatible in choices.items():
        if generic not in explicit:
            continue
        matches = compatible & explicit
        if len(matches) > 1:
            raise Reject("ambiguous")
        if matches:
            unit = next(iter(matches))
            for pos, item in items.items():
                if item.unit == generic:
                    items[pos] = replace(item, unit=unit)
            explicit.remove(generic)
    # A quantity stated in cents or öre has already been rescaled.
    # Never infer that an unqualified repeat uses that fractional unit.
    currencies = explicit - {"percent"}
    percentages = {item.value for item in items.values() if item.unit == "percent"}
    for pos, item in items.items():
        if not item.unit:
            if has_fractional or len(currencies) > 1 or item.value in percentages:
                raise Reject("ambiguous")
            if currencies:
                items[pos] = replace(item, unit=next(iter(currencies)))


# A reply may omit the unit on a disputed amount. Demand financial context,
# an exact earlier anchor and a closed right boundary. Never infer amounts
# from an apartment number, calendar year, a quantity or part of a decimal.
CONDITION = (
    r"(?:only +)?if|unless|provided +that|(?:(?:bara|endast) +)?om|"
    r"(?:s[oó]lo +)?si|siempre +que"
)
_BARE_REPLY = re.compile(
    r"\b(?:dispute[ds]?|reject(?:ed)?|reimburse[ds]?|repay|repaid|charge[ds]?|"
    r"bestrida|bestrider|bestred|återbetala|återbetalar|ersätta|ersätter|"
    r"(?:reclamaría|reclamo|rechazo|rechacé|devolvería|devuelvo)(?: +los)?) +"
    r"(?P<value>(?!(?:19|20)[0-9]{2}\b)(?:[1-9][0-9]{0,2}"
    r"(?:(?:,[0-9]{3}){1,4}|(?:[.][0-9]{3}){1,4}|(?: [0-9]{3}){1,4})|[1-9][0-9]{1,14}))"
    rf"(?=$|[.,;!?](?!\d)| +(?:{CONDITION}|but|instead|men|istället|pero)\b)",
    re.I,
)


def add_amount(text, spans, candidate):
    """Resolve a complete grouped price like 1.100.200.150 only with financial evidence.

    An explicit price, a shared range unit, or a confirmed earlier amount
    can override a phone- or address-shaped number. Never narrow a contact or URL.
    """
    if re.fullmatch(r"[0-9][0-9., ]*[0-9]", candidate.source(text)):
        numeric = Span(candidate.start, candidate.end, "CONTACT")
        if numeric in spans:
            spans[spans.index(numeric)] = candidate
            return
    if not any(s.overlaps(candidate) for s in spans):
        spans.append(candidate)


def corroborate_amounts(view, groups):
    anchors = set()
    for i, turn in enumerate(view.turns):
        spans = groups[i]
        if anchors:
            for m in _BARE_REPLY.finditer(turn.text):
                bare = Span(*m.span("value"), "MONEY")
                if amount(m["value"]).value in anchors:
                    add_amount(turn.text, spans, bare)
            groups[i] = checked(turn.text, sorted(spans))
        money = {s for s in spans if s.kind == "MONEY"}
        if money:
            hints = {bare: unit for main, bare, unit in ranges(turn.text) if main in money}
            for span in money:
                raw = span.source(turn.text)
                item = amount(f"{raw} {hints[span]}" if span in hints else raw)
                if item.unit not in {"", "percent", "cent", "ore"} and not item.sign:
                    anchors.add(item.value)


def offers(view, groups):
    """Link a repeated number with omitted unit only when its unit is unambiguous."""
    items = {}
    for i, (turn, spans) in enumerate(zip(view.turns, groups, strict=True)):
        money = {s for s in spans if s.kind == "MONEY"}
        if not money:
            continue
        hints = {bare: unit for main, bare, unit in ranges(turn.text) if main in money}
        in_order = sorted(money)
        for left, right in zip(in_order, in_order[1:], strict=False):
            connector = turn.text[left.end : right.start]
            if clean(connector).strip() in {"or", "eller", "o"} and all(
                re.search(CURRENCY, s.source(turn.text), re.I) for s in (left, right)
            ):
                continue
            if _RANGE_LINK.fullmatch(connector) and (
                bool(_MULTIPLIER.search(left.source(turn.text)))
                != bool(_MULTIPLIER.search(right.source(turn.text)))
            ):
                raise Reject("amount")
        for s in in_order:
            raw = s.source(turn.text)
            false_scale = _FALSE_SCALE.search(turn.text[s.start :])
            if (
                false_scale
                and false_scale.start() < s.end - s.start
                and not ((rate := _MONETARY_RATE.match(turn.text, s.start)) and rate.end() == s.end)
                or _PARTIAL.search(turn.text[: s.start])
                or _TRAILING_SCALE.match(turn.text[s.end :])
                or (
                    s not in hints
                    and _UNIT_TAIL.match(turn.text[s.end :])
                    and not re.search(CURRENCY, raw, re.I)
                )
            ):
                raise Reject("amount")
            items[i, s] = amount(f"{raw} {hints[s]}" if s in hints else raw)
    _resolve_units(items)
    grouped = defaultdict(dict)
    for item in items.values():
        group = grouped[item.label]
        group.setdefault(item, len(group) + 1)
    result = {}
    for position, item in items.items():
        group = grouped[item.label]
        suffix = f"_{group[item]}" if len(group) > 1 else ""
        result[position] = f"{item.sign}[{item.label}{suffix}]"
    return result
