"""View-local object references. Leave uncertain ordinary language unchanged."""

import re
from collections import Counter
from dataclasses import dataclass, field

from .descriptions import (
    BRANDED,
    CAPITAL,
    ES_COLOR,
    MARKED,
    NEW_ITEM,
    NOUNS,
    UPPER,
    detail_kind,
    named_item,
    vehicle_at,
)
from .schema import Reject, Span, checked, clean

# Explicit singular references only. Pronouns do not assert a new identity.
_LUGGAGE = {"BAG", "SUITCASE", "LUGGAGE_ITEM", "BACKPACK"}
_GENERAL = {
    "BAG": _LUGGAGE,
    "CARRYING_CASE": {"CARRYING_CASE", "INSTRUMENT_CASE"},
    "LUGGAGE_ITEM": _LUGGAGE,
    "VEHICLE": {"CAR", "VEHICLE", "TRAILER"},
    "MUSICAL_INSTRUMENT": {"PIANO", "VIOLIN", "MUSICAL_INSTRUMENT"},
}
# Short references must be ordinary nouns, never the rare word that motivated
# redaction. Keep ownership cues visible when part of a predicted span.
_ALIASES = {
    "en": "violin case|guitar case|cello case|instrument case|carrying case|suitcase|luggage|baggage|carry-on|bag|backpack|rucksack|bicycle|bike|table|boat|toolbox|piano|violin|instrument|car|vehicle|box|house|lamp|cabinet|coat|desk|phone|computer|chair|clock|chest|trailer|wheelchair|kettle|bench|jacket|tool box",
    "sv": "fiolfodralet|gitarrfodralet|cellofodralet|instrumentfodralet|fodralet|resväskan|väskan|bagaget|ryggsäcken|cykeln|bordet|båten|pianot|fiolen|bilen|lådan|huset|lampan|skåpet|datorn|telefonen|mobilen|stolen|klockan|kistan|släpet|rullstolen|vattenkokaren|verktygslådan|jackan|skrivbordet|fordonet|instrumentet|bänken",
    "es": "estuche de (?:guitarra|violín|violonchelo)|estuche|maleta|valija|equipaje|bolso|bolsa|mochila|bicicleta|bici|mesa|barco|piano|violín|coche|caja de herramientas|caja|casa|lámpara|armario|abrigo|escritorio|móvil|teléfono|ordenador|silla de ruedas|silla|reloj|cofre|baúl|remolque|hervidor|instrumento|vehículo|chaqueta|banco de jardín",
}
_SV_OWNED = "fiolfodral|gitarrfodral|cellofodral|instrumentfodral|fodral|resväska|väska|ryggsäck|cykel|bord|båt|piano|fiol|bil|låda|hus|lampa|skåp|dator|telefon|mobil|stol|klocka|kista|släp|rullstol|vattenkokare|verktygslåda|jacka|skrivbord|fordon|instrument|bänk"
_COLORS = {
    "en": "blue|green|red|yellow|orange|black|white|gray|grey|purple|brown|pink|silver|gold|navy|tan|cream",
    "sv": "blå(?:a|tt)?|grön[at]?|röda?|rött|gul[at]?|orangea?|svarta?|vit[at]?|grå(?:a|tt)?|lila|brun[at]?|rosa",
    "es": ES_COLOR,
}
# Only ordinary shade modifiers can cross a hyphen. Do not take the
# last word in a model name, or "blue" from "non-blue", as a colour.
_SHADE = r"(?:(?:bright|midnight|forest|electric|sky|dark|light|pale|deep)(?:-| +))?"
_SHADES = {
    "en": _SHADE,
    "sv": r"(?:(?:klar|ljus|mörk|knall|pastell|havs|sol|brand|vin|skogs)(?=blå|röd|rött|grön|gul|grå|brun|rosa|lila|orange))?",
    "es": "",
}
_COLOR_WORD = {
    lang: re.compile(rf"(?<![\w-])(?P<shade>{_SHADES[lang]})(?P<hue>{colors})(?![\w-])")
    for lang, colors in _COLORS.items()
}
_BRAND_TAIL = {
    lang: re.compile(
        (r" +(?!I(?:['’](?:m|ve|ll|d))?\b)" if lang == "en" else r" +")
        + rf"(?P<token>{_SHADES[lang]}(?:{colors})\b|[('\"“‘«][{UPPER}]|[{UPPER}](?:[^\s.,?!;:)”»\]—–'’\"]|['’](?!s\b))*)"
    )
    for lang, colors in _COLORS.items()
}
# Only treat a lone colour as a reference at a phrase boundary. A following
# noun may describe another item ("den gröna lampan", "la roja camisa").
_ELLIPSIS = {
    "en": re.compile(rf"\bthe +{_SHADES['en']}(?:{_COLORS['en']}) +one\b", re.I),
    "sv": re.compile(rf"\b(?:den|det) +{_SHADES['sv']}(?:{_COLORS['sv']})\b", re.I),
    "es": re.compile(rf"\b(?:el|la) +(?:{_COLORS['es']})\b", re.I),
}
_REF = {
    "en": re.compile(
        rf"\b(?:the|this|that|my|your|our|their|his|her|a|an|another|the other) +(?:{_SHADES['en']}(?:{_COLORS['en']}) +)?"
        rf"(?:{_ALIASES['en']})\b|{_ELLIPSIS['en'].pattern}",
        re.I,
    ),
    "sv": re.compile(
        rf"\b(?:(?:den andra|det andra|den|det|min|din|mitt|ditt|hans|hennes|vår|vårt|deras|sin|sitt|sina|en|ett) +(?:{_SHADES['sv']}(?:{_COLORS['sv']}) +)?)?"
        rf"(?:{_ALIASES['sv']})\b|"
        rf"\b(?:min|din|mitt|ditt|hans|hennes|vår|vårt|deras|sin|sitt|sina|er|ert|era|en|ett|ingen|inget|annan|annat|andra) +(?:{_SHADES['sv']}(?:{_COLORS['sv']}) +)?"
        rf"(?:{_SV_OWNED})\b|{_ELLIPSIS['sv'].pattern}",
        re.I,
    ),
    "es": re.compile(
        rf"\b(?:el|la|mi|tu|su|nuestro|nuestra|vuestro|vuestra|esa|ese|un|una|otro|otra) +(?:{_ALIASES['es']})(?: +(?:{_COLORS['es']}))?\b|{_ELLIPSIS['es'].pattern}",
        re.I,
    ),
}
_OWNER = re.compile(
    r"^(my|your|our|their|his|her|min|din|mitt|ditt|hans|hennes|vår|vårt|deras|sin|sitt|sina|er|ert|era|mi|tu|su|nuestro|nuestra|vuestro|vuestra) +",
    re.I,
)
_INDEFINITE = {
    "a",
    "an",
    "another",
    "other",
    "en",
    "ett",
    "un",
    "una",
    "otra",
    "otro",
    "ingen",
    "inget",
    "annan",
    "annat",
    "andra",
}
_QUOTED = re.compile(r'["“”«»]|(?:^| )[\x27‘]')
# A speaker who checks or stores the only item in a paragraph may
# immediately refer back to it as "my bag". Seeing an object (or someone
# else storing it) provides no such evidence. Never export that inference.
_CUSTODY = {
    "en": re.compile(
        r"(?:^|[.!?] +)I +(?:left|checked|stored|packed|brought|dropped off|handed in) +$", re.I
    ),
    "sv": re.compile(
        r"(?:^|[.!?] +)jag +(?:lämnade|checkade in|ställde|lade|packade|tog med) +$", re.I
    ),
    "es": re.compile(
        r"(?:^|[.!?] +)(?:yo +)?(?:dejé|facturé|guardé|empaqué|traje|entregué) +$", re.I
    ),
}
# A compound modifier does not establish an object mention ("the bag maker").
_FOLLOWS = re.compile(
    r"^(?:$|[.,!?;:]| +(?:is|are|was|were|had|has|needs?|arrived|returned|went|came|belongs?|broke|stays?|stayed|remains?|remained|sat|sits?|fell|disappeared|"
    r"costs?|got|still|can|did|will|might|must|should|would|could|and|or|but|if|because|"
    r"before|after|unless|until|without|again|too|back|here|there|today|tomorrow|yesterday|now|later|"
    r"once|twice|behind|beside|home|away|out|inside|outside|"
    r"(?:[^\W\d_]{2,}ly +)?(?:[^\W\d_]{3,}ed(?! +(?:with|in|like|of|from|on)\b)|broke|fell|went|came|got|was|is)|"
    r"in|at|by|to|on|for|from|along|instead|first|last|please|mine|yours|safe|alone|myself|yourself|ourselves|themselves|herself|himself)\b)",
    re.I,
)


_AFTER = {
    "en": _FOLLOWS,
    "sv": re.compile(
        r"^(?:$|[.,!?;:]| +(?:är|var|blev|finns|fanns|ska|kan|kom|står|ligger|låg|stod|kvar|stannade|blev kvar|återlämnades|lämnades|försvann|saknas|måste|har|hade|behöver|"
        r"gick|går|skulle|höll|hänger|kommit|föll|hem|hemma|borta|[^\W\d_]{3,}ades?(?! +(?:med|av|som|på)\b)|"
        r"din|min|här|där|i|på|till|för|vid|efter|innan|utan|under|hos|från|också|sedan|senare|igen|ännu|redan|idag|igår|imorgon|bredvid|bakom|nu|först|själv|vara|om|och|eller|men|säker|försäkrad|försäkrat)\b)",
        re.I,
    ),
    "es": re.compile(
        r"^(?:$|[.,!?;:]| +(?:es|está|era|estaba|sigue|seguía|llegó|volvió|regresó|devolvieron|fue|quedó|queda|quedaba|se quedó|estuvo|desapareció|tiene|necesita|tengo|puede|puedes|"
        r"enter[ao]|intact[ao]|ha|había|tendrá|será|se|[^\W\d_]{3,}(?:aron|ieron|aba|aban|ió|ó)|"
        r"aquí|allí|hoy|mañana|ayer|después|luego|antes|más|también|junto|detrás|delante|cerca|debajo|si|y|o|pero|para|por|sin|desde|hasta|ahora|primero|primera|en|a|al)\b)",
        re.I,
    ),
}


# Only skip known modifier constructions. A closing quote, unknown verb or
# a distinguishing feature following a color is not evidence of a new noun.
_SV_PRE_MODIFIER = re.compile(
    rf"\b(?:andra|annat|annan|{_SHADES['sv']}(?:{_COLORS['sv']})) +$", re.I
)
_MODIFIER = {
    "sv": re.compile(
        rf"^(?:(?:,| +(?:och|eller)) +{_SHADES['sv']}(?:{_COLORS['sv']}))? +(?:färg(?:en)?|nyans(?:en)?|lampan|tröjan|skjortan|jackan|dörren|väggen|stolen|huset)\b",
        re.I,
    ),
    "es": re.compile(
        rf"^(?:(?:,| +(?:y|o)) +(?:{_COLORS['es']}))? +(?:lámpara|camisa|chaqueta|puerta|pared|silla|casa|es (?:un |el )?color)\b",
        re.I,
    ),
}
_SECOND_GENDER = {
    "sv": re.compile(
        r"(?:fodral(?:et)?|bagage(?:t)?|bord(?:et)?|piano(?:t)?|hus(?:et)?|skåp(?:et)?|fordon(?:et)?|ur(?:et)?|släp(?:et)?|instrument(?:et)?|smycke(?:t)?)\b"
    ),
    "es": re.compile(
        r"\b(?:estuche|equipaje|bolso|barco|piano|violín|coche|armario|abrigo|escritorio|móvil|teléfono|ordenador|reloj|horno|torno|telar|vehículo|camión|remolque|cuadro|baúl|cofre|hervidor|instrumento|banco|broche|telescopio|microscopio|portátil|piso|edificio|taller)\b"
    ),
}


def _article(value, lang):
    if lang == "en":
        return "the"
    first = value.split(" ", 1)[0]
    if lang == "sv":
        if first in {"mitt", "ditt", "vårt", "sitt", "ert", "ett", "det"}:
            return "det"
        if first in {"min", "din", "vår", "sin", "er", "en", "den"}:
            return "den"
    elif first in {
        "el",
        "un",
        "ese",
        "nuestro",
        "vuestro",
        "la",
        "una",
        "esa",
        "nuestra",
        "vuestra",
    }:
        return "el" if first in {"el", "un", "ese", "nuestro", "vuestro"} else "la"
    head = re.split(r"\b(?:med|con|que|de)\b", value, maxsplit=1)[0]
    other = _SECOND_GENDER[lang].search(head)
    return ("det" if other else "den") if lang == "sv" else ("el" if other else "la")


def _modifier(match, text, lang):
    return (
        lang != "en"
        and _ELLIPSIS[lang].fullmatch(match[0])
        and _MODIFIER[lang].match(text[match.end() :])
    )


# A predicted noun immediately before an identifying modifier is a possible
# incomplete description. Let the renderer check it before it can be returned.
_QUALIFIER = {
    language: re.compile(
        r"(?: +|, *)(?:with|made|of|bearing|inlaid|engraved|embroidered|lined with|crowned with|painted|decorated|"
        r"marked|labelled|labeled|tagged|märkt[at]?|etiketterad[et]?|marcad[ao]|etiquetad[ao]|"
        r"med|av(?! +misstag\b)|gjor(?:da?|t)|broderad\w*|målad\w*|dekorerad\w*|"
        + ("" if language == "sv" else "del?|")
        + r"con|que|hech[ao]s?|pintad[ao]s?|bordad[ao]s?|grabad[ao]s?)\b",
        re.I,
    )
    for language in ("en", "es", "sv")
}


# An object mention is a relation to an earlier anchor, not a new anchor just
# because the tagger marks only the noun. Only ignore a prediction wholly
# inside an ordinary common phrase. Revisit it using the full conversation.
def ordinary_reference(text, prediction, language):
    if prediction.kind not in {"DETAIL", "ORG", "PERSON", "JOB"}:
        return False
    for match in _REF[language].finditer(text):
        if match.start() <= prediction.start and prediction.end <= match.end():
            if prediction.kind != "DETAIL" and " " not in match[0]:
                return False
            if CAPITAL.search(match[0][1:]):
                return False
            if _QUALIFIER[language].match(text, match.end()):
                return False
            return True
    return False


_CONNECTOR = re.compile(
    r" *(?:,|and|or|beside|next to|alongside|near|between|och|eller|bredvid|intill|"
    r"y|o|junto a|al lado de|cerca de) +",
    re.I,
)


def spans_joined_by_relation(text, seeds, prediction, language):
    """Protect two whole noun phrases when a prediction swallows their relation."""
    if prediction.kind != "DETAIL":
        return False
    for left, right in zip(seeds, seeds[1:], strict=False):
        if left.kind != "DETAIL" or right.kind != "DETAIL":
            continue
        if not (left.start <= prediction.start < prediction.end <= right.end):
            continue
        if _CONNECTOR.fullmatch(text[left.end : right.start]) and all(
            detail_kind(s.source(text), language) in NOUNS for s in (left, right)
        ):
            return True
    return False


def _color(value, lang):
    # Look only in the head phrase, never at the color of a decoration.
    head = re.split(r"\b(?:with|med|con|que|bearing)\b", value, maxsplit=1)[0]
    m = _COLOR_WORD[lang].search(head)
    if not m:
        return None
    color = m["hue"].replace("grey", "gray")
    if lang == "sv" and color not in {"lila", "rosa"}:
        color = {
            "blått": "blå",
            "grönt": "grön",
            "rött": "röd",
            "gult": "gul",
            "vitt": "vit",
            "grått": "grå",
            "brunt": "brun",
        }.get(color, color.removesuffix("a"))
    # Grammatical gender changes when "la maleta" becomes "el equipaje".
    # Invariant hues such as naranja, rosa and violeta keep their final a.
    if lang == "es" and color in {"roja", "blanca", "negra", "morada", "amarilla", "dorada"}:
        color = color[:-1] + "o"
    return color, m["shade"].rstrip(" -")


@dataclass(repr=False)
class _Object:
    kind: str
    index: int
    owner: str | None
    color: tuple[str, str] | None
    first: tuple[int, int]
    article: str
    descriptions: set[str] = field(default_factory=set)
    features: set[str] = field(default_factory=set)
    mark: str = ""
    labelled: bool = False
    quoted: bool = False
    custody: bool = False

    @property
    def label(self):
        return f"[{self.kind}_{self.index}]"


# In "gave her the suitcase", her is the recipient. Swedish er
# can likewise be the recipient before a definite noun.
_HAS_ARTICLE = re.compile(
    r"^(?:the|a|an|this|that|another|den|det|en|ett|el|la|un|una|ese|esa|otro|otra)\b", re.I
)
_SV_DEFINITE = re.compile(rf"^(?:{_ALIASES['sv']})\b", re.I)
_PRECEDING_OWNER = re.compile(
    r"\b(?:my|your|our|their|his|her|min|din|mitt|ditt|hans|hennes|vår|vårt|deras|sin|sitt|sina|er|ert|era|mi|tu|su|nuestro|nuestra|vuestro|vuestra) +$",
    re.I,
)


def _owner(text, speaker, other):
    if not (m := _OWNER.match(text)):
        return "", ""
    word = clean(m[1])
    if word in {"my", "min", "mitt", "mi"}:
        return speaker, m[0]
    if word in {"your", "din", "ditt", "tu"}:
        return other, m[0]
    # Possessives outside the two speaker roles cannot establish identity.
    return None, m[0]


# Short descriptions can repeat a clue even when the object name is absent.
# Compare only to earlier, already protected descriptors in this view.
_FEATURE_CUE = {
    "en": re.compile(r"\b(?:the|that) one with +", re.I),
    "sv": re.compile(r"\b(?:den|det) med +", re.I),
    "es": re.compile(r"\b(?:el|la) (?:del?|con|que (?:tiene|lleva)) +", re.I),
}
_CLAUSE = re.compile(
    r"[.,;:!?]|\b(?:beside|next to|near|bredvid|junto|is|was|belongs|went|needs?|arrived|returned|stays?|stayed|remains?|remained|sat|sits?|fell|disappeared|got|should|can|did|has|please|too|first|instead|here|there|now|back|again|if|but|and|or|"
    r"är|var|kom|har|behöver|tillhör|ligger|låg|stod|stannade|återlämnades|lämnades|försvann|saknas|snälla|själv|först|här|där|nu|om|men|och|eller|"
    r"es|era|está|fue|llegó|volvió|regresó|devolvieron|quedó|queda|quedaba|se quedó|estuvo|desapareció|tiene|necesita|primero|aquí|allí|ahora|si|pero|y|o)\b",
    re.I,
)
_ARTICLES = set("a an the en ett den det un una el la los las".split())
_HARDWARE = set(
    "its her his med del con och for handle clasp lining zipper lid handtag lock spänne asa cierre tapa forro "
    "front side outside top costado frente lateral exterior utsida framsida baksida sida".split()
)


def _feature_words(phrase, lang):
    words = set(re.findall(r"[^\W\d_]+", clean(phrase))) - _ARTICLES
    if lang == "sv":
        words = {re.sub(r"(?<=\w{3})(?:en|et)$", "", w) for w in words}
        words = {re.sub(r"(?<=\w{3}a)[nt]$", "", w) for w in words}
    return words


def _link_features(i, turn, spans, objects, links, lang, quoted):
    for cue in _FEATURE_CUE[lang].finditer(turn.text):
        boundary = _CLAUSE.search(turn.text, cue.end())
        tail = turn.text[cue.end() : boundary.start() if boundary else None].rstrip()
        if not tail:
            continue
        candidate = Span(cue.start(), cue.end() + len(tail), "DETAIL")
        terms = _feature_words(tail, lang)
        clues = {term for term in terms - _HARDWARE if len(term) >= 3}
        possible = [
            item for item in objects if item.first < (i, cue.start()) and item.features & clues
        ]
        if not possible:
            continue
        if boundary and clean(boundary[0]) in {"and", "or", "och", "eller", "y", "o"}:
            raise Reject("recognition")
        matches = [
            item
            for item in possible
            if terms <= item.features
            and (lang == "en" or clean(cue[0]).startswith(item.article + " "))
        ]
        if len(matches) != 1 or matches[0].quoted or quoted:
            raise Reject("ambiguous")
        if not re.fullmatch(r"[^\W\d_]+(?:[ -][^\W\d_]+){0,7}", tail):
            raise Reject("recognition")
        for overlap in [s for s in spans if s.overlaps(candidate)]:
            if (
                overlap.kind != "DETAIL"
                or overlap.start < candidate.start
                or overlap.end > candidate.end
            ):
                raise Reject("conflict")
            spans.remove(overlap)
            links.pop((i, overlap), None)
        spans.append(candidate)
        links[i, candidate] = matches[0].label


def brands(view, groups):
    lang = view.language
    return {
        clean(m["mark"])
        for turn, spans in zip(view.turns, groups, strict=True)
        for span in spans
        if span.kind == "DETAIL"
        and (m := named_item(turn.text, span, lang))
        and not _COLOR_WORD[lang].fullmatch(clean(m["mark"]))
    }


def _brand_pattern(view, groups):
    marks = brands(view, groups)
    return (
        re.compile(
            r"\b(?:(?:my|your|the|min|din|den|mitt|ditt|det|mi|tu|el|la) +)?(?P<mark>"
            + "|".join(
                re.escape(mark) for mark in sorted(marks, key=lambda word: (-len(word), word))
            )
            + r")\b",
            re.I,
        )
        if marks
        else None
    )


def _candidates(text, spans, lang, mark_ref, quoted):
    candidates = {s: True for s in spans if s.kind == "DETAIL"}
    for match in _REF[lang].finditer(text):
        if _modifier(match, text, lang):
            continue
        s = Span(*match.span(), "DETAIL")
        if not any(s.overlaps(original) for original in spans):
            candidates[s] = False
    brand_refs = {}
    if mark_ref:
        for match in mark_ref.finditer(text):
            s = Span(*match.span(), "DETAIL")
            overlaps = [other_span for other_span in spans if other_span.overlaps(s)]
            if any(
                x.start <= match.start("mark")
                and x.end >= match.end("mark")
                and x.kind == "DETAIL"
                and named_item(text, x, lang)
                for x in overlaps
            ):
                continue
            # A word can occur both as a mark and as the article
            # starting an ordinary reference ("The blue one").
            if match.start() == match.start("mark") and any(
                not annotated and ref.start == s.start and ref.end > s.end
                for ref, annotated in candidates.items()
            ):
                continue
            if (
                match.start() == match.start("mark")
                or quoted
                or not _AFTER[lang].match(text[s.end :])
            ):
                raise Reject("ambiguous")
            for hit in overlaps:
                if (
                    hit.kind not in {"DETAIL", "ORG", "PLACE"}
                    or hit.start < s.start
                    or hit.end > s.end
                ):
                    raise Reject("ambiguous")
                spans.remove(hit)
                candidates.pop(hit, None)
            # The full mark takes precedence over a generic reference
            # inside it, e.g. "bilen" in a repeated "Kalvo-Bilen".
            for other in list(candidates):
                if other.overlaps(s):
                    if other.start < s.start or other.end > s.end or other in brand_refs:
                        raise Reject("ambiguous")
                    del candidates[other]
            candidates[s] = False
            brand_refs[s] = clean(match["mark"])
    return candidates, brand_refs


def _quoted_reference(text, spans, lang, mark_ref):
    """Only ignore balanced quotations disjoint from every object cue.

    A repeated noun inside reported speech can refer to a different
    owner. Keep the conservative turn-wide guard in that case, and for
    unmatched delimiters or uncertain single quotes.
    """
    quotes = list(_QUOTED.finditer(text))
    if len(quotes) % 2:
        return True
    for a, b in zip(quotes[::2], quotes[1::2], strict=True):
        if a[0] + b[0] not in {'""', "“”", "””", "«»"}:
            return True
        inside = text[a.end() : b.start()]
        if (
            any(s.kind == "DETAIL" and s.start < b.start() and a.end() < s.end for s in spans)
            or _REF[lang].search(inside)
            or _FEATURE_CUE[lang].search(inside)
            or (mark_ref and mark_ref.search(inside))
        ):
            return True
    return False


def object_links(view, groups):
    """Return offset-bound substitutions. No map or ID leaves this view."""
    if not any(s.kind == "DETAIL" for spans in groups for s in spans):
        return {}
    lang = view.language
    objects = []
    counts = Counter()
    links = {}
    # A plain alternative also blocks a future uniqueness inference.
    plain = set()
    mark_ref = _brand_pattern(view, groups)
    for i, (turn, spans) in enumerate(zip(view.turns, groups, strict=True)):
        text = turn.text
        # A one-sided transcript can still address "your bag". Keep that role
        # separate from both "my bag" and an unknown third party.
        other = "B" if turn.speaker == "A" else "A"
        quoted = _quoted_reference(text, spans, lang, mark_ref)
        candidates, brand_refs = _candidates(text, spans, lang, mark_ref, quoted)
        for s, annotated in sorted(candidates.items()):
            raw = s.source(text)
            value = " ".join(clean(raw).split())
            kind = "VEHICLE" if vehicle_at(text, s, lang) else detail_kind(raw, lang)
            ellipsis = _ELLIPSIS[lang].fullmatch(value)
            brand = brand_refs.get(s)
            if kind not in NOUNS and not (ellipsis or brand):
                continue
            short = bool(brand or _REF[lang].fullmatch(value))
            # Model names carry no colour information. In Spanish, only a
            # lowercase colour directly after the mark can also be evidence.
            branded = named_item(text, s, lang)
            head = value
            if branded:
                # A driving verb is matched in the full turn. Product
                # descriptions are matched relative to the current span.
                offset = s.start if "item" in branded.re.groupindex else 0
                head = clean(raw[: branded.start("mark") - offset])
                after = raw[branded.end("mark") - offset :]
                if (
                    lang == "es"
                    and after.startswith(" ")
                    and _COLOR_WORD[lang].match(after.lstrip(" "))
                ):
                    head += after
            color = None if brand else _color(head, lang)
            labelled = branded is not None and branded.re is MARKED[lang]
            if (
                annotated
                and (MARKED[lang].fullmatch(raw) or BRANDED[lang].fullmatch(raw))
                and (tail := _BRAND_TAIL[lang].match(text, s.end))
                and not any(t.start == tail.start("token") and t.end >= tail.end() for t in spans)
            ):
                raise Reject("recognition")
            if (
                lang == "sv"
                and short
                and not brand
                and _SV_PRE_MODIFIER.search(text[: s.start])
                and any(o.kind in _GENERAL.get(kind, {kind}) for o in objects)
            ):
                raise Reject("ambiguous")
            if ellipsis and (
                CAPITAL.search(raw[1:])
                or re.match(r" *(?:, +|(?:och|eller|y|o) +)\w", text[s.end :], re.I)
                and lang != "en"
            ):
                raise Reject("ambiguous")
            if (
                short
                and (not annotated or ellipsis)
                and (quoted or not _AFTER[lang].match(text[s.end :]))
            ):
                if color:
                    raise Reject("ambiguous")
                continue
            owner, prefix = _owner(raw, turn.speaker, other)
            # The learned span may begin immediately after a possessive.
            if (
                owner == ""
                and (before := _PRECEDING_OWNER.search(text[: s.start]))
                and not _HAS_ARTICLE.match(raw)
                and not (
                    lang == "sv" and clean(before[0].strip()) == "er" and _SV_DEFINITE.match(raw)
                )
            ):
                owner, _ = _owner(before[0], turn.speaker, other)
            if quoted:
                owner = None
            description = re.sub(r"^(?:the|a|an|den|det|el|la|un|una) +", "", _OWNER.sub("", value))
            types = NOUNS.keys() if ellipsis or brand else _GENERAL.get(kind, {kind})
            possible = [
                item
                for item in objects
                if item.kind in types
                and (not brand or brand == item.mark)
                and (not ellipsis or value.startswith(item.article + " "))
                and owner is not None
                and not item.quoted
                # A neutral "the bag" may refer to the one item described
                # as hers. Never bind that possession to a speaker.
                and (item.owner is not None or (short and owner == ""))
                # Silence about who owns something is no evidence of possession.
                and (
                    not owner
                    or item.owner == owner
                    or (
                        short
                        and owner == turn.speaker
                        and item.owner == ""
                        and item.custody
                        and item.first[0] == i
                        and len(objects) == 1
                    )
                )
                # A bare hue can refer to a more specific shade. A new
                # shade needs its own evidence in the earlier description.
                and (
                    not color
                    or (
                        item.color
                        and color[0] == item.color[0]
                        and (not color[1] or color[1] == item.color[1])
                    )
                )
            ]
            identical = [item for item in possible if description in item.descriptions]
            indefinite = value.split()[0] in _INDEFINITE or value.startswith(
                ("the other ", "den andra ", "det andra ")
            )
            if branded and NEW_ITEM.search(text[: s.start]):
                indefinite = True
            if indefinite and not annotated:
                if color:
                    raise Reject("ambiguous")
                plain.add(kind)
                continue
            if quoted or indefinite:
                identical = []
            # A separate, decorated mention may also have a deterministic
            # annotation. A conflicting shade of the same hue cannot alone
            # establish a second object.
            if (
                short
                and not branded
                and not indefinite
                and color
                and not possible
                and color[1]
                and any(
                    o.kind in types
                    and o.color
                    and o.color[0] == color[0]
                    and o.color[1] != color[1]
                    and (not owner or not o.owner or owner == o.owner)
                    for o in objects
                )
            ):
                raise Reject("ambiguous")
            # A physical inscription can anchor a later full product phrase
            # ("the suitcase marked Fenwick" → "the Fenwick bag"). Models
            # shared by many items are insufficient on their own. Keep the
            # same ownership and shade constraints as for other references.
            if branded and not (indefinite or quoted or identical):
                word = clean(branded["mark"])
                matches = [o for o in possible if o.mark == word]
                if any(o.labelled for o in matches) and (labelled or not CAPITAL.search(after)):
                    if len(matches) != 1:
                        raise Reject("ambiguous")
                    identical = matches
            if brand and len(possible) != 1:
                raise Reject("ambiguous")
            if len(identical) == 1:
                item = identical[0]
            elif (
                short
                and not quoted
                and not indefinite
                and (brand or not (plain & types))
                and len(possible) == 1
            ):
                item = possible[0]
            elif not annotated:
                # A third person's plain bag of a different hue is a new
                # referent. Require positive evidence of the difference.
                if (
                    short
                    and prefix
                    and owner is None
                    and not quoted
                    and color
                    and all(o.color and o.color[0] != color[0] for o in objects if o.kind in types)
                ):
                    plain.add(kind)
                    continue
                if color and (ellipsis or any(o.kind in types for o in objects)):
                    raise Reject("ambiguous")
                if not ellipsis and not possible:
                    plain.add(kind)
                continue
            elif short and (len(possible) > 1 or ellipsis):
                raise Reject("ambiguous")
            else:
                counts[kind] += 1
                item = _Object(
                    kind,
                    counts[kind],
                    owner,
                    color,
                    (i, s.start),
                    _article(value, lang),
                    quoted=quoted,
                    custody=bool(_CUSTODY[lang].search(text[: s.start])),
                )
                if branded:
                    item.mark = clean(branded["mark"])
                    item.labelled = labelled
                objects.append(item)
            if not short:
                item.descriptions.add(description)
                parts = re.split(r"\b(?:with|bearing|med|con|que lleva) +", value, maxsplit=1)
                if len(parts) == 2:
                    item.features.update(_feature_words(parts[1], lang))
            if not annotated:
                spans.append(s)
            links[i, s] = prefix + item.label
        _link_features(i, turn, spans, objects, links, lang, quoted)
        spans.sort()
        checked(text, spans)
    return links
