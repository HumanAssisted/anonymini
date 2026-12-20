"""Closed everyday nouns for distinctive descriptions, independent of BIO tags."""

import re

from .schema import clean

# Only public, ordinary categories may reach a placeholder. Rare artifacts
# deliberately share a parent. Never transcribe a brand, model or free-text noun.
NOUNS = {
    "WORKSHOP_EQUIPMENT": "pottery kiln|ceramic kiln|printing press|wood lathe|weaving loom|keramikugnen|glasugnen|vävstolen|telar",
    "SUITCASE": "suitcase|resväska|resväskan|maleta|valija",
    "LUGGAGE_ITEM": "luggage|baggage|carry-on|bagage|bagaget|equipaje|bulto",
    "BAG": "bag|purse|pouch|handbag|duffel|väska|väskan|skinnpåsen|bolsa|bolso",
    "BACKPACK": "backpack|rucksack|ryggsäck|ryggsäcken|mochila",
    "INSTRUMENT_CASE": (
        "violin case|cello case|guitar case|instrument case|fiolfodral|fiolfodralet|"
        "gitarrfodral|gitarrfodralet|cellofodral|cellofodralet|instrumentfodral|instrumentfodralet|"
        "estuche de violín|estuche de guitarra|estuche de violonchelo"
    ),
    "TOOLBOX": "toolbox|tool box|verktygslåda|verktygslådan|caja de herramientas",
    "BOX": "box|crate|låda|lådan|reseskrinet|caja",
    "CHEST": "chest|trunk|kista|kistan|cofre|baúl",
    "BICYCLE": "bicycle|bike|cykel|cykeln|kristallcykeln|bicicleta|bici",
    "BOAT": "boat|canoe|sailboat|båt|båten|lampbåten|barco|bote|velero",
    "CAR": "car|automobile|bil|bilen|coche|automóvil|auto",
    "VEHICLE": "vehicle|van|truck|bus|fordon|fordonet|buss|bussen|vehículo|camión|furgoneta|autobús|triciclo",
    "TRAILER": "trailer|släp|släpet|remolque",
    "MOBILITY_AID": "wheelchair|walker|rullstol|rullstolen|silla de ruedas",
    "COAT": "coat|jacket|jacka|jackan|abrigo|chaqueta",
    "TABLE": "table|bord|bordet|mesa",
    "DESK": "desk|skrivbord|skrivbordet|escritorio",
    "BENCH": "bench|bänk|bänken|banco de jardín",
    "CABINET": "cabinet|wardrobe|dresser|skåp|skåpet|byrå|byrån|armario|cómoda",
    "CHAIR": "chair|stol|stolen|silla",
    "CLOCK": "clock|watch|klocka|klockan|reloj",
    "LAMP": "lamp|lampa|lampan|kopparlampan|lámpara",
    "KETTLE": "kettle|vattenkokaren|hervidor",
    "GLOBE": "globe|jordgloben|globo",
    "ARTWORK": "mosaic|mosaik|mosaiken|mosaico|painting|tavla|tavlan|cuadro|pintura",
    "SCULPTURE": "sculpture|statue|statuette|träskulpturen|skulptur|skulpturen|statyett|escultura|estatua",
    "ORNAMENT": "ornament|figurine|brooch|mässingsälgen|stålblomman|broche|adorno",
    "MODEL": "model ship|model boat|model train|modellbåten|maqueta",
    "PIANO": "piano|pianot",
    "VIOLIN": "violin|fiol|fiolen|myntfiolen|violín",
    "MUSICAL_INSTRUMENT": (
        "musical instrument|instrument|instrumentet|instrumento|flaskharpa|skedorgeln|"
        "clavichord|orchestrion|harmonium|calliope|hurdy-gurdy|aerófono|clavicordio"
    ),
    "DEVICE": "device|astrolabe|zoetrope|autómata|astrolabio|zoótropo|gramófono|caleidoscopio",
    "PHONE": "phone|smartphone|mobile phone|mobil|mobilen|telefon|telefonen|teléfono|móvil",
    "COMPUTER": "computer|laptop|dator|datorn|portátil|ordenador|computadora",
    "HOUSE": "house|hus|huset|casa",
    "APARTMENT": "apartment|flat|lägenhet|lägenheten|apartamento|piso",
    "CABIN": "cabin|cottage|stuga|stugan|cabaña",
    "ROOM": "room|attic|rum|rummet|vinden|habitación|ático",
    "BUILDING": "building|windmill|mill|shed|kvarnen|byggnaden|molino|edificio",
    "WORKSHOP": "workshop|studio|verkstad|verkstaden|ateljén|taller|estudio",
    "SHOP": "shop|kiosk|bakery|butik|butiken|kiosken|tienda|quiosco|panadería",
}
BY_NOUN = {word: kind for kind, words in NOUNS.items() for word in words.split("|")}
ACTIVITIES = {
    "CRAFT_ACTIVITY": r"carving|making|skär|tillverkar|hacer|tallar",
    "DELIVERY": r"delivering|levererar|repartir",
    "GARDENING": r"growing|odlar|cultivar",
    "MUSIC_ACTIVITY": r"leading a (?:\w+ )?band|spelar|dirigir una banda",
    "ORGANIZING": r"hosting|ordnar|organizar",
    "ACTIVITY": r"taking|carrying|painting|bringing|building|running|transporting",
}
DETAIL_KINDS = frozenset(NOUNS) | ACTIVITIES.keys() | {"DETAIL"}
DETAIL_LABEL = "(?:" + "|".join(sorted(DETAIL_KINDS)) + r")_[1-9]\d*"
_HEAD_END = re.compile(
    r"[,;]|\b(?:with|whose|that|which|made|built|shaped|sewn|embossed|inlaid|holding|"
    r"of|on|at|under|in|from|by|behind|above|beside|beneath|inside|near|"
    r"med|som|formad|av|på|från|vid|intill|ovanför|under|sydd|i|"
    r"con|que|del?|hech[ao]|pintad[ao]|cosid[ao]|en|junto|encima|bajo)\b"
)
_ES_COMPOUND = re.compile(
    r"^(?:(?:la|el|mi|tu|su|una?) +)?(caja de herramientas|estuche de (?:violín|guitarra|violonchelo)|silla de ruedas|banco de jardín)\b"
)


def detail_kind(source, language):
    value = " ".join(clean(source).split())
    if re.search(
        r"\b(?:brass|porcelain|ceramic|bronze|glass|wooden|ivory) +(?:fox|lion|dragon|bird|owl|horse|bear|cat|dog|deer|fish|rabbit)\b",
        _HEAD_END.split(value, 1)[0],
    ):
        return "ORNAMENT"
    for label, pattern in ACTIVITIES.items():
        if re.match(rf"^(?:att jag )?(?:{pattern})\b", value):
            return label
    if _EQUIPMENT[language].fullmatch(value):
        return "WORKSHOP_EQUIPMENT"
    if language == "sv" and (m := BRANDED[language].match(source)):
        value = re.split(r"[ -]", clean(m[0]))[-1]
    if language == "es" and (m := _ES_COMPOUND.match(value)):
        return BY_NOUN[m[1]]
    value = re.sub(r"^(?:that|en|ett) +", "", value)
    head = _HEAD_END.split(value, 1)[0].split()
    if head and head[-1] == "painted":
        head.pop()
    if language == "es":
        # A Spanish head usually precedes its modifiers. Don't take a noun
        # from a complement ("el asa de la maleta").
        if head and head[0] in {"un", "una", "mi", "tu", "su", "la", "el", "esa", "ese"}:
            head = head[1:]
        if head and head[0] in {"gran", "pequeña", "pequeño", "viejo", "vieja"}:
            head = head[1:]
        return BY_NOUN.get(head[0], "DETAIL") if head else "DETAIL"
    if language == "sv" and head:
        if re.fullmatch(r"[^\W\d_]{3,}buss(?:en)?", head[-1]):
            return "VEHICLE"
        head[-1] = re.sub(
            r"^(?:last|låd|transport|tävlings|tandem)(?=cykeln?$)|^(?:trä|plåt)(?=lådan?$)|^(?:ek|trä)(?=(?:bord|skåp)(?:et)?$)",
            "",
            head[-1],
        )
    # Prefer "violin case" over "violin". Never infer that a piano tuner
    # is a piano or that a painting of a house is the house itself.
    for count in (2, 1):
        if (noun := " ".join(head[-count:])) in BY_NOUN:
            return BY_NOUN[noun]
    return "DETAIL"


# A bounded high-precision seed for luggage with unusual hardware or decoration.
# Ordinary damage, a request to return a bag and the attached terms stay visible.
LUGGAGE = {
    "en": re.compile(
        r"\b(?:my|your|his|her|our|their|the|this|that|a|an) +"
        r"(?:(?!(?:and|or|of|to|in|the|my|your|his|her|our|their|with|from|for|on|a|an)\b)[^\W\d_][\w-]* +){0,3}"
        r"(?:suitcase|backpack|bag|luggage|carry-on|(?P<case>(?:violin|cello|guitar|instrument) case)) +(?:with|bearing|embroidered with) +",
        re.I,
    ),
    "sv": re.compile(
        r"\b(?:(?:den|det|min|mitt|din|ditt|en|ett) +(?:(?!(?:min|din|den|det|ett|en)\b)[^\W\d_]+ +){0,2})?"
        r"(?:resväskan?|väskan?|ryggsäck(?:en)?|bagage(?:t)?|(?P<case>(?:fiol|gitarr|cello|instrument)fodral(?:et)?)) +med +",
        re.I,
    ),
    "es": re.compile(
        r"\b(?:el|la|mi|tu|su|un|una|esa|ese) +(?:maleta|mochila|bolso|bolsa|equipaje|(?P<case>estuche de (?:guitarra|violín|violonchelo)))"
        r"(?: +[^\W\d_]+){0,2}? +(?:con|que lleva) +",
        re.I,
    ),
}
# A normal case has a lining and a handle. Require a description of a
# marking on an exterior surface before seeding a whole instrument case.
_SURFACE = re.compile(
    r"\b(?:"
    r"(?:on|along) (?:its|the) (?:side|outside|front|back|cover|top)|"
    r"på (?:sidan|utsidan|framsidan|baksidan|ovansidan)|"
    r"en (?:un |el |la )?(?:lateral|frente|costado|exterior))\b",
    re.I,
)
_FEATURE = re.compile(
    r"\b(?:clasp|handle|grip|lining|lid|emblem|inlaid|engraved|painted|monogram\w*|embroider\w*|"
    r"handtaget|locket|spännet|broder\w*|måla\w*|graver\w*|"
    r"asa|cierre|tapa|forro|bordad[ao]s?|pintad[ao]s?|grabad[ao]s?)\b",
    re.I,
)
_END = re.compile(
    r"[,;:.!?]|\b(?:if|but|unless|so|because|and|or|until|before|after|once|to|"
    r"yesterday|today|tomorrow|again|later|now|last|igår|idag|ayer|mañana|"
    r"(?<!the )(?<!its )(?<! on )back(?=[.,!?;:]|$)|"
    r"beside|near|during|at|next to|bredvid|under|i receptionen|al lado|junto a|en recepción|en la mudanza|"
    r"disappeared|stays?|stayed|sat|sits?|arriv\w*|fell|vanished|remain\w*|turned|leaked|opened|closed|"
    r"försvann|blev|kom|föll|saknas|stod|står|ligger|stannade|låg|hittades|hamnade|"
    r"llegó|salió|desapareció|estaba|cayó|se quedó|quedó|queda|quedaba|estuvo|a(?= +(?-i:[A-ZÀ-ÖØ-Þ]))|"
    r"was|were|is|are|has|had|went|came|broke|needs?|belongs?|costs?|for|"
    r"om|men|och|eller|är|var|har|innan|eftersom|för|till|"
    r"si|pero|y|o|es|era|está|porque|antes|para|por|cuesta|tiene)\b",
    re.I,
)
_DAMAGE = re.compile(
    r"\b(?:broken|missing|damaged|torn|jammed|lost|cracked|loose|"
    r"trasig\w*|skadad\w*|sakna\w*|rot[oa]|perdid[oa]|dañad[oa])\b",
    re.I,
)


# A definite compound noun paired with a color or a craft technique can
# identify an object without a name, serial number, or relative clause.
_DECORATED = {
    "sv": re.compile(
        r"\b(?:den|det|min|mitt|din|ditt|en|ett) +"
        r"(?:(?:klar|ljus|mörk|knall|pastell|havs|sol|brand|vin|skogs)(?:blå|röd|grön|gul|grå)(?:a|tt|t)?|"
        r"hand(?:måla|brodera|snida|väv|tryck|sy)(?:d|de|da|dd|dda|tt|t|ta)) +"
        r"(?:(?:last|låd|transport|tävlings|tandem)?cykeln?|(?:trä|plåt|verktygs)?lådan?|"
        r"(?:res)?väskan?|(?:ek|trä)?bord(?:et)?|(?:ek|trä)?skåp(?:et)?|båt(?:en)?|stolen|lampan)\b"
        r"(?! +(?:med|som|av|från)\b)",
        re.I,
    ),
    "en": re.compile(
        r"\b(?:the|my|your|a|an) +(?:custom[- ]painted|hand[- ](?:painted|carved|woven|embroidered)|"
        r"(?:bright|midnight|forest|electric|sky)[ -](?:red|green|blue|yellow|purple)) +"
        r"(?:(?:wooden|cargo|folding|tandem|oak|silver) +)?"
        r"(?:bicycle|bike|box|suitcase|bag|chair|lamp|boat|table|cabinet)\b"
        r"(?! +(?:with|that|made|of|from)\b)",
        re.I,
    ),
    "es": re.compile(
        r"\b(?:el|la|mi|tu|su|una?) +(?:bicicleta|caja|maleta|bolsa|silla|lámpara|barco|mesa|armario) +"
        r"(?:(?:pintad[oa]|bordad[oa]|tallad[oa]) a mano|(?:azul|verde|rojo|roja) (?:eléctric[oa]|intens[oa]))\b"
        r"(?! +(?:con|que|de)\b)",
        re.I,
    ),
}
# Broaden unusual tools to the domain of use, avoiding precise trade clues.
_EQUIPMENT = {
    "en": re.compile(
        r"\b(?:the|my|your|a) +(?:portable|antique|homemade|custom|mobile) +"
        r"(?:pottery kiln|ceramic kiln|glass furnace|printing press|wood lathe|weaving loom)\b",
        re.I,
    ),
    "sv": re.compile(
        r"\b(?:den|det|min|mitt|din|ditt|en|ett) +(?:bärbar|portabel|antik|mobil|hembyggd|specialbyggd)(?:a|t)? +"
        r"(?:keramikugn|glasugn|drejskiva|tryckpress|träsvarv|vävstol)(?:en|n)?\b",
        re.I,
    ),
    "es": re.compile(
        r"\b(?:la|el|mi|tu|un|una) +(?:horno de cerámica|prensa de impresión|torno de madera|telar)"
        r" +(?:portátil|antigu[oa]|móvil|caser[oa])\b",
        re.I,
    ),
}


def distinctive_objects(text, language):
    for opener in LUGGAGE[language].finditer(text):
        limit = _END.search(text, opener.end())
        end = limit.start() if limit else len(text)
        detail = text[opener.end() : end].rstrip()
        if (
            2 <= len(detail.split()) <= 14
            and (_SURFACE.search(detail) or (not opener["case"] and _FEATURE.search(detail)))
            and not _DAMAGE.search(detail)
        ):
            yield opener.start(), opener.end() + len(detail)
    for pattern in (BRANDED, _DECORATED, _EQUIPMENT):
        for match in pattern[language].finditer(text):
            yield match.span()


# A capitalized modifier in an unambiguous product noun phrase can identify
# the item even when there is no physical description. No brand list needed.
_MARK = r"(?P<mark>[A-ZÀ-ÖØ-Þ][^\W_]{2,}(?:[-][^\W_]+)*)"
_MOD = r"(?:(?:[A-ZÀ-ÖØ-Þ][^\W_]+|[A-Z]\d+)[ -]){0,2}"
BRANDED = {
    "en": re.compile(
        r"\b(?i:my|your|his|her|our|their|the|this|that|a|an) +"
        r"(?:(?:blue|red|green|yellow|black|white|large|small|old|new) +)?"
        + _MARK
        + r" +"
        + _MOD
        + r"(?:suitcase|backpack|luggage|carry-on|bag|handbag|bike|bicycle|phone|laptop|watch|car)\b"
    ),
    "sv": re.compile(
        r"\b(?i:min|din|mitt|ditt|den|det|en|ett) +"
        + _MARK
        + r"[ -]"
        + _MOD
        + r"(?:resväska[n]?|ryggsäck(?:en)?|väska[n]?|cykel[n]?|bil(?:en)?|dator[n]?)\b"
    ),
    "es": re.compile(
        r"\b(?i:mi|tu|su|la|el|esa|ese|una?) +"
        r"(?:maleta|bolso|mochila|equipaje|bicicleta|coche|reloj) +" + _MARK + r"\b"
    ),
}
# Only these ordinary damage phrases may be retained as a unit at the end
# of a predicted description. A damaged item is often the basis of a dispute.
DAMAGE_TAIL = re.compile(
    r" +(?:with (?:a |the )?(?:broken|missing|torn|jammed|cracked|loose|damaged) "
    r"(?:handle|wheel|strap|zipper|zip|clasp|lock|lid|lining|leg|door)|"
    r"med (?:ett |en )?(?:trasig[t]?|skada[dt]) (?:handtag|hjul|lås|dragkedja)|"
    r"con (?:el |la )?(?:asa|rueda|cierre|cremallera) (?:rot[ao]|dañad[ao]))$",
    re.I,
)
