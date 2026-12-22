"""Closed everyday nouns for distinctive descriptions, independent of BIO tags."""

import re
import unicodedata

from .schema import Reject, clean, safe_char

# Explicit capitals for regular expressions that also run in case-sensitive groups.
# Enumerate every stable admitted Latin capital, including letters with
# diacritics outside Western European alphabets. Both runners use this set.
UPPER = "A-Z" + "".join(
    chr(i)
    for block in (range(0xC0, 0x180), range(0x1E00, 0x1F00))
    for i in block
    if chr(i).isupper() and safe_char(chr(i)) and unicodedata.is_normalized("NFKC", chr(i))
)
CAPITAL = re.compile(rf"[{UPPER}]")
CAP = rf"[{UPPER}](?:[^\W\d_]|[-’'](?=[^\W\d_]))+"
# Accept surname particles as parts of the same name. Keeping the
# connector inside a single slot also covers title-cased "Van Den".
DOUBLE_JOIN = r"(?:[Vv]an +(?:[Dd]en|[Dd]er|[Dd]e)|[Vv]on +[Dd]er|[Dd]e +(?:[Ll]a|[Ll]as|[Ll]os))"
NAME_JOIN = rf"(?:{DOUBLE_JOIN}|de|van|von|del)"
NAME = rf"{CAP}(?: +(?:{NAME_JOIN} +)?{CAP}){{0,2}}"

# Only public, ordinary categories may reach a placeholder. Rare artifacts
# deliberately share a parent. Never transcribe a brand, model or free-text noun.
NOUNS = {
    "WORKSHOP_EQUIPMENT": (
        "pottery kiln|ceramic kiln|printing press|wood lathe|weaving loom|cider press|fruit press|"
        "wine press|kiln|lathe|loom|furnace|keramikugn|keramikugnen|glasugn|glasugnen|vävstol|vävstolen|tryckpress|tryckpressen|"
        "träsvarv|svarven|pressen|telar|horno|prensa|torno"
    ),
    "SUITCASE": "suitcase|resväska|resväskan|maleta|valija",
    "LUGGAGE_ITEM": "luggage|baggage|carry-on|bagage|bagaget|equipaje|bulto",
    "BAG": "bag|purse|pouch|handbag|duffel|väska|väskan|skinnpåsen|bolsa|bolso",
    "BACKPACK": "backpack|rucksack|ryggsäck|ryggsäcken|mochila",
    "INSTRUMENT_CASE": (
        "violin case|cello case|guitar case|instrument case|fiolfodral|fiolfodralet|"
        "gitarrfodral|gitarrfodralet|cellofodral|cellofodralet|instrumentfodral|instrumentfodralet|"
        "estuche de violín|estuche de guitarra|estuche de violonchelo"
    ),
    "CARRYING_CASE": "fodral|fodralet|estuche|carrying case",
    "TOOLBOX": "toolbox|tool box|verktygslåda|verktygslådan|caja de herramientas",
    "BOX": "box|crate|låda|lådan|reseskrinet|caja",
    "CHEST": "chest|trunk|kista|kistan|cofre|baúl",
    "BICYCLE": "bicycle|bike|cykel|cykeln|kristallcykeln|bicicleta|bici",
    "BOAT": "boat|canoe|sailboat|kayak|rowboat|båt|båten|lampbåten|snipa|snipan|kanoten|kajaken|barco|bote|velero|canoa|kayak",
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
    "CLOCK": "clock|watch|klocka|klockan|tornur|tornuret|fickuret|kyrkuret|vägguret|uret|reloj",
    "LAMP": "lamp|lampa|lampan|kopparlampan|lámpara",
    "KETTLE": "kettle|vattenkokare|vattenkokaren|hervidor",
    "KITCHEN_EQUIPMENT": (
        "coffee urn|coffee maker|coffee machine|espresso machine|percolator|samovar|toaster|"
        "kaffebryggaren|kaffeurnan|brödrosten|cafetera|tostadora"
    ),
    "AQUARIUM": "aquarium|fish tank|akvarium|akvariet|acuario|pecera",
    "PLANT": "bonsai|orchid|seedling|rosebush|plant|orkidé|orkidén|plantan|planta|orquídea",
    "DOCUMENT": (
        "parchment|scroll|manuscript|certificate|document|manuskriptet|pergamentet|"
        "dokumentet|intyget|pergamino|manuscrito|documento|certificado"
    ),
    "TICKET": "ticket|tickets|biljett|biljetten|biljetterna|billete|billetes|entrada|entradas",
    "RENTAL": "rental|hyra|hyran|alquiler",
    "WINDOW": "window|skylight|fönster|fönstret|ventana|claraboya",
    "MATERIAL": (
        "plastic|oak|pine|birch|walnut|plywood|marble|porcelain|plast|ek|furu|björk|marmor|"
        "plástico|roble|pino|nogal|mármol|porcelana"
    ),
    "TEXTILE": (
        "fabric|velvet|silk|satin|denim|linen|tyg|tyget|sammet|siden|linne|"
        "tela|terciopelo|seda|satén|lino"
    ),
    "GLOBE": "globe|jordgloben|globo",
    "ARTWORK": "mosaic|mural|fresco|portrait|mosaik|mosaiken|mosaico|painting|tavla|tavlan|fresken|cuadro|pintura|retrato",
    "SCULPTURE": "sculpture|statue|statuette|träskulpturen|skulptur|skulpturen|statyett|escultura|estatua",
    "ORNAMENT": "ornament|figurine|brooch|mässingsälgen|stålblomman|broche|adorno",
    "MODEL": "model ship|model boat|model train|modellbåten|maqueta",
    "PIANO": "piano|pianot",
    "VIOLIN": "violin|fiol|fiolen|myntfiolen|violín",
    "MUSICAL_INSTRUMENT": (
        "musical instrument|instrument|instrumentet|instrumento|flaskharpa|skedorgeln|"
        "clavichord|orchestrion|harmonium|calliope|hurdy-gurdy|harpsichord|mandolin|horn|"
        "cello|harp|guitar|trumpet|flute|clarinet|viola|banjo|accordion|drum|saxophone|oboe|"
        "gitarren|hornet|harpan|mandolinen|cembalon|flöjten|dragspel|dragspelet|"
        "aerófono|clavicordio|mandolina|guitarra|trompeta|violonchelo|flauta|arpa|acordeón"
    ),
    "DEVICE": (
        "device|astrolabe|zoetrope|telescope|microscope|projector|camera|compass|binoculars|"
        "sextant|teleskopet|kameran|projektorn|kompass|kompassen|kikaren|sextanten|autómata|"
        "astrolabio|zoótropo|gramófono|caleidoscopio|telescopio|microscopio|proyector|cámara|"
        "brújula|prismáticos|sextante"
    ),
    "PHONE": "phone|smartphone|mobile phone|mobil|mobilen|telefon|telefonen|teléfono|móvil",
    "COMPUTER": "computer|laptop|dator|datorn|portátil|ordenador|computadora",
    "HOUSE": "house|hus|huset|casa",
    "APARTMENT": "apartment|flat|loft|lägenhet|lägenheten|apartamento|piso",
    "CABIN": "cabin|cottage|stuga|stugan|cabaña",
    "ROOM": "room|attic|rum|rummet|vinden|habitación|ático",
    "BUILDING": "building|windmill|mill|shed|greenhouse|barn|warehouse|kvarnen|byggnaden|växthus|växthuset|lagret|molino|edificio|invernadero|almacén",
    "PREMISES": "premises|lokal|lokalen|local",
    "WORKSHOP": "workshop|studio|verkstad|verkstaden|ateljén|taller|estudio",
    "SHOP": "shop|kiosk|bakery|storefront|butik|butiken|kiosken|tienda|quiosco|panadería",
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
# These categories are only applied *inside* already detected spans. Keep
# them out of object matching, which could otherwise join an owner to an item.
_NON_OBJECT = {
    "SEASON": r"spring|summer|autumn|winter|vår(?:ens?)?|sommar(?:ens?)?|höst(?:ens?)?|vinter(?:ns?)?|primavera|verano|otoño|invierno",
    "OWNER": r"(?:boat|car|shop|property|home) ?owner|(?:båt|bil|butiks|fastighets|hus)ägare[n]?|propietari[oa]",
    "GROUP": r"(?:hantverks|arbets|musik|teater|projekt|dans|konstnärs)gruppen|(?:dance|theatre|music|craft) group",
    "DAMAGE": r"(?:[^\W\d_]*)(?:stains?|fläckar|manchas?|repor|scratches|arañazos)",
}
# Explicit role nouns in a rare description can stand for an actor. Don't
# misclassify the person as the object they work with ("a piano tuner").
_ROLE = re.compile(
    r"(?:[\w'-]+ +){0,5}(?:tuner|restorer|(?<!coffee )maker|engraver|bookbinder|"
    r"craftsperson|carver|conservator|repairer|sailor|pilot|captain|"
    r"illustrator|musician|weaver|smith|boatbuilder|clockmaker|watchmaker|"
    r"violinist|pianist|artist|painter|tailor|baker|designer|architect|"
    r"pianostämmaren|bokbindaren|konservatorn|urmakaren|gravören|kaptenen)|"
    r"(?:ex)?(?:capitán|capitana|piloto|calígraf[oa]|restaurador[a]?|"
    r"artesan[oa]|diseñador[a]?|ilustrador[a]?|grabador[a]?|encuadernador[a]?|"
    r"afinador[a]?|músic[oa]|pianista|violinista)(?: +[^\W\d_]+){0,4}"
)
PRODUCT_HEAD = re.compile(
    r" +(?:kiln|lathe|loom|press|stove|furnace|projector|camera|telescope|"
    r"ugn|tryckpress|vävstol|kamera|horno|prensa|telar|cámara)\b",
    re.I,
)
PRODUCT_MODIFIER = re.compile(
    r"(?:(?i:the|a|an|my|your|our|den|det|mi|tu|el|la) +)?"
    r"(?:(?i:cracked|broken|damaged|dented|scratched|faulty|new|old) +)?"
    rf"(?P<mark>[{UPPER}][^\W\d_]{{2,}})"
)
SELF_DESCRIPTION = re.compile(r"\b(?:identify as|identifierar mig som|me identifico como) +$", re.I)
DETAIL_KINDS = (
    frozenset(NOUNS)
    | ACTIVITIES.keys()
    | _NON_OBJECT.keys()
    | {"PRODUCT_NAME", "SELF_DESCRIPTION", "ORIGIN", "DETAIL"}
)
DETAIL_LABEL = "(?:" + "|".join(sorted(DETAIL_KINDS)) + r")_[1-9]\d*"
_HEAD_END = re.compile(
    r"[,;]|(?<!-)\b(?:with|whose|that|which|made|built|shaped|sewn|embossed|inlaid|holding|lined with|crowned with|painted like|"
    r"covered|decorated|bearing|engraved|embroidered|adorned|trimmed|carved|stitched|etched|stamped|featuring|across|outside|through|"
    r"marked|labelled|labeled|tagged|märkt[at]?|etiketterad[et]?|marcad[ao]|etiquetad[ao]|"
    r"of|on|at|under|in|from|by|behind|above|beside|beneath|inside|near|"
    r"med|som|formad|graverad|präglad|snidad|broderad|av|på|från|vid|intill|ovanför|under|sydd|i|"
    r"con|que|del?|hech[ao]|pintad[ao]|cosid[ao]|en|junto|encima|bajo)\b"
)
_ES_COMPOUND = re.compile(
    r"^(?:(?:la|el|mi|tu|su|nuestr[oa]|vuestr[oa]|es[ae]|una?) +)?(caja de herramientas|estuche de (?:violín|guitarra|violonchelo)|silla de ruedas|banco de jardín)\b"
)


_ANIMAL = (
    r"fox|lion|dragon|bird|owl|horse|bear|cat|dog|deer|fish|rabbit|"
    r"räv|lejon|drake|fågel|uggla|häst|björn|katt|hund|hjort|fisk|kanin|"
    r"zorro|león|dragón|pájaro|búho|caballo|oso|gato|perro|ciervo|pez|conejo"
)
_MATERIAL = (
    r"brass|porcelain|ceramic|bronze|glass|wooden|wood|ivory|pewter|copper|gold|silver|"
    r"mässing|porslin|brons|glas|trä|tenn|koppar|guld|latón|porcelana|bronce|cristal|"
    r"madera|estaño|cobre|oro|plata"
)
ORNAMENT = re.compile(rf"\b(?:{_MATERIAL}) +(?:{_ANIMAL})$")
ACTIVITY_PATTERNS = {
    kind: re.compile(rf"^(?:att jag )?(?:{pattern})\b") for kind, pattern in ACTIVITIES.items()
}
_CRAFT = re.compile(
    rf"\b(?:{_ANIMAL}) +(?:(?:with (?:its )?wings |med vingar |con (?:las )?alas )?"
    rf"(?:made (?:of|from)|(?:gjort |gjord )?av|(?:hech[ao] )?de)) +(?:{_MATERIAL})\b"
)


def detail_kind(source, language):
    value = " ".join(clean(source).split())
    noun_phrase = re.sub(r"^(?:that|en|ett) +", "", value)
    head_text = _HEAD_END.split(noun_phrase, 1)[0].strip()
    sculpture = _CRAFT.search(noun_phrase)
    if ORNAMENT.search(head_text) or (sculpture and sculpture.start() < len(head_text)):
        return "ORNAMENT"
    for label, pattern in ACTIVITY_PATTERNS.items():
        if pattern.match(value):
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
    phrase = " ".join(head)
    if _ROLE.fullmatch(phrase):
        return "JOB"
    for label, pattern in _NON_OBJECT.items():
        if re.fullmatch(pattern, phrase):
            return label
    if language == "es":
        # A Spanish head usually precedes its modifiers. Don't take a noun
        # from a complement ("el asa de la maleta").
        if head and head[0] in {
            "un",
            "una",
            "mi",
            "tu",
            "su",
            "vuestro",
            "vuestra",
            "nuestro",
            "nuestra",
            "la",
            "el",
            "esa",
            "ese",
        }:
            head = head[1:]
        if head and head[0] in {"gran", "pequeña", "pequeño", "viejo", "vieja"}:
            head = head[1:]
        return BY_NOUN.get(head[0], "DETAIL") if head else "DETAIL"
    if language == "sv" and head:
        # Strip only known Swedish modifiers of otherwise common heads.
        head[-1] = re.sub(
            r"^(?:hörn|tak|vinds?|botten|källar)(?=(?:lägenhet(?:en)?|fönst(?:er|ret))$)|"
            r"^(?:mässings|silver|koppar|fick|skepps|hand)(?=kompass(?:en)?$)|"
            r"^(?:altar|olje|vägg)(?=tavlan?$)|^(?:trä|motor|rodd|segel)(?=(?:snipa|båt)(?:n|en)?$)|"
            r"^(?:båt|tåg|buss|flyg|teater|konsert)(?=biljett(?:en|erna)?$)|"
            r"^(?:tält|bil|båt|lokal|cykel)(?=hyran?$)",
            "",
            head[-1],
        )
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
_SV_DET = r"(?:den|det|min|mitt|din|ditt|hans|hennes|vår|vårt|deras|sin|sitt|er|ert|en|ett)"
_SV_MODIFIER = (
    r"(?:(?:klar|ljus|mörk|knall|pastell|havs|sol|brand|vin|skogs)?"
    r"(?:blå(?:a|tt)?|grön[at]?|röda?|rött|gul[at]?|orangea?|svarta?|vit[at]?|grå(?:a|tt)?|lila|brun[at]?|rosa)|"
    r"stor[at]?|liten|litet|lilla|gammal|gammalt|gamla|ny(?:a|tt)?|prickig[at]?|randig[at]?|tung[at]?|lätt[at]?|"
    r"hand(?:måla|brodera|snida|väv|tryck|sy)(?:d|de|da|dd|dda|tt|t|ta))"
)
_SV_MARK = rf"(?:[{UPPER}][^\W_]{{2,}}(?:-[^\W_]+)*|[A-Z]{{2}})"
# Use explicit noun modifiers. An unrestricted run of words can swallow
# both the actor and an action, e.g. "the clerk kept its bag with ...".
_EN_MODIFIER = (
    r"(?:(?:(?:bright|midnight|forest|electric|sky|dark|light|pale|deep)[ -])?"
    r"(?:blue|red|green|yellow|black|white|purple|gr[ae]y|orange|brown|pink|"
    r"navy|silver|gold|tan|cream|emerald|violet|teal|maroon|turquoise)|"
    r"dark|light|pale|bright|large|small|old|new|striped|leather|canvas|wheeled|rolling|checked|heavy|"
    r"lightweight|embroidered|patterned|painted|hard[- ]shell|black-and-white|"
    r"fabric|velvet|silk|satin|denim|linen|nylon|cotton|vinyl|plastic|metal|alumin[ui]+m|"
    rf"(?:{_MATERIAL}))"
)
LUGGAGE = {
    "en": re.compile(
        rf"(?<!-)\b(?:(?:my|your|his|her|our|their|the|this|that|a|an) +"
        rf"(?:(?:{_EN_MODIFIER}|(?-i:[{UPPER}][^\W_]+(?:-[^\W_]+)*)) +){{0,3}})?"
        r"(?:suitcase|backpack|bag|luggage|carry-on|carrying case|(?P<case>(?:violin|cello|guitar|instrument) case)) +(?:with|bearing|embroidered with|"
        r"(?P<design>(?:embossed|stitched|carved|etched|stamped|engraved|adorned|trimmed|decorated) +with|"
        r"covered +in|shaped +like)) +",
        re.I,
    ),
    "sv": re.compile(
        # Restrict prenominal words so "En kund lämnade väskan" keeps its
        # subject and verb. Include the entire brand before a hyphen.
        rf"(?<!-)\b(?:{_SV_DET} +(?:{_SV_MODIFIER} +){{0,2}}"
        rf"(?:(?-i:{_SV_MARK})[ -](?:(?-i:[{UPPER}][^\W_]+)[ -]){{0,2}})?"
        rf"|(?-i:{_SV_MARK})-)?"
        r"(?:resväskan?|väskan?|ryggsäck(?:en)?|bagage(?:t)?|(?P<case>(?:fiol|gitarr|cello|instrument)fodral(?:et)?)|fodral(?:et)?) +(?:med|(?P<design>(?:graverad|präglad|snidad|broderad) +med|formad +som)) +",
        re.I,
    ),
    "es": re.compile(
        r"\b(?:el|la|mi|tu|su|nuestro|nuestra|vuestro|vuestra|un|una|esa|ese) +(?:maleta|mochila|bolso|bolsa|equipaje|(?P<case>estuche de (?:guitarra|violín|violonchelo))|estuche)"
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
    r"(?:skinn|läder|trä|mässings)?handtag(?:et|en)?|locket|spänne(?:t|n(?:a)?)?|fastsy(?:dd\w*|tt)|broder\w*|måla\w*|graver\w*|"
    r"asa|cierre|hebilla|tapa|forro|bordad[ao]s?|pintad[ao]s?|grabad[ao]s?)\b",
    re.I,
)
# Swedish can omit "som" in a relative clause. A pronoun following
# a description can introduce a claim, e.g. "de påstår är min". Keep
# plural articles inside a description ("med de två röda spännena").
_SUBJECT = {
    "sv": r"de|jag|du|vi|ni|han|hon|hen",
    "en": r"I(?!-)|you|we|they|she|he",
    "es": r"yo|usted|ustedes|ella|ellas|él|ellos|nosotr[oa]s",
}
# Keep an actor following a distinctive object out of its description.
# These verbs alone do not imply that a capitalized subject is a person.
PERSON_VERB = re.compile(
    r" +(?:asked|asks|agreed|agrees|said|says|knows|knew|did|will|wants|owes|offered|offers|propos\w*|"
    r"request\w*|called|confirmed|confirms|refused|declines|paid|signed|sent|pays|needs|disputes|"
    r"vill|bad|bekräftade|sa|säger|vet|visste|ringde|har|kan|lovar|lovade|föreslog|accepterar|betalar|betalade|"
    r"propuso|confirmó|solicita|quiere|pide|dijo|sabe|sabía|llamó|pagó|ofrece|acepta|puede)\b",
    re.I,
)
_ACTOR = rf"(?-i:(?:[{UPPER}]\. +{CAP}|{CAP} +[{UPPER}]\.|(?:{NAME_JOIN} +)?{NAME}))"
RELATIVE_LINK = re.compile(r" +(?:(?:that|which|som|que) +)?", re.I)
RELATIVE_VERB = re.compile(
    rf"(?: +(?:and|och|y) +{_ACTOR})?"
    r" +(?:borrowed|sold|packed|brought|checked|dented|scratched|cracked|bent|stained|"
    r"lost|ripped|painted|shipped|delivered|handled|hired|collected|dropped|sent|"
    r"lånade|sålde|packade|hämtade|glömde|bucklade|repade|skadade|böjde|skickade|"
    r"vendió|alquiló|trajo|recogió|arregló|olvidó|guardó|llevó|dañó|rayó|abolló|entregó|"
    r"kept|bought|found|took|left|returned|lost|broke|damaged|repaired|carried|stole|opened|closed|"
    r"köpte|hittade|tog|lämnade|behöll|tappade|bar|öppnade|stängde|förstörde|lagade|compró|encontró|dejó|perdió|rompió|abrió|reparó)\b",
    re.I,
)
_END = {
    language: re.compile(
        r"""[,;:.!?()"“”«»]|(?<!\w)['‘]|['’](?!\w)|"""
        rf"(?<![\w'’-]){_ACTOR}(?={RELATIVE_VERB.pattern}|{PERSON_VERB.pattern})|"
        r"\b(?:if|but|unless|so|because|and|or|until|before|after|once|to|"
        + _SUBJECT[language]
        + "|"
        + r"here|there|too|also|still|inside|without|(?:that|which)(?! +(?:resembles?|looks? +like|depicts?)\b)|who|when|where|by (?:the|a) (?:door|desk|counter)|"
        r"should|shall|could|would|might|may|can|cannot|must|will|did|does|contains?|containing|holds?|held|full of|"
        r"igår|idag|imorgon|där|här|dit|hit|också|nu|sedan|efter|senare|utan|som(?! +(?:liknar|föreställer|ser +ut +som)\b)|ska|skulle|måste|finns|kommer|"
        r"behöver|hade|innehåller|innehöll|rymmer|tills|får|kan|kvar|medan|när|av misstag|"
        r"ayer|mañana|hoy|allí|aquí|también|dentro(?! +(?:del|de la) +(?:asa|cierre|tapa|hebilla|forro)\b)|ahora|además|sin|que(?! +(?:parece[n]?|representa[n]?|se +parece[n]? +a)\b)|hasta|después|"
        r"pueden?|podrían?|deben?|contienen?|necesitan?|llevan?|siguen?|desde|"
        r"yesterday|today|tomorrow|again|later|now|last|"
        r"(?<!the )(?<!its )(?<! on )back(?=[.,!?;:]|$)|"
        r"beside|near|during|at|next to|bredvid|under|al lado|junto a|en recepción|en la mudanza|"
        r"i (?:receptionen|knät|handen|bilen|bussen|tåget|hallen)|på (?:golvet|bussen|tåget|flyget)|"
        r"al (?:tren|autobús|avión|coche|hotel|aeropuerto)|a (?:casa|la estación|la tienda)|"
        r"(?:on|onto|in) (?:the (?:train|plane|bus|floor|car)|my (?:lap|hand))|"
        r"disappeared|stays?|stayed|sat|sits?|arriv\w*|fell|vanished|remain\w*|turned|leaked|opened|closed|"
        r"split open|burst open|tore|cracked open|gick sönder|sprack|se rompió|se perdió|se abrió|"
        r"försvann|blev|kom|föll|saknas|stod|står|ligger|stannade|låg|hittades|hamnade|"
        rf"llegó|salió|desapareció|estaba|cayó|se quedó|quedó|queda|quedaba|estuvo|a(?= +(?-i:[{UPPER}]))|"
        r"was|were|is|are|has|had|went|came|broke|needs?|belongs?|costs?|for|"
        r"om|men|och|eller|är|var|har|innan|eftersom|för|till|"
        r"si|pero|y|o|es|era|está|porque|antes|para|por|cuesta|tiene)\b",
        re.I,
    )
    for language in ("en", "es", "sv")
}
# Reuse the same damage vocabulary when excluding decorative matches and
# restoring an ordinary repair complaint from an overlong prediction.
_EN_CONDITION = r"broken|missing|damaged|torn|jammed|stiff|stuck|faulty|lost|cracked|loose|dented|scratched|stained|bent|chipped|split|worn|ripped"
_SV_CONDITION = r"trasig[at]?|skada(?:d[ae]?|t)|bucklig[at]?|repig[at]?|repa(?:d[ae]?|t)|fläckig[at]?|böj[dt]a?|spruck(?:en|et|na)|lös[at]?|slit(?:en|et|na)"
_ES_CONDITION = r"(?:rot|perdid|dañad|abollad|rayad|doblad|torcid|agrietad|arañad|manchad|suelt|astillad|rasgad|desgarrad|estropead)[ao]s?"
_EN_DEFECT = r"dents?|scratch(?:es)?|stains?|cracks?|tears?|holes?|damage"
_SV_DEFECT = r"buckl(?:a|or)|rep(?:a|or)|fläck(?:ar)?|sprick(?:a|or)|hål|skad(?:a|or)"
_ES_DEFECT = r"abolladuras?|grietas?|arañazos?|manchas?|agujeros?|daños?"
# A torn handle is damage in English. A Swedish "torn" is a tower.
_DAMAGE = {
    "en": re.compile(rf"\b(?:{_EN_CONDITION}|{_EN_DEFECT}|without)\b", re.I),
    "sv": re.compile(rf"\b(?:{_SV_CONDITION}|{_SV_DEFECT}|sakna\w*|utan)\b", re.I),
    "es": re.compile(rf"\b(?:{_ES_CONDITION}|{_ES_DEFECT}|faltan?|sin)\b", re.I),
}


# A definite compound noun paired with a color or a craft technique can
# identify an object without a name, serial number, or relative clause.
_DECORATED = {
    "sv": re.compile(
        rf"\b{_SV_DET} +"
        r"(?:(?:klar|ljus|mörk|knall|pastell|havs|sol|brand|vin|skogs)(?:blå(?:a|tt)?|röd[a]?|rött|grön[at]?|gul[at]?|grå(?:a|tt)?|brun[at]?|lila|rosa|orangea?)|"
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
        rf"\b{_SV_DET} +(?:bärbar|portabel|antik|mobil|hembyggd|specialbyggd)(?:a|t)? +"
        r"(?:keramikugn|glasugn|drejskiva|tryckpress|träsvarv|vävstol)(?:en|n)?\b",
        re.I,
    ),
    "es": re.compile(
        r"\b(?:la|el|mi|tu|un|una) +(?:horno de cerámica|prensa de impresión|torno de madera|telar)"
        r" +(?:portátil|antigu[oa]|móvil|caser[oa])\b",
        re.I,
    ),
}


# A quoted inscription inside an unfinished clue is still identifying.
# Distinguish its opening delimiter from the end of reported speech.
INSET = re.compile(
    r"""(?:["“”«‘'](?=\w)|(?<= )["“”«‘'](?= +\w)|\((?!(?:not mine|inte min|inte mitt|no es m[ií][oa])\)))""",
    re.I,
)


def distinctive_objects(text, language):
    for opener in LUGGAGE[language].finditer(text):
        start = opener.end()
        while limit := _END[language].search(text, start):
            if (
                language != "sv"
                or clean(limit[0]) != "de"
                or clean(text[: limit.start()].rsplit(maxsplit=1)[-1])
                not in {"med", "av", "på", "i"}
            ):
                break
            start = limit.end()
        end = limit.start() if limit else len(text)
        if INSET.match(text, end):
            raise Reject("recognition")
        detail = text[opener.end() : end].rstrip()
        if (
            2 <= len(detail.split()) <= 14
            and (
                _SURFACE.search(detail)
                or (
                    not opener["case"]
                    and (_FEATURE.search(detail) or opener.groupdict().get("design"))
                )
            )
            and not _DAMAGE[language].search(detail)
        ):
            yield opener.start(), opener.end() + len(detail)
    for match in DRIVEN[language].finditer(text):
        yield match.span("item")
    for pattern in (MARKED, BRANDED, _DECORATED, _EQUIPMENT):
        for match in pattern[language].finditer(text):
            yield match.span()


# A capitalized modifier in an unambiguous product noun phrase can identify
# the item even when there is no physical description. No brand list needed.
_MARK = rf"(?P<mark>[{UPPER}][^\W_]{{2,}}(?:[-][^\W_]+)*)"
# Without a determiner the first of two title-cased words can be
# part of the mark or the start of an instruction. Withhold an
# unexplained prefix instead of releasing half a name.
SV_COMPOUND = re.compile(
    rf"(?<![\w-])(?!(?i:{_SV_DET}|hämta|ta|skicka|lämna|returnera|återlämna|"
    rf"bara|på|i|om|för|när|under|byt|betala|behåll|transportera|packa|"
    rf"skickade|hämtade|lämnade|returnerade|köpte|sålde)\b)"
    rf"[{UPPER}][^\W_]+ +{_SV_MARK}-(?:resväska[n]?|ryggsäck(?:en)?|väska[n]?|"
    r"bagage(?:t)?|(?:fiol|gitarr|cello|instrument)?fodral(?:et)?|cykel[n]?|bil(?:en)?|"
    r"dator[n]?|(?:mobil|telefon)(?:en)?)\b"
)
_MOD = rf"(?:(?:[{UPPER}][^\W_]+|[A-Z]\d+)[ -]){{0,2}}"
ES_COLOR = r"azul|verde|roj[ao]|amarill[ao]|naranja|negr[ao]|blanc[ao]|gris|morad[ao]|marrón|rosa|violeta|dorado|dorada"
BRANDED = {
    "en": re.compile(
        r"\b(?i:my|your|his|her|our|their|the|this|that|a|an) +"
        rf"(?:(?:{_EN_MODIFIER}) +){{0,2}}"
        + _MARK
        + r" +"
        + _MOD
        + r"(?:suitcase|backpack|luggage|carry-on|carrying case|bag|handbag|bike|bicycle|phone|laptop|watch|car)\b"
    ),
    "sv": re.compile(
        rf"(?<!-)\b(?:(?i:{_SV_DET}) +(?:{_SV_MODIFIER} +){{0,2}}|(?={_SV_MARK}-))"
        + rf"(?P<mark>{_SV_MARK})"
        + r"[ -]"
        + _MOD
        + r"(?:resväska[n]?|ryggsäck(?:en)?|väska[n]?|bagage(?:t)?|(?:fiol|gitarr|cello|instrument)?fodral(?:et)?|"
        r"cykel[n]?|bil(?:en)?|dator[n]?|(?:mobil|telefon)(?:en)?)\b"
    ),
    "es": re.compile(
        r"\b(?i:mi|tu|su|nuestro|nuestra|vuestro|vuestra|la|el|esa|ese|una?) +"
        r"(?:maleta|bolso|mochila|equipaje|estuche|bicicleta|coche|reloj|móvil|teléfono|ordenador) +"
        + _MARK
        + rf"\b(?: +(?:{ES_COLOR})\b)?"
    ),
}
# A name written on a physical item can be as distinctive as its brand.
# Include the whole noun phrase in the span and keep the mark available
# for later references. A plain shipping instruction is useful context.
_TAG_WORD = rf"[{UPPER}](?:[^\W_]+(?:[’'-][^\W_]+)*|[’'-][^\W_]+)"
_HANDLING = (
    r"fragile|heavy|damaged|urgent|down|up|lost|returned|missing|sold|as|by|with|for|old|new|available|unavailable|ok|"
    r"delivered|collected|paid|broken|open|closed|reserved|empty|full|used|out|safe|unsafe|ready|late|my|your|the|this|that|their|our|"
    r"ömtålig[at]?|tung[at]?|skadad[et]?|med|av|för|som|ny(?:tt)?|gammal|gammalt|sål[dt]|tom[tr]?|försvunnet|hämtad|levererad|"
    r"frágil|fragil|pesad[ao]|dañad[ao]|urgente|con|por|para|como|usad[ao]|nuev[ao]|viej[ao]|disponible|vendid[ao]|perdid[ao]|entregad[ao]"
)
_LABELS = {
    # Prefix, item head, copula, marking verb, standalone statement.
    "en": (
        rf"(?:(?:my|your|his|her|our|their|the|this|that|a|an) +(?:{_EN_MODIFIER} +){{0,2}})?",
        r"(?:suitcase|backpack|handbag|bag|luggage|carry-on|tool ?box|box|bike|bicycle|coat|"
        r"(?:violin|guitar|cello|instrument|carrying) case)",
        r"(?:is|was|had been|has been)",
        r"(?:marked|labelled|labeled|tagged)",
        r"(?:the|my|your|its) +(?:label|tag|inscription) +(?:says?|reads?|said)",
    ),
    "sv": (
        rf"(?:{_SV_DET} +(?:{_SV_MODIFIER} +){{0,2}})?",
        r"(?:resväskan?|väskan?|ryggsäck(?:en)?|bagage(?:t)?|(?:fiol|gitarr|cello|instrument)?fodral(?:et)?|"
        r"(?:verktygs)?lådan?|cykeln?|jackan?)",
        r"(?:är|var|blev)",
        r"(?:märkt[at]?|etiketterad[et]?)",
        r"(?:etiketten +(?:säger|lyder)|(?:på +etiketten +(?:står|stod)|(?:står|stod) +det +på +etiketten))",
    ),
    "es": (
        r"(?:(?:el|la|mi|tu|su|nuestro|nuestra|vuestro|vuestra|un|una|esa|ese) +)?",
        r"(?:maleta|mochila|bolso|bolsa|equipaje|caja(?: de herramientas)?|abrigo|chaqueta|bicicleta|"
        r"estuche(?: de (?:guitarra|violín|violonchelo))?)",
        r"(?:está|estaba|fue)",
        r"(?:marcad[ao]|etiquetad[ao])",
        r"(?:la|su|mi) +(?:etiqueta|inscripción) +(?:dice|decía|pone)",
    ),
}
_SKIP_STATUS = rf"(?!(?i:{_HANDLING})\b(?! +{_TAG_WORD}))"
_TAG_TEXT = (
    _SKIP_STATUS
    + rf"(?:{_TAG_WORD}(?: +{_TAG_WORD}){{0,2}}|"
    + r"[^\W\d_]+(?:[’'-][^\W\d_]+)*(?: +[^\W\d_]+){0,2}(?=[\x22'”»])|"
    + rf"[{UPPER}]|"
    + r"[^\W\d_]+(?=$|[.?!,]|\x22|['”»]| +(?:is|was|has|had|went|arrived|broke|fell|"
    r"on|at|in|from|to|yesterday|today|är|var|har|försvann|gick|kom|föll|vid|på|från|till|igår|idag|"
    r"es|fue|está|estaba|llegó|se|ayer|hoy|en|desde|a)\b))\b"
)
_TAG_START = (
    r"(?i:(?: +with(?: +(?:the +)?(?:name|word|letters))?| +med(?: +(?:namnet|texten))?|"
    r" +con(?: +(?:el +)?nombre)?)?)(?: +|: *)" + r"""(?:["“”«'] *)?(?=[^\W\d_])"""
)
# For a predicate such as "the bag was labelled X", retain the
# assertion about marking. Only X is a lookup word in that sentence.
_PREDICATE = "|".join(
    # Without a physical item, a lowercase word after "the label
    # reads" can also be course material. Leave that to the detector.
    rf"(?:{item} +{copula} +{verb}|{statement}(?={_TAG_START}(?-i:[{UPPER}])))"
    for _, item, copula, verb, statement in _LABELS.values()
)
_PREDICATE += (
    r"|(?<!guitar )(?<!violin )(?<!cello )(?<!instrument )(?<!carrying )"
    r"case +(?:(?:is|was) +)?(?:marked|labelled|labeled|tagged)"
)
ITEM_LABEL = rf"\b(?:{_PREDICATE}){_TAG_START}(?P<value>(?-i:{_TAG_TEXT}))"
MARKED = {
    lang: re.compile(
        rf"(?<!-)\b(?i:{prefix}{item} +{verb}){_TAG_START}(?P<mark>{_TAG_TEXT})"
        + r"""(?:["”»'](?!\w))?"""
    )
    for lang, (prefix, item, _, verb, _) in _LABELS.items()
}
# Check every candidate independently of span arbitration. Unsupported
# formatting, initials and partial matches must never leave an inscription.
_TAG_HEAD = (
    _PREDICATE + "|" + "|".join(rf"{item} +{verb}" for _, item, _, verb, _ in _LABELS.values())
)
TAG_STATUS = re.compile(
    rf"\b(?i:{_TAG_HEAD})\b{_TAG_START}"
    + rf"(?P<value>(?i:fragile|heavy|urgent|returned|delivered|ömtålig[at]?|tung[at]?|frágil|fragil|urgente|entregad[ao]))\b(?! +{_TAG_WORD})"
)
TAG_SCAN = re.compile(
    # A form can have an ordinary "box marked bed count", a label can
    # carry a lesson. Unbounded lowercase prose needs contextual judgment.
    rf"\b(?i:{_TAG_HEAD})\b{_TAG_START}{_SKIP_STATUS}"
    + rf"(?P<mark>{_TAG_TEXT}|[{UPPER}][^\s.,?!]*|"
    + r"[^\W\d_]+(?: +[^\W\d_]+){1,3}(?= +(?:is|was|has|had|är|var|har|es|fue|está|estaba)\b))"
)
NEW_ITEM = re.compile(
    r"\b(?:another|other|second|third|annan|annat|andra|tredje|otra|otro|segund[ao]|tercer[ao]?) +$",
    re.I,
)
TAG_TAIL = re.compile(rf" +[{UPPER}]|[-’'][^\W_]|[.][^\W_]")
# Model names need not be in a brand list. Limit the implicit noun to an
# indefinite article, a driving verb and a complete short complement.
DRIVEN = {
    lang: re.compile(rf"\b(?i:{verbs}) +(?P<item>(?:{articles}) +{_MARK})(?=[.!?]|$)")
    for lang, verbs, articles in (
        ("en", "drive|drives|drove|driving|parked", "a|an"),
        ("sv", "kör|körde|parkerade", "en|ett"),
        ("es", "conduje|conducía|conduzco|conduce|aparqué", "un|una"),
    )
}


def vehicle_at(text, span, lang):
    return next(
        (m for m in DRIVEN[lang].finditer(text) if m.span("item") == (span.start, span.end)),
        None,
    )


def named_item(text, span, lang):
    raw = span.source(text)
    return MARKED[lang].match(raw) or BRANDED[lang].match(raw) or vehicle_at(text, span, lang)


# Only these ordinary damage phrases may be retained as a unit at the end
# of a predicted description. A damaged item is often the basis of a dispute.
_DAMAGE_PHRASE = (
    rf" +(?:with (?:a |the )?(?:(?:{_EN_CONDITION}) "
    r"(?:handles?|wheels?|straps?|zippers?|zips?|clasps?|locks?|lids?|linings?|legs?|doors?|bridges?|hinges?|strings?|"
    r"frames?|seats?|shades?|glass|pedals?|chains?|drawers?|keys?|corners?|brakes?)|"
    rf"(?:{_EN_DEFECT}))|"
    rf"med (?:ett |en )?(?:(?:{_SV_CONDITION}) (?:handtag|hjul|lås|dragkedjor|dragkedja|spännen?|ben|dörr(?:ar)?|"
    r"ram(?:ar)?|sits(?:ar)?|skärm(?:ar)?|glas|pedal(?:er)?|kedj(?:a|or)|gångjärn|lock|låda|band|broms(?:ar)?)|"
    rf"(?:{_SV_DEFECT}))|"
    r"con (?:el |la |los |las |una? )?(?:(?:asas?|ruedas?|cierres?|cremalleras?|correas?|tapas?|hebillas?|patas?|puertas?|"
    r"cuadros?|marcos?|asientos?|pantallas?|cristal(?:es)?|pedal(?:es)?|cadenas?|bisagras?|frenos?|cajón|llaves?) "
    rf"(?:{_ES_CONDITION})|(?:{_ES_DEFECT})))"
)
DAMAGE_TAIL = re.compile(_DAMAGE_PHRASE + "$", re.I)
# Keep claims about a defect when the noun phrase is the subject. A
# decorative continuation after the defect still needs review.
DAMAGE_CLAUSE = re.compile(
    _DAMAGE_PHRASE
    + r"""(?=$|['’"”»](?: +behind)?$| +(?:is|was|has|needs?|arrived|broke|fell|went|costs?|remains?|will|should|must|"""
    r"yesterday|tomorrow|today|cannot|does|did|still|igår|idag|imorgon|kan|ayer|hoy|mañana|puede|"
    r"gick sönder|kom|är|var|har|behöver|försvann|kostar|ska|måste|"
    r"necesita|llegó|está|es|tiene|se rompió|desapareció|cuesta|debe)\b)",
    re.I,
)
