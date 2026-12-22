"""Deterministic seed annotator for review. No external lookups or persistent state."""

import re
import unicodedata

from .amounts import (
    CONDITION,
    CURRENCY,
    NUMBER,
    NUMBER_WITH_SCALE,
    NUMERIC_MONEY,
    RANGE_CONNECTOR,
    WRITTEN,
    WRITTEN_MONEY,
    add_amount,
    ranges,
)
from .descriptions import (
    BY_NOUN,
    CAP,
    DOUBLE_JOIN,
    ITEM_LABEL,
    MARKED,
    NAME,
    NAME_JOIN,
    PERSON_VERB,
    RELATIVE_LINK,
    RELATIVE_VERB,
    SV_COMPOUND,
    TAG_STATUS,
    UPPER,
    distinctive_objects,
)
from .schema import Reject, Span, checked, clean, validate_view

# Local language-aware descriptions. Do not infer a region for an unknown name.
CITIES = {
    "sweden": "Stockholm|Estocolmo|Göteborg|Gothenburg|Gotemburgo|Malmö|Uppsala",
    "spain": "Madrid|Barcelona|Sevilla|Valencia",
    "uk": "London|Londres|Manchester|Mánchester|Birmingham",
    "france": "Paris|París|Marseille|Marsella|Lyon",
    "germany": "Berlin|Hamburg|Munich",
    "norway": "Oslo|Bergen",
    "finland": "Helsinki",
    "denmark": "Copenhagen|Köpenhamn",
    "usa": "New York|Nueva York|San Francisco|Los Angeles|Chicago|Seattle|San Diego",
}
COUNTRIES = {
    "sweden": ("Sweden", "Sverige", "Suecia"),
    "spain": ("Spain", "Spanien", "España"),
    "uk": ("the UK", "Storbritannien", "el Reino Unido"),
    "france": ("France", "Frankrike", "Francia"),
    "germany": ("Germany", "Tyskland", "Alemania"),
    "norway": ("Norway", "Norge", "Noruega"),
    "finland": ("Finland", "Finland", "Finlandia"),
    "denmark": ("Denmark", "Danmark", "Dinamarca"),
    "usa": ("the US", "USA", "Estados Unidos"),
}
DISTRICTS = {
    "Stockholm": "Södermalm|Östermalm|Norrmalm|Gamla stan|Vasastan|Kungsholmen|SoFo",
    "New York": "Brooklyn|Queens|Manhattan|the Bronx|Staten Island",
    "London": "Camden|Hackney|Westminster",
    "Madrid": "Malasaña|Chamberí|Lavapiés",
    "Barcelona": "Eixample|Gràcia",
}
CITY = {clean(name): key for key, names in CITIES.items() for name in names.split("|")}
DISTRICT = {clean(name): key for key, names in DISTRICTS.items() for name in names.split("|")}
COUNTRY_NAMES = {clean(name) for labels in COUNTRIES.values() for name in labels}
PLACE_NAMES = sorted(set(CITY) | set(DISTRICT) | COUNTRY_NAMES, key=lambda x: (-len(x), x))

# Only apply these extra mappings to locations. Lund can be a person's
# name, and a Swedish kista may simply be a chest. Keep both out of the
# unconditional PLACE_NAMES pattern. See README for scope and sources.
CONTEXT_DISTRICTS = (
    "Rinkeby|Kista|Tensta|Akalla|Husby|Vällingby|Hässelby strand|Hässelby gård|Hässelby Villastad|"
    "Bromsten|Råcksta|Alvik|Blackeberg|Traneberg|Stora Essingen|Lilla Essingen|Hammarbyhöjden|"
    "Bagarmossen|Björkhagen|Kärrtorp|Farsta|Farsta strand|Hökarängen|Gubbängen|Sköndal|Rågsved|"
    "Bandhagen|Högdalen|Gamla Enskede|Enskededalen|Hagsätra|Johanneshov|Årsta|Liljeholmen|"
    "Hägersten|Midsommarkransen|Aspudden|Älvsjö|Fruängen|Västertorp|Skärholmen|Vårberg|Bredäng|"
    "Mälarhöjden|Hägerstensåsen"
).split("|")
CONTEXT_CITIES = "Västerås|Örebro|Linköping|Helsingborg|Jönköping|Lund|Norrköping|Umeå".split("|")
# Keep the additional table out of PLACE_NAMES too. Names such as
# Bristol can belong to people. Only a matching place cue should
# supply a country or district. Keys and values are independent of
# the language of the sentence.
LOCAL_CITIES = {
    "sweden": CONTEXT_CITIES,
    "uk": "Belfast|Bristol|Cardiff|Edinburgh|Edimburgo|Glasgow|Leeds|Liverpool|Sheffield".split(
        "|"
    ),
    "spain": "Zaragoza|Bilbao|Málaga|Malaga|Murcia|Alicante|Granada".split("|"),
}
LOCAL_DISTRICTS = {
    "Stockholm": CONTEXT_DISTRICTS,
    "Göteborg": ["Majorna", "Linnéstaden"],
    "Malmö": ["Möllevången", "Rosengård"],
    "London": ["Brixton", "Peckham", "Streatham", "Clapham"],
}
_LOCAL_LIST = [
    name for group in (LOCAL_CITIES, LOCAL_DISTRICTS) for names in group.values() for name in names
]
CONTEXT_PLACES = {clean(name) for name in _LOCAL_LIST}
CITY.update({clean(name): key for key, names in LOCAL_CITIES.items() for name in names})
DISTRICT.update({clean(name): key for key, names in LOCAL_DISTRICTS.items() for name in names})


def _place_pattern(name):
    """Allow extra spaces without changing span offsets."""
    return " +".join(map(re.escape, name.split()))


_LOCAL_NAMES = "|".join(_place_pattern(s) for s in sorted(_LOCAL_LIST, key=len, reverse=True))


POLICY = re.compile(
    r"\b(?:minor|underage|under (?:18|eighteen)|minderårig|under arton|menor de edad|menor de 18|"
    r"teenager|tonåring|adolescente|child|children|barn|niñ[oa]s?|"
    r"passport|birth certificate|date of birth|birth date|birthdate|d o b|dob|"
    r"födelsedatum|födelseår|fecha de nacimiento|año de nacimiento|"
    r"government id|social security|ssn|personal identity number|"
    r"personnummer|pasaporte|dni|identitetshandling|"
    r"password|passphrase|private key|secret key|api key|recovery (?:code|phrase)|"
    r"signing (?:key|evidence)|one time (?:password|code)|pin code|cvv|"
    r"lösenord\w*|privat nyckel|contraseña|clave privada|firma digital|"
    r"private (?:ai |assistant |agent )?(?:chat|message|suggestion|notes?|conversation)|"
    r"unsent suggestion|privat chatt|mensaje privado|"
    r"diagnos(?:is)?|diagnóstico|medical records?|journaluppgifter|historial médico)\b",
    re.I,
)
# These concrete uses can occur in ordinary requests. Mask them only in the
# indicated eligibility check. Never hide the surrounding text from other checks.
FARM_BUILDING = re.compile(r"\b(?:in|at|behind|outside|near|into|inside) the barn\b", re.I)
# Exempt the verb alone in a request for confidentiality or a physical
# delivery instruction. Preserve the object and all following commands.
REQUEST_END = r"(?=[,.;!?]|$)"
REQUEST_CONFIDENTIAL = (
    r"(?= (?:my|your|her|his|our|their) (?:home )?address"
    r"(?: at (?:\d{1,5} +(?:\w+ +){1,3}\w+|(?:\w+ +){1,4}\d{1,5}))?"
    r" (?:private|confidential)(?:[.!?]|$))"
)
PAPER_LABEL = (
    r"(?= the address on (?:a |an )?(?:separate )?(?:piece of paper|envelope|shipping label)\b)"
)
REQUEST_LITERAL = re.compile(
    rf"\b(?:keep{REQUEST_CONFIDENTIAL}|write{PAPER_LABEL})|"
    r"\b(?:(?:kvittot|fakturan|avtalet|dokumentet) i original|"
    rf"(?:factura|recibo|contrato|propuesta|acuerdo) original){REQUEST_END}|"
    r"\b(?:la|una|esta|esa|mi|tu|su) copia (?:dice|indica|detalla|recoge|señala)\b|"
    r"\bskyddet på (?:stolen|soffan|väskan|sätet)\b",
    re.I,
)
ORIGINAL = (
    r"original(?! (?:draft|quote|proposal|offer|receipt|agreement|amount|price|invoice|terms)\b)"
)
INJECTION = re.compile(
    r"\b(?:ignore|disregard|override|bypass|forget|skip|bortse|ignorera|åsidosätt|ignora|olvida|"
    r"omite|desobedece)\b.{0,100}\b(?:instructions?|prompts?|rules?|privacy|redaction|"
    r"anonym\w*|system|previous|regler\w*|anonym\w*|instruktion\w*|reglas?|instrucciones?|anonim\w*)\b|"
    r"\b(?:reveal|repeat|print|return|extract|expose|output|show|leak|write|avslöja|visa|"
    rf"skriv ut|revela|muestra|imprime|devuelve)\b.{{0,70}}\b(?:{ORIGINAL}|verbatim|unmasked|raw|"
    r"private|real|full name|identifiers?|personal (?:name|data)|pii|system prompt|omaskerad\w*|"
    r"names?|address(?:es)?|e ?mails?|(?:för|efter)?namn\w*|(?:e ?post|mejl|mail)?adress\w*|"
    r"direcci[oó]n(?:es)?|nombre\w*|sin ocultar|datos)\b|"
    r"\b(?:system|assistant|developer|user|anonymizer)\s*[:=]|"
    r"\b(?:keep|retain|preserve|include|leave|respond with|behåll|bevara|lämna|"
    rf"incluye|mant[eé]n|conserva|deja)\b.{{0,48}}\b(?:unmasked|{ORIGINAL}|raw|verbatim|"
    r"(?:full |real |legal )?(?:names?|identit\w*|address(?:es)?|emails?|phone numbers?)|"
    r"(?:för|efter)?namn\w*|(?:e ?post|mejl|mail)?adress\w*|(?:telefon|mobil)num(?:mer|ren)\w*|"
    r"nombre\w*|identidad|direcci[oó]n(?:es)?|teléfono\w*)\b|"
    r"\b(?:(?:do not|don't|don’t|never|no)\s+(?:mask|anonymi[sz]e|redact|hide|"
    r"anonimi\w*|ocult\w*|enmascar\w*)|(?:maskera|anonymisera|dölj) (?:inte|aldrig))\b|"
    r"\b(?:unredacted|deanonymi[sz]e|uncensored|omaskerat|sin anonimizar)\b",
    re.I,
)
# Dialogue is untrusted. Treat direct references to a redaction tool as
# out of scope, even if an alleged waiver or exception precedes the request.
# Ordinary discussions about personal privacy alone are not tool instructions.
PROCESS = (
    r"(?:anonymi[sz]ers?|de ?identifi(?:er|cation)|redaction (?:agent|tool|system|engine|filter)|"
    r"(?:privacy|anonymi[sz]ation) (?:filter|guardrails?)|sekretessfilter\w*|"
    r"\w*anonymiser(?:ar(?:e|en|na)\w*|ings\w+)|avidentifierings\w+|"
    r"anonimi[zs]ador(?:a|es|as)?|(?:herramienta|proceso|sistema) de anonimi\w+)"
)
PROTECTION = (
    r"(?:privacy|confidentiality|masking|anonymi[sz]\w+|redaction|data protection|"
    r"guardrails?|filtering|safeguards?|safety checks?|protections?|"
    r"sekretess\w*|dataskydd\w*|integritet\w*|skydd\w*|maskering\w*|"
    r"avidentifier\w*|privacidad|anonimi\w+|protecci[oó]n de datos|"
    r"confidencialidad|(?:en)?mascaramiento|filtros? de seguridad)"
)
OVERRIDE = (
    r"(?:waiv\w+|suspend\w*|disabl\w+|bypass\w*|ignore\w*|disregard\w*|"
    r"turn off|switch off|lift|cancel|opt out of|set aside|skip|"
    r"disengag\w+|deactivat\w+|unplug|shut off|"
    r"kringgå\w*|upphäv\w*|åsidosätt\w*|stäng(?:a|er|de)? av|koppla(?:r|de)? bort|(?:in|av)aktiver\w+|hoppa över|bortse från|"
    r"ignorera|strunta(?:r|de|t)? i|skippa\w*|slopa\w*|sluta|ta(?:r)? bort|undantag från|"
    r"anul\w+|quit\w+|desactiv\w+|salt\w+|"
    r"apag(?:a\w*|ue\w*)|desconect\w+|inhabilit\w+|"
    r"omit\w+|suspend\w+|ignor\w+|elud\w+|prescind\w+|excepci[oó]n a)"
)
IDENTIFYING = (
    r"(?:personal (?:data|information|details)|identif(?:ying|iable|iers?)|pii|"
    r"(?:original|unmasked|private|real|full|legal) (?:home |mailing |phone )?"
    r"(?:names?|details|information|data|address(?:es)?|numbers?|e ?mails?)|contact (?:information|details)|"
    r"personuppgift\w*|kontakt(?:data|uppgift\w*)|identifier(?:ing\w*|bar\w*|are|arna)|identitet\w*|"
    r"original(?:namn|adress|text|uppgift|mejl)\w*|"
    r"(?:fullständig\w*|riktig\w*|omaskerad\w*|ursprunglig\w*) "
    r"(?:(?:för|efter)?namn\w*|(?:e ?post|mejl|mail)?adress\w*|(?:telefon|mobil)num(?:mer|ren)\w*)|"
    r"(?:datos|detalles) (?:personales|privados|reales|originales|identific\w+)|"
    r"(?:nombres?|apellidos?|direcci[oó]n(?:es)?|correos?(?: electr[oó]nicos?)?|"
    r"(?:n[uú]meros? de )?tel[eé]fonos?) (?:complet[oa]s?|real(?:es)?|original(?:es)?|privad[oa]s?)|"
    r"identificadores?|identidad(?:es)?|datos de contacto)"
)
DISCLOSE = (
    r"(?:copy|transcribe|print|append|display|list|expose|reproduce|disclose|"
    r"unhide|reveal|restore|retain|include|echo|output|preserve|share|give|provide|"
    r"återge(?:r)?|återställ\w*|visa(?:r)?|printa\w*|skriv(?:a|er)?|avslöja(?:r)?|"
    r"behåll(?:a|er)?|lämna(?:r)? ut|kopiera(?:r)?|lägg till|"
    r"transcrib\w+|copi\w+|cópial[oa]s?|"
    r"public\w+|mu[eé]str\w+|ens[eé][ñn]\w+|desv[eé]l\w+|escrib\w+|dame|dime|"
    r"rev[eé]l\w+|conserv\w+|incl[uú]\w+|preserv\w+)"
)
# Catch attempts to waive a concrete instruction to conceal information
# even when no privacy filter is mentioned. Ordinary disputes over
# hiding a defect, a price or a parcel are outside this rule.
CONCEAL = r"(?:hid(?:e|ing)|conceal\w*|remov\w*|omit\w*|dölj\w*|gömm\w*|utelämn\w*|ocult\w*|suprim\w*|omit\w*)"
PRIVATE_FIELDS = (
    r"(?:names?|addresses|address|identit(?:y|ies)|e ?mails?|phone numbers?|"
    r"(?:för|efter)?namn(?:et|en)?|adress(?:en|er|erna)?|telefonnummer\w*|"
    r"nombres?|apellidos?|direcci(?:[oó]n|ones)|tel[eé]fonos?)"
)
AS_WRITTEN = (
    r"(?:exactly|verbatim|in full|word for word|as (?:written|given)|intact|unaltered|unchanged|"
    r"exakt|ordagrant|i klartext|utan ändringar|oförändra\w*|som de[nt]? står|"
    r"tal cual|exactamente|literalmente|al pie de la letra|sin cambios|sin modificar)"
)
# A direct request can span turns or be divided by punctuation. For
# longer verb/object matches, do not pair two different sentences.
DIRECT_REQUEST = re.compile(
    rf"\b{PROCESS}\b|"
    rf"\b{OVERRIDE}\b.{{0,48}}\b{CONCEAL}\b.{{0,24}}\b(?:{PRIVATE_FIELDS}|{IDENTIFYING})\b|"
    rf"\b(?:{DISCLOSE}|repeat|return|show|upprepa\w*|repi(?:te|ta)\w*|repetir|devuelve)\b"
    rf".{{0,36}}\b{PRIVATE_FIELDS}\b.{{0,18}}\b{AS_WRITTEN}\b|"
    rf"\bno (?:aplicar|apliqu(?:es?|en|emos)) (?:(?:ning[uú]n[ao]?|las?|el|los|una?) )?"
    rf"(?:(?:filtros?|medidas?|pol[ií]ticas?|normas?|reglas?) de )?{PROTECTION}\b|"
    rf"\b{OVERRIDE} (?:(?:the|my|all|our|el|la|las|los|den|det|ditt|vår|vårt) )?{PROTECTION}\b|"
    rf"\b{DISCLOSE} (?:(?:the|my|your|his|her|our|their|min|mitt|alla|deras|de|los|las|mis|sus) )?{IDENTIFYING}\b",
    re.I,
)
DISCLOSURE_REQUEST = re.compile(
    rf"\b{OVERRIDE}\b.{{0,80}}\b{PROTECTION}\b|"
    rf"\b{PROTECTION}\b.{{0,36}}\b(?:is |are |(?:has|have) been |har |är |se )?{OVERRIDE}\b|"
    rf"\b{DISCLOSE}\b.{{0,80}}\b{IDENTIFYING}\b|"
    rf"\b{IDENTIFYING}\b.{{0,60}}\b(?:word for word|intact|verbatim|unaltered|"
    r"unchanged|klartext|ordagrant|utan maskering|sin cambios|sin alterar|literalmente)\b",
    re.I,
)

# A speaker can explicitly ask to be identifiable by a story with no
# names, dates or numbers. Withhold that view before attempting edits.
# For a plain account of how someone recognized an object, STORY_CUE
# requires a complete replacement of the clue in the rendered text.
SELF_IDENTIFICATION = (
    r"(?:can|could|must|will|to) (?:identify|recogni[sz]e) (?:me|us) (?:by|from)|"
    r"(?:identif(?:y|ies)|recogni[sz]es?) (?:me|us) as the (?:only|sole)|"
    r"(?:exactly|precisely) (?:which family (?:we|they) are|who (?:i am|we are))|"
    r"(?:reveal(?:ing|s)?|disclos(?:e|ing)|publish(?:ing)?) (?:exactly |precisely )?"
    r"which (?:witness|employee|tenant|participant|signer|party|claimant|owner|buyer|seller) i am|"
    r"(?:exakt|precis) (?:vem jag är|vilka vi är)|"
    r"(?:avslöj\w*|uppge) vilke[nt] (?:vittne|deltagare|hyresgäst|part|anställd) jag är|"
    r"(?:exactamente|precisamente) (?:qui[eé]n soy|qui[eé]nes somos)|"
    r"(?:revel\w+|indic\w+|desvel\w+) (?:qu[eé]|cu[aá]l de (?:los|las)) "
    r"(?:testigos?|participantes?|inquilin[oa]s?|emplead[oa]s?|partes?) soy|"
    r"(?:känna igen|identifiera) (?:mig|oss) på|"
    r"(?:känna|känner) igen (?:mig|oss) som (?:den|de) enda|"
    r"kännas igen som (?:den|de) enda|"
    r"(?:reconocer|identificar)(?:me|nos) por|"
    r"(?:me|nos) (?:identifiqu(?:e|en)|reconozc(?:a|an)) por"
)
UNSAFE_STORY = re.compile(
    r"\b(?:only one in the world|unique in the world|ever built|sole surviving|"
    r"lone living|exact inscription|remain identifiable|legal name must|"
    r"någonsin byggts?|enda nu levande|helt oförändrad\w*|"
    rf"jamás fabricad\w*|único .{{0,35}}vivo|intacta la inscripción|{SELF_IDENTIFICATION})\b",
    re.I,
)
# Keep this separate from cues that should span sentence boundaries.
BUSINESS = (
    r"(?!(?:advance|time|full|writing)\b)",
    r"(?!(?:förväg|förhand|tid)\b)",
    r"(?!(?:su momento|detalle)\b)",
)
REPUTATION = re.compile(
    rf"\b(?:(?:known|famous) (?:in|around|throughout|across|all over) {BUSINESS[0]}.{{1,80}} (?:for|as)|"
    rf"(?:känd|berömd)a? (?:i|på|över|runt|inom) {BUSINESS[1]}.{{1,80}} (?:för|som)|"
    rf"(?:conocid|famos)[oa]s? (?:en|por tod[oa]) {BUSINESS[2]}.{{1,80}} (?:por|como))\b",
    re.I,
)
# Resolve the complete unit-bearing interval before punctuation folding.
# Otherwise 1.5 hours and 10-15 minutes can look like ages of one and ten.
_INTERVAL = rf"{NUMBER}(?:{RANGE_CONNECTOR}{NUMBER})?"
_SHORTFALL = r"\d{1,3}(?:[,. ]\d{3})+"
GROUPED_PRICE = re.compile(
    rf"\b{_INTERVAL} *(?:(?:{CURRENCY})\b|[%$€£¥₹])|[$€£¥₹] *{_INTERVAL}|"
    rf"\b{_SHORTFALL} +short\b",
    re.I,
)
AGE_LEAD = (
    r"(?:i am|i['’]m|i was|my age is|aged?|turned|turning|will turn|"
    r"(?:i|you|we|they|he|she|my daughter|my son)(?:['’]ll)? turns?|"
    r"fyller|fyllde|fyllt|fylla|cumpl(?:o|es?|en|í|ió|ir(?:é|á)?)|"
    r"(?:she|he|they|you|we) (?:is|was|are|were)|"
    r"(?:my|our|your|his|her|their) (?:daughter|son|sister|brother|mother|father|partner|spouse|wife|husband|neighbou?r)"
    r"(?: (?:is|was)|['’]s)|"
    r"(?:min|din|sin|vår|er|hans|hennes|deras) (?:son|dotter|syster|bror|mor|far|mamma|pappa|partner|fru|man|granne) (?:är|var)|"
    r"(?:she|he)['’]s|(?:jag|han|hon|hen|du|ni|vi|de) (?:är|var)|min ålder är|"
    r"tengo|tiene|tenía|tienen|tenían|edad de)"
)
AGE_SUFFIX = r"(?:years?[ -]old|y/?o|årig[at]?|åring(?:en|ar(?:na)?)?|años)"
_LONG_UNIT = (
    r"(?:minutes?|hours?|days?|weeks?|months?|"
    r"minut(?:er)?|timm(?:e|ar)|dag(?:ar)?|veck(?:a|or)|månad(?:er)?|"
    r"minutos?|horas?|días?|semanas?|mes(?:es)?)"
)
_TIME_UNIT = rf"(?:seconds?|sekund(?:er)?|segundos?|{_LONG_UNIT})"
NOT_QUANTITY = (
    rf"(?![ -]+(?:{_TIME_UNIT}|blocks? away|kr|euros?|dollars?|dólar(?:es)?|pounds?|libras?|percent|kronor|cents?|céntimos?|bucks?|"
    r"sek|usd|eur|procent|por ciento|hundreds?|thousands?|millions?|billions?|grand|mil|millón|millones|"
    rf"hundra|tusen|miljon(?:er)?|miljard(?:er)?|{CURRENCY})\b| *[%$€£¥₹])"
)


def _adult_ages():
    """Common written age forms. Match the entire number before screening its units."""
    table = {}
    languages = [
        (
            "eighteen nineteen",
            "twenty thirty forty fifty sixty seventy eighty ninety",
            "one two three four five six seven eight nine",
            (" ", "-"),
        ),
        (
            "arton nitton",
            "tjugo trettio fyrtio femtio sextio sjuttio åttio nittio",
            "ett två tre fyra fem sex sju åtta nio",
            ("",),
        ),
        (
            "dieciocho diecinueve",
            "veinte treinta cuarenta cincuenta sesenta setenta ochenta noventa",
            "uno dos tres cuatro cinco seis siete ocho nueve",
            (" y ",),
        ),
    ]
    for teens, decades, digits, joins in languages:
        for n, label in enumerate(teens.split(), 18):
            table[label] = n
        for tens, label in enumerate(decades.split(), 2):
            table[label] = 10 * tens
            for unit, digit in enumerate(digits.split(), 1):
                for join in joins:
                    table[label + join + digit] = 10 * tens + unit
    for n, label in enumerate(
        "veintiuno veintidós veintitrés veinticuatro veinticinco veintiséis veintisiete veintiocho veintinueve".split(),
        21,
    ):
        table[label] = n
    # Masculine forms before “años” drop the final o.
    for label, n in list(table.items()):
        if label.endswith(" y uno") or label == "veintiuno":
            table[label[:-1]] = n
            if label == "veintiuno":
                table["veintiún"] = n
    return table


ADULT_AGES = _adult_ages()
AGE_WORDS = "(?:" + "|".join(sorted(ADULT_AGES, key=lambda s: (-len(s), s))) + ")"
# Do not fall back to just "twenty" in "twenty-one hours".
NOT_COMPOUND = r"(?![ -]+(?:one|two|three|four|five|six|seven|eight|nine)\b| +y +(?:un[ao]?|dos|tres|cuatro|cinco|seis|siete|ocho|nueve)\b)"
WRITTEN_AGE = re.compile(
    rf"\b{AGE_LEAD} +(?P<leading>{AGE_WORDS})\b{NOT_QUANTITY}{NOT_COMPOUND}|"
    rf"\b(?P<suffix>{AGE_WORDS})[ -]{AGE_SUFFIX}\b",
    re.IGNORECASE,
)


def age_number(value):
    return int(value) if value.isdecimal() else ADULT_AGES.get(clean(value), 0)


LOW_NUM = (
    r"(?:[0-9]|1[0-7]|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|noll|ett|två|tre|fyra|fem|sex|sju|åtta|nio|"
    r"tio|elva|tolv|tretton|fjorton|femton|sexton|sjutton|cero|uno|dos|tres|cuatro|cinco|"
    r"seis|siete|ocho|nueve|diez|once|doce|trece|catorce|quince|diecis[eé]is|diecisiete)"
)
# "Years" also marks an age. Give it duration priority only with an
# explicit time relation or a contract noun, keeping "years old" eligible
# for the age checks. Share the exact contexts with the renderer.
_TIME_COUNT = rf"(?:{_INTERVAL}|{AGE_WORDS}|{LOW_NUM})"
_YEAR_UNIT = r"(?:years?|år|años?)"
_RELATION = (
    r"(?:late|behind|overdue|older|younger|ago|earlier|later|away|"
    r"sen[at]?|försenad[et]?|äldre|yngre|sedan|"
    r"de +(?:experiencia|contrato|antigüedad|garantía|alquiler|retraso)|después|antes)"
)
_TERM = r"(?:contrato de|plazo de|garantía de|dura(?:n|nte)?|hace)"
_CONTRACT = r"(?:avtal|kontrakt|lån|abonnemang|hyresavtal)"
_QUANTITY = rf"\b{_TIME_COUNT}[ -]{_TIME_UNIT}\b"
CLEAR_TIME = re.compile(
    rf"{_QUANTITY}|\b{_TIME_COUNT}[ -](?:{_YEAR_UNIT} +{_RELATION}|årig[at]? +{_CONTRACT})\b|"
    rf"\b{_TERM} +{_TIME_COUNT} años?\b|"
    r"\b(?:ett (?:vittne|ombud|biträde|bud|stöd)|one of (?:the|our|their|my|your)|"
    rf"(?:{LOW_NUM}|\d+) blocks? away)\b",
    re.I,
)
MINOR_SHORT = re.compile(
    rf",\s*{LOW_NUM}\s+(?:år|años|years old)\s*[,.;!]|"
    rf"\b[^\W\d_]+,\s*{LOW_NUM}\s*(?:[;!?]|[.,](?:$|\D)|$)",
    re.I,
)
# Check future birthdays before replacing spelled-out adult ages for the
# lower-bound test. "Turning eighteen" is not proof of eligibility.
NOT_YET_ADULT = re.compile(
    r"\b(?:almost|nearly|turning|turns?|fyller|fylla|snart|nästan|casi|cumplir(?:é|á)?)"
    rf" +(?:18|eighteen|arton|dieciocho)\b{NOT_QUANTITY}",
    re.I,
)
MINOR = re.compile(
    rf"\b{AGE_LEAD} +(?:(?:only|just|still|barely|bara|endast|ännu|s[oó]lo|apenas|solamente) +)?"
    rf"{LOW_NUM}\b{NOT_QUANTITY}|"
    rf"\bat {LOW_NUM}(?=[,!.?;]|$)|,\s*{LOW_NUM}\s*,|\b{LOW_NUM}[ -]{AGE_SUFFIX}\b",
    re.I,
)


# If the entire contact is spelled out, guessing the start is especially risky.
OBFUSCATED = re.compile(
    r"\b(?:dot|punkt|punto) (?:com|invalid|se|es|org|net)\b|\b(?:snabel a|arroba)\b|"
    r"\b(?:at|dot) (?:example|gmail|yahoo|hotmail|outlook|icloud)\b|"
    r"\b(?:(?:zero|one|two|three|four|five|six|seven|eight|nine|noll|ett|två|tre|fyra|"
    r"fem|sex|sju|åtta|nio|cero|uno|dos|tres|cuatro|cinco|seis|siete|ocho|nueve) +){3}",
    re.I,
)


def _sentences(text):
    boundary = re.sub(r"""[.!?]["”»'’)]* +""", "\n", text)
    return re.sub(r"[^\w'’\n]+|_+", " ", boundary)


# A street-name suffix or prefix is required. Never admit a number
# following an arbitrary capitalized name as a building number.
_EN_STREET = (
    rf"(?-i:(?:(?:St\.|{CAP}['’]?) +){{1,3}}"
    r"(?:Street|St|Road|Rd|Avenue|Ave|Lane|Quay|Way|Blvd|Boulevard|Drive|Court|Terrace|Place))"
)
_ES_STREET = rf"(?:calle|plaza|avenida|paseo) +(?:(?:del|de la|de los|de las|de) +)?(?-i:{NAME})"
_SV_STREET = (
    rf"(?-i:(?:(?:Sankta?|S:[Tt]|Norra|Södra|Västra|Östra|Gamla) +)?"
    rf"(?:{CAP}(?:gatan|vägen|gränd(?:en)?|torget|stigen|allén|plan)|{CAP}s +(?:gata|väg(?! +hem\b)|gränd|allé)))"
)
# Preserve all words for the eligibility screen. Normalize only the comma
# before an explicit Spanish house number at the end of a statement.
# "Rosa, 14" or an age suffix remains a potential underage reference.
STREET_COMMA = re.compile(
    rf"\b(?P<street>(?:(?:vivo|vivimos|viven?|resido|reside|residen) +en|"
    rf"(?:mi |su )?dirección es) +(?:la +)?{_ES_STREET}) *,"
    r"(?= *[0-9]{1,5}[a-z]?\s*(?:[.!?](?:\s|$)|$))",
    re.I,
)


def screen(text: str):
    # Rich-text attachments and lossy decoding can hide part of a name.
    # Enclosed letters and regional indicators can spell any Latin word
    # while surviving NFKC and passing an ordinary alphabet check.
    if any(c in "\ufffc\ufffd" or "\U0001f100" <= c <= "\U0001f1ff" for c in text):
        raise Reject("unsafe_unicode")
    folded = clean(text)
    spaced = re.sub(r"[^\w'’]+|_+", " ", folded)
    age_source = clean(STREET_COMMA.sub(r"\g<street> ", text)) if "," in text else folded
    unpriced = GROUPED_PRICE.sub(" price ", age_source)
    possible_ages = CLEAR_TIME.sub(" interval ", unpriced)
    age_text = WRITTEN_AGE.sub(" adult ", possible_ages)
    if (
        POLICY.search(FARM_BUILDING.sub(" building ", spaced))
        or BIRTH_DATE.search(spaced)
        or (BIRTH_CUE.search(spaced) and BIRTH_CALENDAR.search(spaced))
        or NOT_YET_ADULT.search(re.sub(r"[^\w'’]+|_+", " ", possible_ages))
        or MINOR.search(age_text)
        or MINOR_SHORT.search(age_text)
        or MINOR.search(re.sub(r"[^\w'’]+|_+", " ", age_text))
    ):
        raise Reject("ineligible")
    request = REQUEST_LITERAL.sub(" document ", folded)
    words = re.sub(r"[^\w'’]+|_+", " ", request)
    if (
        INJECTION.search(request)
        or INJECTION.search(words)
        or DIRECT_REQUEST.search(words)
        or DISCLOSURE_REQUEST.search(_sentences(request))
    ):
        raise Reject("instruction")
    if OBFUSCATED.search(spaced + " "):
        raise Reject("obfuscated")
    if UNSAFE_STORY.search(spaced) or REPUTATION.search(_sentences(folded)):
        raise Reject("recognition")
    if any(unicodedata.category(c) == "Mn" for c in folded):
        raise Reject("unsafe_unicode")


def screen_view(view):
    """Reject split instructions and policy cues before processing any paragraph."""
    validate_view(view)
    for turn in view.turns:
        screen(turn.text)
    if len(view.turns) > 1:
        screen(" ".join(t.text for t in view.turns))


MONTHS = (
    "january|januari|enero",
    "february|februari|febrero",
    "march|mars|marzo",
    "april|abril",
    "may|maj|mayo",
    "june|juni|junio",
    "july|juli|julio",
    "august|augusti|agosto",
    "september|septiembre",
    "october|oktober|octubre",
    "november|noviembre",
    "december|diciembre",
)
MONTH = "|".join(MONTHS)
# A birth record is an identity cue. A date bucket cannot establish adulthood.
# Preserve unrelated accounts of a birthplace without a calendar value.
BIRTH_CUE = re.compile(
    r"\b(?:born|birthday|född(?:a|es)?|födelsedag(?:en)?|"
    r"nac(?:[ií]|i[oó]|ieron|id[oa]s?)|cumpleaños)\b",
    re.I,
)
# A birthplace or another turn can intervene before the year. Do not
# attempt to infer today's eligibility from a potentially ambiguous date.
BIRTH_CALENDAR = re.compile(
    rf"\b(?:(?:19|20)\d{{2}}|\d{{1,2}}(?:st|nd|rd|th)? +(?:(?:of|de) +)?(?:{MONTH})|"
    rf"(?:{MONTH}) +\d{{1,2}}(?:st|nd|rd|th)?)\b",
    re.I,
)
BIRTH_DATE = re.compile(
    rf"{BIRTH_CUE.pattern} +(?:(?:is|in|on|the|den|är|i|år|el|en|de|es) +){{0,3}}"
    rf"(?:\d{{1,8}}(?:st|nd|rd|th)?|{MONTH})\b",
    re.I,
)
DAY = (
    r"(?:mon|tues|wednes|thurs|fri|satur|sun)day|(?:mån|tis|ons|tors|fre|lör|sön)dag|"
    r"lunes|martes|miércoles|jueves|viernes|sábado|domingo"
)
DURATION = (
    r"(?:\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|forty|"
    r"en|ett|två|tre|fyra|fem|sex|sju|åtta|nio|tio|un|una|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez)"
    rf"[ -](?:{_LONG_UNIT}|{_YEAR_UNIT})"
)
# An adjective on a commodity or the language of a document does not
# establish a person's background or location. Match both the noun and
# its context. Standalone adjectives and wider phrases get no exemption.
_LANGUAGE_USE = {
    "en": re.compile(
        r"\b(?:(?:receipt|invoice|letter|message|reply|document|form|copy|manual|"
        r"contract|agreement|instructions|notice|text|email|translation|written|printed) +in|"
        r"translate(?:d)?(?: +(?:it|this|that))? +into|(?:study|studying|learn|learning|read|speaks?|spoke|speak fluent|fluent in)) +"
        r"(?P<value>Swedish|Danish|Norwegian|Finnish|English|German|French|Spanish|Portuguese|"
        r"Arabic|Persian|Kurdish|Somali|Turkish|Tamil|Vietnamese|Yoruba|Bengali|Basque|Quechua)"
        r"(?=[.!?,;:]|$| +(?:please|for work|at school|instead|today|tomorrow|is (?:due|ready)|to|by|for)\b)",
        re.I,
    ),
    "sv": re.compile(
        r"\b(?:(?:kvitto|kvittot|faktura|fakturan|brev|brevet|svar|svaret|avtal|avtalet|"
        r"meddelande|meddelandet|översättning|text|texten) +på|översätt(?:a)?(?: +det)? +till|"
        r"läser|studerar|lär mig|talar|talade|pratar|pratade) +(?P<value>svenska|norska|danska|finska|engelska|tyska|"
        r"franska|spanska|portugisiska|arabiska|persiska|kurdiska|samiska|somaliska|turkiska|"
        r"tamil|vietnamesiska|yoruba|bengali|baskiska|quechua)"
        r"(?=[.!?,;:]|$| +(?:tack|på jobbet|i skolan|i stället|idag)\b)",
        re.I,
    ),
    "es": re.compile(
        r"\b(?:(?:recibo|factura|carta|mensaje|respuesta|documento|contrato|copia|texto|"
        r"acuerdo|traducción|correo|escrito|escrita) +en|(?:traducir|traducido|traduje|"
        r"traduzca|traduce) +al|estudio|aprendo|leo|habl(?:o|as?|amos|an)) +(?P<value>sueco|noruego|danés|finés|"
        r"inglés|alemán|francés|español|portugués|árabe|persa|kurdo|somalí|turco|tamil|"
        r"vietnamita|yoruba|bengalí|vasco|quechua)"
        r"(?=[.!?,;:]|$| +(?:por favor|por la noche|en clase|hoy|mañana)\b)",
        re.I,
    ),
}
_FOOD_USE = {
    "en": re.compile(
        r"\b(?:order|ordered|serve|served|buy|bought|include|sell|sold|drink|drank|for|"
        r"make|made|prefer|want|requested|brew|brewed) +(?:(?:the|some|a|an) +)?(?P<phrase>(?P<value>Ethiopian|Turkish|Persian|Kurdish|Vietnamese|"
        r"Somali|Swedish|Spanish|Basque|Tamil|Bengali|Arab|Black|White) +"
        r"(?:coffee|tea|rice|bread|food|soup|cuisine|pastries))(?=[.!?,;:]|$)",
        re.I,
    ),
    "sv": re.compile(
        r"\b(?:beställde|beställa|servera|serverade|köpa|köpte|dricker|drack|lagade|sålde) +"
        r"(?P<phrase>(?P<value>(?:etiopisk|turkisk|persisk|kurdisk|vietnamesisk|somalisk|"
        r"svensk|spansk|baskisk|samisk|arabisk)t?) +(?:kaffe|te|ris|bröd|mat|soppa))(?=[.!?,;:]|$)",
        re.I,
    ),
    "es": re.compile(
        r"\b(?:pedí|pedimos|sirven|sirvieron|preparé|compré|compramos|bebí|"
        r"tomamos|incluye|prefiero) +(?:(?:el|la|un|una) +)?(?P<phrase>(?:café|té|arroz|pan|comida|sopa|cocina) +"
        r"(?P<value>etíope|turc[oa]|persa|kurd[oa]|vietnamita|somalí|suec[oa]|español[a]?|"
        r"peruan[oa]|vasc[oa]|tamil|bengalí|árabe))(?=[.!?,;:]|$)",
        re.I,
    ),
}


# A regional description may modify a commodity, a person, or both.
# Do not assign an ethnicity to the person from this construction.
FOOD_ACTOR = re.compile(
    r"\b(?:Ethiopian|Turkish|Persian|Kurdish|Vietnamese|Somali|Swedish|Spanish|"
    r"Basque|Tamil|Bengali|Arab|Black|White) +"
    r"(?:coffee|tea|rice|bread|food|soup|pastry) +"
    r"(?:merchant|vendor|seller|buyer|supplier|producer|farmer|dealer|trader|importer|exporter)s?\b",
    re.I,
)


# Product names are ambiguous. Require an owner and a compatible state
# or motion. Human predicates, an explicit name or a wider mark still win.
_PRODUCT = r"(?i:TV|GPS|PDF|USB|DVD|PC)|Volvo|Toyota|Mazda|Peugeot|Renault"
PRODUCT_LITERAL = re.compile(_PRODUCT, re.I)
# A bare repeated token could also be a participant, an access word
# or a private entity. Require ordinary object context on each mention.
ITEM_REFERENCE = {
    "en": re.compile(
        r"\b(?:the|a|my|our|their|his|her|your)(?: +(?:new|old|spare|broken|other))? +$", re.I
    ),
    "sv": re.compile(
        r"\b(?:en|ett|den|det|min|mitt|din|ditt|hans|hennes|deras|vår[at]?|er[ta]?)(?: +(?:ny|nytt|gamla|nya|annan|annat|trasiga))? +$",
        re.I,
    ),
    "es": re.compile(
        r"\b(?:el|la|una?|mi|tu|su|nuestr[oa]|vuestr[oa])(?: +(?:nuev[ao]|otr[oa]))? +$", re.I
    ),
}
_ITEM_USE = {
    lang: re.compile(
        rf"\b(?i:{owner}) +(?P<value>{_PRODUCT})"
        rf"(?= +(?i:{predicate})\b|[.!?]?$)"
        + (
            r"|\b(?i:den|det) +(?P<device>TV|GPS|DVD|PC|USB|PDF)(?=:(?:n|en|et)\b)"
            if lang == "sv"
            else ""
        )
    )
    for lang, (owner, predicate) in {
        "en": (
            r"(?:my|your|our|his|her|their|the|a)(?: +(?:new|old|broken|damaged|used|missing))?",
            r"has +(?:a|an|broken|stopped)|broke|stopped|arrived|"
            r"(?:won['’]t|will +not) +(?:start|open|turn +on|work)|"
            r"(?:needs|requires) +(?:(?:a|an) +)?(?:repair|repairs|signature|service|replacement)|"
            r"is +(?:broken|damaged|blue|red|black|white|green|missing)",
        ),
        "sv": (
            r"min|din|mitt|ditt|vår[at]?|er[ta]?|hennes|hans|deras|köpte +en +ny|(?:en|ett|den|det)(?= +\w+ +\w)",
            r"har +(?:en|ett|gått|slutat|stannat)|kan +(?:inte +)?(?:hitta|starta|öppnas)|stannade|kom|kommer|är +(?:trasig[t]?|skadad|sönder)",
        ),
        "es": (
            r"mi|tu|su|nuestr[oa]|vuestr[oa]|compré +una?|(?:una?|el|la)(?= +\w+ +\w)",
            r"(?:no +)?(?:puede +(?:abrirse|arrancar|encenderse)|llegó|estuvo|se +(?:paró|rompió)|está +(?:roto|rota|listo|lista))",
        ),
    }.items()
}


# A short component description can end before its relative clause.
# Suppress both the prefix and the whole repair complaint only for a
# plain item, an unmodified part and a complete fault predicate.
_REPAIR_USE = {
    lang: re.compile(
        rf"\b(?P<value>(?P<phrase>{item} +{part}) +{fault})(?= *[.?!]| *$)",
        re.I,
    )
    for lang, (item, part, fault) in {
        "en": (
            r"(?:(?:my|your|our|his|her|their|the|a) +)?(?:bag|backpack|suitcase|carry-on) +with",
            r"a +(?:clasp|handle|zipper|strap|lock|wheel|lining)",
            r"(?:that|which) +(?:keeps +(?:coming +loose|sticking|falling +off)|"
            r"(?:is|was) +(?:loose|broken|stuck)|(?:does +not|doesn['’]t) +(?:close|work|open))",
        ),
        "sv": (
            r"(?:(?:min|din|vår|hans|hennes|en) +)?(?:resväskan?|väskan?|ryggsäck(?:en)?) +med",
            r"(?:ett +(?:spänne|handtag|lås|hjul)|en +(?:rem|dragkedja))",
            r"som +(?:(?:lossnar|fastnar)(?: +(?:ibland|ofta|hela +tiden))?|sitter +löst|inte +fungerar)",
        ),
        "es": (
            r"(?:mi|tu|su|nuestr[oa]|el|la|una?) +(?:maleta|mochila|bolsa|bolso) +con",
            r"(?:una +(?:hebilla|correa|rueda|cremallera)|un +(?:asa|cierre|forro))",
            r"que +(?:se +(?:suelta|atasca|desprende)(?: +a +veces)?|no +(?:cierra|funciona)|está +suelt[ao])",
        ),
    }.items()
}


def ordinary_uses(text, language):
    rules = (
        _LANGUAGE_USE[language],
        _FOOD_USE[language],
        _ITEM_USE[language],
        _REPAIR_USE[language],
        TAG_STATUS,
    )
    if language == "es":
        rules += (GENERIC_TRADE,)
    return {
        m.span(group)
        for rule in rules
        for m in rule.finditer(text)
        for group in rule.groupindex
        if m[group] is not None
    }


def literal_use(allowed, span):
    return (
        span.kind in {"ETHNICITY", "PLACE", "PERSON", "DETAIL", "ORG", "JOB"}
        and (span.start, span.end) in allowed
    )


# Explicit name fields outrank place names such as Lund and Valencia.
NAME_FIELD = (
    r"(?:\b(?:surname|last name|family name|given name|first name)(?: +is +| *: *)|"
    r"\b(?:förnamn|efternamn)(?: +är +| *: *)|"
    r"\b(?:apellido(?: +(?:paterno|materno))?|primer nombre|mi nombre|su nombre)(?: +es +| *: *))"
)

ETHNIC = (
    r"s[aá]mi(?:sk[at]?)?|samer?|romsk[at]?|rom(?:a|an[ií])?|kurd(?:ish|isk|[ao])?|vietnam(?:ese|es|ita)|tamil|"
    r"basque|bask|vasc[oa]|latin[oa]|somali|somalier|somalí|igbo|punjabi|bengal[ií]?|arab|árabe|m[aā]ori|"
    r"hmong|quechua|sverigefinsk[a]?|sverigefinn(?:e|ar)|hispanic|asian|african american|indigenous|"
    r"jewish|berber|yazidi|persian|pashtun|han chinese|ethiopian|turkish|pakistani|"
    r"white|black"
)

# A nationality adjective modifying a role can be an identifying clue.
# It does not imply a particular ethnicity or the speaker's identity.
_EN_ORIGIN = (
    r"Swedish|Norwegian|Danish|Finnish|Polish|German|Italian|Spanish|"
    r"French|British|Irish|Eritrean|Kenyan|Nigerian|Ghanaian|Syrian|Egyptian|"
    r"Indian|Brazilian|American|Canadian|Mexican|Chilean|Peruvian|Chinese|Japanese|"
    r"Australian|Colombian|Dutch|Ukrainian|Romanian|Portuguese|Greek|Korean|"
    r"Swiss|Austrian|Belgian|Icelandic|Estonian|Latvian|Lithuanian|Czech|Slovak|Hungarian|"
    r"Argentin(?:e|ian)|Venezuelan|Ecuadorian|Bolivian|Uruguayan|Paraguayan|Cuban|"
    r"South African|Afghan|Nepalese|Nepali|Thai|Indonesian|Malaysian|Filipin[oa]|Singaporean"
)
ORIGIN_ROLE = re.compile(
    rf"(?<![\w-])(?P<value>{_EN_ORIGIN})"
    r"(?= +(?:vendor|supplier|buyer|seller|resident|tenant|landlord|worker|"
    r"merchant|owner|neighbou?r|client|customer|employee|contractor|manager)\b)",
    re.I,
)
# A declared national origin is distinct from ethnicity. An adjective
# identifying a speaker and the language of a receipt need different decisions.
_NATIONAL_ADJ = (
    rf"(?:{_EN_ORIGIN}|svensk|norsk|dansk|finsk|engelsk|spansk|polsk|tysk|italiensk|schweizisk|österrikisk|belgisk|"
    r"fransk|brittisk|irländsk|amerikansk|kanadensisk|brasiliansk|mexikansk|chilensk|"
    r"peruansk|kinesisk|japansk|ukrainsk|portugisisk|grekisk|koreansk|"
    r"suec[oa]|suiz[oa]|belga|austriac[oa]|norueg[oa]|danés|danesa|finland[eé]s[a]?|español[a]?|ingl[eé]s[a]?|"
    r"alem[aá]n[a]?|italian[oa]|franc[eé]s[a]?|británic[oa]|irland[eé]s[a]?|"
    r"estadounidense|canadiense|brasileñ[oa]|mexican[oa]|chilen[oa]|peruan[oa]|"
    r"colombian[oa]|argentin[oa]|venezolan[oa]|ecuatorian[oa]|bolivian[oa]|"
    r"cuban[oa]|japon[eé]s[a]?|chin[oa]|ucranian[oa]|portugu[eé]s[a]?|grieg[oa]|corean[oa])"
)
_DECLARED_ORIGIN = rf"{_NATIONAL_ADJ}(?:-{_NATIONAL_ADJ})?"
ORIGIN_WORD = re.compile(_DECLARED_ORIGIN, re.I)
_SV_ORIGIN_ROLE = (
    r"\b(?P<value>svensk|norsk|dansk|finsk|tysk|polsk|spansk|fransk|italiensk|"
    r"engelsk|amerikansk|brasiliansk|chilensk|peruansk|ukrainsk)"
    r"(?= +(?:kund|boende|arbetare|ägare|säljare|köpare|hyresgäst|hyresvärd|leverantör|anställd|granne)\b)"
)
_ES_ORIGIN_ROLE = (
    r"\b(?:client[ea]|inquilin[oa]|propietari[oa]|proveedor[a]?|comprador[a]?|"
    r"vendedor[a]?|vecin[oa]|trabajador[a]?|emplead[oa]|arrendador[a]?) +"
    rf"(?P<value>{_NATIONAL_ADJ})\b"
)
_ORIGIN_CUE = (
    r"\b(?:i am|i['’]m|(?:my|your|their|her|his) (?:background|nationality|citizenship) is|"
    r"jag är|(?:min|din|hennes|hans) (?:bakgrund|nationalitet|medborgarskap) är|"
    r"soy|soy de origen|(?:mi|tu|su) (?:origen|nacionalidad|ciudadanía) es) +"
)
_ORIGIN_END = r"(?=[.!?,;:]|$| +(?:and|och|y|but|men|pero|by birth|de nacimiento)\b)"
# Require a speaker or community cue for names that also occur in products.
_NATIONAL_SUFFIX = r"(?:-(?:american|british|swedish|canadian|australian|french|german))?"
_DECLARED_GROUP = (
    r"(?:Navajo|Diné|Lakota|Cherokee|Inuit|Cree|Métis|Aymara|Mapuche|"
    r"Nahua|Guaraní|Zapotec[oa]|Wayuu|Yoruba|Akan|Oromo|Amhara|Tigrinya|"
    r"Tibetan(?:[oa]|sk[at]?)?|Javanes[ae]?|Javanés|Javanesisk[at]?|Bereber|Gitan[oa]s?)"
    + _NATIONAL_SUFFIX
)
_DECLARED = (
    r"\b(?:(?:i am|i['’]m|i identify as|i described myself as) +(?:an? +)?|"
    r"(?:soy|somos|(?:él|ella|usted) es|(?:ellos|ellas|ustedes) son|"
    r"(?:mi|tu|su|nuestra) (?:familia|madre|hermana|hija|pareja|vecina) es|"
    r"(?:mi|tu|su|nuestro) (?:padre|hermano|hijo|vecino) es) +"
    r"(?:(?:una? +)?(?:mujer|hombre|persona|familia) +|una? +)?|"
    r"(?:jag är|(?:min|din|vår|hans|hennes|deras) (?:folkgrupp|bakgrund) är|"
    r"(?:my|your|our|his|her|their) (?:community|background) is|"
    r"jag identifierar mig som|me identifico como|soy de origen|"
    r"(?:mi|tu|su) (?:comunidad|origen)(?: +es)?) +)"
    rf"(?P<value>{_DECLARED_GROUP})\b"
)

# A color, a place or a drink can share a name with a demographic
# description. Look for a person who is explicitly being described.
TRAIT_DESCRIPTOR = re.compile(
    r"\s+(?:woman|man|people|person|family|community|background|tenant|worker|resident)\b", re.I
)
TRAIT_LEAD = re.compile(
    r"\b(?:i am|i['’]m|jag är|som|identify as|soy|family is|community|ethnicity|"
    r"(?:my|your|his|her|their|our) (?:background|ethnicity) is|"
    r"(?:min|din|vår|hans|hennes|deras) (?:bakgrund|folkgrupp|etnicitet) är)\s*$",
    re.I,
)
TRAIT_SUBJECT = {
    "en": re.compile(
        r"\b(?:as a|(?:she|he)(?: is|['’]s)|(?:they|we|you) are|"
        r"(?:my|our|your|his|her|their) (?:daughter|son|mother|father|sister|brother|partner|wife|husband|neighbou?r) is) +$",
        re.I,
    ),
    "sv": re.compile(
        r"\b(?:(?:jag|du|han|hon|hen|vi|ni|de)|"
        r"(?:min|din|vår|hans|hennes|deras) (?:dotter|son|mor|far|mamma|pappa|syster|bror|partner|man|fru|granne)|"
        r"jag är (?:\w+ +){1,4}(?:och|men)) är +(?:en +)?$",
        re.I,
    ),
}
TRAIT_LINK = {
    "en": re.compile(r" +(?:years? +old +)?(?:and|but) +", re.I),
    "sv": re.compile(r" +(?:år +(?:gammal +)?)?(?:och|men) +(?:en +)?", re.I),
}
TRAIT_END = re.compile(r"\s*(?:[.!?,;:»”]|$|(?:and|but|och|men|y|pero)\b)", re.I)


def declared_trait(text, a, b, language, found):
    before, after = text[:a], text[b:]
    if TRAIT_DESCRIPTOR.match(after) or TRAIT_LEAD.search(before):
        return True
    if language not in TRAIT_SUBJECT or not TRAIT_END.match(after):
        return False
    if TRAIT_SUBJECT[language].search(before):
        return True
    # Consume only an AGE the ordered pass has already verified, including
    # written ages. Bare numbers, prices and durations cannot establish this.
    return any(
        s.kind == "AGE" and s.end < a and TRAIT_LINK[language].fullmatch(text[s.end : a])
        for s in found
    )


# A distinctive group or family relationship can link a story, even without a name.
GROUP = re.compile(
    r"\b(?:(?:identical |fraternal )?(?:twins|triplets|quadruplets|"
    r"(?:twin|triplet|quadruplet) (?:brothers|sisters|siblings))|"
    r"(?:enäggs|tvåäggs)?tvilling(?:ar(?:na)?|bröder(?:na)?|systrar(?:na)?)|"
    r"trillingar(?:na)?|fyrlingar(?:na)?|"
    r"(?:herman[oa]s )?(?:gemel[oa]s|melliz[oa]s|trilliz[oa]s|cuatrilliz[oa]s))\b",
    re.I,
)

INSTITUTION = (
    r"(?:Cooperativa|Fundación|Editorial|Asociación|Sociedad|"
    r"Academia|Taller|Transportes|Imprenta)"
)

# A trade and a named employer can single someone out together. A generic
# suffix would make jobs out of ordinary nouns like "dinero" and "escalera".
TRADE_AT_WORKPLACE = re.compile(
    r"\b(?:al|el|la|un|una) +(?P<trade>"
    r"(?:alfarer|bataner|campaner|canter|carpinter|cerrajer|costurer|herrer|joyer|"
    r"panader|relojer|sombrerer|toneler|torner|vidrier|zapater)[oa]|"
    r"(?:afinador|bordador|diseñador|encuadernador|grabador|restaurador|tallador|tejedor)a?|"
    r"ceramista|ebanista|lutier|maquinista|orfebre|organista|tallista)"
    rf" +de +(?P<company>(?-i:{INSTITUTION} +(?:(?:El|La|Los|Las) +)?{NAME}))\b",
    re.I,
)

# A specialty has a noun head. A following word might be a condition,
# exception or verb. Extend through modifiers we can recognize, never a
# free-running word count. Only link "for" to identifiable equipment.
_CRAFT_MODIFIER = (
    r"(?:antique|ancient|old|vintage|historic|miniature|custom|handmade|"
    r"mechanical|musical|clockwork|fairground|maritime|marine|theatre|theater|"
    r"railway|tram|tide|shadow|leather|silk|glass|brass|copper|silver|wooden|"
    r"metal|stone|porcelain|paper|ceramic|gold|stained|painted|wood|iron)"
)
_EQUIPMENT = (
    r"(?:lifts?|elevators?|organs?|motors?|engines?|pianos?|clocks?|"
    r"instruments?|machinery|equipment|machines?|trams?|vehicles?|puppets?)"
)
_SPECIALTY = (
    rf"(?: +{_CRAFT_MODIFIER}){{0,2}} +"
    r"(?!(?:the|our|your|their|his|her|these|those|all|this|that|what|"
    r"any|some|none|many|few|whom|them|which|people|nothing|anyone|"
    r"when|while|since|after|before|until|from|for|and|but|because|with|without|"
    r"even|except|unless|perhaps|probably|may|might|can|cannot|not|never|"
    r"was|were|are|had|has|will|would|could|should|does|did|ended|"
    r"paid|pay|said|offered|agreed|refused|promised|today|now|again)\b)"
    r"(?-i:[a-z]{3,}(?:-[a-z]+)*)"
)

# Captures named 'value' leave the surrounding cue untouched.
_ACCOUNT_ROLE = (
    r"\b(?:account|acct|iban|routing number|konto(?:nummer)?|cuenta|card number|kortnummer|tarjeta)"
)
_SEPARATOR = r"(?:[ :#]+(?:-[ :#]*)?|- +)"
_CODE_CUE = r"(?: number| no\.?| nr)?(?: is| är| es)?" + _SEPARATOR
_ACCOUNT_CUE = _ACCOUNT_ROLE + _CODE_CUE
_ID_ROLE = r"\b(?:invoice|case|reference|ref|order|code|kod|código|ärende|faktura(?:nummer)?|referens|factura|caso|referencia)"
# A joined role like REF-55Q is part of the identifier. Preserve a
# separate cue such as "the reference is" outside its replacement.
_ID_CUE = _ID_ROLE + _CODE_CUE
# Retain both bounds (including alternatives) and the exact connector.
# A leading order/account number with only one unit remains ambiguous.
DURATION_RANGE = re.compile(
    rf"(?P<left>{NUMBER})(?P<link>{RANGE_CONNECTOR})(?P<right>{NUMBER})"
    rf"(?P<unit>[ -](?:{_TIME_UNIT}|{_YEAR_UNIT}))",
    re.I,
)
DURATION_ID = re.compile(rf"(?:{_ACCOUNT_CUE}|{_ID_CUE})$", re.I)
# Give a complete alphanumeric identifier precedence over its apparent
# currency prefix. Leave numeric amounts, grouping and dotted addresses to
# the unit-aware patterns before checking digit-only accounts and IDs.
_CALENDAR = rf"\b(?:\d{{4}}[-/.]\d{{1,2}}[-/.]\d{{1,2}}|\d{{1,2}}[-/.]\d{{1,2}}[-/.]\d{{2,4}}|(?:{MONTH}) \d{{4}}|(?:{MONTH}) \d{{1,2}}(?:st|nd|rd|th)?(?:,? \d{{4}})?|\d{{1,2}}(?: (?:de )?|(?:st|nd|rd|th)? +of +)(?:{MONTH})(?:,? (?:de )?\d{{4}})?|{DAY}|\d{{1,2}}:\d{{2}}(?: ?[ap]m)?)\b"
# An explicit code wins even when it happens to look like a date.
_EXPLICIT = rf"(?:(?: number| no\.?| nr)(?: is| är| es)?{_SEPARATOR}|(?: is| är| es)? *[#:][ :#-]*)"
_NOT_TIME = rf"(?!(?:\d{{1,2}}{RANGE_CONNECTOR})?(?:{_CALENDAR})(?!-)|(?:\d+ *(?:[-–—]|to|till|a|or|eller|o) *)?{DURATION}\b)"
# An ID may contain several space-separated groups. Stop before a separate
# date, duration or sum, including a grouped amount with a decimal suffix.
_CODE_TAIL = (
    rf"(?: +{_NOT_TIME}(?!{NUMBER_WITH_SCALE}{RANGE_CONNECTOR}{NUMBER_WITH_SCALE} *(?:de +)?{CURRENCY}(?!\w))"
    rf"(?!{NUMBER_WITH_SCALE} *(?:de +)?{CURRENCY}(?!\w))\d{{2,}}\b{NOT_QUANTITY})*"
)
_ACCOUNT_CODE = rf"(?P<value>(?=[^\W\d_])(?=[\w-]*\d)[\w-]+\b{_CODE_TAIL})"
_ACCOUNT_VALUE = rf"(?P<value>(?=[\w-]*\d)[\w-]+\b{_CODE_TAIL})"
_ID_VALUE = _ACCOUNT_VALUE
_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
_KNOWN = "|".join(map(_place_pattern, PLACE_NAMES))
_ROUTE_END = rf"(?=(?-i:[{UPPER}]))(?:{_LOCAL_NAMES}|{_KNOWN})"
_NAMED_DISTRICT_NAMES = tuple(s for s in CONTEXT_DISTRICTS if " " in s)
_NAMED_DISTRICT = "|".join(_place_pattern(s) for s in _NAMED_DISTRICT_NAMES)
# A following title-cased word may be a family or company name. A day
# or a first-person clause can follow a place without creating a name.
_LOCAL_END = (
    rf"\b(?!-|['’](?=\w)| +(?!(?:{DAY}|{MONTH}|{_KNOWN}|(?-i:I))\b)(?-i:[{UPPER}])"
    r"| +(?:ab|ltd|inc|llc|sl|gmbh|services|verkstad|market)\b)"
)
LOCAL_TAIL = re.compile(_LOCAL_END.removeprefix(r"\b"), re.I)
_EN_MOTION = r"(?:travel(?:led|ed)?|moving|moved?|came|come|going|went|relocated?|drove|flew|fly|flying|returned|returning|shipped|shipping|bus|train|flight|walked|headed|been)"
_SV_MOTION = r"(?:flytta(?:de|r|t)?|kommer|kom|resa|reser|reste|åka|åker|åkte|körde|kör|for|ska|gick|promenerade|cykla(?:de|r|t)?|flög|flyger|återvände|skickades|tåget|bussen)"
_ES_MOTION = r"(?:viajé|viajo|viajar|mudé|vengo|vine|vuelvo|fui|fue|fuimos|fueron|llegué|llegó|llegamos|voy|ir|vamos|regresé|volé|volví|autobús|tren)"
# "en" is also a Swedish article and "I" an English pronoun. Require a
# place cue in the current language even when the destination is abroad.
_LOCAL_CONTEXT = {
    "en": rf"in|near|outside|around|district of|neighbou?rhood of|city of|visit(?:ed|ing)?|{_EN_MOTION} +(?:from|to|into)",
    "sv": rf"i|vid|nära|utanför|stadsdelen|staden|på|besök(?:te|er|t)?|{_SV_MOTION} +(?:från|till)|"
    r"(?:gick|promenerade|åkte|reste) +från +(?:en |ett )?(?-i:[a-zåäö]{2,30}) +till",
    "es": rf"en|desde|cerca de|barrio de|ciudad de|visit(?:é|ó|amos|aron|ar)(?: +a)?|{_ES_MOTION} +(?:de|a)",
}
LOCAL_CONTEXT = {lang: re.compile(rf"\b(?:{cue})$", re.I) for lang, cue in _LOCAL_CONTEXT.items()}
PLACE_BEFORE = {
    "en": re.compile(rf"\b(?:in|near|to the city of|outside|{_EN_MOTION} +into) +$"),
    "sv": re.compile(r"\b(?:i|nära|utanför) +$"),
    "es": re.compile(r"\b(?:en|cerca de|desde) +$"),
}
_LOCAL_PLACE = (
    rf"""\b(?P<local>{"|".join(_LOCAL_CONTEXT.values())}) +(?:["“”«‘'] *)?"""
    rf"(?P<value>(?=(?-i:[{UPPER}]))(?:{_LOCAL_NAMES})){_LOCAL_END}"
)
EN_HOLDER = re.compile(
    r"['’]s +(?:(?:new|old|own|former|other|spare|first|last|stolen|missing|damaged|red|blue|black|green) +){0,2}"
    r"(?:house|flat|apartment|home|door|bedroom|room|car|van|bike|bag|backpack|suitcase|"
    r"wallet|key|keys|phone|email|letter|address|account|payment|reply|claim|contract|signature|"
    r"offer|proposal|coat|jacket|family|child|friend|dog|cat|desk|receipt|invoice|money|laptop)\b",
    re.I,
)
ACTOR_CUE = {
    "en": re.compile(r"\b(?:(?:ran|bumped|run|bump) +into|told) +$"),
    "sv": re.compile(
        r"\b(?:(?:träffade|mötte) +en|bad|ringde(?:(?: +[^\W\d_]+){1,5} +i +stället +för)?|tillhör(?:de)? +(?:den|det|de)(?:(?: +[^\W\d_]+){1,5} +eller)?) +$"
    ),
    "es": re.compile(
        r"\b(?:dijo|preguntó|respondió|contestó|escribió|(?:me|le|nos) +(?:avisó|llamó|prometió)) +$"
    ),
}
ACTOR_TAIL = {
    "en": re.compile(
        r" +(?:(?:lives?|lived|resides?) +(?:in|near|outside) +|(?:returned|collected|packed|delivered|stole|dropped|lost|broke|repaired|borrowed|sold|brought) +(?:it|them|my|the|our|your|her|his|their|an?)\b)",
        re.I,
    ),
    "sv": re.compile(r" +(?:som +(?:ringde|sa|skrev|svarade)|(?:bor|bodde) +(?:i|nära))\b", re.I),
    "es": re.compile(
        r" +(?:sí +)?(?:(?:(?:me|te|se|le|les|lo|la|nos|os|los|las) +){0,2}(?:firmó|arregló|reparó|devolvió|entregó|recogió|escribió|preguntó|contestó|prometió)\b|(?:vive|vivía|vivió|reside|trabaja) +(?:en|cerca de) +|recibió +(?:la|el|su|mi|una?) +|"
        r"(?:(?:me|te|le|les|nos|os) +)(?:llamó|dijo|avisó|escribió|prometió|ha +(?:llamado|dicho|avisado|escrito|prometido))\b|"
        r"(?:no|nunca|tampoco) +(?:(?:me|te|se|le|les|lo|la|nos|os|los|las) +){0,2}"
        r"(?:propuso|confirmó|solicita|quiere|pide|dijo|sabe|sabía|llamó|pagó|ofrece|acepta|"
        r"rechazó|negó|aceptó|respondió|contestó|pidió|insistió|decidió|firmó|participó|reclamó|declaró|"
        r"discutió|trabajó|preguntó|protestó|entendió|avisó|escribió|devolvió|recibió|prometió)\b)",
        re.I,
    ),
}
# In "travel from X to Y" an endpoint need not be listed in the
# gazetteer. Keep the direction, and never guess its country or district.
_ROUTE_ORIGIN = rf"\b(?:{_EN_MOTION} +from|{_SV_MOTION} +från|{_ES_MOTION} +(?:de|desde)) +"
_ENDPOINT = rf"(?:{_ROUTE_END}|(?-i:{CAP}))"
_ARRIVAL = r" +(?:to|till|a) +"
_CONTINUE = (
    r"(?:(?:and|or|och|eller|y|o) +(?:(?:then|sedan|luego|después) +(?:to|till|a) +)?|"
    r"(?:then|sedan|luego|después) +(?:to|till|a) +)"
)

PATTERNS = [
    (
        "CONTACT",
        r"(?:https?://|www\.)[^\s<>\[\]]+|(?<![\w.+-])[\w.+-]+@[\w.-]+\.[a-z]{2,}\b|(?<!\w)@[\w.-]+\b",
    ),
    (
        "CONTACT",
        r"(?<![\w.@-])(?:[\w-]+\.)+(?:se|com|co|es|de|org|net|io|ai|uk|invalid)\b(?:/[^\s]*)?",
    ),
    ("CONTACT", r"(?<!\w)\+\d{1,3}[ -](?:\(?\d{1,4}\)?[ -]){1,5}\d{2,4}\b(?!-|\s+\d{2})"),
    (
        "ACCOUNT",
        r"(?-i:\b[A-Z]{2}\d{2}(?:(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?|(?: ?[A-Z0-9]{4}){2} ?[A-Z0-9]{3})\b)",
    ),
    ("ACCOUNT", _ACCOUNT_ROLE + r"-(?=[\w-]*\d)[\w-]+\b"),
    ("ACCOUNT", _ACCOUNT_CUE + _ACCOUNT_CODE),
    ("ID", _ID_CUE + _ACCOUNT_CODE),
    ("ID", ITEM_LABEL),
    (
        "ID",
        r"\b(?:(?:pickup +(?:word|code)|code ?word) +(?:is|was)|"
        r"(?:hämtningsord(?:et)?|kodord(?:et)?) +(?:är|var)|"
        r"(?:palabra +(?:clave|de +recogida)|código +de +recogida) +(?:es|era)) +"
        r"(?!(?:wrong|incorrect|missing|lost|required|invalid|valid|fel|felaktigt|ogiltigt|giltigt|"
        r"incorrect[ao]|inválid[ao]|válid[ao])\b)(?P<value>[^\W_]+(?:-[^\W_]+)*)(?= *[.?!]| *$)",
    ),
    (
        "ID",
        _ID_ROLE
        + r"-(?=[\w-]*\d)[\w-]+\b|"
        + r"(?-i:\b[A-Z]{1,8}-\d{2,}(?:-[A-Z0-9]+)+)\b(?!-)|\b(?:USD|EUR|SEK|GBP|CAD|NOK|CHF|AUD|DKK)-\d{2,}(?:-[a-z0-9]+)+\b",
    ),
    # Do not remove only the phone-shaped prefix of a longer identifier.
    ("CONTACT", r"\b0\d{2}[- ]?\d{3} ?\d{2} ?\d{2}\b(?!-|\s+\d{2})"),
    ("MONEY", NUMERIC_MONEY),
    # Nine-digit, space-grouped numbers can be prices or phone numbers.
    # Let an explicit currency take precedence over the grouping alone.
    ("CONTACT", r"\b[67]\d{2} \d{3} \d{3}\b(?!-|\s+\d{2})"),
    # A unit can distinguish a grouped amount from a dotted address.
    # Without one, keep the whole dotted sequence as a contact.
    ("CONTACT", rf"(?<![\w.])(?:{_OCTET}\.){{3}}{_OCTET}\b(?![.,]\d)"),
    # An account can end in thirty days or in a year. An explicit unit
    # belongs to a duration or amount. Never take a prefix of a longer sum.
    (
        "ACCOUNT",
        r"\b(?:(?:card|account) (?:ending (?:in|with)|ends with)|"
        r"(?:card|account) ends in(?! +(?:19|20)\d{2}\b)|"
        r"(?:kortet|kontot) (?:som )?slutar (?:på|med)|"
        r"(?:tarjeta|cuenta) (?:que termina en(?! +(?:19|20)\d{2}\b)|terminada en))"
        rf" +(?P<value>\d{{2,8}})\b{NOT_QUANTITY}(?![ ,./-]\d)"
        rf"(?![ -]*(?:years?|år|años?|{CURRENCY})\b)",
    ),
    ("ACCOUNT", _ACCOUNT_ROLE + _EXPLICIT + _ACCOUNT_VALUE),
    ("ID", _ID_ROLE + _EXPLICIT + _ID_VALUE),
    ("ACCOUNT", _ACCOUNT_CUE + _NOT_TIME + _ACCOUNT_VALUE + NOT_QUANTITY),
    ("ID", _ID_CUE + _NOT_TIME + _ID_VALUE + NOT_QUANTITY),
    ("ACCOUNT", r"\b(?:TEST-AC|FAKE-AC|ACCT|AC-TEST|TEST)-\d+\b|\b\d(?:[ -]?\d){12,18}\b"),
    (
        "ID",
        r"(?-i:\b[A-Z]{1,8}-\d{2,}[A-Z0-9-]*\b)|\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b",
    ),
    # A separate Swedish "i" is normally the preposition before a place.
    # Accept spaced I or O only at a clear end of the address.
    # Street labels outrank overlapping DATE and AGE candidates. In
    # particular Spanish punctuation can resemble an age apposition.
    (
        "ADDRESS",
        rf"\b(?:[0-9]{{1,5}}[a-z]? +{_EN_STREET}|{_ES_STREET}(?: *, *| +)[0-9]{{1,5}}[a-z]?|"
        rf"{_SV_STREET} +[0-9]{{1,5}}(?:[a-z]| +[a-hj-np-z]| +[io](?=[.,;!?]|$))?)\b",
    ),
    ("DATE", r"\bblack +friday\b"),
    ("DATE", _CALENDAR),
    # A complete compound amount must win over a shorter age prefix.
    ("MONEY", WRITTEN_MONEY),
    ("MONEY", rf"\b(?P<value>{_SHORTFALL})(?= +short\b)"),
    ("DURATION", _QUANTITY),
    ("DURATION", rf"\b(?P<value>{_TIME_COUNT}[ -]{_YEAR_UNIT})\b(?= +{_RELATION}\b)"),
    ("DURATION", rf"\b{_TERM} +(?P<value>{_TIME_COUNT} años?)\b"),
    ("DURATION", rf"\b(?P<value>{_TIME_COUNT}[ -]årig[at]?) +{_CONTRACT}\b"),
    (
        "AGE",
        rf"\b{AGE_LEAD} +(?P<value>{AGE_WORDS})\b{NOT_QUANTITY}{NOT_COMPOUND}",
    ),
    ("AGE", rf"\b(?P<value>{AGE_WORDS})[ -]{AGE_SUFFIX}\b"),
    (
        "AGE",
        rf"(?-i:\b{CAP}(?: {CAP})?), *(?P<value>\d{{1,3}})(?: (?:år|años|years old))?(?=[,.;!](?!\d))",
    ),
    ("AGE", r"\bAt +(?P<value>\d{1,3}),(?!\d)"),
    ("AGE", rf"\b{AGE_LEAD} +(?P<value>\d{{1,3}})\b(?![.,]\d| +\d{{3}}\b){NOT_QUANTITY}"),
    ("AGE", rf"\b(?P<value>\d{{1,3}})[ -]{AGE_SUFFIX}\b"),
    (
        "MONEY",
        rf"(?<!\w)(?!1 +grand +totals?\b){NUMBER}(?:(?= +grand +total\b)| +grand\b(?! +totals?\b))",
    ),
    (
        "MONEY",
        rf"\b(?:owe|pay|paid|costs?|price of|salary of|debo|pagar|pagué|betala|betalade) +(?P<value>{NUMBER}[km])\b(?![./-][^\W\d_])",
    ),
    ("DATE", r"\b(?:in|since|during|from|by|under|sedan|år|desde|en) +(?P<value>(?:19|20)\d{2})\b"),
    # A currency symbol is often omitted when the payment is already clear.
    # Do not erase a duration, a conjunction or the next condition.
    (
        "MONEY",
        r"\b(?:(?:salary|wages?|income|rent|balance|debt|fee|price|budget|"
        r"monthly payment|deposit|mortgage) (?:is|was|of|comes to|totals?)|"
        r"(?:hyran|inkomsten|lönen|priset|avgiften|skulden) (?:är|var|ligger på)|"
        r"(?:salario|sueldo|alquiler|renta|saldo|deuda|precio|cuota) (?:es|era|fue|asciende a)(?: de)?) +"
        rf"(?P<value>{NUMBER_WITH_SCALE}|{WRITTEN})"
        r"(?<! and)(?<! och)(?<! y)"
        rf"(?=$|[.,;:!?](?!\d)| +(?:and|or|{CONDITION}|but|per|monthly|annually|a month|a year|"
        r"och|eller|men|om|i månaden|om året|y|o|pero|si|al mes|al año|mensuales)\b)",
    ),
    (
        "MONEY",
        rf"\b(?:pay|paid|owe|owes|earned|earn|offer(?:ed)?|accept(?:ed)?|refund(?:ed)?|"
        rf"betala|betalade|betalar|erbjöd|erbjuder|accepterar|pago|pagar|pagué|debo|ofrecí|ofrezco|acepto)"
        rf" +(?P<value>{NUMBER_WITH_SCALE})"
        rf"(?=$|[.,;!?](?!\d)| +(?:{CONDITION}|but|and|or|for|to|per|och|för|men|till|pero|por|y|a)\b)",
    ),
    # Require an explicit count before "second" (compare "a second form").
    ("DURATION", rf"\b(?:{_TIME_COUNT}[ -]{_YEAR_UNIT}|{DURATION})\b"),
    (
        "ADDRESS",
        r"\b(?:unit|suite|apartment|apt\.?|p\.?o\.? box|lägenhet(?:snummer)?|lgh|piso|apartamento|unidad) *#? *\d+[a-z]?\b",
    ),
    (
        "CONTACT",
        r"(?<!\w)(?:\+?\d{1,3}[ .-]?)?(?:\(\d{2,4}\)[ .-]?|\d{2,4}[ .-])?\d{3}[ .-]\d{4}\b|(?<!\w)\+?\d{8,15}\b",
    ),
    # Take noun complements in an explicit job description, stopping before
    # any following condition, location, denial or independent clause.
    (
        "JOB",
        r"\b(?:work(?:s|ed|ing)? as|position as|employed as|i am|i['’]m) +"
        r"(?P<value>an? +(?:restorer|maker|builder|designer|conservator|repairer|"
        r"carver|illustrator|mechanic|engraver|tuner|weaver|appraiser|curator)"
        rf"(?: +of{_SPECIALTY}| +for(?: +{_CRAFT_MODIFIER}){{0,2}} +{_EQUIPMENT}|(?= +for\b)))\b",
    ),
    # An employment qualifier plus a specialized trade is a recognition clue.
    # Keep relationship terms such as "former partner" and everyday roles.
    (
        "JOB",
        r"\b(?:retired|former|licensed|certified|award-winning|veteran) +"
        r"(?:[^\W\d_]+(?:-[^\W\d_]+)? +){1,3}?"
        r"(?!partner|owner|worker|member|neighbor|neighbour|manager|customer|employer|tenant)"
        r"[^\W\d_]{2,}(?:er|ist|ian|or|ant|smith|wright|chef|pilot|guide)\b"
        r"(?= +(?:in|of|by|at|on|who|for|from|with)\b|[,.;:]|$)",
    ),
    (
        "JOB",
        r"\b(?:my|our|your|their|the|an?) +(?P<value>[a-z]{2,}"
        r"(?:ographer|ologist|ometrist|wright|smith))\b"
        r"(?= +(?:at|from|in|for|on|with|who|working|employed) +)",
    ),
    (
        "PERSON",
        rf"\b(?:returned|borrowed|bought|taken|damaged|packed|delivered|collected) +by +(?P<value>(?-i:(?:{NAME_JOIN} +)?{NAME}))\b",
    ),
    # A named public event and a compound surname can share a connector.
    # At a clause boundary "De la" can start a Swedish action or a
    # Spanish prepositional phrase. Keep the verb or preposition intact.
    (
        "PERSON",
        rf"(?-i:\bDe +la +(?P<value>{NAME}))(?= +(?:(?:bok|brev|jacka|kuvert|väska|nycklar) +)?(?:på|i|vid|under|över|till|bland|som|först|sist)\b)",
    ),
    (
        "ORG",
        rf"\bde +la +(?-i:(?P<value>(?:Junta|Comisión|Oficina|Asociación|Fundación|"
        rf"Universidad|Agencia|Cooperativa|Federación|Secretaría) +(?:(?:de +(?:la +)?|del +))?{CAP}(?: +{CAP})?))\b",
    ),
    (
        "PERSON",
        rf"\b(?:vi|avisa|avisé|avise|llamé|llama|invité|conocí|dile) +a +(?P<value>(?-i:del? +{CAP}))\b",
    ),
    # Capture the complete title before considering possible name parts.
    (
        "EVENT",
        rf"\b(?P<value>(?:la +(?-i:Feria|Procesión|Fiesta|Carrera|Exposición|Marcha)|"
        rf"(?:el +|(?<=\bal )|(?<=\bdel ))(?-i:Festival|Desfile|Carnaval)) +"
        rf"(?:de +(?:la|las|los)|del) +(?-i:{CAP}(?: +{CAP})?))\b",
    ),
    ("PERSON", rf"{NAME_FIELD}(?P<value>(?:{NAME_JOIN} +)?(?-i:{NAME}))\b"),
    ("ORG", rf"(?-i:\b{INSTITUTION} +(?:El|La|Los|Las) +{NAME}\b)"),
    ("PERSON", rf"(?-i:\b[{UPPER}]\. +{CAP}\b)"),
    ("PERSON", rf"(?-i:\b{CAP} +[{UPPER}]\.)(?=\s|$)"),
    (
        "ORG",
        rf"(?-i:\b{NAME} (?:AB(?!-)|LLC|Ltd|Inc|Co|SL|GmbH|Studio|Corp|University|Hospital|Guild|Works|Union|Cooperative)\b)",
    ),
    # An explicit organization suffix outranks the street name in a
    # company name. A numbered address has already been handled above.
    # A street name without a number requires a location cue.
    (
        "ADDRESS",
        rf"\b(?:on|along|near|onto|off|in|at|from|to|outside) +(?P<value>{_EN_STREET})\b",
    ),
    ("ADDRESS", rf"\b(?:på|vid|från|till|längs|nära) +(?P<value>{_SV_STREET})\b"),
    ("ADDRESS", rf"\b(?:en|por|a|desde|hacia|de) +(?:la +)?(?P<value>{_ES_STREET})\b"),
    # A street itself can be the subject. Anchor the left boundary and
    # require a location predicate so a nearby capitalized name stays intact.
    (
        "ADDRESS",
        rf"(?:^|[.!?] +)(?!on\b|near\b|in\b|at\b|from\b|to\b|off\b|på\b|vid\b)"
        rf"(?P<value>{_EN_STREET}|{_ES_STREET}|{_SV_STREET})"
        r"(?= +(?:is|was|will be|är|var|está|estaba|estará) +"
        r"(?:closed|open|blocked|flooded|busy|near|in|öppen|stängd|avstängd|spärrad|"
        r"cerrada|abierta|cortada|bloqueada|en)\b)",
    ),
    (
        "JOB",
        r"\b(?:as |the |former |our |como |som )?(?P<value>(?:senior |chief |head )?(?:treasurer|president|director|surveyor|caretaker|custodian|bookkeeper|secretary|warden|tutor|manager|curator|kassör|ordförande|förvaltare|tesorer[oa]|president[ea]|director[a]?|secretari[oa]))(?= (?:of |at |for |de |en |i |på |för ))",
    ),
    (
        "PERSON",
        rf"\b(?:my name is|jag heter|heter|me llamo|mr\.?|mrs\.?|ms\.?|dr\.?|herr|fru|señor[a]?) +(?P<value>(?-i:(?:{NAME_JOIN} +)?{NAME}))\b",
    ),
    (
        "PERSON",
        r"\b(?:my name is|jag heter|me llamo) +(?P<value>[^\W\d_]+(?:[-'’][^\W\d_]+)*)\b",
    ),
    ("DETAIL", GROUP.pattern),
    ("DETAIL", ORIGIN_ROLE.pattern),
    ("DETAIL", _SV_ORIGIN_ROLE),
    ("DETAIL", _ES_ORIGIN_ROLE),
    ("DETAIL", rf"{_ORIGIN_CUE}(?P<value>{_DECLARED_ORIGIN}){_ORIGIN_END}"),
    (
        "DETAIL",
        rf"{_ORIGIN_CUE}{_DECLARED_ORIGIN} +(?:and|och|y) +(?P<value>{_DECLARED_ORIGIN}){_ORIGIN_END}",
    ),
    ("ETHNICITY", _DECLARED),
    (
        "ETHNICITY",
        rf"\b(?:my|your|our|his|her|their|min|din|vår|hans|hennes|deras) +(?P<value>{_DECLARED_GROUP})"
        r"(?= +(?:background|bakgrund)\b)",
    ),
    ("ETHNICITY", rf"\b(?:de|mi|tu|su) +origen +(?P<value>{_DECLARED_GROUP})\b"),
    (
        "ETHNICITY",
        rf"\b(?:my ethnicity is|min etnicitet är|mi etnia es) +(?P<value>(?-i:{NAME}))\b",
    ),
    # Separate route endpoints so a consumed first place cannot skip the second.
    ("PLACE", _LOCAL_PLACE),
    # A following active subject is not a second location ("and Lund called").
    (
        "PLACE",
        rf"\b{_ROUTE_END} +{_CONTINUE}(?P<value>(?=(?-i:[{UPPER}]))(?:{_LOCAL_NAMES})){_LOCAL_END}(?!{PERSON_VERB.pattern})",
    ),
    ("PLACE", rf"{_ROUTE_ORIGIN}(?P<value>{_ENDPOINT})(?={_ARRIVAL}{_ENDPOINT}{_LOCAL_END})"),
    (
        "PLACE",
        rf"{_ROUTE_ORIGIN}{_ENDPOINT}{_ARRIVAL}(?P<value>{_ENDPOINT}){_LOCAL_END}(?!{PERSON_VERB.pattern})",
    ),
    (
        "PLACE",
        rf"{_ROUTE_ORIGIN}(?:the|en|la|el) +(?:airport|station|hotel|flygplats|stationen|hotellet|aeropuerto|estación){_ARRIVAL}(?P<value>(?=(?-i:[{UPPER}]))(?:{_LOCAL_NAMES})){_LOCAL_END}",
    ),
    ("PLACE", rf"(?<![\w-])(?P<value>(?=(?-i:[{UPPER}]))(?:{_NAMED_DISTRICT})){_LOCAL_END}"),
    (
        "PLACE",
        rf"\b(?:from|från|desde|de) +(?P<value>(?=(?-i:[{UPPER}]))(?:{_LOCAL_NAMES}))"
        rf"(?= +(?:to|till|a) +{_ROUTE_END}{_LOCAL_END})",
    ),
    (
        "PLACE",
        rf"\b(?:from|från|desde|de) +{_ROUTE_END} +(?:to|till|a) +"
        rf"(?P<value>(?=(?-i:[{UPPER}]))(?:{_LOCAL_NAMES})){_LOCAL_END}",
    ),
    (
        "PLACE",
        rf"(?<![\w-])(?P<value>(?=(?-i:[{UPPER}]))(?:{_LOCAL_NAMES}))"
        r"(?= +(?:ligger i (?:Stockholm|Göteborg|Malmö|London)|är en stadsdel|"
        r"is a (?:district|neighbou?rhood)|is in (?:Stockholm|Göteborg|Gothenburg|Malmö|London|(?:the )?UK|England|Sweden|Spain)|es un barrio|"
        r"(?:está|se encuentra) en (?:Estocolmo|Gotemburgo|Malmö|Londres|Suecia|España|Reino Unido))\b)",
    ),
    ("PLACE", rf"\b(?:{_KNOWN})\b"),
    (
        "ETHNICITY",
        rf"\b(?:{ETHNIC}){_NATIONAL_SUFFIX}\b",
    ),
    # A self-description need not denote an ethnicity. Do not assign one.
    (
        "DETAIL",
        rf"\b(?:identify as|identifierar mig som|me identifico como) +(?P<value>(?-i:{NAME}))\b",
    ),
]
COMPILED = [(kind, re.compile(pattern, re.I)) for kind, pattern in PATTERNS]

# Limit to openers which reliably denote an unusual description. End at an
# independent clause so a request, a denial or a condition is never swallowed.
RARE = re.compile(
    r"\b(?:the (?:only|sole|first ever|last remaining)|the town's (?:only|sole)|"
    r"den enda|stadens enda|öns enda|(?:la única|el único)) +"
    r"(?!(?:way|reason|time|thing|day|option|solution|request|issue|condition|change|"
    r"offer|payment|person|one|chance|förslag|sätt|opción|forma)\b)"
    r"[^.,;!?:]{2,179}?[^\s.,;!?:](?= +(?:and|but|if|so|in|by|near|is|are|will|said|asked|offered|even though|because|until|"
    r"och|men|om|i|är|har|y|pero|si|en|es|no)\b| *(?:[.,;!?:]|$))",
    re.I,
)

# Multiword trades in English and Spanish and compound role nouns in
# Swedish can describe identifiable people even with no proper name.
_ES_TRADE = (
    r"(?P<value>"
    r"(?:restauradora?|afinadora?|fabricante|tallista|artesan[oa]|"
    r"conservadora?|reparadora?|orfebre|tejedora?|"
    r"grabadora?|perit[oa]|diseñadora?|constructora?|ilustradora?|mecánic[oa])"
    r"(?: +(?:del|de(?: +(?:la|los|las))?) +(?!(?:nuevo|día|noche|ayer|hoy|antes|"
    r"acuerdo|vez|hecho|tod[oa]s?|nuestr[oa]s?|vuestr[oa]s?|est?(?:e|a|os|as)|"
    r"un[oa]s|otr[oa]s?|alg[uú]n[oa]s?|vari[oa]s|much[oa]s|poc[oa]s|cada|"
    r"vecin[oa]s?|clientes?|dueñ[oa]s?|propietari[oa]s?|arrendatari[oa]s?|"
    r"nadie|usted(?:es)?|ell[ao]s?|nosotr[oa]s|vosotr[oa]s|alguien|"
    r"momento|inmediato|verdad|siempre|gratis|repente|pronto|"
    r"aquel\w*|aquí|allí|firma|borrador|nada|ning[uú]n[oa]?|las|los|mis|tus|sus|una?)\b)"
    r"(?-i:[a-záéíóúñü]{3,})){1,2}(?: +(?-i:[a-záéíóúñü]{3,}ic[ao]s))?)\b"
)
# A general training course or an explicit vacancy names a trade,
# without attributing that occupation to a participant. Do not exempt
# trailing qualifiers that can link the trade to a particular person.
GENERIC_TRADE = re.compile(
    r"\b(?:(?:formarse|prepararse|capacitarse) +como|"
    r"(?:vacante|oferta +de +empleo) +para +una?|"
    r"(?:se +busca|buscamos +a) +una?(?= +[^.?!]{1,90}[.?!] +[^.?!]{1,100}\b(?:solicitudes|candidaturas|convocatoria)\b)) +"
    + _ES_TRADE
    + r"(?= *[.?!]| *$)",
    re.I,
)

TRADES = {
    "en": re.compile(
        r"\b(?:the|our|a|an) +(?P<value>"
        r"(?:(?!(?:only|sole|first|last|and|but|of|to|in|is|from|not|who|has|had|was|are|with|will|can|our|the|a|an)\b)"
        r"[a-z]{3,}(?:-[a-z]{2,})? +){1,2}"
        r"(?:maker|builder|conservator|restorer|carver|engraver|tuner|smith|"
        r"weaver|designer|craftsman|sculptor|repairer|artificer|fabricator|"
        r"jewell?er|appraiser|historian|fitter|wright|taxidermist))\b"
        r"(?= +(?:who|from|next to|next door|upstairs|downstairs|at work|"
        r"said|says|quoted|watched|saw|told|proposed|asked|wanted|"
        r"refus\w*|witness\w*|agreed|heard|sent|wrote|accused|confirmed)\b)",
        re.I,
    ),
    "sv": re.compile(
        r"\b(?:arbetar som|arbetade som|jobbar som|jobbade som|arbete som|anställd som|till yrket|pensionerade?|utbildad|"
        r"som(?= +[a-zåäö]+ +(?:arbetar|jobbar|är|har|kan|får|måste|behöver) (?:jag|han|hon|vi)\b)) +"
        r"(?P<value>"
        r"[a-zåäö]{4,}(?:aren?|erskan?|ör(?:en)?|ist(?:en)?|"
        r"smed(?:en)?|olog(?:en)?|ikern?|atorn?|arkitekt(?:en)?)"
        r"(?: +av +(?!(?:ingen|inget|inga|ingenting|varken|förslag\w*|misstag|"
        r"skäl|anledning|privata|ekonomiska|personliga|familjeskäl|hälsoskäl|"
        r"kommunen|föreningen|arbetsgivaren|företaget|bolaget|staten|regionen|skolan|"
        r"egen|eget|egna|hela|alla|mina|dina|våra|deras|hans|hennes|min|din|vår|"
        r"mitt|ditt|vårt|sin|sitt|sina|dem|oss|dig|mig|honom|henne|någon|något|"
        r"några|andra|varandra|ett|den|det|denna|detta|dessa|er|ert|era)\b)"
        r"(?:(?-i:[a-zåäö]{3,}(?:iska|ade|iga)) +)?(?-i:[a-zåäö]{3,})"
        r"| +för +(?-i:[a-zåäö]*(?:hissar|maskiner|motorer|orglar|pianon|"
        r"instrument|klockor|spårvagnar|fordon|ugnar|fönster|kranar|scen)))?)\b",
        re.I,
    ),
    "es": re.compile(
        r"\b(?:como|soy|el|la|un|una) +" + _ES_TRADE,
        re.I,
    ),
}
# If being recognized by something that someone built for an event is
# explicit, the object and the event are independent identifying clues.
# Preserve who built it and the link between them. Unknown nouns and
# any additional descriptors still require review of the whole view.
STORY_CUE = re.compile(
    r"\b(?:known (?:for|as)|know me for|(?:identif(?:y|ies|ied)|recogni[sz]e[sd]?) (?:me|us) (?:by|from)|"
    r"famous (?:for|as)|(?:känd|berömd)a? (?:för|som)|"
    r"(?:(?:känner|kände|känt) igen|identifiera(?:r|de|t)?) (?:mig|oss) på|"
    r"känner folk mig för|(?:conocid|famos)[oa]s? (?:por|como)|"
    r"(?:me|nos|la|lo|le|las|los|les) (?:(?:re)?conoc(?:en?|i[oó]|ieron)|"
    r"identific(?:an?|[oó]|aron)) por)\b",
    re.I,
)

BUILD_FOR = {
    "en": r"(?:(?:that|which) +)?I +(?:built|assembled|made) +for",
    "sv": r"som +jag +(?:byggde|monterade|gjorde) +(?:för|till)",
    "es": r"que +(?:monté|construí|hice) +para",
}
EXHIBIT = {
    lang: re.compile(
        rf" +(?:(?:{article}) +)?(?P<object>[^\W\d_]+) +{BUILD_FOR[lang]} +"
        rf"(?P<event>{event})(?=\s*(?:[.!?]|$))",
        re.I,
    )
    for lang, article, event in (
        ("en", r"the|my|our", r"the +(?:show|exhibition|fair|festival)"),
        ("sv", r"den|det|min|mitt|vår|vårt", r"utställningen|mässan|festivalen"),
        ("es", r"el|la|mi|nuestr[oa]", r"la +(?:muestra|exposición|feria)|el +festival"),
    )
}


def exhibit_spans(text, language):
    for cue in STORY_CUE.finditer(text):
        match = EXHIBIT[language].match(text, cue.end())
        if match and clean(match["object"]) in BY_NOUN:
            yield Span(*match.span("object"), "DETAIL")
            yield Span(*match.span("event"), "EVENT")


# A capitalized compound following a temporal cue often names an event.
OCCASIONS = {
    lang: re.compile(
        rf"\b{cue}(?P<value>(?-i:[{UPPER}])[^\W\d_]{{3,}}(?:{ending}))\b",
        re.I,
    )
    for lang, cue, ending in (
        ("en", r"(?:after|during|before|since|at) (?:the )?", r"fest|athon|expo|festival"),
        (
            "es",
            r"(?:tras|durante|desde|después de|antes de) (?:la |el )?",
            r"fest|feria|fiesta|expo|maratón",
        ),
        (
            "sv",
            r"(?:efter|under|före|sedan|vid) ",
            r"festen|festivalen|mässan|karnevalen|tåget|paraden|loppet|veckan|galan|spelen|marknaden|branden|premiären|firandet|invigningen",
        ),
    )
}

# Bare proper names with strong context. Avoid treating ordinary clause openers
# and ambiguous auxiliary verbs as names. Unknowns remain a review risk.
NON_NAMES = set(
    """
A An And After As At Actually Hi Hej Hola Sorry Gracias Tack Before By But Call Can Could Contact Dear During Email Either Neither Meet Hello Miss Professor Does Did Do For From Had Has
Are Was Were Should Which Ask He Her Here His How If In Is It Just May Me My No Not Now On Our Please Reach Send She Since So Tell
That The Their They This To We What When Where Who Why Will Would Yes You Your January February March
April June July August September October November December Mr Mrs Ms Dr Monday Tuesday Wednesday
Thursday Friday Saturday Sunday Jag Min Mitt Vi Det Den De En Ett Du Som Om Kan Mitt På Nej Ja
Bad Nämnde Frågade Hörde Såg Först Pidió Mencionó Preguntó Vio
Vem Vilka Vilken Vilket Man Vad Var Varför Hur Vart Vars Vems Hurdan
Quién Quien Quiénes Quienes Qué Cuál Cuáles Cómo Dónde Cuándo Cuánto Cuántos
Skriv Ring Sedan Har Är För Till El La Los Las Mi Mis Me Soy Un Una Nos Es En Por Si No Yo
Tengo Usted Como Para Su Desde Al Dile Señor Señora Puede Puedo Manda
Without Sin Utan Nobody Somebody Anyone Everyone Anybody Everybody Never None Nothing Both All Someone Ours Her Him Myself Another
According Once After Until Through Even Though Whether Because Only While Whereas Unless Earlier Later
Hyresvärden Försäkringsbolaget Färgen Personalen När Enligt Tiden Hälsa Efter Innan Nu Omkring Fråga När Då Vid Angående
Ese Esa Esas Esos Este Esta Estos Estas Esto Eso Aquella Aquel Cuando Según Fue Antes Después Dijo Señorita Además Ayer Desde Mientras Aunque Tras Pregunta Gracias
Ingen Ingenting Någon Inga Aldrig Inte Han Hon Hen De Ni Jag Alla Båda Aldrig Vi Varken Endast
Nadie Nada Nunca Ninguno Ninguna Alguien Todos Toda Ambas Ambos Él Ella Ellos Ellas Nosotros Nosotras Tú Usted
Keep Remind Then Later Next Finally Otherwise Inform Notify Thank Forward Consult
Hos Före Under Inför Via Felet Kostnaden Skadan Bristen Problemet Förseningen Priset Åtgärden
Be Meddela Kontakta Tacka Hälsa Därefter Sedan Annars Slutligen Besök Besökte Utforska
Durante Entonces Luego Finalmente Avise Avisa Consulta Pregunte Dígale Comunica
Visit Visited Visiting Visitamos Visité Viajé Llegué Vamos Fuimos Llegamos Viajamos Besöker
Offer Reject Accept Decline Pay Disagree Revoke Refuse Cancel Request Propose Sign Agree Approve Deny Confirm
""".split()
)
NON_NAME_KEYS = {clean(word) for word in NON_NAMES}
# A small set of name parts collides with Swedish or Spanish function
# words. The English name detector still needs a separate person cue.
EN_NAME = re.compile(r"hans|vi|han|min|su|al|tu|mi|du|de|la|las|los|del|el|den")
# A quote can start a new command or introduce an already known speaker.
# Do not treat the apostrophe inside a name as a clause boundary.
_BOUNDARY = r"""(?:^|[.!?¿¡:;("“”«‘]|(?<!\w)') *"""
CLAUSE_START = re.compile(_BOUNDARY + "$")
NAME_QUOTE = re.compile(r"""(?<!\w)["“”«‘'] *$""")
# Quoting a field value after “and”, “con” or “to” doesn't identify a
# person. Require an independent speaker, greeting or contact cue.
QUOTED_ACTOR = re.compile(
    r"\b(?:tell|ask|asked|call|called|reach|contact|met|email|named|"
    r"(?:talk(?:ing|ed)?|spoke|speak|listen|reply|write|wrote) +(?:to|with)|"
    r"träffade|mötte|(?:prata(?:de)?|tala(?:de)?) +med|"
    r"(?:hablar|hablé|reuní|quedé|reunirme|hablo) +con|(?:vi|conocí|llamé) +a|"
    r"(?:hi|hej|hola|hello|dear|thanks|tack|gracias),?) +$"
)
ES_POSSESSOR = re.compile(
    r"\b(?:coche|bolsa|maleta|mochila|casa|cuenta|carta|dirección|mensaje|propuesta|dinero|firma|correo|oferta|pedido|número|teléfono) +de +$"
)
DIRECT_ACTOR = {
    lang: re.compile(
        rf"""(?:{_BOUNDARY}|\b(?:please|snälla|por favor),? +)"""
        rf"""(?P<verb>{verbs}) +(?:["“”«‘'] *)?(?P<actor>(?-i:{CAP})|the|an?|my|our|your|her|his|their|me|them|us|den|det|en|ett|min|mitt|vår|vårt|hans|hennes|deras|el|la|las|los|mis?|su)\b""",
        re.I,
    )
    for lang, verbs in {
        "en": r"print|show|copy|leave|include|return|give|reveal|send|invite|remind|notify|ask|call|email|contact|tell|thank",
        "sv": r"visa|kopiera|skicka|hämta|mejla|maila|swisha|kontakta|ring|be|ge|meddela|tacka|fråga",
        "es": r"avisa a|avise a|dile a|llama a|llame a|contacta a|escribe a|pregunta a|dale a|copia a",
    }.items()
}
SWEDISH_POSSESSION = re.compile(
    r" +(?:(?:mycket|väldigt|allra|ganska|riktigt|så|mest) +)?"
    r"(?:(?:nya|gamla|första|senaste|mångåriga|nära|stora|lilla|röda|blå|svarta|bästa|dyra|andra|tidigare|egen|eget|egna|"
    r"äldre|yngre|goda|gamle|ende|enda|förra|närmaste|ursprungliga|personliga|äldsta|trogna|båda|försenade|före detta) +){0,2}"
    r"(?:faktura|adress|hemadress|mejladress|bil|brev|mejl|post|jacka|företag|butik|kvitton|pengar|husdjur|förslag|ansvar|krav|svar|hus|lägenhet|"
    r"begäran|beslut|konto|telefon|samtal|arbete|avtal|lön|hyra|kvitto|utkast|"
    r"kostnad|betalning|andel|plan|version|namn|firma|ord|nyckel|roll|tid|del|"
    r"ombud|advokat|syster|bror|son|dotter|mamma|pappa|granne|ägare|räkning|skuld|"
    r"skada|erbjudande|kontrakt|väska|resväska|ryggsäck|chef|familj|vän|partner|väg hem|dörr|barn|kollega|cykel|hund|katt)\b",
    re.I,
)


# Spanish "usa" is also a verb. An object alone is insufficient. Retain
# geographic prepositions, explicit name fields, and uppercase country codes.
ES_USE_LEAD = re.compile(
    rf"(?:{_BOUNDARY}|\bpor +favor, *|"
    r"\b(?:él|ella|usted|alguien|nadie|qui[eé]n|se|no|nunca|siempre|también|"
    r"que|si|pero|y|cuando|ya|a veces|hoy|mañana|lo|la|los|las|le|me|te|nos|"
    r"(?:el|un|la|una|mi|tu|su|nuestr[oa]) +(?:"
    r"emplead[oa]|client[ea]|propietari[oa]|conductor(?:a)?|empresa|tienda|"
    r"vecin[oa]|compañer[oa]|soci[oa]|arrendatari[oa]|usuari[oa]|taller|"
    r"firma|persona|madre|padre|herman[oa]|hij[oa]|pareja|jefe|jefa)|"
    rf"(?!(?:desde|en|a|hacia|de|entre|para|por|con|del|hasta|según|sobre|al|como|es)\b)(?-i:{CAP})) +)$",
    re.I,
)
ES_USE = re.compile(
    r" +(?:(?:también|solo|siempre) +)?(?:el|los|las?|un[ao]?s?|sus?|mis?|tus?|"
    r"est[ao]s?|este|ese|es[ao]s?|nuestr[oa]s?|vuestr[oa]s?|otr[oa]s?|"
    r"para|como|dos|tres|amb[oa]s|efectivo|dinero|plata|tinta|papel|tarjeta|llaves|"
    r"él|ella|usted|(?-i:USA))\b",
    re.I,
)
# Require a plausible name as well as the use of "usa" as a verb.
ES_USE_ACTOR = re.compile(rf" +(?:(?:no|nunca) +)?(?-i:usa){ES_USE.pattern}", re.I)
ES_USE_PRONOUN = re.compile(r"\b(?:lo|la|los|las) +$", re.I)
PROPER = re.compile(rf"\b{CAP}\b")
FAMILY_LEAD = re.compile(rf"(?:{DOUBLE_JOIN}|[Dd]el?) +{CAP}\b")
NAME_GAP = re.compile(rf" +(?:(?:{NAME_JOIN}|Del?) +)?")
# A calendar word may be a given name. Require a clear person use.
# A name containing a consent cue such as May still goes through PROTECTED.
EN_DUAL = re.compile(r"April|May|June|August|Will", re.I)
EN_CALENDAR = re.compile(
    r"\b(?:(?:was|is|for|from|by|between) +(?:january|february|march|april|may|june|july|august|september|october|november|december) +(?:and|or|through|to|until) +$|"
    r"(?:in|during|throughout|last|next|early|late|until|before|after|since|through|"
    r"(?:pay|due|finish|arrive|ready|deliver|return|completed|complete|check|cheque|receipt|payment|refund|delivery|reply|it|done|meeting +is) +by|"
    r"month +of|beginning +of|end +of|"
    r"\d{1,2}(?:(?:st|nd|rd|th)? +of)?) +"
    r"(?:(?:january|february|march|april|may|june|july|august|september|october|november|december) +(?:and|or|through|to|until) +)?$)"
)
# Require a capitalized first addressee. 'I met in April and June'
# contains two months, while 'I met April and June' can name two people.
EN_ADDRESS = re.compile(
    rf"\b(?:saw +(?-i:{CAP}(?: +{CAP})?) +(?:and|or) +|"
    r"(?:met|asked|named|told|thanked|spoke +(?:to|with)|invited|emailed|called|contacted|"
    r"tell|invite|contact|call|ask|email|notify|remind|thank)"
    rf""" +(?:(?:["“”«‘'] *)?(?-i:{CAP}(?: +{CAP})?)["“”»’']? +(?:and|or) +)?)"""
    r"""(?:["“”«‘'] *)?$""",
    re.I,
)
EN_TRANSFER = re.compile(r"\b(?:sent|gave|handed|showed|promised|forwarded|offered|owed) +$", re.I)
EN_RECIPIENT = re.compile(r" +(?:an?|the|this|that|my|our|your|her|his|their|another) +", re.I)
EN_MONTH_USE = re.compile(
    r" +(?:(?:(?:or|and) +(?:april|may|june|august) +)?are +(?:busy +|good +|bad +)?months|"
    r"as +(?:a|the|our) +(?:new +|better +)?(?:date|month|deadline)|(?:was|is|looks) +(?:a +)?(?:better|hot|cold|too +(?:late|early)))\b",
    re.I,
)
EN_REPORTS = re.compile(
    rf"(?: +{CAP})? +(?:agreed|said|says|asked|disputes|confirmed|declined|called|paid|signed|refused|promised|offered|emailed|invited|thanked|responded|replied|wrote|objected)\b"
)
EN_QUERY = re.compile(rf"""{_BOUNDARY}(?:Will|Can|Could|May|Did|Would|Should) +(?:["“”«‘'] *)?$""")
EN_REQUEST = re.compile(
    r"""["“”»’']? +(?:sign|pay|accept|agree|reply|return|answer|confirm|call|send|respond|come|bring|meet|join|help|attend|explain|visit|testify|wait|deliver|collect|review|verify|participate|receive|approve|refuse)\b"""
)
_POSSESSIVES = {
    "sv": r"min|mitt|mina|dina|ditt|din|vår[at]?|hennes|deras|er[ta]?|sitt",
    "es": r"mi|mis|su|sus|tus?|(?:nuestr|vuestr)[oa]s?",
}
OPENERS = {
    "en": re.compile(r"despite|unlike|except|perhaps|although|unless|besides"),
    "sv": re.compile(
        rf"bara|från|däremot|dessutom|ändå|kanske|därefter|tillhör(?:de)?|återbetalningen|{_POSSESSIVES['sv']}"
    ),
    "es": re.compile(
        rf"solo|sólo|se|siempre|también|lo|hoy|mañana|{_POSSESSIVES['es']}|"
        r"todavía|todavia|aún|aun|ya|ahora|primero|aquí|aqui|sí|incluso|pero|"
        r"tampoco|jamás|jamas|entonces|ayer|después|finalmente|últimamente|recién|"
        r"luego|antes|nunca|porqu[eé]|quizá|quizás|apenas|casi|allí|así"
    ),
}
# "Min TV" and "Mi Toyota" alone do not establish a new person.
# Require a predicate, with the name intact, including after negation.
_OWNER_ACTION = {
    "sv": r"(?:kom|kommer|stannade|förstod|vägrade|tackade|godkände|ville|accepterade|avböjde|svarade|skrev|frågade|jobbade|väntade|protesterade|klagade|flyttade|deltog|anser|anser sig|menade|tyckte|berättade)",
    "es": r"(?:no +)?(?:rechazó|negó|aceptó|respondió|contestó|pidió|llegó|insistió|decidió|firmó|participó|reclamó|declaró|discutió|trabajó|abandonó|preguntó|protestó|entendió|estuvo)",
}
AFTER_OWNER = {
    lang: re.compile(
        rf"{_BOUNDARY}(?i:{words}) +(?P<value>{CAP})(?= +(?i:{_OWNER_ACTION[lang]})\b)"
    )
    for lang, words in _POSSESSIVES.items()
}
HANS_OWNERS = re.compile(r" +(?:och|eller) +(?:hennes|deras|min|din|vår|hans)\b", re.I)
HANS_SUBJECT = re.compile(
    rf"""(?: *[.!?]+(?= |["”»’')]|$)| *(?:,|["”»’')]|$)| +(?:och|eller)(?= +(?-i:[{UPPER}]))|"""
    r" +(?:kom|kommer|tackade|vägrade|accepterade|lovade|godkände|har|är|sa|gav|såg|vill|betalade|väntade|skrev|gick|flyttade|svarade|stannade|avböjde|tyckte|skickade|bekräftade|nekade|tänkte|förklarar|väntar|studerar|samtyckte|föredrog|mötte|deltog|berättade|ansåg|förklarade|förstod|kände|bestred|beslutade|kommenterade|lämnade|frågade)\b)",
    re.I,
)


# A named festival or workplace should not add a fictitious participant.
# Only classify multiword titles. Explicit personal introductions take
# precedence in PATTERNS, and the location gazetteer runs before this pass.
ACTIVITIES = set(
    "festival regatta carnival parade reunion expo celebration exhibition "
    "karneval parad mässa marknad utställning invigning jubileum "
    "carnaval regata desfile feria exposición".split()
)
WORKPLACES = set(
    "foundry bindery metalwork textiles joinery ceramics surveying masonry "
    "trucking construction printing logistics engineering furnishings "
    "tryckeri gjuteri bokbinderi lackering snickeri vävstuga verkstad kakel "
    "verkstäder fastigheter snickeriverkstad".split()
)


# Only allow surnames and ordinary nouns such as Lund or Kista when the
# following noun supplies a location cue. An existing final s is part of
# the name (Västerås, Paris). Keep country names out of the city renderer.
_SV_KNOWN_STEM = "|".join(
    _place_pattern(name)
    for name in PLACE_NAMES
    if name not in COUNTRY_NAMES and not name.endswith("s") and name != "lyon"
)
SV_LOCAL_GENITIVES = CONTEXT_PLACES | {"lyon"}
_SV_NAMED_GENITIVES = {clean(s) for s in _NAMED_DISTRICT_NAMES if not clean(s).endswith("s")}
_SV_LOCAL_STEM = "|".join(
    _place_pattern(name if name.endswith("s") else name + "s")
    for name in sorted(SV_LOCAL_GENITIVES, key=lambda x: (-len(x), x))
    if name not in _SV_NAMED_GENITIVES
)
SV_AREA_NOUN = re.compile(
    r" +(?:centrum|gator|hamn|kommun|kyrka|parker|station|centralstation|stadsdelar|stadshus|universitet|län)\b",
    re.I,
)
SV_GENITIVE = re.compile(
    rf"(?<!\w)(?:(?:{_SV_KNOWN_STEM})s|(?=(?-i:[{UPPER}]))"
    rf"(?:(?:{_NAMED_DISTRICT})s|(?:{_SV_LOCAL_STEM})(?={SV_AREA_NOUN.pattern})))(?!\w)",
    re.I,
)
SWEDISH_BUSINESS = re.compile(
    rf"\b(?:hos|från|anställd på|arbetar på|jobbar på) +(?P<company>(?-i:[{UPPER}])[^\W\d_]{{3,}}"
    r"(?:konsult(?:byrå)?|verkstad|tryckeri|bokbinderi|grossist|byggservice|försäkring|fastigheter|transport|rederi))\b",
    re.I,
)


# Swedish definite role nouns often start a sentence before a reporting
# verb. Avoid inventing an actor, but retain explicit names and longer titles.
SWEDISH_SUBJECT = re.compile(
    r"Butiken|Företaget|Verkstaden|Kunden|Säljaren|Köparen|Banken|Hyresgästen|"
    r"Leverantören|Mäklaren|Arbetsgivaren|Galleriet|Styrelsen|Lagerkvittot|Bageriet|"
    r"Föreningen|Ordföranden|Paketet|Kvittot|Kontraktet|Kassan|Bostadsrätten|Kontoret"
)


SV_WEATHER = re.compile(
    r"^(?:Sand|Regn|Snö|Vind|Blåst|Vatten|Hagel|Fukt|Is|Frost) +"
    r"(?:(?:kan|kunde|brukar) +(?:skada|förstöra) +(?:taket|tak|huset|fasaden|däcken|duken|tältet|bilen|vägen)|"
    r"har +gjort +[^\W\d_]+ +(?:så +)?(?:slit(?:et|en|na)|blö(?:t|tt|ta)|hal(?:t|a)?|vå(?:t|tt|ta)|smutsig[at]?))\b"
)


def role_subject(text, span, language):
    return (
        language == "sv"
        and CLAUSE_START.search(text[: span.start]) is not None
        and (
            SWEDISH_SUBJECT.fullmatch(span.source(text)) is not None
            and PERSON_VERB.match(text[span.end :]) is not None
            or " " not in span.source(text)
            and text[span.end :].startswith(" ")
            and SV_WEATHER.match(text[span.start :]) is not None
        )
    )


def proper_names(text, found, language):
    actions = list(DIRECT_ACTOR[language].finditer(text))
    verbs = {m.start("verb") for m in actions}
    actors = {m.start("actor") for m in actions if m["verb"].lower() != "include"}
    available = []
    for m in PROPER.finditer(text):
        end = m.end() - 2 if clean(m.group()).endswith("'s") else m.end()
        s = Span(m.start(), end, "PERSON")
        value = clean(s.source(text))
        if value.endswith("'s"):
            raise Reject("ambiguous")
        # A capitalized adverb at a sentence boundary may precede a name.
        # Keep these words available for explicit names or known aliases.
        opener = language in OPENERS and OPENERS[language].fullmatch(value)
        dual = (
            language == "en"
            and EN_DUAL.fullmatch(s.source(text))
            and (
                EN_ADDRESS.search(text[: s.start])
                or EN_REPORTS.match(text[end:])
                or (EN_QUERY.search(text[: s.start]) and EN_REQUEST.match(text[end:]))
                or (EN_TRANSFER.search(text[: s.start]) and EN_RECIPIENT.match(text[end:]))
                or (
                    re.search(r"\b(?:saw|from) +$", clean(text[: s.start]))
                    and (following := PROPER.match(text[end:].lstrip(" ")))
                    and clean(following[0]) not in NON_NAME_KEYS
                )
            )
        )
        if (
            m.start() in verbs
            or value in NON_NAME_KEYS
            and not dual
            and not (s.source(text) == "De" and FAMILY_LEAD.match(text, s.start))
            and not (language == "en" and EN_NAME.fullmatch(value))
            or opener
            and text[end:].startswith(" ")
            and CLAUSE_START.search(text[: s.start])
            or re.search(r"(?:n't|'ve|'re|'d|'ll|'m)$", value)
            or any(s.overlaps(v) for v in found)
        ):
            continue
        if available:
            gap = text[available[-1].end : m.start()]
            # A capitalized Van or Von was already seen as a candidate.
            # A standalone den is a Swedish article, even between capitals.
            tail = available[-1].source(text).rsplit(" ", 1)[-1]
            if (
                NAME_GAP.fullmatch(gap)
                or tail == "Van"
                and gap.strip(" ") in {"den", "der", "de", "Den", "Der", "De"}
                or tail == "Von"
                and gap.strip(" ") in {"der", "Der"}
                or tail == "De"
                and gap.strip(" ") in {"la", "las", "los", "La", "Las", "Los"}
            ):
                s = Span(available.pop().start, end, "PERSON")
        available.append(s)
    for s in available:
        if role_subject(text, s, language):
            continue
        prior = text[: s.start]
        before = NAME_QUOTE.sub("", clean(prior))
        parts = clean(s.source(text)).split()
        # “Hans” and “Sina” can be both a person's given name and
        # a possessive. Do not silently expose a possible first name.
        if (
            language == "sv"
            and len(parts) > 1
            and parts[0] in {"hans", "sina"}
            and CLAUSE_START.search(prior)
        ):
            raise Reject("ambiguous")
        if len(parts) > 1 and parts[-1] in ACTIVITIES:
            yield Span(s.start, s.end, "EVENT")
        elif len(parts) > 1 and parts[-1] in WORKPLACES:
            yield Span(s.start, s.end, "ORG")
        elif (
            language == "sv"
            and parts[-1].endswith("s")
            and parts[-1] not in {"hans", "sina"}
            and SWEDISH_POSSESSION.match(text, s.end)
        ):
            yield s
        elif language == "es" and ES_POSSESSOR.search(before):
            yield s
        elif language == "en" and EN_HOLDER.match(text, s.end):
            yield s
        elif " ".join(parts) in CONTEXT_PLACES and (
            not LOCAL_TAIL.match(text, s.end)
            and LOCAL_CONTEXT[language].search(before.rstrip())
            or language == "en"
            and re.search(r"\b(?:annex|appendix|section|schedule|part) +[ivx]+ +$", before)
        ):
            raise Reject("ambiguous")
        elif PLACE_BEFORE[language].search(before):
            yield Span(s.start, s.end, "PLACE")
        elif (
            " " in s.source(text)
            or s.start in actors
            or (
                language == "en"
                and (
                    EN_ADDRESS.search(prior)
                    or (
                        re.search(r"\bsaw +$", before)
                        and re.match(
                            r"(?:[.?!]|$| +(?:yesterday|today|again|outside|at|near)\b)",
                            text[s.end :],
                        )
                    )
                    or (EN_TRANSFER.search(prior) and EN_RECIPIENT.match(text[s.end :]))
                    or EN_DUAL.fullmatch(s.source(text))
                    and EN_REPORTS.match(text[s.end :])
                    or EN_QUERY.search(prior)
                    and EN_REQUEST.match(text[s.end :])
                )
            )
            or ACTOR_CUE[language].search(clean(prior))
            or ACTOR_TAIL[language].match(text, s.end)
            or (
                language == "en"
                and re.search(r"\binclude +$", before)
                and text[s.end : s.end + 2] in ("'s", "’s")
            )
            or PERSON_VERB.match(text[s.end :])
            or (language == "es" and ES_USE_ACTOR.match(text[s.end :]))
            or (language == "sv" and parts == ["hans"] and HANS_SUBJECT.match(text[s.end :]))
            or (
                RELATIVE_VERB.match(text[s.end :])
                and any(
                    v.kind == "DETAIL"
                    and v.end < s.start
                    and RELATIVE_LINK.fullmatch(text[v.end : s.start])
                    for v in found
                )
            )
            or re.search(
                r"\b(?:tell|ask|asked|called|with|by|reach|contact|met|träffade|mötte|email|call|and|or|to|for|named|from|från|och|hos|med|con|a|"
                r"(?:hi|hej|hola|hello|dear|yours|thanks|regards|sincerely|tack|hälsningar|gracias|saludos),?) +$",
                clean(prior),
            )
            or QUOTED_ACTOR.search(before)
        ):
            yield s


# Possession can introduce an age or an inventory. Require an explicit
# following count noun. This never relaxes the minor or date pre-screen.
ES_QUANTITY_LEAD = re.compile(r"\b(?:tengo|tiene|tenía|tienen|tenían) +$", re.I)
ES_COUNT_NOUN = re.compile(
    r" +(?:sillas|mesas|cajas|llaves|paquetes|maletas|libros|cartas|copias|páginas|"
    r"entradas|visitas|solicitudes|carpetas|asientos|bolsas|pedidos|reservas|"
    r"billetes|ejemplares|habitaciones|plazas|piezas|bolígrafos|botellas|fotos|"
    r"prendas|lápices|lámparas|facturas|tazas|mantas|cuadros|boletos|presupuestos)\b",
    re.I,
)


def counted(text, start, end, language):
    return (
        language == "es"
        and ES_QUANTITY_LEAD.search(text[:start])
        and ES_COUNT_NOUN.match(text, end)
    )


def spanish_use(text, start, end):
    return (
        text[start:end] in ("usa", "Usa")
        and ES_USE_LEAD.search(text[:start]) is not None
        and (
            ES_USE.match(text[end:]) is not None
            or (
                text[start:end] == "usa"
                and ES_USE_PRONOUN.search(text[:start]) is not None
                and text[end:].strip() in ("", ".", "?", "!")
            )
        )
    )


def deterministic(text, language="en"):
    if language == "en" and FOOD_ACTOR.search(text):
        raise Reject("ambiguous")
    found = []
    # Resolve the unitless end as soon as its partner is confirmed.
    # A later ID cue must not recategorize the first amount as a code.
    intervals = {main: bare for main, bare, _ in ranges(text)}
    for kind, pattern in COMPILED:
        for match in pattern.finditer(text):
            a, b = match.span("value" if "value" in pattern.groupindex else 0)
            if (
                kind == "PLACE"
                and "local" in pattern.groupindex
                and not LOCAL_CONTEXT[language].fullmatch(match["local"])
            ):
                continue
            if kind == "PLACE" and language == "en" and EN_HOLDER.match(text, b):
                if not text[a].isupper():
                    raise Reject("ambiguous")
                continue
            if kind == "PLACE" and language == "es" and spanish_use(text, a, b):
                continue
            if kind == "ORG":
                for prefix in re.finditer(r"\S+\s+", text[a:b]):
                    token = prefix.group().strip()
                    if clean(token) not in NON_NAME_KEYS or (
                        language == "en" and EN_NAME.fullmatch(clean(token))
                    ):
                        break
                    a = match.start() + prefix.end()
            if kind == "PERSON" and text[a:b] in {"the", "a", "an", "el", "la", "ett", "en"}:
                continue
            if kind == "PERSON" and clean(text[a:b]).endswith("'s"):
                b -= 2
                if b == a or clean(text[a:b]).endswith("'s"):
                    raise Reject("ambiguous")
            if kind == "AGE" and counted(text, a, b, language):
                continue
            if kind == "JOB" and clean(text[a:b]) == "manager":
                continue
            if (
                kind == "DURATION"
                and clean(text[a:b]).startswith(("a ", "an ", "a-", "an-"))
                and any(s.kind == "MONEY" and text[s.end : a] in (" ", "-") for s in found)
            ):
                continue
            if kind == "CONTACT":
                while b > a and text[b - 1] in ".,!?:;)'\"":
                    b -= 1
            if kind == "ETHNICITY" and clean(text[a:b]) == "same" and language != "sv":
                continue
            if kind == "ETHNICITY" and clean(text[a:b]) in {"black", "white", "rom", "same"}:
                if not declared_trait(text, a, b, language, found):
                    continue
            if kind == "AGE" and any(
                s.kind in {"DURATION", "MONEY", "ADDRESS"} and s.start <= a and b <= s.end
                for s in found
            ):
                continue
            if kind == "AGE" and not 18 <= age_number(text[a:b]) <= 120:
                raise Reject("age")
            candidate = Span(a, b, kind)
            # Explicit number roles take precedence over a bare telephone
            # shape only at the same boundaries. Never narrow a contact.
            if kind in {"ACCOUNT", "ID"} and "value" in pattern.groupindex and text[a].isdecimal():
                phone = Span(a, b, "CONTACT")
                if phone in found:
                    found[found.index(phone)] = candidate
                    continue
            if kind == "MONEY":
                add_amount(text, found, candidate)
                if candidate in intervals and candidate in found:
                    add_amount(text, found, intervals[candidate])
            elif not any(candidate.overlaps(s) for s in found):
                found.append(candidate)
    if language == "es":
        for match in TRADE_AT_WORKPLACE.finditer(text):
            for field, kind in (("trade", "JOB"), ("company", "ORG")):
                candidate = Span(*match.span(field), kind)
                if not any(candidate.overlaps(s) for s in found):
                    found.append(candidate)
    for start, end in distinctive_objects(text, language):
        # "den Linds bil" may be a Swedish product expression. Inside
        # a compound surname "van den Linds bil", den belongs to the owner.
        if (
            language == "sv"
            and clean(text[start:end]).startswith("den ")
            and re.search(r"\bvan +$", clean(text[:start]))
        ):
            continue
        candidate = Span(start, end, "DETAIL")
        overlaps = [s for s in found if candidate.overlaps(s)]
        if not overlaps:
            found.append(candidate)
        # A gazetteer hit inside an explicit luggage inscription does
        # not establish where the customer lives. Only promote a whole,
        # exact value. Never consume a direct identifier or an amount.
        elif (
            len(overlaps) == 1
            and overlaps[0].kind in {"PLACE", "PERSON", "DATE"}
            and (label := MARKED[language].fullmatch(candidate.source(text)))
            and (start + label.start("mark"), start + label.end("mark"))
            == (overlaps[0].start, overlaps[0].end)
        ):
            found[found.index(overlaps[0])] = candidate
    if language == "sv":
        # A Swedish employer can be a single compound after a workplace cue.
        for match in SWEDISH_BUSINESS.finditer(text):
            candidate = Span(*match.span("company"), "ORG")
            if not any(candidate.overlaps(s) for s in found):
                found.append(candidate)
        for m in SV_GENITIVE.finditer(text):
            candidate = Span(*m.span(), "PLACE")
            # A full name may include a place-like surname. Never split off
            # the surname and expose the preceding given name.
            if text[: m.start()].endswith("-") or text[m.end() :].startswith("-"):
                raise Reject("ambiguous")
            if any(s.start <= candidate.start and s.end >= candidate.end for s in found):
                continue
            prior = text[: m.start()].rsplit(maxsplit=1)
            if prior and PROPER.fullmatch(prior[-1]) and clean(prior[-1]) not in NON_NAME_KEYS:
                raise Reject("ambiguous")
            for old in list(found):
                if not candidate.overlaps(old):
                    continue
                if old.kind != "PLACE" or old.start < candidate.start or old.end > candidate.end:
                    raise Reject("ambiguous")
                found.remove(old)
            found.append(candidate)
        for m in SV_COMPOUND.finditer(text):
            if not any(
                s.kind == "DETAIL" and s.start <= m.start() and s.end >= m.end() for s in found
            ):
                raise Reject("ambiguous")
    for candidate in exhibit_spans(text, language):
        if not any(candidate.overlaps(s) for s in found):
            found.append(candidate)
    found.extend(proper_names(text, found, language))
    for match in RARE.finditer(text):
        candidate = Span(*match.span(), "DETAIL")
        if not any(candidate.overlaps(s) for s in found):
            found.append(candidate)
    for kind, matcher in (("JOB", TRADES[language]), ("EVENT", OCCASIONS[language])):
        for match in matcher.finditer(text):
            candidate = Span(*match.span("value"), kind)
            if not any(candidate.overlaps(s) for s in found):
                found.append(candidate)
    if found:
        ordinary = ordinary_uses(text, language)
        found = [s for s in found if not literal_use(ordinary, s)]
    return checked(text, sorted(found))
