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
_SHARED_UPPER_ACRONYMS = (
    "ASAP FYI ETA EOD COB TBD TBA RSVP WIP FAQ PDF URL SMS PIN NDA SLA OK OKAY"
)
UPPER_NON_NAMES = {
    "en": frozenset(
        (
            _SHARED_UPPER_ACRONYMS
            + """
TODAY TOMORROW YESTERDAY TONIGHT NOW SOON LATER DIRECTLY IMMEDIATELY URGENT URGENTLY
PLEASE THANKS AGAIN FIRST NEXT HERE THERE BACK ALONE TOGETHER ONCE TWICE
RIGHT AWAY VERY QUITE RATHER PRETTY JUST ONLY EVEN ALSO STILL ALREADY ALWAYS NEVER
PERSONALLY PROMPTLY QUICKLY SHORTLY SEPARATELY PRIVATELY CAREFULLY BRIEFLY POLITELY QUIETLY NICELY CLEARLY
WEEKLY BIWEEKLY MONTHLY QUARTERLY YEARLY ANNUALLY HOURLY NIGHTLY
REGULARLY FREQUENTLY PERIODICALLY OCCASIONALLY ROUTINELY REPEATEDLY CONSTANTLY
"""
        ).split()
    ),
    "sv": frozenset(
        (
            _SHARED_UPPER_ACRONYMS
            + """
IDAG IMORGON IGÅR IKVÄLL IMORSE NU SNART SEN SEDAN SENARE SENAST DIREKT GENAST STRAX SNABBT FORT IGEN TILLBAKA
OMGÅENDE OMEDELBART SNARAST FÖRST NÄSTA HÄR DÄR OCKSÅ GÄRNA TACK SNÄLLA TILLSAMMANS ENSAM SEPARAT PRIVAT PERSONLIGEN
REDAN FORTFARANDE ÄNNU
"""
        ).split()
    ),
    "es": frozenset(
        (
            _SHARED_UPPER_ACRONYMS
            + """
HOY MAÑANA AYER ANOCHE AHORA PRONTO LUEGO DESPUÉS ANTES TARDE TEMPRANO ENSEGUIDA DIRECTO RÁPIDO DESPACIO PRIMERO
YA AÚN TODAVÍA TAMBIÉN TAMPOCO AQUÍ ALLÍ ACÁ ALLÁ GRACIAS INMEDIATAMENTE URGENTEMENTE RÁPIDAMENTE CLARAMENTE
DIRECTAMENTE PERSONALMENTE
"""
        ).split()
    ),
}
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
            or _is_upper_non_name(s.source(text), language)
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


# Lowercase person names in explicit interaction, greeting, field or subject
# contexts. Avoid a name gazetteer so ordinary words stay intact outside
# person slots, while protected modals (may, will) still fail closed.
_LOWER_WORD = r"[^\W\d_]+(?:[-'’][^\W\d_]+)*"
_LOWER_PARTICLE = (
    r"(?:van +(?:den|der|de)|von +der|de +(?:la|las|los)|del|de|van|von|da|di|dos)"
)
_LOWER_FIELD = (
    rf"(?:{NAME_FIELD}|(?:^|[.!?;] +)(?:(?:full +)?name|namn|nombre(?: +completo)?) *: *)"
)
LOWER_NON_NAMES = {
    "en": frozenset(
        """
a an the my your his her its our their this that these those some any no every each either neither both all half such another other others
one two three four five six seven eight nine ten several many few more most much less least next last first second third new old own same
local upper lower front back main head chief senior junior former current outside external internal general public private regional national central
building property customer client member guest human tech technical room lost help et
i me we us you he him she it they them myself yourself himself herself itself ourselves yourselves themselves
someone somebody something anyone anybody anything everyone everybody everything nobody nothing none
who whom whose whoever whomever which what whatever where when why how whether if there here ones
in on at to for from by with without about around before after during until unless since while through over under into onto out off up down away again
despite regardless including excluding except beyond within across among amongst against toward towards upon throughout beneath underneath beside besides unlike via per versus vs plus minus between behind above below near past along amid amidst following considering assuming barring save whereas whereby wherein whereupon wherever however moreover furthermore nonetheless nevertheless therefore thus hence consequently accordingly likewise conversely alternatively
now then later soon today tomorrow yesterday tonight overnight already still yet just only even also too not never always often sometimes maybe perhaps
please yes ok okay thanks sorry and or but nor so because although though as than regarding concerning whenever once twice thrice
upstairs downstairs outside inside indoors outdoors nearby abroad home online offline remotely alone together instead anyway otherwise finally earlier
forthwith nowadays someday sometime anytime everywhere somewhere anywhere nowhere elsewhere forever seldom late early straightaway aloud pronto posthaste
directly personally immediately promptly quickly shortly urgently separately privately carefully briefly politely quietly asap normally usually actually really simply easily
especially specifically explicitly clearly plainly closely kindly openly jointly mutually formally informally verbally orally publicly officially repeatedly recently lately currently previously formerly originally initially eventually suddenly constantly frequently regularly typically generally commonly rarely occasionally fully completely entirely totally partly partially strictly solely purely exactly precisely roughly approximately similarly differently independently obviously apparently evidently presumably supposedly reportedly allegedly effectively essentially basically literally practically ultimately meanwhile thereafter afterward afterwards beforehand almost nearly barely hardly merely truly surely certainly definitely probably possibly likely unlikely properly correctly wrongly safely calmly gently warmly freely willingly gladly happily sadly hopefully thankfully unfortunately fortunately further ahead aside apart forth forward
monday tuesday wednesday thursday friday saturday sunday
january february march april june july august september october november december
unknown missing blank empty omitted redacted withheld listed shown given provided required optional wrong incorrect correct unchanged pending
is am are was were be been being have has had do does did can could should would must shall might
get got let make take send sent give gave keep kept leave left put set go went come came see saw know knew think thought want need try use work wait
pay paid sign signed agree agreed refuse refused accept accepted decline declined reject rejected cancel canceled cancelled
confirm confirmed reply replied respond responded check checked call called ask asked tell told write wrote written read move moved
return returned bring brought hold held show showed include included remove removed delete deleted change changed update updated fix fixed repair repaired replace replaced review reviewed approve approved verify verified
explain explained clarify clarified discuss discussed decide decided arrange arranged schedule scheduled book booked order ordered deliver delivered collect collected pick picked drop dropped open opened close closed lock locked unlock unlocked start started stop stopped finish finished complete completed continue continued follow followed stay stayed meet met
share shared copy copied print printed file filed submit submitted report reported list listed note noted add added cut run ran walk walked drive drove ship shipped pack packed store stored clean cleaned wash washed dry paint painted turn turned pull pulled push pushed lift lifted carry carried pass passed hand handed
reach reached contact contacted email emailed phone phoned message messaged text texted notify notified remind reminded invite invited thank thanked inform informed consult consulted coordinate coordinated speak spoke talk talked chat chatted listen look watch hear heard
find found lose lost break broke damage damaged claim claimed dispute disputed offer offered propose proposed promise promised owe owed charge charged refund refunded reimburse reimbursed
cover covered settle settled negotiate negotiated insist insisted object objected complain complained deny denied admit admitted revoke revoked withdraw withdrew
advise advised proceed proceeded assist assisted help helped resolve resolved handle handled address addressed investigate investigated escalate escalated revert reverted acknowledge acknowledged
opt opted opting opt-out opt-in unsubscribe unsubscribed subscribe subscribed inquire inquired enquire enquired countersign countersigned cosign cosigned co-sign co-signed resign resigned initial initialed initialled mediate mediated arbitrate arbitrated notarize notarized notarise notarised retract retracted redact redacted resubmit resubmitted fax faxed pinged sync synced log logged alert alerted flag flagged step stepped
very quite rather pretty somewhat super ultra mostly scarcely utterly wholly endorse endorsed vouch vouched attest attested concur concurred ratify ratified certify certified validate validated expedite expedited reconcile reconciled archive archived dispatch dispatched rescind rescinded comply complied remit remitted disburse disbursed itemize itemized prioritize prioritized synchronize synchronized annotate annotated collate collated tabulate tabulated adjourn adjourned convene convened debrief debriefed triage triaged remediate remediated rectify rectified toll-free sign-off follow-up check-in wrap-up close-out e-mail cross-check cross-checked doublecheck reverify reverified counteroffer counterclaim prepay prepaid overpay overpaid underpay underpaid backdate postdate unfreeze withhold withheld xerox xeroxed photocopy photocopied shred shredded staple stapled visit visited visiting inspect inspected inspecting weekly biweekly monthly quarterly yearly annually hourly nightly
recheck rechecked double-check reconfirm reconfirmed reconsider reconsidered reopen reopened rebook rebooked reissue reissued resend resent repay repaid recalculate recalculated
act acted apply applied attach attached attend attended avoid avoided begin began build built buy bought purchase purchased choose chose compare compared create created delay delayed describe described determine determined document documented edit edited ensure ensured enter entered estimate estimated evaluate evaluated examine examined exchange exchanged expect expected extend extended fill filled finalize finalized finalise finalised gather gathered issue issued release released process processed record recorded register registered scan scanned upload uploaded download downloaded save saved pause paused resume resumed repeat repeated retry retried attempt attempted manage managed sort sorted organize organized organise organised plan planned reserve reserved load loaded unload unloaded modify modified adjust adjusted amend amended revise revised connect connected disconnect disconnected detach detached exclude excluded mention mentioned state stated specify specified detail detailed outline outlined summarize summarized summarise summarised indicate indicated demonstrate demonstrated prove proved contest contested challenge challenged appeal appealed request requested demand demanded require required prefer preferred recommend recommended suggest suggested disagree disagreed consent consented authorize authorized authorise authorised permit permitted allow allowed forbid forbade block blocked prevent prevented postpone postponed reschedule rescheduled renew renewed terminate terminated end ended apologize apologized apologise apologised guide guided direct directed lead led track tracked monitor monitored audit audited assess assessed measure measured calculate calculated quote quoted credit credited debit debited transfer transferred deposit deposited split divide divided deduct deducted waive waived lodge lodged raise raised refer referred assign assigned delegate delegated fetch fetched place placed obtain obtained acquire acquired receive received locate located discover discovered identify identified recognize recognized recognise recognised remember remembered forget forgot understand understood learn learned learnt believe believed assume assumed suppose supposed guess guessed wonder wondered doubt doubted fear feared worry worried care cared mind minded matter mattered seem seemed appear appeared become became remain remained happen happened occur occurred exist existed fail failed succeed succeeded travel traveled travelled arrive arrived depart departed exit exited live lived reside resided own owned rent rented lease leased sell sold trade traded swap swapped borrow borrowed lend lent loan loaned operate operated install installed setup configure configured reset restart restarted switch switched scratch scratched dent dented crack cracked tear tore stain stained spill spilled spilt misplace misplaced steal stole
able clear sure ready free available broken right good bad better best fine true false full different similar separate
verbal oral printed typed formal informal official complete partial brief short quick prompt immediate urgent direct exact detailed specific explicit prior advance additional extra final initial original revised valid proper due equal fair reasonable mutual joint sole total net gross average standard regular ordinary common usual basic plain raw fresh active invalid void null zero fast hard well long far close wide deep high low left straight enough
support reception management staff billing accounting maintenance security legal admin administration hr finance sales operations dispatch payroll
customs insurance counsel service services housing facilities logistics shipping delivery receiving warehouse office desk engineering police fire medical emergency
campus transit parking housekeeping catering cleaning plumbing heating electrical landscaping repairs warranty claims collections returns refunds
orders bookings reservations scheduling membership registration admissions records compliance audit procurement purchasing inventory stores supply
transport freight mail post courier licensing permits planning inspection inspections testing quality safety health benefits recruiting training
communications marketing press media events community outreach relations team teams committee board council union guild department division branch headquarters hq helpdesk concierge
neighbors neighbours tenants residents owners landlords vendors suppliers contractors clients customers members participants witnesses parties signers
workers employees colleagues coworkers friends parents family folks people guests drivers cleaners movers authorities officials regulators
builders plumbers electricians mechanics doctors nurses lawyers attorneys managers directors supervisors inspectors agents brokers carriers shippers buyers sellers merchants technicians clerks
sir madam owner tenant landlord neighbor neighbour manager director supervisor vendor supplier contractor driver clerk agent broker lawyer attorney doctor nurse
friend colleague partner spouse husband wife mother father mom dad sister brother parent witness buyer seller worker employee plumber electrician mechanic builder inspector technician
caretaker custodian guard officer chief secretary assistant receptionist coordinator accountant adjuster surveyor appraiser sender recipient
person persons individual individuals party representative spokesperson user applicant claimant complainant defendant plaintiff respondent signatory guarantor beneficiary trustee executor assignee holder subscriber passenger visitor caller speaker writer author editor reviewer advisor adviser consultant specialist expert handler operator dispatcher courier porter mover cleaner attendant host cashier teller underwriter examiner investigator mediator arbitrator solicitor barrister notary registrar principal chair chairperson chairman chairwoman president treasurer administrator lead leader boss renter lessee lessor occupant roommate flatmate housemate relative guardian sibling cousin uncle aunt nephew niece son daughter child minor adult
care caution patience attention respect urgency discretion accuracy precision diligence ease speed clarity confidence tact courtesy kindness delight pride relief trust faith peace love prudence skill force honesty candor warmth empathy humility restraint calm firmness openness directness sincerity sensitivity compassion dignity courage integrity pleasure gratitude regret sorrow anger concern doubt surprise hesitation interest enthusiasm effort intent purpose
consensus compromise settlement resolution conclusion conclusions decision decisions accord truce stalemate deadlock closure completion maturity parity quorum threshold milestone target goal peak bottom safety stability confirmation verification clarification explanation documentation authorization authorisation notification certification reimbursement compensation restitution redress remediation acknowledgment acknowledgement instructions suggestions recommendations alternatives options objections updates news word
time money cash card credit debit cheque tape glue water soap oil light heat power paper ink paint wood glass metal plastic fabric cloth wool cotton silk tweed leather stone granite cork
sand snow rain wind ice frost dust dirt mud smoke steam air gas fuel food coffee tea bread rice curry salmon lamb trout haddock fish meat fruit milk sugar salt butter cheese wine beer
evidence proof photos pictures notes details receipts invoices records documents files forms copies numbers dates prices quotes estimates
questions feedback comments messages emails letters calls complaints requests offers proposals terms conditions permission approval consent agreement notice warning
delay delays success failure resistance concerns doubts apologies
account address addresses info information number count body header subject line link url domain site id code reference ref invoice order ticket
parks mills gates bridges hills rivers
period limit capacity gallery payment collector street road avenue floor section area zone policy clause fee charge rate tax cost price amount balance status history access funding program programme scheme application award tone manner words advice discussion conversation answer response statement comment assessment opinion view
""".split()
    ),
    "sv": frozenset(
        """
en ett den det de min mitt mina din ditt dina vår vårt våra hans hennes deras sin sitt sina er ert era denna detta dessa
någon något några ingen inget inga alla båda både annan annat andra varje vilken vilket vilka vem vad var när hur varför om att som
flera flesta färre många olika ny nytt nya gammal gammalt gamla första tredje sista samma gång gånger gången
jag mig du dig han honom hon henne hen vi oss ni dem sig själv själva varandra man
i på till för från med utan vid hos över under efter före innan genom kring bland mellan
och eller men för så eftersom medan trots än
inte aldrig alltid ofta ibland kanske bara redan fortfarande ännu nu då sedan sen snart idag igår imorgon ikväll imorse tillbaka kvar åter här där hit dit bort ut in upp ner av bortom fram hem
först sist tidigare senare numera nyligen faktiskt gärna direkt genast snabbt långsamt fort strax nyss precis exakt visst väl nog ju hemma borta ute inne uppe nere framme igen
tyvärr äntligen dessutom däremot därefter samtidigt plötsligt slutligen annars dock ändå
särskilt speciellt uttryckligen tydligt noga noggrant försiktigt vänligt artigt snällt kort långt sent tidigt högt lågt tyst lugnt öppet hemligt privat separat ensam tillsammans personligen skriftligen muntligen återigen omgående omedelbart snarast ytterligare extra också heller ens knappast verkligen säkert troligen troligtvis möjligen eventuellt naturligtvis självklart givetvis vanligtvis normalt oftast sällan nästan knappt drygt cirka ungefär minst högst åtminstone endast enbart blott huvudsakligen framför främst mest helst hellre snarare tvärtom därför därmed däri därom därtill därvid härför härmed härom härtill efteråt dessförinnan häromdagen mycket lite mer mindre bra bättre bäst dåligt
ja nej tack förlåt snälla okej ok
måndag tisdag onsdag torsdag fredag lördag söndag
januari februari mars april maj juni juli augusti september oktober november december
okänd okänt saknas tom tomt utelämnad oförändrad ej
är var varit blir blev blivit har hade haft kan kunde ska skulle vill ville måste får fick gör gjorde gjort
gå gick komma kom se såg ta tog ge gav få säga sa veta visste tro trodde tycka tyckte tänka tänkte behöva behövde
betala betalade skriva skrev ringa ringde skicka skickade mejla mejlade maila mailade svara svarade fråga frågade be bad
lämna lämnade hämta hämtade flytta flyttade ställa ställde lägga lade hålla höll öppna stänga vänta stanna arbeta jobba bo står stod
hette uppgav läste berättade bekräftade lovade vägrade accepterade avböjde
bekräfta återkom återkomma meddela hör höra kolla kontrollera granska räkna signera godkänna godkänn fortsätt fortsätta hjälp hjälpa lösa lös fixa ordna boka avboka omboka ändra uppdatera spara prata tala kontakta tacka påminna påminn berätta säg skriv svara ring mejla maila skicka dela visa ge ta kom gå se läs vänta stäm förklara föreslå
dubbelkolla motteckna kontrasignera vidarebefordra avvakta återkoppla samordna överklaga bestrida reklamera avsluta påbörja slutföra
väldigt ganska rätt riktigt helt lagom alldeles alltför ytterst synnerligen jätte enkelt smidigt ordentligt e-post vidimera vidimerade arkivera arkiverade eskalera eskalerade stämpla stämplade kvittera kvitterade
noll ett två tre fyra fem sex sju åtta nio tio
support supporten reception receptionen kundtjänst kundtjänsten personal personalen ledning ledningen förvaltning förvaltningen ekonomi säkerhet juridik underhåll städning leverans transport lager kontor kontoret verkstad verkstaden butik butiken styrelse styrelsen förening föreningen kommun kommunen polis polisen banken bolaget företaget teamet huset gruppen familjen
granne grannen grannar grannarna hyresgäst hyresgästen hyresgäster hyresvärd hyresvärden värden ägare ägaren kund kunden kunder kunderna säljare säljaren köpare köparen leverantör leverantören ombud ombudet advokat advokaten kollega kollegor kollegorna vän vänner vännerna familj team chefen föraren chauffören teknikern läkaren mäklaren handläggare handläggaren mottagaren avsändaren vittnet budet bärarna resten anställda
person personen personer kontakt kontaktperson kontaktpersonen individ part användare representant ansvarig
omsorg försiktighet respekt noggrannhet hänsyn
kvittot fakturan brevet svaret meddelandet bilden avtalet utkastet protokollet kontraktet ändringen adressen mejladressen telefonnumret dokumentet förslaget kopian
ritningen räkningen betalningen bokningen leveransen beställningen ersättningen anmälan ordern offerten listan filen länken koden nyckeln lappen blanketten mallen rapporten boken tidningen kartan planen schemat intyg intyget underlaget beslutet beskedet kravet mailet mejlet paketet godset varan varorna sakerna pengarna beloppet summan priset kostnaden skadan felet problemet frågan ärendet numret kontot kortet datumet tiden platsen namnet rummet dörren fönstret bilen cykeln väskan lådan kassen påsen kuvertet
hägg rönn asp alm trast svan örn hök snö regn sand vind järn flinta lax öring brunn backe
""".split()
    ),
    "es": frozenset(
        """
el la los las un una unos unas mi mis tu tus su sus nuestro nuestra nuestros nuestras vuestro vuestra vuestros vuestras
este esta estos estas ese esa esos esas aquel aquella aquellos aquellas algún alguna algunos algunas ningún ninguna
todo toda todos todas otro otra otros otras mismo misma mismos mismas cada ambos ambas cualquiera quien quienes cual cuales
yo me mí tú te ti él ella usted nosotros nosotras nos vosotros vosotras os ellos ellas ustedes se sí le les lo
alguien nadie algo nada qué quién cuál dónde cuándo cómo cuánto cuántos porqué porque
en a al de del con sin por para sobre entre hacia desde hasta ante bajo tras según durante mediante
y e o u pero sino ni que si aunque mientras como pues
no nunca jamás siempre también tampoco todavía aún ya ahora luego después antes pronto tarde temprano ayer hoy mañana anoche aquí allí allá acá cerca lejos arriba abajo dentro fuera adelante atrás junto juntos
primero finalmente entonces además incluso apenas casi quizá quizás acaso solo sólo así directamente personalmente enseguida
inmediato seguido despacio deprisa rápido lento alto bajo claro fuerte suave directo encima aparte debajo enfrente detrás delante poco mucho bastante demasiado tanto
especialmente concretamente expresamente claramente separadamente privadamente brevemente amablemente rápidamente inmediatamente urgentemente recientemente actualmente anteriormente originalmente inicialmente eventualmente repentinamente frecuentemente normalmente generalmente habitualmente raramente completamente totalmente parcialmente exactamente precisamente aproximadamente obviamente aparentemente supuestamente efectivamente básicamente literalmente únicamente solamente simplemente realmente seguramente ciertamente definitivamente probablemente posiblemente
sí gracias perdón favor vale bien mal mejor peor más menos muy
lunes martes miércoles jueves viernes sábado domingo
enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre
desconocido desconocida vacío vacía omitido omitida pendiente igual incorrecto incorrecta correcto correcta
es son era eran fue fueron está están estaba estaban hay había ha han he hemos tengo tiene tienen puedo puede pueden quiero quiere quieren
hacer haz haga dar da dé ver ve vea decir dime dile diga saber poder pueda deber deba ir vaya venir ven venga llegar salir sal salga pasar pasa pase quedar queda quede dejar deja deje llevar lleva lleve traer trae traiga poner pon ponga tomar toma tome pedir pide pida preguntar pregunta pregunte llamar llama llame escribir escribe escriba enviar envía envíe mandar manda mande responder responde responda confirmar confirma confirme aceptar acepta acepte rechazar rechaza rechace pagar paga pague firmar firma firme esperar espera espere trabajar vivir
llamó escribió respondió contestó preguntó avisó confirmó aceptó rechazó negó prometió ofreció insistió dijo
di dio dije vi vio fui tuve tuvo puse puso hice hizo vine vino supe supo pude pudo quise quiso traje trajo dejé dejó envié envió mandé mandó pedí pidió llamé escribí respondí contesté pregunté avisé confirmé acepté rechacé negué prometí ofrecí insistí hablé habló pagué pagó firmé firmó devolví devolvió entregué entregó recogí recogió llevé llevó guardé guardó cambié cambió cancelé canceló arreglé arregló reparé reparó compré compró vendí vendió presté prestó perdí perdió encontré encontró olvidé olvidó pasé pasó quedé quedó salí salió llegué llegó volví volvió abrí abrió cerré cerró tomé tomó usé usó esperé esperó trabajé trabajó viví vivió
avisar avisa avise informar informa informe consultar consulta consulte verificar verifica verifique comprobar comprueba compruebe revisar revisa revise hablar habla hable contar cuenta cuente explicar explica explique aclarar aclara aclare indicar indica indique señalar señala señale resolver resuelve resuelva solucionar soluciona solucione ayudar ayuda ayude continuar continúa continúe seguir sigue siga cancelar cancela cancele devolver devuelve devuelva entregar entrega entregue recoger recoge recoja cambiar cambia cambie actualizar actualiza actualice corregir corrige corrija arreglar arregla arregle reparar repara repare reemplazar reemplaza reemplace reembolsar reembolsa reembolse negociar negocia negocie acordar acuerda acuerde aprobar aprueba apruebe autorizar autoriza autorice gestionar gestiona gestione tramitar tramita tramite coordinar coordina coordine proceder procede proceda actuar actúa actúe volver vuelve vuelva guardar guarda guarde abrir abre abra cerrar cierra cierre buscar busca busque encontrar encuentra encuentre recordar recuerda recuerde olvidar olvida olvide necesitar necesita necesite querer quiera tener tenga recomendar recomienda recomiende aconsejar aconseja aconseje sugerir sugiere sugiera proponer propone proponga ofrecer ofrece ofrezca prometer promete prometa reclamar reclama reclame denunciar denuncia denuncie notificar notifica notifique comunicar comunica comunique contactar contacta contacte atender atiende atienda
soporte recepción administración gerencia dirección mantenimiento seguridad atención facturación contabilidad personal recursos equipo oficina tienda taller banco seguro seguros comunidad urgencias emergencias policía bomberos ventas compras envíos entregas reservas devoluciones reclamaciones incidencias cobros pagos caja centralita portería conserjería secretaría tesorería junta ayuntamiento juzgado comisaría hospital farmacia correos fábrica clínica escuela universidad iglesia
señor señora señorita vecino vecina vecinos vecinas inquilino inquilina propietario propietaria dueño dueña cliente clientes proveedor encargado encargada técnico técnica jefe jefa compañero compañera amigo amiga familia resto grupo
persona personas contacto individuo parte usuario representante responsable
cuidado atención respeto calma paciencia urgencia precisión detalle cuenta dirección correo teléfono número foto copia factura recibo carta nota propuesta oferta presupuesto mensaje borrador contrato acuerdo documento
antelación anticipación prisa claridad frecuencia cortesía varias varios muchas muchos pocas pocos refrendar refrenda refrende reenviar reenvía reenvíe validar valida valide ratificar ratifica ratifique optar opta opte
bastante demasiado súper medio harto avalar avala avale endosar endosa endose archivar archiva archive certificar certifica certifique escalar escala escale liquidar liquida liquide subsanar subsana subsane cofirmar cofirma cofirme co-firmar
mano casa máquina lápiz bolígrafo tinta ordenador computadora tiempo diario menudo veces fondo gusto ciegas solas oscuras salvo medias propósito bordo pie distancia domicilio gritos voces tierra puerta ventana calle plaza mercado estación aeropuerto puerto hotel obra cita reunión llave llaves mesa silla bolsa maleta mochila coche auto moto bici tren bus avión barco trabajo clase curso viaje vuelta regreso salida entrada llegada cierre apertura firma fecha plazo hora día semana noche forma manera modo nivel punto cabo cargo cambio causa falta base fuerza costa través partir pesar raíz fin medio lado caso tema asunto problema error fallo daño precio coste costo importe saldo pago cobro reembolso descuento alquiler renta fianza mudanza tarifa garantía póliza cuota multa deuda lista guía clave código dato datos lugar sitio piso zona ciudad país empresa compañía agencia ley norma regla
castaño arena oliva oro león gallo gato lobo puentes iglesias molinos casas trigo lino toro cuervo canales muros
""".split()
    ),
}
LOWER_FIELD_NON = {
    "en": frozenset(
        "unknown missing blank empty omitted redacted withheld none pending na tbd not no same different unchanged listed shown given provided required optional wrong incorrect correct the a an".split()
    ),
    "sv": frozenset(
        "okänd okänt saknas tom tomt utelämnad oförändrad ingen inget inte ej samma annan annat fel rätt en ett den det".split()
    ),
    "es": frozenset(
        "desconocido desconocida vacío vacía omitido omitida pendiente ninguno ninguna nadie nada no mismo misma otro otra igual incorrecto incorrecta correcto correcta el la un una".split()
    ),
}
LOWER_LABEL_NOUNS = frozenset(
    """
case account acct ref reference order invoice ticket code id no nr number page ward unit room suite apt floor building line ext extension box lot section part step item model version level grade class group phase stage tier zone area sector gate dock bay lane track platform terminal shelf bin row seat table chair desk phone tel cell mobile fax email mail user handle pin key card check cheque policy claim file record form copy doc document bill receipt quote estimate contract agreement
ärende konto faktura referens kod nummer sida rum avdelning våning
caso cuenta factura referencia código número página sala planta piso puerta
""".split()
)
LOWER_CONTACT_LABELS = frozenset(
    """
email e-mail mail phone telephone tel cell mobile fax sms text number nr no contact support helpdesk office desk reception line hotline helpline toll-free switchboard direct ext extension handle user username address whatsapp
telefon mobil mejl epost e-post nummer kontakt kontaktperson
teléfono móvil correo contacto número
""".split()
)
LOWER_LY_NAMES = frozenset(
    """
emily lily lilly kelly molly holly sally billy willy olly polly dolly wally kimberly beverly carly cecily nataly shelly nelly tully sully
ally aly ely everly waverly milly tilly lesly orly lally mcnally brantly marly charly karly neely healy daly keely mcneely
reilly o'reilly scully connolly connelly donnelly
""".split()
)
LOWER_ES_CION_NAMES = frozenset(
    """
ascensión concepción asunción encarnación consolación visitación anunciación presentación
purificación adoración coronación pasión exaltación redención salvación resurrección clemente
""".split()
)
LOWER_MANNER = frozenset({"grace", "hope", "joy"})
LOWER_HEAD_NOUNS = frozenset(
    """
honesty candor clarity directness openness sincerity manner tone words feedback advice discussion conversation answer reply response statement comment comments assessment review opinion view confirmation verification clarification explanation documentation
period department office desk team staff nurse doctor manager room number limit capacity gallery payment collector account address street road lane avenue building house unit floor section area zone policy clause notice form copy file record report fee charge rate tax cost price amount balance status history details info information support service services care help access funding program programme scheme application request approval proposal award
""".split()
)
LOWER_REL_PREV = {
    "en": re.compile(
        r"\b(?:person|people|one|man|woman|clerk|owner|neighbou?r|manager|driver|buyer|seller|tenant|landlord|worker|employee|supplier|vendor|client|customer|agent|contact|friend|colleague|partner|representative|who|whom|that|someone|anyone) +(?:i|we|you|they|he|she) +$",
        re.I,
    ),
    "sv": re.compile(
        r"\b(?:personen|kunden|ägaren|grannen|hyresvärden|hyresgästen|säljaren|köparen|den|någon|vem|som) +(?:jag|vi|du|ni|de|han|hon|hen) +$|\bsom +$",
        re.I,
    ),
    "es": re.compile(r"\b(?:persona|cliente|propietari[oa]|vecin[oa]|quien|que) +$", re.I),
}
LOWER_NOUN_PREV = {
    "en": re.compile(
        r"\b(?:the|an?|my|our|your|his|her|their|this|that|new|old|last|first|direct|phone|voice|text|sample|primary|main|only|spare|missed|return|initial|final|next|who|whom|which|was|were|be|been|being|is|are|am|get|got) +$",
        re.I,
    ),
    "sv": re.compile(
        r"\b(?:en|ett|den|det|de|min|mitt|mina|din|ditt|dina|vår|vårt|våra|hans|hennes|deras|ny|nytt|nya|gamla|första|sista|som) +$",
        re.I,
    ),
    "es": re.compile(
        r"\b(?:el|la|un|una|mi|tu|su|nuestr[oa]|vuestr[oa]|est[ae]|es[ae]|nuev[oa]|viej[oa]|que|quien) +$",
        re.I,
    ),
}
LOWER_CUE = {
    "en": re.compile(
        r"(?:(?:"
        r"(?P<manner>\b(?:speak|spoke|speaking|talk|talked|talking|chat|chatted|chatting) +with)|"
        r"(?P<rel>\b(?:check|checked|checking|checks|confirm|confirmed|confirming|verify|verified|verifying|"
        r"follow(?:ed|ing)? +up|coordinate|coordinated|coordinating|consult|consulted|consulting|"
        r"touch(?:ed|ing)? +base|sync(?:ed|ing)?) +with|"
        r"\b(?:speak|spoke|speaking|talk|talked|talking|write|wrote|writing|reply|replied|replying|reach(?:ed|ing)? +out) +to|"
        r"\b(?:forward(?:ed|ing)?|send(?:ing)?|sent|give|gave|hand(?:ed|ing)?|pass(?:ed|ing)?|deliver(?:ed|ing)?) +"
        r"(?:it|this|that|them|(?:the|this|that|my|our|your|his|her|their|an?) +"
        r"(?:estimate|receipt|invoice|copy|file|document|form|letter|note|message|email|draft|report|photo|picture|quote|offer|proposal|contract|agreement|keys?|package|parcel|envelope|list|details|records?)) +to|"
        r"\b(?:(?:try(?:ing)?|tried|unable) +to|cannot|can['’]t|could(?:n['’]t| +not)|please) +reach)|"
        r"(?P<bare>\b(?:contact(?:ed|ing)?|email(?:ed|ing)?|notify|notified|notifying|remind(?:ed|ing)?|invite[ds]?|inviting|thank(?:ed|ing)?|inform(?:ed|ing)?|message[ds]?|messaging|cc|ask|asked|tell|told|call|called))|"
        r"(?P<greet>(?:^|[.!?] +)(?:hi|hello|hey|dear))"
        rf") +|(?P<field>{_LOWER_FIELD})(?:(?P<fpart>{_LOWER_PARTICLE}) +)?)(?P<word>{_LOWER_WORD})\b",
        re.I,
    ),
    "sv": re.compile(
        r"(?:(?:"
        r"(?P<rel>\b(?:kolla(?:de)?|stäm(?:ma|de)? +av|prata(?:de)?|tala(?:de)?|samordna(?:de)?|rådgör(?:a)?) +med|"
        r"\b(?:skriv(?:a|er)?|skrev|svara(?:de)?) +till|"
        r"\b(?:skicka(?:de)?|mejla(?:de)?|maila(?:de)?) +"
        r"(?:det|den|dem|kvittot|fakturan|brevet|utkastet|avtalet|meddelandet|kopian|bilden|förslaget|dokumentet) +till)|"
        r"(?P<bare>\b(?:kontakta(?:de)?|mejla(?:de)?|maila(?:de)?|ring(?:de)?|meddela(?:de)?|påminn(?:de)?|tacka(?:de)?|fråga(?:de)?|be|bad))|"
        r"(?P<greet>(?:^|[.!?] +)(?:hej|kära))"
        rf") +|(?P<field>{_LOWER_FIELD})(?:(?P<fpart>{_LOWER_PARTICLE}) +)?)(?P<word>{_LOWER_WORD})\b",
        re.I,
    ),
    "es": re.compile(
        r"(?:(?:"
        r"(?P<rel>\b(?:consult(?:a|e|ar|[éeó]|aré)|confirm(?:a|e|ar|[éeó])|comprueb[ae]|comprobar|verifi(?:ca|que|car)|"
        r"habl(?:a|e|ar|[éeó])|coordin(?:a|e|ar)|contact(?:a|e|ar)) +con|"
        r"\b(?:contact(?:a|e|ar)|avis(?:a|e|ar|[éeó])|llam(?:a|e|ar|[éeó])|escrib(?:e|a|ir|[íi]|i[óo])|"
        r"respond(?:e|a|er|[íi]|i[óo])|dile|d[ií]ganle|p[ií]dele|preg[uú]ntale) +a|"
        r"\b(?:mand(?:[éeó]|a|ar)|envi(?:[éeó]|a|ar)|reenvi(?:[éeó]|a|ar)) +"
        r"(?:una?|el|la) +(?:foto|copia|factura|recibo|carta|nota|propuesta|oferta|presupuesto|mensaje|correo|borrador|contrato|acuerdo|documento) +a)|"
        r"(?P<greet>(?:^|[.!?] +|¡ *)(?:hola|estimad[oa]))"
        rf") +|(?P<field>{_LOWER_FIELD})(?:(?P<fpart>{_LOWER_PARTICLE}) +)?)(?P<word>{_LOWER_WORD})\b",
        re.I,
    ),
}
LOWER_SUBJ = {
    "en": re.compile(
        rf"(?:^|[.!?] +)(?P<word>{_LOWER_WORD})(?P<rest>(?: +(?:(?i:{_LOWER_PARTICLE}) +)?{_LOWER_WORD}){{0,2}})"
        r"(?= +(?:called|emailed|messaged|phoned|texted|replied|responded|wrote|asked|told|confirmed|agreed|refused|declined|promised|offered|insisted|objected|complained|denied|admitted|said|says)\b)"
    ),
    "sv": re.compile(
        rf"(?:^|[.!?] +)(?P<word>{_LOWER_WORD})(?P<rest>(?: +(?:(?i:{_LOWER_PARTICLE}) +)?{_LOWER_WORD}){{0,2}})"
        r"(?= +(?:ringde|mejlade|mailade|svarade|skrev|frågade|sa|berättade|bekräftade|lovade|vägrade|accepterade|avböjde)\b"
        r"(?! +(?:jag|vi|du|ni|han|hon|hen|de|man)\b))"
    ),
    "es": re.compile(
        rf"(?:^|[.!?] +|¡ *)(?P<word>{_LOWER_WORD})(?P<rest>(?: +(?:(?i:{_LOWER_PARTICLE}) +)?{_LOWER_WORD}){{0,2}})"
        r"(?= +(?:llamó|escribió|respondió|contestó|preguntó|avisó|confirmó|aceptó|rechazó|negó|prometió|ofreció|insistió|dijo)\b)"
    ),
}
LOWER_SECOND = re.compile(
    rf" +(?:(?P<particle>(?i:{_LOWER_PARTICLE})) +)?(?P<word2>{_LOWER_WORD})\b"
)
LOWER_SECOND_STOP = {
    "en": re.compile(
        r"[.,!?;:]|$|['’]s\b|"
        r" +(?:to|for|about|regarding|concerning|before|after|on|at|in|by|from|with|without|as|if|when|while|whether|because|until|unless|and|or|but|so|that|who|since|during|over|under|through|via|per|"
        r"today|tomorrow|yesterday|tonight|overnight|first|next|soon|later|now|again|directly|personally|asap|please|thanks|here|there|back|too|also|instead|alone|together|offline|online|twice|once|already|still|yet|then|earlier|beforehand|afterwards|afterward|straightaway|pronto|forthwith|posthaste)\b|"
        r" +(?:this|next|last) +(?:morning|afternoon|evening|night|week|month|year|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b|"
        r" +(?:right +(?:now|away|here|there|back|after|before)|as +(?:soon|well|far|long)|at +once|once +(?:more|again)|one +more +time|no +later|any +time|first +thing|real +(?:quick|soon))\b|"
        r" +(?:every|each|all) +(?:day|week|month|morning|afternoon|evening|night|time|hour|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b|"
        r" +the +(?:same|next|following|other|first|last|whole) +(?:day|week|month|morning|afternoon|evening|night|time|hour|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b|"
        r" +(?:very|pretty|rather|quite) +",
        re.I,
    ),
    "sv": re.compile(
        r"[.,!?;:]|$|"
        r" +(?:att|för|om|angående|gällande|kring|före|efter|på|i|vid|från|med|utan|som|när|och|eller|men|så|eftersom|medan|innan|tills|via|"
        r"idag|imorgon|igår|ikväll|imorse|först|snart|sen|sedan|senare|senast|nästa|nu|igen|direkt|genast|strax|fort|snabbt|tyst|lugnt|själv|ensam|tillsammans|tillbaka|kvar|åter|här|där|också|heller|ändå|gärna|snälla|tack|då|nyss|redan|fortfarande|ännu|tidigare|nyligen|omgående|omedelbart|snarast|personligen|separat|privat|skriftligen|muntligen|återigen)\b|"
        r" +i +(?:dag|morgon|går|kväll|morse|eftermiddag|förmiddag|natt|vecka|månad|tid|förväg|stället|person)\b|"
        r" +(?:en|två|flera|varje|nästa|förra) +(?:gång(?: +till)?|gånger|stund|dag|vecka|månad|kväll|morgon|eftermiddag|tid)\b|"
        r" +(?:ett +tag|hela +(?:dagen|veckan|kvällen|tiden)|den(?:na| +här) +(?:vecka|veckan|månad|månaden|gång|gången))\b|"
        r" +på +(?:måndag|tisdag|onsdag|torsdag|fredag|lördag|söndag|morgonen|kvällen|eftermiddagen|plats|telefon)\b|"
        r" +(?:väldigt|mycket|ganska|så) +",
        re.I,
    ),
    "es": re.compile(
        r"[.,!?;:]|$|"
        r" +(?:que|para|sobre|acerca|respecto|antes|después|en|por|de|del|con|sin|como|si|cuando|mientras|hasta|porque|aunque|y|e|o|u|pero|sino|hacia|desde|entre|según|durante|mediante|"
        r"hoy|mañana|ayer|anoche|primero|pronto|luego|ahora|ya|aún|todavía|también|tampoco|aquí|allí|acá|allá|tarde|temprano|enseguida|directo|junto|juntos|despacio|deprisa|rápido|por favor|gracias)\b|"
        r" +(?:est[ae]|es[ae]|el +próxim[oa]|la +próxim[ae]) +(?:mañana|tarde|noche|semana|mes|año|lunes|martes|miércoles|jueves|viernes|sábado|domingo)\b|"
        r" +(?:el|los) +(?:lunes|martes|miércoles|jueves|viernes|sábado|domingo|próxim[oa]|siguiente|mismo|otro|día|mes|año|fin)\b|"
        r" +(?:la|las) +(?:próxima|siguiente|misma|otra|semana|mañana|tarde|noche|hora|vez)\b|"
        r" +(?:un|una) +(?:momento|minuto|segundo|rato|poco|vez|día|semana|hora)\b|"
        r" +(?:otra|una|dos|varias|muchas) +ve(?:z|ces)\b|"
        r" +(?:cada|tod[oa]s? +l[oa]s) +(?:días?|semanas?|mes(?:es)?|mañanas?|tardes?|noches?|ve(?:z|ces)|lunes|martes|miércoles|jueves|viernes|sábado|domingo)\b|"
        r" +(?:ahora +mismo|ya +mismo|cuanto +antes|lo +antes|más +(?:tarde|pronto|adelante|bien)|de +(?:inmediato|nuevo|vez|prisa)|sin +(?:falta|demora)|a +(?:tiempo|menudo))\b|"
        r" +tan +(?:pronto|rápido|rapido|tarde|temprano|bien|mal|claro|urgente|lejos|cerca|solo|sólo|poco|fácil|facil|difícil|dificil|directo|fuerte|suave|lento|deprisa|despacio)\b|"
        r" +muy +",
        re.I,
    ),
}
LOWER_SPAN_BRIDGE = {
    "en": re.compile(r" +(?:the|on|at|by|in|for|before|after|until|from|since) +", re.I),
    "sv": re.compile(r" +(?:den|det|på|i|vid|kl\.?|före|efter|från|till|inom|senast) +", re.I),
    "es": re.compile(
        r" +(?:el|la|los|las|en|a|por|para|antes +de|después +de|desde|hasta) +", re.I
    ),
}
LOWER_COORD_LEAD = {
    "en": re.compile(
        r"\b(?:with|to|contact(?:ed|ing)?|email(?:ed|ing)?|notify|notified|notifying|remind(?:ed|ing)?|invite[ds]?|inviting|thank(?:ed|ing)?|inform(?:ed|ing)?|message[ds]?|messaging|cc|ask|asked|tell|told|call|called|reach|reached) +$",
        re.I,
    ),
    "sv": re.compile(
        r"\b(?:med|till|kontakta(?:de)?|mejla(?:de)?|maila(?:de)?|ring(?:de)?|meddela(?:de)?|påminn(?:de)?|tacka(?:de)?|fråga(?:de)?|be|bad) +$",
        re.I,
    ),
    "es": re.compile(r"\b(?:con|a) +$", re.I),
}
LOWER_COORD = {
    "en": re.compile(rf" +(?:and|or) +(?P<word>{_LOWER_WORD})\b"),
    "sv": re.compile(rf" +(?:och|eller) +(?P<word>{_LOWER_WORD})\b"),
    "es": re.compile(rf" +(?:y|o) +(?P<word>{_LOWER_WORD})\b"),
}
LOWER_TAIL_SKIP = re.compile(r"[-@+/:]|\.[a-z]", re.I)
LOWER_NEXT_WORD = re.compile(rf" +(?P<next>{_LOWER_WORD})\b")
LOWER_DIGIT_TAIL = re.compile(r" +\d")
LOWER_SV_TILL = re.compile(r" +till\b", re.I)
LOWER_CLAUSE_END = re.compile(r"[.,!?;:]|$")
LOWER_EN_CALLED_OBJ = re.compile(
    r" +(?:the|an?|my|our|your|his|her|their|this|that)\b", re.I
)
LOWER_EN_MODAL_TAIL = re.compile(
    r" +(?:i|we|you|they|he|she|it|not|be|have|do|confirm|check|send|reply|pay|sign|ask|tell|call|come|go|need|want|get|take|make|give|leave|keep|return|wait|meet|help|try|use|work)\b",
    re.I,
)
LOWER_EN_RING_TAIL = re.compile(r" +(?:back|up|in|out|me|us|him|her|them|it)\b", re.I)
LOWER_EN_CONTRACTION = re.compile(r"(?:n't|'(?:ve|re|d|ll|m))$")
LOWER_ES_TAN_TAIL = re.compile(
    r" +(?:pronto|rápido|rapido|tarde|temprano|bien|mal|claro|urgente|lejos|cerca|solo|sólo|poco|fácil|facil|difícil|dificil|importante|necesario|grave|seguro|directo|fuerte|suave|alto|bajo|largo|corto|nuevo|viejo|bueno|malo|grande|pequeño|pequeno|mucho|exacto|simple|obvio|cierto|posible|probable|frecuente|reciente|actual|normal|común|comun|raro|serio|justo|libre|listo|abierto|cerrado|lento|deprisa|despacio|seguido|inmediato|amable|breve|atento|encima|abajo|arriba|dentro|fuera)\b",
    re.I,
)


def _strip_lower_possessive(text, start, end, language):
    word = text[start:end]
    if language == "en" and clean(word).endswith("'s"):
        end -= 2
        word = text[start:end]
        if not word or clean(word).endswith("'s"):
            raise Reject("ambiguous")
    return end, word


def _has_adjacent_span(text, raw_end, seen, kinds):
    return any(
        s.kind in kinds and s.start > raw_end and text[raw_end : s.start].isspace() for s in seen
    )


def _has_stop_span(text, raw_end, seen, language, *, coord=False):
    kinds = (
        {"CONTACT", "DATE", "DURATION", "ADDRESS"}
        if coord
        else {"CONTACT", "DATE", "DURATION", "MONEY", "ADDRESS"}
    )
    return any(
        s.kind in kinds
        and s.start > raw_end
        and (
            text[raw_end : s.start].isspace()
            or bool(LOWER_SPAN_BRIDGE[language].fullmatch(text[raw_end : s.start]))
        )
        for s in seen
    )


def _has_colon_contact(text, raw_end, seen):
    if not text.startswith(":", raw_end) or text.startswith("://", raw_end):
        return False
    after = raw_end + 1
    return any(
        s.kind == "CONTACT"
        and s.start >= after
        and all(ch.isspace() for ch in text[after : s.start])
        for s in seen
    )


def _is_non_name_suffix(stem, language):
    if language == "en":
        if stem.endswith("ly") and stem not in LOWER_LY_NAMES:
            return True
        if len(stem) >= 5 and stem.endswith("ify"):
            return True
        if len(stem) >= 6 and stem.endswith("ize"):
            return True
        if (
            len(stem) >= 6
            and stem not in {"clement", "blankenship"}
            and stem.endswith(
                ("tion", "sion", "ment", "ness", "ship", "able", "ible", "ful", "less")
            )
        ):
            return True
        for prefix in ("re-", "co-", "counter-", "double-"):
            if (
                stem.startswith(prefix)
                and stem[len(prefix) :] in LOWER_NON_NAMES["en"]
                and stem[len(prefix) :]
                not in {
                    "wood",
                    "stone",
                    "hill",
                    "park",
                    "mill",
                    "gate",
                    "river",
                    "sand",
                    "snow",
                    "rain",
                    "wind",
                    "frost",
                    "glass",
                    "gold",
                    "salt",
                    "wine",
                    "mills",
                    "parks",
                    "gates",
                    "hills",
                    "rivers",
                }
            ):
                return True
        for prefix in ("co", "re", "counter", "pre", "double", "cross", "mis", "un"):
            if (
                stem.startswith(prefix)
                and len(stem) - len(prefix) >= 4
                and stem[len(prefix) :] in LOWER_NON_NAMES["en"]
            ):
                return True
    elif language == "sv":
        if len(stem) >= 6 and stem.endswith(
            (
                "arna",
                "erna",
                "orna",
                "ligen",
                "mässigt",
                "ningen",
                "ingen",
                "heten",
                "skapen",
            )
        ):
            return True
    elif language == "es":
        if (
            len(stem) >= 6
            and stem not in LOWER_ES_CION_NAMES
            and stem.endswith(("mente", "ción", "sión", "miento"))
        ):
            return True
    return False


def _is_upper_non_name(word, language):
    return len(word) >= 2 and word.isupper() and word in UPPER_NON_NAMES[language]


def _is_non_surname_suffix(stem, language):
    if _is_non_name_suffix(stem, language):
        return True
    if language == "en":
        if (
            len(stem) >= 5
            and stem not in {"clive", "olive", "irving", "henning", "erling", "sterling", "fleming"}
            and stem.endswith(("ing", "ity", "ous", "ive"))
        ):
            return True
    elif language == "sv":
        if len(stem) >= 6 and stem.endswith(("vis", "ande", "ende")):
            return True
    elif language == "es":
        if (
            len(stem) >= 6
            and stem not in {"fernando", "armando", "rolando", "orlando"}
            and stem.endswith(("ando", "iendo"))
        ):
            return True
    return False


def _has_stop_word(text, end, language, *, coord=False):
    nxt = LOWER_NEXT_WORD.match(text, end)
    if not nxt:
        return False
    word = nxt["next"]
    if language == "en" and LOWER_EN_CONTRACTION.search(clean(word)):
        return True
    if len(word) >= 2 and word.isupper():
        stem = clean(word)
        return (
            stem in NON_NAME_KEYS
            or _is_upper_non_name(word, language)
            or (language == "en" and word == "DAILY")
        )
    if not word.islower():
        return False
    stem = clean(word)
    if not coord and stem in LOWER_NON_NAMES[language]:
        return True
    if language == "en":
        return stem.endswith("ly") and stem not in LOWER_LY_NAMES
    if language == "sv":
        return len(stem) >= 6 and stem.endswith(("ligen", "vis", "mässigt"))
    if language == "es":
        return len(stem) >= 7 and stem.endswith("mente")
    return False


def _valid_lower_token(text, start, raw_end, language, seen, *, allow_field=False):
    end, word = _strip_lower_possessive(text, start, raw_end, language)
    if not word or not word.islower() or len(word) < 2:
        return None
    if any(s.start < end and start < s.end for s in seen):
        return None
    colon_contact = _has_colon_contact(text, raw_end, seen)
    if LOWER_TAIL_SKIP.match(text, raw_end) and not colon_contact:
        return None
    stem = clean(word)
    if not allow_field and end == raw_end:
        if colon_contact:
            if stem in LOWER_CONTACT_LABELS:
                return None
        elif stem in LOWER_LABEL_NOUNS and (
            LOWER_DIGIT_TAIL.match(text, raw_end)
            or _has_adjacent_span(text, raw_end, seen, {"ID", "ACCOUNT", "CONTACT"})
        ):
            return None
    if allow_field:
        if stem in LOWER_FIELD_NON[language]:
            return None
        return end, stem
    if language == "en" and LOWER_EN_CONTRACTION.search(stem):
        return None
    if stem in LOWER_NON_NAMES[language] or _is_non_name_suffix(stem, language):
        return None
    if (
        language == "en"
        and stem in {"may", "will"}
        and LOWER_EN_MODAL_TAIL.match(text, raw_end)
    ):
        return None
    return end, stem


def _valid_surname_token(
    text, start, raw_end, language, seen, *, allow_field=False, allow_daily=False
):
    end, word = _strip_lower_possessive(text, start, raw_end, language)
    if not word or len(word) < 2:
        return None
    colon_contact = _has_colon_contact(text, raw_end, seen)
    if LOWER_TAIL_SKIP.match(text, raw_end) and not colon_contact:
        return None
    stem = clean(word)
    if not allow_field and language == "en" and LOWER_EN_CONTRACTION.search(stem):
        return None
    if word.islower():
        if any(s.start < end and start < s.end for s in seen):
            return None
        if allow_field:
            if stem in LOWER_FIELD_NON[language]:
                return None
            return end, stem
        if stem in LOWER_NON_NAMES[language] or _is_non_surname_suffix(stem, language):
            return None
        if end == raw_end:
            if colon_contact:
                if stem in LOWER_CONTACT_LABELS:
                    return None
            elif stem in LOWER_LABEL_NOUNS and (
                LOWER_DIGIT_TAIL.match(text, raw_end)
                or _has_adjacent_span(text, raw_end, seen, {"ID", "ACCOUNT", "CONTACT"})
            ):
                return None
        if (
            language == "en"
            and stem in {"may", "will"}
            and LOWER_EN_MODAL_TAIL.match(text, raw_end)
        ):
            return None
        if language == "es" and stem == "tan" and LOWER_ES_TAN_TAIL.match(text, raw_end):
            return None
        return end, stem
    if PROPER.fullmatch(word):
        if any(s.start < end and start < s.end and s.kind != "PERSON" for s in seen):
            return None
        if not allow_field and end == raw_end and colon_contact and stem in LOWER_CONTACT_LABELS:
            return None
        if not allow_field and (
            stem in NON_NAME_KEYS
            or _is_upper_non_name(word, language)
            or (not allow_daily and end == raw_end and language == "en" and word == "DAILY")
        ):
            return None
        return end, stem
    return None


def lowercase_names(text, found, language):
    result = []
    seen = list(found)

    def at_stop(end, raw_end, allow_field, *, coord=False):
        return bool(
            LOWER_SECOND_STOP[language].match(text, end)
            or (allow_field and LOWER_CLAUSE_END.match(text, raw_end))
            or _has_stop_span(text, raw_end, seen, language, coord=coord)
            or _has_colon_contact(text, raw_end, seen)
            or _has_stop_word(text, end, language, coord=coord)
        )

    def extend(start, end, raw_end, *, allow_field=False, allow_es_de=True, allow_daily=False):
        if end != raw_end:
            return end, raw_end
        if not allow_field and language == "en":
            probe = LOWER_SECOND.match(text, end)
            if probe and probe["particle"] is None:
                _, w2 = _strip_lower_possessive(
                    text, probe.start("word2"), probe.end("word2"), language
                )
                if clean(w2) in LOWER_HEAD_NOUNS:
                    return -1, -1
        candidates = []
        cur_end = end
        for _ in range(2):
            follow = LOWER_SECOND.match(text, cur_end)
            if not follow:
                break
            particle = follow["particle"]
            a2, raw_b2 = follow.span("word2")
            if (
                language == "es"
                and particle is not None
                and not allow_es_de
                and text[a2:raw_b2].islower()
            ):
                break
            token = _valid_surname_token(
                text, a2, raw_b2, language, seen, allow_field=allow_field, allow_daily=allow_daily
            )
            if token is None:
                break
            b2, _ = token
            candidates.append((b2, raw_b2))
            if b2 != raw_b2:
                break
            cur_end = b2
        for cand_end, cand_raw in reversed(candidates):
            if any(
                s.kind == "PERSON" and s.start >= start and s.start < cand_end < s.end
                for s in seen
            ):
                continue
            if at_stop(cand_end, cand_raw, allow_field):
                return cand_end, cand_raw
        return end, raw_end

    def record(span):
        seen[:] = [
            s for s in seen if not (s.kind == "PERSON" and span.start <= s.start and s.end <= span.end)
        ]
        result[:] = [
            s
            for s in result
            if not (s.kind == "PERSON" and span.start <= s.start and s.end <= span.end)
        ]
        result.append(span)
        seen.append(span)

    for match in LOWER_CUE[language].finditer(text):
        groups = match.groupdict()
        allow_field = groups.get("field") is not None
        if groups.get("bare") is not None and LOWER_NOUN_PREV[language].search(
            text[: match.start("bare")]
        ):
            continue
        if (groups.get("rel") is not None or groups.get("manner") is not None) and LOWER_REL_PREV[
            language
        ].search(text[: match.start()]):
            continue
        start, raw_end = match.span("word")
        if (
            language == "en"
            and groups.get("bare") is not None
            and groups["bare"].lower() == "called"
            and LOWER_EN_CALLED_OBJ.match(text, raw_end)
        ):
            continue
        if (
            language == "sv"
            and groups.get("bare") is not None
            and groups["bare"].lower().startswith(("mejla", "maila"))
            and LOWER_SV_TILL.match(text, raw_end)
        ):
            continue
        token = _valid_lower_token(text, start, raw_end, language, seen, allow_field=allow_field)
        if token is None:
            continue
        end, stem = token
        if language == "en" and groups.get("manner") is not None and stem in LOWER_MANNER:
            continue
        span_start = match.start("fpart") if groups.get("fpart") is not None else start
        allow_es_de = not (
            language == "es"
            and groups.get("rel") is not None
            and groups["rel"].lower().startswith("habl")
        )
        end, final_raw = extend(
            span_start,
            end,
            raw_end,
            allow_field=allow_field,
            allow_es_de=allow_es_de,
            allow_daily=groups.get("greet") is not None,
        )
        if end < 0:
            continue
        if groups.get("greet") is not None and not LOWER_CLAUSE_END.match(text, final_raw):
            continue
        record(Span(span_start, end, "PERSON"))

    for match in LOWER_SUBJ[language].finditer(text):
        start, raw_end = match.span("word")
        token = _valid_lower_token(text, start, raw_end, language, seen, allow_field=False)
        if token is None:
            continue
        end, _ = token
        rest = match["rest"]
        if rest:
            if end != raw_end:
                continue
            cur = raw_end
            rest_end = match.end("rest")
            valid = True
            while cur < rest_end:
                step = LOWER_SECOND.match(text, cur)
                if not step or step.end("word2") > rest_end:
                    valid = False
                    break
                a2, raw_b2 = step.span("word2")
                sub = _valid_surname_token(
                    text, a2, raw_b2, language, seen, allow_field=False, allow_daily=True
                )
                if sub is None:
                    valid = False
                    break
                b2, _ = sub
                if b2 != raw_b2 and raw_b2 < rest_end:
                    valid = False
                    break
                end = b2
                cur = raw_b2
            if not valid:
                continue
        record(Span(start, end, "PERSON"))

    for existing in list(seen):
        if existing.kind != "PERSON" or not LOWER_COORD_LEAD[language].search(
            text[: existing.start]
        ):
            continue
        follow = LOWER_COORD[language].match(text, existing.end)
        if not follow:
            continue
        start, raw_end = follow.span("word")
        token = _valid_lower_token(text, start, raw_end, language, seen, allow_field=False)
        if token is None:
            continue
        end, stem = token
        if language == "en" and stem == "ring" and LOWER_EN_RING_TAIL.match(text, raw_end):
            continue
        end, final_raw = extend(start, end, raw_end, allow_field=False, allow_es_de=True)
        if (
            language == "en"
            and end == raw_end
            and len(stem) >= 5
            and stem.endswith("ing")
            and stem
            not in {"irving", "henning", "erling", "sterling", "fleming", "channing", "manning"}
        ):
            continue
        if end < 0 or not at_stop(end, final_raw, False, coord=True):
            continue
        record(Span(start, end, "PERSON"))

    return result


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
    for span in lowercase_names(text, found, language):
        found[:] = [
            s
            for s in found
            if not (s.kind == "PERSON" and span.start <= s.start and s.end <= span.end)
        ]
        found.append(span)
    if found:
        ordinary = ordinary_uses(text, language)
        found = [s for s in found if not literal_use(ordinary, s)]
    return checked(text, sorted(found))
