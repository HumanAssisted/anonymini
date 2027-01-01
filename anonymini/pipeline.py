"""A draft is an in-boundary review aid, never an authorized training copy."""

import re
import secrets
from collections import defaultdict
from datetime import date

from .amounts import corroborate_amounts, offers
from .annotation import _annotate
from .audit import LABEL, residual, validate_envelope
from .descriptions import (
    BY_NOUN,
    DAMAGE_CLAUSE,
    DAMAGE_TAIL,
    DETAIL_LABEL,
    MARKED,
    PRODUCT_HEAD,
    PRODUCT_MODIFIER,
    SELF_DESCRIPTION,
    TAG_SCAN,
    TAG_TAIL,
    UPPER,
    detail_kind,
)
from .references import brands, object_links, ordinary_reference, spans_joined_by_relation
from .rules import (
    ACTOR_CUE,
    ACTOR_TAIL,
    AFTER_OWNER,
    BUILD_FOR,
    CITY,
    CLAUSE_START,
    CONTEXT_PLACES,
    COUNTRIES,
    COUNTRY_NAMES,
    DIRECT_ACTOR,
    DISTRICT,
    DURATION_ID,
    DURATION_RANGE,
    EN_CALENDAR,
    EN_DUAL,
    EN_HOLDER,
    EN_MONTH_USE,
    EN_NAME,
    EN_QUERY,
    EN_REPORTS,
    EN_REQUEST,
    FAMILY_LEAD,
    GROUP,
    HANS_OWNERS,
    HANS_SUBJECT,
    ITEM_REFERENCE,
    LOWER_COORD_LEAD,
    LOWER_ES_TAN_TAIL,
    MONTHS,
    NAME_FIELD,
    NON_NAMES,
    OPENERS,
    ORIGIN_WORD,
    PERSON_VERB,
    PRODUCT_LITERAL,
    PROPER,
    QUOTED_ACTOR,
    STORY_CUE,
    SV_AREA_NOUN,
    SV_LOCAL_GENITIVES,
    SWEDISH_POSSESSION,
    age_number,
    counted,
    deterministic,
    literal_use,
    ordinary_uses,
    role_subject,
    screen_view,
    spanish_use,
)
from .schema import LANGUAGES, Reject, Span, View, checked, clean

# A span crossing one of these cues could reverse intent. Abstain as a unit.
PROTECTED = re.compile(
    r"\b(?:nobody|nothing|none|no one|neither|nor|without|hardly|never|someone|"
    r"\w+n't|reject\w*|cancel\w*|revok\w*|disagree\w*|den(?:y|ied)|"
    r"not|no|never|cannot|can't|won't|don't|didn't|wouldn't|might|maybe|may|could|"
    r"if|unless|but|even|except|perhaps|probably|refus\w*|propos\w*|offer\w*|consent\w*|agree\w*|sign\w*|approv\w*|"
    r"accept\w*|withdr\w*|draft|review\w*|declin\w*|ow(?:e[ds]?|ing)|paid|pay|will|can|"
    r"promis(?:e[sd]?|ing)|lovar|lovat|lovades?|löften?|promet\w*|"
    r"ingen|inget|inga|ingenting|varken|utan|inte|nej|aldrig|vägr\w*|men|om|kanske|förslag\w*|godkän\w*|kan|får|"
    r"föresl(?:å|og|ag)\w*|erbjud\w*|erbjöd\w*|accepter\w*|avböj\w*|bestri[dt]\w*|bestred|återkall\w*|"
    r"utkast\w*|samtyck\w*|betal\w*|skyldig[at]?|underteckn\w*|signer\w*|lovade|"
    r"propon\w*|propus\w*|propuest[ao]s?|ofre(?:c|zc)\w*|ofert[ao]s?|acuerd\w*|"
    r"acord(?:ar\w*|a(?:mos|steis|ste|ban?|bas|ndo|d[oa]s?)|emos|éis|é|ó)|cons(?:ient|int)\w*|"
    r"aprob\w*|aprueb\w*|neg(?:ar\w*|áis|u[ée]\w*|aste(?:is)?|ábamos|a(?:mos|ban?|bas|bais|ndo|d[oa]s?)|ó)|nieg\w*|retir(?:ar\w*|[oaeéó]|[ae]mos|aste|aron|ad[oa]s?)|cancel\w*|revoc\w*|"
    r"pag(?:ar\w*|[oaéó]|as|an|áis|u[ée]\w*|aste(?:is)?|ábamos|a(?:mos|ban?|bas|bais|ndo|d[oa]s?))|"
    r"deb(?:[oe]|es|en|emos|éis|í|ió|imos|ieron|iendo|a[ns]?|amos|áis|id[oa]s?|iste(?:is)?|ía\w*|er\w*)|impugn\w*|reclam\w*|salvo|excepto|"
    r"nadie|nada|ning[uú]n[oa]?|jamás|tampoco|nunca|sin|pero|si|quizá|podría|puedo|puede|acept\w*|recha(?:z\w*|c[ée]\w*)|firm\w*|borrador)\b",
    re.I,
)
# A direct identifier can be longer than a matching telephone or card.
# Never expose either end of a partially recognized code.
IDENTIFIER_HEAD = re.compile(r"[^\W_][-_‐‑/]\Z")
IDENTIFIER_TAIL = re.compile(r"[-_‐‑/][^\W_]")
# These are residual risks even if no model label fired.
RESIDUAL = re.compile(
    r"[@\d$€£¥₹]|https?://|www\.|"
    r"\b(?:routing number|sort code)\b|"
    r"\b(?:only one|sole surviving|one of a kind|känd i(?! (?:förväg|förhand|tid)\b)|"
    r"conocid[oa] en(?! (?:su momento|detalle)\b)|the only(?! (?:way|thing|person|reason|time|day|option|change|offer|one)\b)|"
    r"one and only|the only person who (?:still|ever)|"
    r"den enda|el único|la única)\b",
    re.I,
)
# A description after a recognition cue must have no surviving tail. An
# identified object followed by a precise color or location can still identify.
STORY_REPLACED = re.compile(
    # The code can be supplied in an adjacent sentence. Require an actual
    # ID replacement there, with neither a modifier nor a trailing clue.
    r" +(?:(?:(?:(?:a word I chose|my (?:passphrase|code word|pickup code))\. +it was|"
    r"(?:mitt kodord|min (?:kod|hämtningskod))\. +det var|"
    r"(?:mi palabra clave|mi código de recogida)\. +era) +)?\[ID_[1-9]\d*\]|"
    r"(?:(?:the|den|det|el|la|my|our|min|mitt|vår|vårt|mi|nuestr[oa]) +)?"
    rf"(?:\[{DETAIL_LABEL}\] +(?:{'|'.join(BUILD_FOR.values())}) +\[EVENT_[1-9]\d*\]|"
    rf"\[(?:{DETAIL_LABEL}|(?:EVENT|JOB)_[1-9]\d*)\]"
    r"(?: (?:in|i|en) (?:a city|an urban district|en stad|en stadsdel|una ciudad|un barrio urbano|\[(?:PLACE|CITY|DISTRICT)_[1-9]\d*\]))?))"
    r"\s*(?=[.!?]|$)",
    re.I,
)
# An extra quoted name or a bracketed inscription beside a replacement
# can uniquely identify an object even when the object itself is hidden.
ATTACHED_QUOTE = re.compile(
    rf"""\[{DETAIL_LABEL}\] +(?:["“”«‘']|\((?!(?:not mine|inte min|inte mitt|no es m[ií][oa])\)))""",
    re.I,
)
# A trailing composition phrase may still single out a person or object.
# Abstain instead of guessing how far to extend the detected description.
PARTIAL_DESCRIPTION = re.compile(
    rf"\[{DETAIL_LABEL}\](?:\s+|,\s*)"
    r"(?:of|made\s+(?:of|from|with)|av(?! +misstag\b)|gjor(?:da?|t)\s+(?:av|med|i)|"
    r"hech[ao]s?\s+(?:del?|con|a|en)|(?P<origin>del?))"
    r"\s+(?P<initial>[^\W\d_])",
    re.I,
)
# A tag ending at the noun can leave the most recognizable words exposed.
# Preserve narrow ordinary continuations, including explicitly described damage.
ATTACHED_DETAIL = re.compile(
    rf"\[{DETAIL_LABEL}\](?:,|(?= ))(?P<tail> *"
    r"(?:(?:with|med(?! +bud(?=$|[.,!?;:]))|con) +(?!(?:the rest of|resten av|el resto de|me|you|us|them|mig|dig|oss|dem|usted|él|ella)\b)|"
    r"(?:bearing|inlaid|engraved|embroidered|embroidered with|lined with|crowned with|painted|decorated|"
    r"marked|labelled|labeled|tagged|märkt[at]?|etiketterad[et]?|marcad[ao]|etiquetad[ao]|"
    r"(?:embossed|covered|shaped|carved|stitched|etched|trimmed|adorned|stamped) +(?:with|like|in|by|from|on)|"
    r"(?:graverad|snidad|präglad|formad)\w* +(?:med|av|som|på)|"
    r"broderad\w*|målad\w*|dekorerad\w*|pintad[ao]s?|bordad[ao]s?|grabad[ao]s?|"
    r"que +(?:tienen?|llevan?)) +)[^\W\d_])",
    re.I,
)


# A split inside a modifier can leave a decoration, mark or exact location
# immediately after the replacement. A longer rule match takes precedence.
_DANGLING = re.compile(
    r"(?<!-)\b(?:with|bearing|on|in|along|under|from|of|made|med|på|vid|av|från|i|"
    r"gjor(?:da?|t)|con|de|del|en|bajo|hech[ao]s?)$",
    re.I,
)


def unfinished_object(text):
    for match in ATTACHED_DETAIL.finditer(text):
        phrase = re.split(r"[.,!?;:]", text[match.start("tail") :], maxsplit=1)[0]
        if not DAMAGE_CLAUSE.match(phrase):
            return True
    return False


SPANISH_CITY = {
    "Stockholm": "Estocolmo",
    "London": "Londres",
    "New York": "Nueva York",
    "Göteborg": "Gotemburgo",
}
# A different spelling of the same city must not create another referent.
_CITY_ALIASES = {
    "estocolmo": "stockholm",
    "gothenburg": "göteborg",
    "gotemburgo": "göteborg",
    "mánchester": "manchester",
    "edimburgo": "edinburgh",
    "malaga": "málaga",
    "marsella": "marseille",
    "londres": "london",
    "parís": "paris",
    "köpenhamn": "copenhagen",
    "nueva york": "new york",
}


def genitive_place(word, language):
    if (
        language == "sv"
        and word.endswith("s")
        and word not in CITY
        and word not in DISTRICT
        and (word[:-1] in CITY or word[:-1] in DISTRICT)
    ):
        return word[:-1]
    return None


def place_key(source):
    name = " ".join(clean(source).split())
    return _CITY_ALIASES.get(name, name)


def geographic_parent(source, parent):
    # For adjacent place names, only assert containment if it is known.
    child = place_key(source)
    name = place_key(parent)
    if child in DISTRICT:
        return name == place_key(DISTRICT[child])
    return child in CITY and any(name == place_key(label) for label in COUNTRIES[CITY[child]])


DESCRIPTIONS = {"JOB", "DETAIL", "EVENT"}
DIRECT = {"CONTACT", "ACCOUNT", "ID", "ADDRESS"}
MULTI = {"PERSON", "ORG", "PLACE", "DETAIL", "JOB", "EVENT", "ETHNICITY", "ADDRESS"}
FIXED_PHRASES = {
    "city": ("a larger city in {}", "en större stad i {}", "una ciudad grande de {}"),
    "district": ("a district in {}", "en stadsdel i {}", "un barrio de {}"),
    "area": ("an urban district", "en stadsdel", "un barrio urbano"),
    "broad": ("a city", "en stad", "una ciudad"),
}


FUNCTION_WORDS = set(
    """
a an the in or and my your his her our their by of i we you it at on is was with through to for from as
el la los las un una de en por para a al mi tu yo es su lo que con del nuestro nuestra vuestro vuestra nuestros nuestras vuestros vuestras
en ett jag det den för med som min din hans hennes vår vårt våra deras er ert era sitt och mitt ditt vi att du på är hos
""".split()
)


PREFIXES = {clean(word) for word in NON_NAMES} | FUNCTION_WORDS


# A phone's parentheses and a signed amount may be meaningful. Keep
# structural delimiters outside other predictions, including quoted names.
EDGE = '.,;:!?¿¡"“”«» \t'
DELIMITERS = EDGE + "()"


# Recover the object of a clause when the model includes the actor
# and action in its prediction. Keep the possessive on the object so
# object_links can retain its wording and resolve it from the speaker.
# A quoted direct object still has an actor and an action. Consume the
# opening delimiter here so DETAIL refinement starts at the actual noun.
_OBJECT_LEAD = r"""(?:[("“”«‘'] *){0,3}"""
CLAIM_INTRO = {
    "en": re.compile(
        r"^(?:(?:i|you|we|they|she|he) +)?(?:left|kept|gave|sent|loaned|lent|"
        r"borrowed|packed|carried|stored|took|returned|lost|found|brought|dropped|sold|"
        r"bought|saw|want|need|forgot)(?: +(?:me|her|him|you|us|them))? +"
        rf"{_OBJECT_LEAD}(?=(?:my|your|his|her|our|their|the|a|an|this|that|another) +|(?-i:[{UPPER}]))",
        re.I,
    ),
    "sv": re.compile(
        r"^(?:(?:jag|vi|du|de|hon|han|ni) +)?(?:lämnade|behöll|gav|skickade|lånade|"
        r"packade|bar|ställde|tog|hämtade|tappade|hittade|köpte|såg|glömde)"
        r"(?: +(?:jag|vi|du|de|hon|han|ni))?(?: +(?:mig|dig|er|oss|dem))? +"
        rf"{_OBJECT_LEAD}(?=(?:min|din|mitt|ditt|sin|sitt|hans|hennes|vår[ta]?|deras|er[ta]?|den|det|en|ett) +|(?-i:[{UPPER}]))",
        re.I,
    ),
    "es": re.compile(
        r"^(?:(?:yo|tú|ell[ao]s?|él|nosotr[oa]s|vosotr[oa]s|usted(?:es)?) +)?(?:(?:me|te|se|le|nos|os|les|lo|la|los|las) +){0,2}"
        r"(?:(?:dej|guard|envi|prest|llev|encontr|compr|olvid)(?:é|aste(?:is)?|ó|amos|aron)|"
        r"(?:devolv|perd)(?:í|iste(?:is)?|ió|imos|ieron)|d(?:i|iste(?:is)?|io|imos|ieron)|"
        r"traj(?:e|iste(?:is)?|o|imos|eron)|v(?:i|iste(?:is)?|io|imos|ieron)) +"
        rf"{_OBJECT_LEAD}(?=(?:a|al|(?:mi|tu|su|nuestr[oa]|vuestr[oa]|es[aeo]|est[aeo]|la|una)s?|el|los|un|unos) +|(?-i:[{UPPER}]))",
        re.I,
    ),
}


CLAIM_LEAD = {
    lang: re.compile(
        rf"""^[.,;:!?¿¡"“”«» \t()'‘’]*(?:(?:{words})\b[.,;:!?¿¡"“”«» \t()'‘’]+){{0,5}}""", re.I
    )
    for lang, words in {
        "en": "and|then|that|but|so|or|because|when|as|the|later|yesterday|today|first|finally",
        "sv": "att|men|och|eller|då|som|när|igår|idag|sedan|senare|därefter|först",
        "es": "que|pero|y|cuando|entonces|lo|al|ayer|hoy|después|luego|primero|finalmente",
    }.items()
}


def prefix_name(token, language):
    return token == "Hans" or (
        language == "en" and token[:1].isupper() and EN_NAME.fullmatch(clean(token))
    )


def ordinary_noun(prior, word):
    return word in {"den", "page", "bill", "rose"} and re.search(
        r"\b(?:the|this|that|an?|another|my|our|your|his|her|their) +(?:(?:final|next|last|new|old|first|previous|unpaid|original|red|white|pink|front|back|total) +)?$",
        prior,
    )


def calendar_use(text, a, b):
    """Use the same context for a single predicted name and a later alias."""
    before, after = clean(text[:a]), clean(text[b:])
    if clean(text[a:b]) in {"may", "will"} and re.match(r" +(?:i|we|you|they|he|she|it)\b", after):
        return True
    if clean(text[a:b]) == "will" or EN_REPORTS.match(text[b:]):
        return False
    return bool(
        EN_CALENDAR.search(before)
        or EN_MONTH_USE.match(text, b)
        or re.match(
            r" +(?:or|and|until|through|to) +(?:january|february|march|april|may|june|july|august|september|october|november|december)\b",
            after,
        )
        and re.search(r"\b(?:was|is|for|from|between|by) +$", before)
    )


def refine(text, s, language=None):
    """Advance offsets when trimming. Searching again can hit an earlier letter."""
    a, b = s.start, s.end
    claim = CLAIM_INTRO[language or "en"]
    if s.kind in {"PERSON", "ORG", "PLACE", "JOB", "EVENT", "DETAIL"}:
        # A quote or a leading conjunction can place the verb after
        # the first model token. Keep words outside the real object.
        lead = CLAIM_LEAD[language or "en"].match(text[a:b])
        if lead and claim.match(text[a + lead.end() :]):
            a += lead.end()
    if s.kind in {"PERSON", "ORG", "PLACE", "JOB", "EVENT", "DETAIL"} and (
        action := claim.match(text[a:])
    ):
        if b <= a + action.end():
            return None
        if s.kind != "DETAIL":
            raise Reject("meaning")
    if s.kind in {"PERSON", "PLACE", "ORG"}:
        for part in re.finditer(r"\S+\s+", text[a:b]):
            token = part.group().strip().rstrip(".")
            if (
                s.kind == "PERSON"
                and (
                    prefix_name(token, language)
                    or FAMILY_LEAD.match(text, a, b)
                    or (
                        language == "en"
                        and token[:1].isupper()
                        and EN_DUAL.fullmatch(token)
                        and not (
                            token in {"May", "Will"}
                            and EN_QUERY.search(text[: s.start + part.end()])
                            and EN_REQUEST.match(text, b)
                        )
                    )
                )
            ) or (
                s.kind in {"PLACE", "ORG"}
                and token in {"El", "La", "Las", "Los", "De", "Del", "Den"}
                and text[s.start + part.end() : b][:1].isupper()
            ):
                break
            if clean(token) not in PREFIXES:
                break
            a = s.start + part.end()
        # Trimming a model prefix can expose a second possible action.
        pos = a + len(text[a:b]) - len(text[a:b].lstrip(DELIMITERS))
        if pos > a or a > s.start:
            if action := claim.match(text[pos:]):
                if b <= pos + action.end():
                    return None
                raise Reject("meaning")
    if s.kind == "CONTACT":
        # A detector may extend a phone number onto an adjacent preposition.
        prefix = re.match(r"(?:at|to|on|på|till|al|a) +(?=[+\d(])", text[a:b], re.I)
        if prefix:
            a += prefix.end()
    punctuation = EDGE if s.kind == "CONTACT" else DELIMITERS
    if s.kind == "DETAIL":
        punctuation += "'‘’"
    leading = punctuation.lstrip(".,") if s.kind == "MONEY" else punctuation
    while a < b and text[a] in leading:
        a += 1
    while a < b and text[b - 1] in punctuation:
        b -= 1
    if s.kind == "PERSON" and clean(text[a:b]).endswith("'s"):
        b -= 2
        if b == a or text[b - 1] in DELIMITERS or clean(text[a:b]).endswith("'s"):
            raise Reject("ambiguous")
    if s.kind == "DETAIL":
        if intro := claim.match(text[a:b]):
            a += intro.end()
        if PRODUCT_HEAD.match(text[b:]) and (product := PRODUCT_MODIFIER.fullmatch(text[a:b])):
            a += product.start("mark")
        elif year := re.fullmatch(r"(?:(?:the|år|el) +)?((?:19|20)\d\d)", text[a:b], re.I):
            return Span(a + year.start(1), b, "DATE")
        if mark := re.match(r"(?:med|with|con) +(?=\w)", text[a:b], re.I):
            if re.match(
                r"[^\W\d_]*(?:fläckar|stains?|scratches|manchas?|arañazos)\b",
                text[a + mark.end() : b],
                re.I,
            ):
                a += mark.end()
        # Keep attribution and the action outside the object description.
        manner = re.match(
            r"(?:who (?:repaired|fixed|restored)|som (?:lagade|reparerade|renoverade)|"
            r"que (?:reparó|arregló|restauró)) +(?=\w)",
            text[a:b],
            re.I,
        )
        if manner:
            a += manner.end()
        after = re.search(
            r" +(?:across|beside|behind|outside|inside|under|near) +"
            r"(?:our|their|my|your|her|his|the)$",
            text[a:b],
            re.I,
        )
        if after and re.match(r" +[^\W\d_]", text[b:]):
            b = a + after.start()
    if s.kind == "DETAIL" and (damage := DAMAGE_TAIL.search(text[a:b])):
        b = a + damage.start()
    if (
        s.kind == "DETAIL"
        and text[a:b].endswith(" back")
        and not re.search(r"\b(?:the|its|a|my|your|her|his|their|on) back$", text[a:b], re.I)
        and re.search(
            r"\b(?:want|need|bring|take|send|give|get|return)\w*\b[^.!?]{0,48}$", text[:a], re.I
        )
    ):
        b = a + len(text[a : b - len(" back")].rstrip())
    if s.kind == "DETAIL":
        # Trimming a trailing clause can expose a comma or closing quote.
        b = a + len(text[a:b].rstrip(punctuation))
    value = text[a:b]
    if (
        s.kind == "PERSON"
        and language == "en"
        and value.islower()
        and ordinary_noun(clean(text[:a]), value)
    ):
        return None
    if s.kind == "PERSON" and language == "sv" and (value == "Hans" or value.startswith("Hans ")):
        before = text[:a].rstrip()
        if CLAUSE_START.search(before) and not hans_actor(text, a + 4):
            raise Reject("ambiguous")
    if s.kind == "PERSON" and language == "en" and value[:1].isupper() and EN_DUAL.fullmatch(value):
        if calendar_use(text, a, b):
            return None
        return Span(a, b, s.kind)
    if s.kind == "PERSON" and prefix_name(value, language):
        if value == "Hans" and language == "sv" and SWEDISH_POSSESSION.match(text, b):
            # A capitalized owner and a given name can coincide.
            raise Reject("ambiguous")
        return Span(a, b, s.kind)
    if not any(c.isalnum() for c in value) or set(clean(value).split()) <= FUNCTION_WORDS:
        return None
    if s.kind in {"PERSON", "ORG"} and clean(value) in PREFIXES:
        return None
    # A calendar guess must not consume a request for permission.
    if clean(value) == "may" and re.match(r" +(?:i|we|you|they|he|she)\b", clean(text[b:])):
        return None
    if s.kind == "PERSON" and clean(value) == "tal" and re.match(r" +vez\b", clean(text[b:])):
        return None
    if s.kind in {"JOB", "DETAIL", "EVENT", "ETHNICITY"} and clean(value) in {
        "aged",
        "age",
        "edad",
        "ålder",
        "years old",
        "år",
        "åring",
        "años",
    }:
        return None
    if s.kind in {"DATE", "DURATION", "DETAIL", "EVENT"} and clean(value) in {
        "another",
        "more",
        "additional",
        "more time",
        "next week",
        "next month",
        "weekday",
        "weekend",
        "weekdays",
        "weekends",
        "after work",
        "tomorrow",
        "yesterday",
        "today",
        "tonight",
        "nästa vecka",
        "i dag",
        "idag",
        "i morgon",
        "imorgon",
        "helg",
        "helgen",
        "vardagar",
        "helger",
        "hoy",
        "mañana",
        "ayer",
        "fin de semana",
        "fines de semana",
        "entre semana",
        "la semana que viene",
        "la próxima semana",
        "day",
        "dag",
        "día",
        "week",
        "vecka",
        "semana",
        "year",
        "år",
        "año",
    }:
        return None
    return Span(a, b, s.kind)


# A day before "may" needs a year to distinguish it from "15 may refuse".
# Do not relax the auxiliary-verb guard on ambiguous bare phrases.
MAY_DATE = re.compile(
    r"(?:may +(?:\d{4}|\d{1,2}(?:st|nd|rd|th)?(?:,? +\d{4})?)|\d{1,2} +may,? +\d{4}|\d{1,2}(?:st|nd|rd|th)? +of +may(?:,? +\d{4})?)"
)


def protected(value, kind):
    normalized = clean(value)
    return PROTECTED.search(normalized) and not (kind == "DATE" and MAY_DATE.fullmatch(normalized))


# A proper noun after "from" or "to" may name a person, firm, event
# or place. A positive role cue or a mapped location is stronger evidence.
NAME_INTRO = re.compile(
    rf"{NAME_FIELD}$|"
    r"\b(?:my name is|jag heter|me llamo|dear|hello|hi|hej|hola|sincerely|"
    r"mr|mrs|ms|dr|herr|fru|señor|señora)[.,]? +$"
)
AMBIGUOUS_PREPOSITION = re.compile(
    r"\b(?:to|from|for|in|by|från|hos|till|för|vid|en|de|a|con|desde) +$"
)


def can_relabel(text, seed, proposal, language=None):
    """Only resolve identical offsets, never merge actors or narrow protection."""
    value = seed.source(text)
    if seed.kind == "DETAIL":
        return proposal.kind in DESCRIPTIONS and not GROUP.fullmatch(value)
    if seed.kind == "PLACE":
        value = name_key(value)
        return (
            proposal.kind == "ORG"
            and value not in CITY
            and value not in DISTRICT
            and value not in COUNTRY_NAMES
            and not genitive_place(value, language)
        )
    if seed.kind != "PERSON" or proposal.kind not in {"ORG", "PLACE", "EVENT", "JOB"}:
        return False
    before = clean(text[: seed.start])
    if (
        NAME_INTRO.search(before)
        or language
        and (ACTOR_TAIL[language].match(text, seed.end) or ACTOR_CUE[language].search(before))
        or language == "en"
        and EN_HOLDER.match(text, seed.end)
        or language == "sv"
        and clean(value).endswith("s")
        and SWEDISH_POSSESSION.match(text, seed.end)
    ):
        return False
    return bool(
        AMBIGUOUS_PREPOSITION.search(before) or (" " in value and proposal.kind in {"ORG", "JOB"})
    )


# Preserve a leading function word when the rest of the prediction
# exactly matches an independently detected, same-type fact.
_FACT_PREFIX = re.compile(r"(?:on|in|for|of|at|i|på|under|vid|en|de|por|durante) +", re.I)


def preserve_action(text, prediction, actions):
    if prediction.kind not in {"PERSON", "ORG", "PLACE", "JOB", "EVENT", "DETAIL"}:
        return prediction
    a, b = prediction.start, prediction.end
    for action in actions:
        start, end = action.span("verb")
        if a >= end or b <= start:
            continue
        if text[a:start].strip(DELIMITERS):
            raise Reject("conflict")
        a = action.start("actor")
        if b <= a:
            return None
    return Span(a, b, prediction.kind)


def combine(text, seeds, predictions, *, language=None):
    """A neural guess can add coverage, never cancel an existing detector."""
    merged = list(checked(text, seeds))
    actions = list(DIRECT_ACTOR[language].finditer(text)) if predictions and language else []
    for raw in checked(text, predictions):
        candidate = preserve_action(text, raw, actions)
        if candidate is None:
            continue
        pred = refine(text, candidate, language)
        if pred is None:
            continue
        overlaps = [s for s in merged if s.overlaps(pred)]
        if (
            language == "sv"
            and len(overlaps) == 1
            and overlaps[0].kind == "PERSON"
            and pred.kind == "PERSON"
            and pred.start < overlaps[0].start
            and pred.end == overlaps[0].end
            and clean(text[pred.start : overlaps[0].start]).strip() in {"de la", "från"}
            and CLAUSE_START.search(text[: pred.start])
        ):
            continue
        if any(s.start <= pred.start and pred.end <= s.end and s.kind in DIRECT for s in overlaps):
            continue
        if (
            language
            and len(overlaps) == 1
            and overlaps[0].kind == "DETAIL"
            and MARKED[language].fullmatch(overlaps[0].source(text))
        ):
            # Protect both the item category and the separate damage claim.
            if overlaps[0].start <= pred.start and pred.end <= overlaps[0].end:
                continue
            raise Reject("conflict")
        if (
            len(overlaps) == 1
            and pred.kind in {"AGE", "MONEY", "DURATION", "DATE"}
            and pred.kind == overlaps[0].kind
            and pred.end == overlaps[0].end
            and pred.start < overlaps[0].start
            and _FACT_PREFIX.fullmatch(text[pred.start : overlaps[0].start])
        ):
            continue
        # The renderer verifies that any Swedish reflexive prefix is
        # actually preserved. Screen the rest before combining proposals.
        part = pred.source(text)
        word, space, rest = part.partition(" ")
        if language == "sv" and pred.kind == "DETAIL" and space and clean(word) == "sin":
            part = rest
        if protected(part, pred.kind):
            raise Reject("meaning")
        # A neural tag alone cannot establish a sensitive demographic attribute.
        if pred.kind == "ETHNICITY" and not any(s.kind == "ETHNICITY" for s in overlaps):
            pred = Span(pred.start, pred.end, "DETAIL")
        if not overlaps:
            merged.append(pred)
            continue
        if len(overlaps) == 1 and overlaps[0].start == pred.start and overlaps[0].end == pred.end:
            seed = overlaps[0]
            if can_relabel(text, seed, pred, language):
                merged[merged.index(seed)] = pred
            continue
        if any(s.start <= pred.start and pred.end <= s.end for s in overlaps):
            continue
        # A family label describes an actor. Keep nearby actions separate.
        if any(s.kind == "DETAIL" and GROUP.fullmatch(s.source(text)) for s in overlaps):
            raise Reject("conflict")
        # A broad prediction must never fuse independent references.
        if (
            len(overlaps) == 1
            and pred.kind in MULTI
            and all(s.kind not in DIRECT for s in overlaps)
            # A longer phrase can refine a description or extend one name.
            # It must not absorb a person into an organization or an event.
            and all(
                s.kind == pred.kind or (s.kind in DESCRIPTIONS and pred.kind in DESCRIPTIONS)
                for s in overlaps
            )
            and all(pred.start <= s.start and pred.end >= s.end for s in overlaps)
        ):
            for s in overlaps:
                merged.remove(s)
            merged.append(pred)
            continue
        # A model can absorb adjacent punctuation, e.g. the final period of a URL.
        remainder = list(pred.source(text))
        for s in overlaps:
            for i in range(max(pred.start, s.start), min(pred.end, s.end)):
                remainder[i - pred.start] = " "
        if any(ch.isalnum() for ch in remainder):
            raise Reject("conflict")
    # Restore only a linking preposition immediately before a separately
    # covered date or location, even if both spans came from the tagger.
    ordered = sorted(merged)
    for i, (left, right) in enumerate(zip(ordered, ordered[1:], strict=False)):
        if (
            left.kind != "DETAIL"
            or right.kind not in {"PLACE", "DATE"}
            or not text[left.end : right.start].isspace()
        ):
            continue
        link = re.search(r" +(?:from|in|on|från|i|på|vid|de|del|en)$", left.source(text), re.I)
        if link and link.start():
            stem = left.source(text)[: link.start()].rstrip(DELIMITERS)
            end = left.start + len(stem)
            if stem and not any(s.start < left.end and end < s.end for s in seeds):
                ordered[i] = Span(left.start, end, left.kind)
    return checked(text, ordered)


def term_stem(word, language):
    word = clean(word).removesuffix("'s")
    # The same disclosure can differ only by grammatical gender or number.
    if language == "sv" and word.endswith(("ska", "skt")):
        return word[:-1]
    if language == "es" and word.endswith(
        (
            "vasca",
            "vasco",
            "kurda",
            "kurdo",
            "turca",
            "turco",
            "peruana",
            "peruano",
            "sueca",
            "sueco",
            "española",
        )
    ):
        return word[:-1]
    return word


def corroborate(view, groups, literals):
    """Look for names and identifying terms repeated across separate paragraphs.

    Reuse unambiguous known place or organization spans. For an otherwise
    unexplained proper noun appearing mid-sentence across turns, withhold the
    term with a local detail label without guessing the person's identity.
    """
    # Do not expose a private term as a language/product, or turn the
    # language into an alias for a person elsewhere in the same view.
    if literals:
        for turn, spans in zip(view.turns, groups, strict=True):
            allowed = ordinary_uses(turn.text, view.language)
            for match in NAME_PART.finditer(turn.text):
                if not any(
                    term_stem(part, view.language) in literals for part in match.group().split("-")
                ):
                    continue
                # A repeated unmarked device can be mentioned without
                # another owner or predicate. Still reject any collision
                # with a private mention, even on a different turn.
                item = PRODUCT_LITERAL.fullmatch(match[0]) and (
                    ITEM_REFERENCE[view.language].search(turn.text[: match.start()])
                    or view.language == "sv"
                    and re.match(r":(?:n|en|et)\b", turn.text[match.end() :])
                )
                if (match.span() not in allowed and not item) or any(
                    span.start < match.end() and match.start() < span.end for span in spans
                ):
                    raise Reject("ambiguous")
    # A single paragraph can repeat a location in another sentence.
    if len(view.turns) == 1 and not any(s.kind == "PLACE" for s in groups[0]):
        return
    roles = defaultdict(set)
    occurrences = defaultdict(list)
    people = set()
    for i, (turn, spans) in enumerate(zip(view.turns, groups, strict=True)):
        for s in spans:
            value = clean(s.source(turn.text))
            if s.kind == "PERSON":
                people.update(value.removesuffix("'s").split())
            elif s.kind in {"PLACE", "ORG"}:
                if s.kind == "PLACE":
                    value = name_key(value)
                    value = genitive_place(value, view.language) or value
                if len(view.turns) > 1 or value in (
                    SV_LOCAL_GENITIVES if view.language == "sv" else CONTEXT_PLACES
                ):
                    roles[value].add(s.kind)
        for m in PROPER.finditer(turn.text):
            word = clean(m.group()).removesuffix("'s")
            if literals and term_stem(word, view.language) in literals:
                continue
            if len(word) < 4 or word in PREFIXES or PROTECTED.search(word):
                continue
            start = m.start()
            stop = m.end() - (2 if clean(m.group()).endswith("'s") else 0)
            if any(start < span.end and span.start < stop for span in spans):
                continue
            middle = not CLAUSE_START.search(turn.text[:start])
            occurrences[word].append((i, start, stop, middle))
    for word, hits in occurrences.items():
        stem = genitive_place(word, view.language)
        if stem and "PLACE" in roles.get(stem, ()) and word not in roles:
            if (
                stem in people
                or word in people
                or stem in SV_LOCAL_GENITIVES
                and any(SWEDISH_POSSESSION.match(view.turns[i].text, end) for i, _, end, _ in hits)
            ):
                raise Reject("ambiguous")
            word = stem
        if word in people or (view.language == "sv" and word + "s" in people):
            continue
        if len(roles[word]) > 1:
            raise Reject("ambiguous")
        if roles[word]:
            kind = next(iter(roles[word]))
        elif len({i for i, _, _, mid in hits if mid}) >= 2:
            kind = "DETAIL"
        else:
            continue
        for idx, start, stop, _ in hits:
            groups[idx].append(Span(start, stop, kind))
    for spans in groups:
        spans.sort()


def name_key(value):
    """Normalize internal spaces for matching without changing source offsets."""
    return " ".join(clean(value).split())


# An s at the end of a given name is common. Only infer a genitive from a
# marked name in possessive context and an independent mention of its stem.
def hans_actor(text, end):
    return HANS_SUBJECT.match(text[end:]) or PERSON_VERB.match(text[end:])


# Link a whole surname with its particles, for example "van den Berg".
# A second full name with that surname makes the short form ambiguous.
FAMILY_NAME = re.compile(
    r"(?!van |von |de |del )\S+(?: (?!van |von |de |del )\S+)? (?P<family>(?:van(?: den| der| de)?|von(?: der)?|de(?: la| las| los)?|del) \S+)"
)


def aliases(view, groups):
    """Only propagate *person* aliases. A job or article must not become an alias."""
    people = defaultdict(set)
    values = set()
    possessives = set()
    prefixes = PREFIXES - {"hans"}
    if view.language == "en":
        prefixes = {
            x
            for x in prefixes
            if not (EN_NAME.fullmatch(x) or (EN_DUAL.fullmatch(x) and not PROTECTED.fullmatch(x)))
        }
    for turn, spans in zip(view.turns, groups, strict=True):
        for span in spans:
            if span.kind != "PERSON":
                continue
            name = name_key(span.source(turn.text)).removesuffix("'s")
            if not name or name.endswith("'s"):
                raise Reject("ambiguous")
            values.add(name)
            if (
                view.language == "sv"
                and name.endswith("s")
                and SWEDISH_POSSESSION.match(turn.text, span.end)
            ):
                possessives.add(name)

    mentions = set(values)
    if view.language == "sv":
        mentions.update(clean(m.group()) for t in view.turns for m in PROPER.finditer(t.text))
    families = set()
    for name in values:
        # Bind compound surnames to the same actor as the full name
        # before a Swedish possessive can create a second identity.
        actor = name[:-1] if name in possessives and name[:-1] in values else name
        if matched := FAMILY_NAME.fullmatch(actor):
            family = matched["family"]
            # A genitive can be the only occurrence of the full name.
            # A surname in running text might have no independent seed.
            if actor in possessives and (
                family[:-1] in values or family.rsplit(" ", 1)[-1][:-1] in mentions
            ):
                family = family[:-1]
            families.add(family)
            people[family].add(actor)
    stems = set()
    genitives = {}
    for name in values:
        if name in possessives and name[:-1] in families:
            people[name].update(people[name[:-1]])
            continue
        if name in families:
            continue
        parts = name.split()
        actor = name
        if view.language == "sv" and name.endswith("s") and (len(parts) > 1 or name in possessives):
            stem = parts[-1][:-1]
            if len(stem) >= 3 and stem not in PREFIXES and stem in mentions:
                if name not in possessives:
                    raise Reject("ambiguous")
                stems.add(stem)
                if len(parts) == 1:
                    genitives[name] = stem
                    continue
                if name[:-1] in values:
                    actor = name[:-1]
                    people[name].add(actor)
                people[stem].add(actor)
        if len(parts) > 1:
            for index, part in enumerate(parts):
                if part in {"de", "del", "la", "van", "von", "der", "da", "dos", "di"} or (
                    0 < index < len(parts) - 1 and part in {"el", "las", "los", "den"}
                ):
                    continue
                # A dotted initial is not evidence for the S. in "U.S.".
                stem = part.rstrip(".")
                if len(stem) > 1 and stem not in prefixes and not PROTECTED.fullmatch(stem):
                    people[part].add(actor)
    # Wait for full names before resolving “Anna”, “Anna Lind” and “Annas”.
    for name, stem in genitives.items():
        people.setdefault(stem, {stem})
        people[name].update(people[stem])
    # A multi-word span whose first token is lowercase and already maps to
    # multiple participants must never bypass ambiguity checks by inventing a
    # new full name (including mixed-case or ALL-CAPS continuations).
    def first_word_lower(raw):
        tokens = raw.split()
        return bool(tokens) and tokens[0].islower()

    cased_values = {
        name_key(span.source(turn.text)).removesuffix("'s")
        for turn, spans in zip(view.turns, groups, strict=True)
        for span in spans
        if span.kind == "PERSON" and not first_word_lower(span.source(turn.text))
    }
    for turn, spans in zip(view.turns, groups, strict=True):
        for span in spans:
            if span.kind != "PERSON":
                continue
            raw = span.source(turn.text)
            if not first_word_lower(raw):
                continue
            name = name_key(raw).removesuffix("'s")
            parts = name.split()
            if (
                len(parts) > 1
                and name not in cased_values
                and len(people.get(parts[0], set()) - {name}) > 1
            ):
                raise Reject("ambiguous")
    known = (values | set(people)) - prefixes
    if not known:
        return people
    ordered = sorted(known, key=lambda x: (-len(x), x))
    optional_s = r"(?P<suffix>s)?" if view.language == "sv" else ""
    phrase = re.compile(
        r"(?<!\w)(?P<name>"
        + "|".join(
            " +".join(re.escape(part).replace("'", "['’]") for part in name.split())
            for name in ordered
        )
        + ")"
        + optional_s
        + r"(?!\w)",
        re.IGNORECASE,
    )
    upper_tokens = {
        token
        for turn, spans in zip(view.turns, groups, strict=True)
        for span in spans
        if span.kind == "PERSON"
        for token in span.source(turn.text).split()
        if token.isupper()
    }
    for turn, spans in zip(view.turns, groups, strict=True):
        for match in phrase.finditer(turn.text):
            raw_name = match["name"]
            if (
                raw_name == "PIN"
                and raw_name not in upper_tokens
                and not (
                    LOWER_COORD_LEAD[view.language].search(turn.text[: match.start()])
                    or QUOTED_ACTOR.search(clean(turn.text[: match.start()]))
                    or PERSON_VERB.match(turn.text[match.end() :])
                )
            ):
                continue
            key = name_key(raw_name)
            if (
                view.language == "es"
                and key == "tan"
                and LOWER_ES_TAN_TAIL.match(turn.text, match.end())
                and not LOWER_COORD_LEAD["es"].search(turn.text[: match.start()])
            ):
                continue
            if (
                view.language == "en"
                and EN_DUAL.fullmatch(key)
                and calendar_use(turn.text, match.start(), match.end())
            ):
                # "from April to June" can be a transfer between people
                # after one was introduced as an actor. Do not guess.
                if re.search(
                    r"\b(?:sent|forwarded|transferred|handed|paid|passed|delivered)\b[^.!?]{0,48}\bfrom +(?:[a-z]+ +to +)?$",
                    clean(turn.text[: match.start()]),
                ):
                    raise Reject("ambiguous")
                continue
            if view.language == "en" and match["name"].islower():
                prior = clean(turn.text[: match.start()])
                if (
                    (key == "al" and re.search(r"\bet +$", prior))
                    or (
                        key == "min"
                        and re.search(
                            r"\b(?:a|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty|per|few|\d+) +$",
                            prior,
                        )
                    )
                    or ordinary_noun(prior, key)
                ):
                    continue
            if view.language == "sv" and key == "bo" and match["name"].islower():
                continue
            if view.language == "sv" and key == "hans":
                before = turn.text[: match.start()].rstrip()
                if match["name"].islower():
                    continue
                if not hans_actor(turn.text, match.end()):
                    if CLAUSE_START.search(before):
                        if not (
                            SWEDISH_POSSESSION.match(turn.text, match.end())
                            or HANS_OWNERS.match(turn.text, match.end())
                        ):
                            raise Reject("ambiguous")
                        continue
                    if SWEDISH_POSSESSION.match(turn.text, match.end()):
                        raise Reject("ambiguous")
            if view.language == "sv" and match["suffix"]:
                if not SWEDISH_POSSESSION.match(turn.text, match.end()):
                    raise Reject("ambiguous")
                people[name_key(match.group())].update(people.get(key, {key}))
            candidate = Span(*match.span(), "PERSON")
            matches = [v for v in spans if candidate.overlaps(v)]
            if not matches:
                spans.append(candidate)
                continue
            if len(matches) != 1:
                raise Reject("ambiguous")
            overlap = matches[0]
            if (
                overlap.kind == "PERSON"
                and candidate.start <= overlap.start
                and overlap.end <= candidate.end
            ):
                # A single first or last name can be expanded to a known full name.
                spans[spans.index(overlap)] = candidate
            elif not (overlap.start <= candidate.start and candidate.end <= overlap.end):
                # A partial match could leave one part of the known alias visible.
                raise Reject("ambiguous")
            elif (
                overlap.kind not in DIRECT | {"PERSON"}
                and (candidate.start, candidate.end) == (overlap.start, overlap.end)
                and key in known
            ):
                # A surname can also be a place or a company. Only override a
                # guess with positive evidence of a person. Otherwise withhold.
                if (
                    view.language == "sv"
                    and overlap.kind in {"ORG", "PLACE"}
                    and key in stems
                    and (
                        (key not in CITY and key not in DISTRICT)
                        or (overlap.kind == "ORG" and key in CONTEXT_PLACES)
                    )
                    and len(people[key]) == 1
                ):
                    spans[spans.index(overlap)] = candidate
                else:
                    raise Reject("ambiguous")
        spans.sort()
        checked(turn.text, spans)
    return people


def calendar(value):
    iso = re.fullmatch(r"\d{4}[-/.](\d{1,2})[-/.]\d{1,2}", value)
    month = (
        int(iso.group(1))
        if iso
        else next(
            (i for i, names in enumerate(MONTHS, 1) if re.search(r"\b(?:" + names + r")\b", value)),
            0,
        )
    )
    if 1 <= month <= 12:
        return ("JAN_APR", "MAY_AUG", "SEP_DEC")[(month - 1) // 4]
    if re.fullmatch(r"(?:19|20)\d{2}", value):
        return "YEAR"
    return "TIME" if ":" in value else "DAY"


def calendar_day(value):
    """Resolve only complete, unambiguous dates. Never guess a numeric locale."""
    iso = re.fullmatch(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", value)
    if iso:
        year, month, day = map(int, iso.groups())
    else:
        month = next(
            (i for i, names in enumerate(MONTHS, 1) if re.search(r"\b(?:" + names + r")\b", value)),
            None,
        )
        numbers = re.findall(r"\d+", value)
        if not month or len(numbers) != 2 or len(numbers[1]) != 4:
            return None
        day, year = map(int, numbers)
    try:
        return date(year, month, day)
    except ValueError:
        raise Reject("date") from None


def duration(value):
    for label, cue in (
        ("SECONDS", r"second|sekund|segundo"),
        ("MINUTES", r"minut"),
        ("HOURS", r"hour|timm|hora"),
        ("DAYS", r"day|dag|día"),
        ("WEEKS", r"week|veck|semana"),
        ("MONTHS", r"month|månad|mes"),
        ("YEARS", r"year|år|año"),
    ):
        if re.search(cue, value):
            return label
    return "INTERVAL"


class Renderer:
    def __init__(self, view, groups):
        self.index = LANGUAGES.index(view.language)
        self.people = aliases(view, groups)
        self.links = object_links(view, groups)
        self.ids = defaultdict(dict)
        self.places = set()
        self.product_names = set()
        self.days = {}
        self.risks = set()
        self.source = clean(" ".join(t.text for t in view.turns))
        for turn, spans in zip(view.turns, groups, strict=True):
            for span in spans:
                value = clean(span.source(turn.text))
                if span.kind == "DATE" and (day := calendar_day(value)):
                    self.days[value] = day
                if span.kind == "PLACE":
                    surface = name_key(value)
                    self.places.add(place_key(genitive_place(surface, view.language) or surface))
                if (
                    span.kind == "DETAIL"
                    and PRODUCT_HEAD.match(turn.text[span.end :])
                    and (product := PRODUCT_MODIFIER.fullmatch(span.source(turn.text)))
                    and product.start("mark") == 0
                ):
                    self.product_names.add(value)
                if span.kind in DESCRIPTIONS | {"ETHNICITY", "AGE", "ORG", "ADDRESS"}:
                    self.risks.add(span.kind)
        self.distinguish_cities = len(self.places.intersection(CITY)) > 1
        self.distinguish_districts = len(self.places.intersection(DISTRICT)) > 1
        self.links.update(offers(view, groups))
        self.ranks = {v: i for i, v in enumerate(sorted(set(self.days.values())), 1)}
        if len(self.risks & DESCRIPTIONS) >= 2 and len(self.risks) >= 4:
            raise Reject("recognition")

    def replace(self, kind, original, following=""):
        value = clean(original)
        if kind != "CONTACT" and protected(value, kind):
            raise Reject("meaning")
        if kind == "DETAIL" and GROUP.fullmatch(value):
            kind = "GROUP"
        elif kind == "DETAIL":
            kind = detail_kind(original, LANGUAGES[self.index])
        suffix = ""
        if kind == "EVENT" and LANGUAGES[self.index] == "es":
            # "al" and "del" contain the article that otherwise stays
            # inside a masculine event span. Use the same identity for both.
            value = re.sub(r"^el +(?=(?:festival|desfile|carnaval) +(?:de |del ))", "", value)
        if kind == "PERSON":
            if value.endswith("'s"):
                suffix = original[-2:]
                original = original[:-2]
            value = name_key(original)
            if not value or value.endswith("'s"):
                raise Reject("ambiguous")
            names = self.people.get(value, set())
            if len(names) > 1:
                raise Reject("ambiguous")
            if names:
                value = next(iter(names))
        if kind == "PLACE":

            def lookup(key):
                return FIXED_PHRASES[key][self.index]

            # Possession depends on the spelling in the text, not the
            # canonical alias (“Londres” ends in s even though “London” does not).
            value = name_key(original)
            stem = genitive_place(value, LANGUAGES[self.index])
            if (
                LANGUAGES[self.index] == "sv"
                and value.endswith("s")
                and (value in CITY or value in DISTRICT)
                and SV_AREA_NOUN.match(following)
            ):
                stem = value
            if stem:
                if len(self.places) > 1:
                    raise Reject("ambiguous")
                return "stadsdelens" if stem in DISTRICT else "stadens"
            value = place_key(original)
            broaden = bool(self.risks) or len(self.places) > 1
            if value in DISTRICT and self.distinguish_districts:
                kind = "DISTRICT"
            elif value in CITY and self.distinguish_cities:
                kind = "CITY"
            elif value in DISTRICT:
                parent = DISTRICT[value]
                if (
                    broaden
                    or clean(parent) in self.source
                    or any(
                        city == clean(parent) and alias in self.source
                        for alias, city in _CITY_ALIASES.items()
                    )
                ):
                    return lookup("area")
                if LANGUAGES[self.index] == "es":
                    parent = SPANISH_CITY.get(parent, parent)
                return lookup("district").format(parent)
            elif value in CITY:
                country = COUNTRIES[CITY[value]][self.index]
                if broaden:
                    return lookup("broad")
                return lookup("city").format(country).replace(" de el ", " del ")
        if kind == "MONEY":
            raise Reject("amount")  # All financial spans must be resolved by position.
        if kind == "AGE":
            n = age_number(value)
            if not 18 <= n <= 120:
                raise Reject("age")
            band = "18-29" if n < 30 else "30-49" if n < 50 else "50-69" if n < 70 else "70+"
            return "[ADULT]" if len(self.risks) > 1 else f"[AGE_{band}]"
        if kind == "DATE":
            if value in self.days:
                if len(self.ranks) > 1:
                    return f"[DATE_ORDER_{self.ranks[self.days[value]]}]"
                value = self.days[value].isoformat()
            kind = "DATE_" + calendar(value)
        if kind == "DURATION":
            kind = "DURATION_" + duration(value)
            if interval := DURATION_RANGE.fullmatch(original):
                unit = clean(interval["unit"])
                return (
                    self._numbered(kind, interval["left"] + unit)
                    + interval["link"]
                    + self._numbered(kind, interval["right"] + unit)
                )
        return self._numbered(kind, value) + suffix

    def _numbered(self, kind, value):
        table = self.ids[kind]
        number = table.setdefault(value, len(table) + 1)
        return f"[{kind}_{number}]"

    def render(self, text, spans, turn_index=0):
        return self.render_with_replacements(text, spans, turn_index)[0]

    def render_with_replacements(self, text, spans, turn_index=0):
        parts = []
        replacements = []
        copied = []
        # A generated place after Spanish "de" expresses origin. Never exempt
        # a matching phrase copied from the input or a composition cue.
        destinations = set()
        shift = 0
        offset = 0
        previous_place = None
        for s in checked(text, spans):
            if s.kind == "DETAIL" and _DANGLING.search(s.source(text)):
                raise Reject("recognition")
            if s.kind in {"ACCOUNT", "ID", "CONTACT"} and (
                IDENTIFIER_TAIL.match(text, s.end) or IDENTIFIER_HEAD.search(text, 0, s.start)
            ):
                raise Reject("residual")
            if (
                s.kind == "DURATION"
                and DURATION_RANGE.fullmatch(s.source(text))
                and DURATION_ID.search(text[: s.start])
            ):
                raise Reject("residual")
            copied.append(text[offset : s.start])
            replacement = self.links.get((turn_index, s))
            if replacement is None:
                kind = s.kind
                if kind == "DETAIL":
                    if ORIGIN_WORD.fullmatch(s.source(text)):
                        kind = "ORIGIN"
                    elif SELF_DESCRIPTION.search(text[: s.start]):
                        kind = "SELF_DESCRIPTION"
                    elif clean(s.source(text)) in self.product_names:
                        kind = "PRODUCT_NAME"
                replacement = self.replace(kind, s.source(text), text[s.end :])
            else:
                # Swedish reflexive "sin" is copied verbatim. It coincides
                # with a Spanish negation cue. Check everything we remove.
                hidden = s.source(text)
                first, space, rest = hidden.partition(" ")
                if (
                    LANGUAGES[self.index] == "sv"
                    and s.kind == "DETAIL"
                    and space
                    and clean(first) == "sin"
                    and replacement.startswith(first + space)
                ):
                    hidden = rest
                if protected(hidden, s.kind):
                    raise Reject("meaning")
            if (
                s.kind == "PLACE"
                and LANGUAGES[self.index] == "sv"
                and replacement in {"stadens", "stadsdelens"}
                and (
                    not text[: s.start].strip()
                    or text[: s.start].rstrip().endswith((".", "!", "?"))
                )
            ):
                replacement = replacement.capitalize()
            if s.kind == "PLACE" and previous_place and copied[-1].isspace():
                if not geographic_parent(previous_place, s.source(text)):
                    raise Reject("ambiguous")
                replacement = ("in ", "i ", "en ")[self.index] + replacement
            previous_place = s.source(text) if s.kind == "PLACE" else None
            if s.kind == "PLACE" and LANGUAGES[self.index] == "es":
                destinations.add(s.start + shift)
            shift += len(replacement) - (s.end - s.start)
            replacements.append(replacement)
            parts.extend((copied[-1], replacement))
            offset = s.end
        copied.append(text[offset:])
        parts.append(copied[-1])
        if any(RESIDUAL.search(piece) for piece in copied):
            raise Reject("residual")
        result = "".join(parts)
        if (
            unfinished_object(result)
            or ATTACHED_QUOTE.search(result)
            or any(
                not m["origin"]
                # Swedish "de" isn't an origin preposition. An actual
                # Spanish "de" must introduce a known replacement.
                or (
                    not (LANGUAGES[self.index] == "sv" and clean(m["origin"]) == "de")
                    and m.start("initial") not in destinations
                )
                for m in PARTIAL_DESCRIPTION.finditer(result)
            )
            or any(not STORY_REPLACED.match(result, m.end()) for m in STORY_CUE.finditer(result))
        ):
            raise Reject("recognition")
        # Generic detector tags are useful in the review queue. A final
        # draft must have a defensible, more informative replacement.
        if any(label.startswith("[DETAIL_") for label in replacements):
            raise Reject("unsupported_detail")
        return result, replacements


NAME_PART = re.compile(r"[^\W\d_]+(?:[-’'][^\W\d_]+)*")


def check_actor_changes(view, groups, displaced):
    """A wider role or organization may have absorbed a person candidate.

    Permit the same wider label or a fully protected contact. Withhold a
    separate, unexplained mention rather than expose it or invent an actor.
    """
    if not displaced:
        return
    for turn, spans in zip(view.turns, groups, strict=True):
        for match in NAME_PART.finditer(turn.text):
            value = clean(match.group())
            word = value.removesuffix("'s")
            if word not in displaced and view.language == "sv" and word.endswith("s"):
                word = word[:-1]
            if word not in displaced:
                continue
            end = match.end() - (2 if value.endswith("'s") else 0)
            cover = next((s for s in spans if s.start <= match.start() and end <= s.end), None)
            if cover is None or (
                cover.kind not in DIRECT
                and (cover.kind, clean(cover.source(turn.text))) not in displaced[word]
            ):
                raise Reject("ambiguous")


# Some common requests start with a verb which is also a name. Only ignore
# the neural *single-word* hypothesis in an explicit imperative construction.
# A separate actor mention can still protect it via the view's alias pass.
_IMPERATIVE = {
    "en": re.compile(
        r"^(?:Park +(?:the|your|my|our) +(?:(?:delivery|rental|moving|company|work|family) +)?"
        r"(?:car|truck|van|trailer|vehicle|bike|bicycle|motorcycle|scooter)\b|"
        r"(?:Wade|Look|Sort|Read|Work) +through +(?:the|these|those|your|my|our) +[a-z])"
    ),
    "sv": re.compile(r"^Lova +(?:mig +)?att +(?:du|ni|vi) +[a-zåäö]"),
}


# Unmodified common damage describes the complaint. Longer distinguishing
# phrases are still subject to the full detection and rendering policy.
_DAMAGE_WORDS = {
    "en": {"dent", "scratch", "stain", "crack", "tear", "damage"},
    "sv": {
        "buckla",
        "bucklan",
        "repa",
        "repan",
        "fläck",
        "fläcken",
        "spricka",
        "sprickan",
        "skada",
        "skadan",
    },
    "es": {"abolladura", "arañazo", "mancha", "grieta", "daño"},
}


def grammatical_use(text, span, language):
    # Model spans align to whole words. A partial person fragment from
    # a custom detector could otherwise expose the rest of a surname.
    a, b = span.start, span.end
    if span.kind == "PERSON" and (
        a and text[a - 1 : a + 1].isalpha() or b < len(text) and text[b - 1 : b + 1].isalpha()
    ):
        raise Reject("invalid_spans")
    if span.kind == "AGE" and counted(text, span.start, span.end, language):
        return True
    if (
        span.kind in {"PERSON", "ORG"}
        and language in {"es", "sv"}
        and CLAUSE_START.search(text[: span.start])
        and OPENERS[language].fullmatch(clean(span.source(text)))
        and (
            ACTOR_TAIL[language].match(text, span.end)
            or language == "es"
            and clean(span.source(text)) in {"porque", "porqué"}
            and text[span.end :].startswith(" ")
            or language == "sv"
            and re.match(
                r" +(?:har|hade|blev|är|var|vill|ville|kom|måste|ska|skulle|kan|kunde|får|fick|kräver|behöver|säger|sa)\b",
                text[span.end :],
                re.I,
            )
            or language == "sv"
            and clean(span.source(text)) == "från"
            and FAMILY_LEAD.match(text[span.end :].lstrip(" "))
        )
    ):
        return True
    if (
        language == "es"
        and span.kind in {"PLACE", "PERSON", "ORG"}
        and spanish_use(text, span.start, span.end)
    ):
        return True
    if span.kind in {"PERSON", "ORG"} and role_subject(text, span, language):
        return True
    if span.kind == "DETAIL" and span.source(text) in _DAMAGE_WORDS[language]:
        return True
    if (
        span.kind == "PERSON"
        and span.start == 0
        and span.end == text.find(" ")
        and language in _IMPERATIVE
        and _IMPERATIVE[language].match(text)
    ):
        return True
    if span.kind in {"DETAIL", "ETHNICITY", "JOB"}:
        if language == "sv" and clean(span.source(text)) in {"han", "hon", "hen"}:
            return bool(re.match(r" +som +\w", text[span.end :], re.I))
        if language == "en" and span.source(text) in {"Polish", "polish"}:
            # A request to polish a surface, not evidence of origin.
            return bool(
                re.match(r" +(?:the|our|your|my|these|those) +[a-z]", text[span.end :])
                and (
                    not text[: span.start]
                    or re.search(
                        r"(?:[.!?]|\b(?:please|to|could you)) +$", text[: span.start], re.I
                    )
                )
            )
    if language == "es" and span.kind in {"ETHNICITY", "DETAIL", "JOB"}:
        # Keep the predicate in an indirect statement. No title-case names.
        return span.source(text) in {
            "estorban",
            "faltan",
            "sobran",
            "molestan",
            "funcionan",
            "necesitan",
            "cuestan",
            "sirven",
            "llegan",
            "quedan",
            "pagan",
            "cobran",
        } and bool(re.search(r"\bque +$", text[: span.start]))
    return False


def joined_nouns(text, predictions):
    """Recover a known hyphenated common noun split into conflicting BIO tags."""
    if len(predictions) < 2 or "-" not in text:
        return predictions
    for match in re.finditer(r"\b[^\W\d_]+(?:-[^\W\d_]+)+\b", text):
        if clean(match[0]) not in BY_NOUN:
            continue
        noun = Span(*match.span(), "DETAIL")
        pieces = [s for s in predictions if s.overlaps(noun)]
        if (
            len(pieces) >= 2
            and pieces[0].start == noun.start
            and pieces[-1].end == noun.end
            and any(s.kind == "DETAIL" for s in pieces)
            and all(s.kind in {"DATE", "EVENT", "JOB", "DETAIL"} for s in pieces)
            and all(
                text[left.end : right.start] in {"", "-"}
                for left, right in zip(pieces, pieces[1:], strict=False)
            )
        ):
            predictions = sorted([s for s in predictions if s not in pieces] + [noun])
    return predictions


def owner_names(view, groups):
    """Use weak person evidence only when there is no established object mark."""
    matcher = AFTER_OWNER.get(view.language)
    if matcher is None:
        return
    marks = brands(view, groups)
    for turn, spans in zip(view.turns, groups, strict=True):
        text = turn.text
        for m in matcher.finditer(text):
            value = clean(m["value"])
            s = Span(*m.span("value"), "PERSON")
            # Leave exact brand mentions to the object resolver, which
            # substitutes an established reference or abstains on a conflict.
            if (
                value not in PREFIXES
                and value not in marks
                and not any(s.overlaps(v) for v in spans)
                and not literal_use(ordinary_uses(text, view.language), s)
            ):
                spans.append(s)
        spans.sort()


def detect(view, detector):
    screen_view(view)
    groups = []
    displaced = defaultdict(set)
    literals = set()
    for turn in view.turns:
        text = turn.text
        seeds = deterministic(text, view.language)
        extra = [] if detector is None else checked(text, detector.detect(text))
        ordinary = ordinary_uses(text, view.language)
        literals.update(
            term_stem(text[start:end], view.language)
            for start, end in ordinary
            if " " not in text[start:end]
        )
        extra = [
            s
            for s in joined_nouns(text, extra)
            if not literal_use(ordinary, s)
            and not grammatical_use(text, s, view.language)
            and not ordinary_reference(text, s, view.language)
            and not spans_joined_by_relation(text, seeds, s, view.language)
        ]
        if view.language == "sv":
            # A relative clause can turn an apparent job into an action.
            extra = [
                s
                for s in extra
                if not (
                    s.kind in DESCRIPTIONS
                    and clean(s.source(text)) in {"driver", "leder", "äger", "sköter", "arbetar"}
                    and re.search(r"\b(?:som|vi|de|jag|han|hon) +$", clean(text[: s.start]))
                )
            ]
        spans = combine(text, seeds, extra, language=view.language)
        for seed in seeds:
            if seed.kind != "PERSON":
                continue
            cover = next(s for s in spans if s.start <= seed.start and seed.end <= s.end)
            if cover.kind == "PERSON":
                continue
            for part in NAME_PART.findall(seed.source(text)):
                word = clean(part).removesuffix("'s")
                if len(word) > 1 and word not in PREFIXES:
                    displaced[word].add((cover.kind, clean(cover.source(text))))
        groups.append(spans)
    owner_names(view, groups)
    corroborate(view, groups, literals)
    if len(groups) > 1:
        corroborate_amounts(view, groups)
    check_actor_changes(view, groups, displaced)
    return groups


def draft(view: View, detector=None, *, output_mode="replace"):
    """Process one whole view. Opt-in annotations contain original sensitive text."""
    if type(output_mode) is not str or output_mode not in ("replace", "annotate"):
        raise Reject("arguments")
    if output_mode == "replace":
        return _trace_draft(view, detector)[0]

    result, groups, values = _trace_draft(view, detector, include_replacements=True)
    # Keep the checked review envelope free of originals, even on a later codec failure.
    turns = []
    for turn, out, spans, replacements in zip(
        view.turns, result["turns"], groups, values, strict=True
    ):
        text = _annotate(turn.text, out["text"], spans, replacements)
        turns.append({"speaker": out["speaker"], "text": text})
    return {
        "status": "annotated",
        "output_mode": "annotate",
        "contains_original_text": True,
        "turns": turns,
    }


def _check_marks(view, groups, texts):
    # Guard the entire view, including earlier mentions and individual
    # components of a longer inscription. Never keep a lookup table on disk.
    marks = set()
    for turn in view.turns:
        for match in TAG_SCAN.finditer(turn.text):
            marks.update(re.findall(r"[^\W_]+", clean(match["mark"])))
            if TAG_TAIL.match(turn.text, match.end()):
                raise Reject("recognition")
    if marks:
        for turn, spans, text in zip(view.turns, groups, texts, strict=True):
            for span in spans:
                if span.kind == "PERSON" and not marks.isdisjoint(
                    re.findall(r"[^\W_]+", clean(span.source(turn.text)))
                ):
                    raise Reject("ambiguous")
            if not marks.isdisjoint(re.findall(r"[^\W_]+", clean(LABEL.sub(" ", text)))):
                raise Reject("residual")


def _trace_draft(view, detector, *, include_replacements=False):
    """Expose the final edits to local callers only, after every check."""
    groups = detect(view, detector)
    values = []
    renderer = Renderer(view, groups)
    speakers = {}
    turns = []
    for index, (turn, spans) in enumerate(zip(view.turns, groups, strict=True)):
        if turn.speaker not in speakers:
            speakers[turn.speaker] = "Speaker " + secrets.token_hex(12)
        text, replacements = renderer.render_with_replacements(turn.text, spans, index)
        if include_replacements:
            values.append(replacements)
        turns.append({"speaker": speakers[turn.speaker], "text": text})
    result = {"status": "review", "turns": turns}
    texts = validate_envelope(view, result)
    _check_marks(view, groups, texts)
    if residual(texts):
        raise Reject("residual")
    if include_replacements:
        return result, groups, values
    return result, groups
