"""Original fictional conversations with explicit and unresolved referents.

One slash between spaces starts the next turn. Each bracketed mention contains
its local label(s), a bar and the source words. A leading equals sign preserves
the words, even when the reference has just one plausible antecedent.
"""

TRAIN = {
    "en": """
I brought my [SUITCASE_1|{case}]. / Your [SUITCASE_1|bag] arrived. Should I open [=SUITCASE_1|it]? / Please return [SUITCASE_1|the one with the {feature}].
Please move [SUITCASE_1|the {case}] and [SUITCASE_2|the {second}]. / I sent [SUITCASE_2|the {other_color} one] back. / I need [SUITCASE_1|the {color} suitcase] too.
Both [SUITCASE_1|the {case}] and [SUITCASE_2|the {second}] disappeared. / I saw [=SUITCASE_1,SUITCASE_2|the suitcase] outside. / Which one was [=SUITCASE_1,SUITCASE_2|it]?
I left my [SUITCASE_1|{brand} suitcase] by the desk. / Is [SUITCASE_1|the {brand}] yours? / Yes, please keep [=SUITCASE_1|it] there.
My [SUITCASE_1|{case}] was damaged. / My [SUITCASE_2|{second}] was fine. I only saw your [SUITCASE_1|suitcase] later. / Can you send a photo of your [SUITCASE_2|bag]?
I spoke to [PERSON_1|{first} {family}] yesterday. / Did [PERSON_1|{first}] mention the broken wheel? / Yes, [=PERSON_1|she] offered to replace the wheel.
[PERSON_1|{first} {family}] asked [PERSON_2|{peer} {surname}] to wait. / Did [=PERSON_1,PERSON_2|she] agree? / I meant [PERSON_2|{peer}]. I never heard from [PERSON_1|{first}].
I could pay [MONEY_THOUSANDS_1|{first_price}], not [MONEY_THOUSANDS_2|{second_price}]. / I can accept [MONEY_THOUSANDS_1|{first_price}] if you cover delivery. / I have not agreed to [=MONEY_THOUSANDS_1|that amount].
I proposed [MONEY_THOUSANDS_1|{first_price}] for labor or [MONEY_THOUSANDS_2|{second_price}] including materials. / I accept [MONEY_THOUSANDS_2|{bare}]. / Is [=MONEY_THOUSANDS_2|that amount] final?
Repairing [BICYCLE_1|the {bike}] would cost [MONEY_HUNDREDS|{small_price}]. / Is [BICYCLE_1|the bike] safe to ride? / I cannot use [=BICYCLE_1|it] yet.
I left my [SUITCASE_1|{brand} suitcase] here. / I have my [SUITCASE_2|{brand} suitcase] too. Your [SUITCASE_1|bag] is by the exit. / I will leave your [SUITCASE_2|bag] alone.
They charged [PERCENT_TENS|{rate}] on [MONEY_THOUSANDS|{first_price}]. / I disputed [=PERCENT_TENS|that rate], not [=MONEY_THOUSANDS|the original price].
""",
    "sv": """
Jag tog med min [SUITCASE_1|{owned}]. / Din [SUITCASE_1|väska] kom fram. Får jag öppna [=SUITCASE_1|den]? / Lämna tillbaka [SUITCASE_1|den med {feature}], tack.
Flytta [SUITCASE_1|den {case_def}] och [SUITCASE_2|den {second_def}]. / Jag skickade tillbaka [SUITCASE_2|den {other_color} resväskan]. / Jag behöver [SUITCASE_1|den {color} resväskan] också.
Både [SUITCASE_1|den {case_def}] och [SUITCASE_2|den {second_def}] försvann. / Jag såg [=SUITCASE_1,SUITCASE_2|resväskan] utanför. / Vilken var [=SUITCASE_1,SUITCASE_2|det]?
Jag lämnade min [SUITCASE_1|{brand}-resväska] vid disken. / Är [SUITCASE_1|resväskan] din? / Ja, låt [=SUITCASE_1|den] stå kvar.
Min [SUITCASE_1|{owned}] blev skadad. / Min [SUITCASE_2|{other_owned}] var hel. Jag såg din [SUITCASE_1|resväska] senare. / Kan du skicka ett foto av din [SUITCASE_2|väska]?
Jag pratade med [PERSON_1|{first} {family}] i går. / Nämnde [PERSON_1|{first}] det trasiga hjulet? / Ja, [=PERSON_1|hon] erbjöd sig att byta ut hjulet.
[PERSON_1|{first} {family}] bad [PERSON_2|{peer} {surname}] att vänta. / Gick [=PERSON_1,PERSON_2|hon] med på det? / Jag menade [PERSON_2|{peer}]. Jag hörde aldrig av [PERSON_1|{first}].
Jag kan betala [MONEY_THOUSANDS_1|{first_price}], inte [MONEY_THOUSANDS_2|{second_price}]. / Jag kan acceptera [MONEY_THOUSANDS_1|{first_price}] om du står för frakten. / Jag har inte godkänt [=MONEY_THOUSANDS_1|det beloppet].
Jag föreslog [MONEY_THOUSANDS_1|{first_price}] för arbetet eller [MONEY_THOUSANDS_2|{second_price}] med material. / Jag accepterar [MONEY_THOUSANDS_2|{bare}]. / Är [=MONEY_THOUSANDS_2|det beloppet] slutgiltigt?
En reparation av [BICYCLE_1|den {bike}] skulle kosta [MONEY_HUNDREDS|{small_price}]. / Är [BICYCLE_1|cykeln] säker att köra? / Jag kan inte använda [=BICYCLE_1|den] än.
Jag lämnade min [SUITCASE_1|{brand}-resväska] här. / Jag har min [SUITCASE_2|{brand}-resväska] också. Din [SUITCASE_1|väska] står vid utgången. / Jag låter din [SUITCASE_2|väska] vara.
De tog [PERCENT_TENS|{rate}] på [MONEY_THOUSANDS|{first_price}]. / Jag bestred [=PERCENT_TENS|procentsatsen], inte [=MONEY_THOUSANDS|grundpriset].
""",
    "es": """
Traje mi [SUITCASE_1|{case}]. / Tu [SUITCASE_1|bolsa] llegó. ¿Puedo abrir[=SUITCASE_1|la]? / Devuelve [SUITCASE_1|la de la {feature}], por favor.
Mueve [SUITCASE_1|la {case}] y [SUITCASE_2|la {second}]. / Ya devolví [SUITCASE_2|la maleta {other_color}]. / Necesito [SUITCASE_1|la maleta {color}] también.
Desaparecieron [SUITCASE_1|la {case}] y [SUITCASE_2|la {second}]. / Vi [=SUITCASE_1,SUITCASE_2|la maleta] fuera. / ¿Cuál era [=SUITCASE_1,SUITCASE_2|esa]?
Dejé mi [SUITCASE_1|maleta {brand}] junto al mostrador. / ¿Es tuya [SUITCASE_1|la {brand}]? / Sí, déja[=SUITCASE_1|la] allí.
Mi [SUITCASE_1|{case}] llegó dañada. / Mi [SUITCASE_2|{second}] llegó bien. Vi tu [SUITCASE_1|maleta] más tarde. / ¿Me mandas una foto de tu [SUITCASE_2|bolsa]?
Hablé con [PERSON_1|{first} {family}] ayer. / ¿Mencionó [PERSON_1|{first}] la rueda rota? / Sí, [=PERSON_1|ella] se ofreció a cambiar la rueda.
[PERSON_1|{first} {family}] le pidió a [PERSON_2|{peer} {surname}] que esperara. / ¿Aceptó [=PERSON_1,PERSON_2|ella]? / Me refería a [PERSON_2|{peer}]. No supe nada de [PERSON_1|{first}].
Puedo pagar [MONEY_THOUSANDS_1|{first_price}], no [MONEY_THOUSANDS_2|{second_price}]. / Aceptaría [MONEY_THOUSANDS_1|{first_price}] si pagas el envío. / No he aceptado [=MONEY_THOUSANDS_1|esa cantidad].
Propuse [MONEY_THOUSANDS_1|{first_price}] por la mano de obra o [MONEY_THOUSANDS_2|{second_price}] con materiales. / Acepto [MONEY_THOUSANDS_2|{bare}]. / ¿Es definitiva [=MONEY_THOUSANDS_2|esa cantidad]?
Reparar [BICYCLE_1|la {bike}] costaría [MONEY_HUNDREDS|{small_price}]. / ¿Es seguro usar [BICYCLE_1|la bicicleta]? / Todavía no puedo usar[=BICYCLE_1|la].
Dejé mi [SUITCASE_1|maleta {brand}] aquí. / También tengo mi [SUITCASE_2|maleta {brand}]. Tu [SUITCASE_1|bolsa] está en la salida. / No voy a tocar tu [SUITCASE_2|bolsa].
Cobraron un [PERCENT_TENS|{rate}] sobre [MONEY_THOUSANDS|{first_price}]. / Cuestioné [=PERCENT_TENS|ese porcentaje], no [=MONEY_THOUSANDS|el precio original].
""",
}

# Each tuple keeps just the related forms together. Rotate the independent
# columns between frames so a name does not imply one price or item.
PEOPLE = {
    "en": ("Lena Whitley", "Mina Crowell", "Tara Ashby", "Nina Beaumont"),
    "sv": ("Elin Hallvik", "Karin Stenudd", "Stina Bergmo", "Tove Hedfors"),
    "es": ("Clara Almena", "Julia Cabral", "Eva Verano", "Lucía Roldán"),
}
BRANDS = {
    "en": ("Nerivo", "Alvana", "Porvella", "Livaro"),
    "sv": ("Tersila", "Fylona", "Veluno", "Maveli"),
    "es": ("Leravia", "Telvora", "Darelo", "Yovena"),
}
CASES = {
    "en": (
        ("red suitcase with a brass kite on its lid", "red", "kite"),
        ("green suitcase with a crown in the clasp", "green", "crown"),
        ("blue suitcase with an embroidered pear", "blue", "pear"),
        ("yellow suitcase with a glass acorn in the handle", "yellow", "acorn"),
    ),
    "sv": (
        ("röd resväska med en puma på locket", "röda", "puman"),
        ("grön resväska med en krona på spännet", "gröna", "kronan"),
        ("blå resväska med en broderad rosa tulpan", "blå", "tulpanen"),
        ("gul resväska med en räv i handtaget", "gula", "räven"),
    ),
    "es": (
        ("maleta roja con una cometa en la tapa", "roja", "cometa"),
        ("maleta verde con una corona en el cierre", "verde", "corona"),
        ("maleta azul con una pera bordada", "azul", "pera"),
        ("maleta amarilla con una bellota de cristal en el asa", "amarilla", "bellota"),
    ),
}
BIKES = {
    "en": (
        "hand-painted cargo bike",
        "sky-blue folding bicycle",
        "custom-painted bicycle",
        "bright green bike",
    ),
    "sv": ("handmålade lastcykeln", "havsblå cykeln", "knallgula lådcykeln", "ljusgröna cykeln"),
    "es": (
        "bicicleta pintada a mano",
        "bicicleta azul eléctrico",
        "bicicleta verde intensa",
        "bicicleta roja intensa",
    ),
}
PRICES = {
    "en": (
        ("$1,365", "$1,835", "1835", "$483", "19%"),
        ("$2,040", "$2,675", "2675", "$318", "21%"),
        ("£4,320", "£4,860", "4860", "£279", "26%"),
        ("£5,170", "£5,970", "5970", "£896", "14%"),
    ),
    "sv": (
        ("1 363 kr", "1 821 kr", "1821", "478 kr", "17 procent"),
        ("2 470 kr", "2 690 kr", "2690", "316 kr", "22 procent"),
        ("4 335 kr", "4 869 kr", "4869", "277 kr", "28 procent"),
        ("5 180 kr", "5 990 kr", "5990", "897 kr", "12 procent"),
    ),
    "es": (
        ("1.367 euros", "1.834 euros", "1834", "487 €", "18 por ciento"),
        ("2.039 euros", "2.673 euros", "2673", "319 €", "23 por ciento"),
        ("4.380 euros", "4.875 euros", "4875", "271 €", "27 por ciento"),
        ("5.175 euros", "5.983 euros", "5983", "895 €", "13 por ciento"),
    ),
}


def variations(language, frame):
    pool = CASES[language]
    for i, (case, color, feature) in enumerate(pool):
        second, other_color, _ = pool[(i + 1 + frame % 3) % 4]
        first, family = PEOPLE[language][(i + frame) % 4].split()
        peer, surname = PEOPLE[language][(i + frame + 1) % 4].split()
        first_price, second_price, bare, small_price, rate = PRICES[language][(i - frame) % 4]
        yield {
            "case": case,
            "color": color,
            "feature": feature,
            "second": second,
            "other_color": other_color,
            "owned": color + " " + case.split(" ", 1)[1],
            "other_owned": other_color + " " + second.split(" ", 1)[1],
            "case_def": color + " resväskan " + case.split(" ", 2)[2],
            "second_def": other_color + " resväskan " + second.split(" ", 2)[2],
            "brand": BRANDS[language][(i + frame // 2) % 4],
            "bike": BIKES[language][i],
            "first": first,
            "family": family,
            "peer": peer,
            "surname": surname,
            "first_price": first_price,
            "second_price": second_price,
            "bare": bare,
            "small_price": small_price,
            "rate": rate,
        }


VALIDATION = {
    "en": """
[PERSON_1|Rita Fallon] handed the parcel to [PERSON_2|Celia Fallon]. / Did [PERSON_1|Rita] ask for a receipt? / [PERSON_2|Celia] signed for it.
I lent my [SUITCASE_1|velvet suitcase with a crescent on the clasp] to [PERSON_1|Tina Meyer]. / I saw [PERSON_1|Meyer] return your [SUITCASE_1|bag]. / Was [=SUITCASE_1|it] open?
I found [SUITCASE_1|the copper suitcase with a snail on the handle] near [SUITCASE_2|the navy suitcase with a glass button in the lid]. / I moved [=SUITCASE_1,SUITCASE_2|the suitcase]. / I cannot tell which one you moved.
Can we split [MONEY_HUNDREDS|£515] for parts and [MONEY_THOUSANDS|£1,550] for labor? / I might pay [MONEY_HUNDREDS|£515] for parts. I did not accept [=MONEY_THOUSANDS|the labor charge].
The first estimate was [MONEY_THOUSANDS_1|€3,160] and the final bill was [MONEY_THOUSANDS_2|€3,815]. / I challenged [=MONEY_THOUSANDS_2|the final bill]. / I would pay [MONEY_THOUSANDS_1|3160 euros] today.
Your [SUITCASE_1|Lumaro suitcase] was still in the lobby. / My [SUITCASE_1|bag] was locked. Did you move [=SUITCASE_1|it]?
[PERSON_1|Ada Marsh] told [PERSON_2|Beth Lake] that the latch was stuck. / Did [=PERSON_1,PERSON_2|she] break it? / I never said who broke it.
We stored [BACKPACK_1|the backpack with a tiny bridge painted on the flap]. / Does [=BACKPACK_1|it] belong to [PERSON_1|Wes Martin]? / [PERSON_1|Wes] left [BACKPACK_1|the backpack] here for repairs.
""",
    "sv": """
[PERSON_1|Siri Hällström] gav paketet till [PERSON_2|Mona Hällström]. / Bad [PERSON_1|Siri] om ett kvitto? / [PERSON_2|Mona] kvitterade paketet.
Jag lånade ut min [SUITCASE_1|vita resväska med en halvmåne på spännet] till [PERSON_1|Disa Väst]. / Jag såg [PERSON_1|Disa] lämna tillbaka din [SUITCASE_1|väska]. / Var [=SUITCASE_1|den] öppen?
Jag hittade [SUITCASE_1|resväskan med en snigel på handtaget] bredvid [SUITCASE_2|resväskan med en glasknapp på locket]. / Jag flyttade [=SUITCASE_1,SUITCASE_2|resväskan]. / Jag vet inte vilken du flyttade.
Kan vi dela på [MONEY_HUNDREDS|815 kr] för delar och [MONEY_THOUSANDS|5 635 kr] för arbetet? / Jag kanske kan betala [MONEY_HUNDREDS|815 kr] för delar. Jag godkände inte [=MONEY_THOUSANDS|arbetskostnaden].
Först bad de om [MONEY_THOUSANDS_1|3 165 kr]. Fakturan låg på [MONEY_THOUSANDS_2|3 819 kr]. / Jag bestred [=MONEY_THOUSANDS_2|slutbeloppet]. / Jag kan betala [MONEY_THOUSANDS_1|3165 kr] i dag.
Din [SUITCASE_1|Suleva-resväska] var kvar i entrén. / Min [SUITCASE_1|väska] var låst. Flyttade du [=SUITCASE_1|den]?
[PERSON_1|Lisa Kall] sa till [PERSON_2|Mira Sohl] att låset hade fastnat. / Var det [=PERSON_1,PERSON_2|hon] som tog sönder det? / Jag sa aldrig vem som gjorde det.
Vi tog hand om [BACKPACK_1|ryggsäcken med en broderad blå bro]. / Tillhör [=BACKPACK_1|den] [PERSON_1|Mats Holmroth]? / [PERSON_1|Mats] lämnade in [BACKPACK_1|ryggsäcken] för lagning.
""",
    "es": """
[PERSON_1|Pilar Ojeda] entregó el paquete a [PERSON_2|Sara Ojeda]. / ¿Pidió [PERSON_1|Pilar] un recibo? / [PERSON_2|Sara] firmó la entrega.
Presté mi [SUITCASE_1|maleta blanca con una media luna en el cierre] a [PERSON_1|Nuria Mena]. / Vi a [PERSON_1|Nuria] devolver tu [SUITCASE_1|bolsa]. / ¿[=SUITCASE_1|La] viste abierta?
Encontré [SUITCASE_1|la maleta con un caracol en el asa] junto a [SUITCASE_2|la maleta con un botón de cristal en la tapa]. / Moví [=SUITCASE_1,SUITCASE_2|la maleta]. / No sé cuál moviste.
¿Podemos repartir [MONEY_HUNDREDS|517 euros] por piezas y [MONEY_THOUSANDS|1.540 euros] por el trabajo? / Quizá pague [MONEY_HUNDREDS|517 euros] por las piezas. No acepté [=MONEY_THOUSANDS|el coste de la mano de obra].
El primer presupuesto fue de [MONEY_THOUSANDS_1|3.163 euros] y la factura final de [MONEY_THOUSANDS_2|3.818 euros]. / Reclamé [=MONEY_THOUSANDS_2|el importe final]. / Puedo pagar [MONEY_THOUSANDS_1|3163 euros] hoy.
Tu [SUITCASE_1|maleta Valuria] seguía en el vestíbulo. / Mi [SUITCASE_1|bolsa] estaba cerrada. ¿[=SUITCASE_1|La] moviste?
[PERSON_1|Luisa Navas] le dijo a [PERSON_2|Lola Soler] que la cerradura estaba atascada. / ¿La rompió [=PERSON_1,PERSON_2|ella]? / Nunca dije quién la rompió.
Guardamos [BACKPACK_1|la mochila con un puente bordado]. / ¿Es de [PERSON_1|Rafa Luna]? / [PERSON_1|Rafa] dejó [BACKPACK_1|la mochila] aquí para reparar[=BACKPACK_1|la].
""",
}
