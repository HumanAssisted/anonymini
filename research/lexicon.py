"""Invented slot values, with real geography and broad social categories.

Fictional adult contexts only. Contacts use reserved domains and fictional
numbers. No private messages, identities, financial records or benchmarks.
"""

# Capitalization, diacritics, word boundaries and currencies vary on purpose.
COMMON = {
    "person": (
        "PERSON",
        "Mira Lind|Sofia Ek|Malik Andersson|Robin Hall|Juno Soto|Talia Weber|Héctor Mora|Maja Alm|Inez Vera|Elin Strand|Kim Silva|Bela Torres|Samira Moen|Niko Elm|Malin Otero|Åsa Bro|Jesper Nilsson|Noah North|Marta Ruiz|Ingrid Skog|Ari Lund|Johan Li|Sven Holm|Hana Larsson|Cora Ríos|Ava Noor|Linnea Berg|Emil Sund|Leo Dahl|Max Novak|Zara Dahlén|Idris Paz",
    ),
    "first": (
        "PERSON",
        "Sofia|Elin|Robin|Mira|Sol|Héctor|Kim|Niko|Inez|Åsa|Hana|Max|Marta|Leo|Ingrid|Jesper|Juno|Bela|Idris|Linnea|Malik|Sara|Maja|Johan|Elvira|Zara|Jonas|Félix|Camila|Rune|Carla|Cleo",
    ),
    "place": (
        "PLACE",
        "Stockholm|Södermalm|Gothenburg|Madrid|Oslo|Uppsala|Malmö|Göteborg|Norrmalm|Gamla stan|Barcelona|London|Östermalm|Paris|Chicago|Copenhagen|Seattle|Valencia|Kungsholmen|Manchester|Brooklyn|Berlin|Helsinki|SoFo|Lisbon|Sevilla|Vasastan|Lund|Nordstan|Santa Cruz|San Diego|Lakewood",
    ),
    "org": (
        "ORG",
        "Copper Kite Studio|Frostglas AB|Brisa Naranja SL|Fennel Street Works|Tallskogens Bageri|Luna Violeta|Pine Tin Ltd|North Bell Housing|Dos Brújulas|Juniper Wheel Co|Blåvik Service|Nube Abierta|Sundkammen AB|Gull Works|Siete Robles|Echo Birch Union",
    ),
    "age": (
        "AGE",
        "18|19|21|24|26|28|29|30|32|33|35|37|38|41|43|46|48|49|50|51|53|57|60|62|64|67|69|70|73|78|82|91",
    ),
    "money": (
        "MONEY",
        "$75|€1,650|SEK 12,750|3 425 kr|£680.20|95 EUR|USD 420|€75,50|£1,299|$9,500.22|2 500 SEK|€135|500 kr|$225|800 €|SEK 9400|USD 2,200|$42.50|179 kr|€400|£800|$250,000|29 800 kr|USD 5000",
    ),
    "contact": (
        "CONTACT",
        "room.42@example.invalid|user+desk@example.invalid|+1 202-555-0147|@copper_fable|+1 (415) 555-0137|desk-7@example.invalid|https://service.example.invalid/r/42|@blue_cloud78|mail+rent@example.invalid|room@test.invalid|+1 212 555 0154|http://example.invalid/path?q=case|+1 202 555 0113|desk_52@example.invalid|https://example.invalid/office|@frosted_tin",
    ),
    "account": (
        "ACCOUNT",
        "TEST-AC-1274|FAKE-AC-8061|ACCT-00022|AC-TEST-3862|SE00 0000 0000 0000 0000 0000|GB00 TEST 0000 0000 0000 00|TEST-5420|DE00 0000 0000 0000 0000 00",
    ),
    "id": (
        "ID",
        "INV-6463|REF-28A|RS-10993|C-1003|PO-2455B|CASE-8732|DOC-8421|ID-43563|RF-2244|REF-55Q|INV-4401|XX-44881",
    ),
    "address": (
        "ADDRESS",
        "17 Clover Quay|8 Violet Street|14 Moss Lane|Liljevägen 28|Calle Brisa 14|Klintgatan 9|6 Spruce Road|Calle Nube 25|Bäckvägen 61|88 Pine Avenue|Calle Sol 18|Fyrgatan 33",
    ),
}

LOCAL = {
    "en": {
        "date": (
            "DATE",
            "April 7, 2026|12 June 2025|Monday|2025-09-03|August 18|Friday|3 October 2024|2026-01-22|May 17|Tuesday|January 14, 2026|25 December 2025",
        ),
        "duration": (
            "DURATION",
            "two weeks|six days|thirteen months|four hours|eleven weeks|three years|five days|nine months|forty minutes|six months|one week|eight days",
        ),
        "ethnicity": (
            "ETHNICITY",
            "Sámi|Roma|Kurdish|Vietnamese|Tamil|Basque|Latina|Somali|Igbo|Punjabi|Arab|Māori",
        ),
        "job": (
            "JOB",
            "the only clock restorer at the glass ferry terminal|a night porter at the floating hostel|the first female pilot of the solar ferry|the town's sole glass harmonica tuner|a violin maker on the night train|the head baker in the lighthouse café|the carpenter who repairs the harbor bells|the sole caretaker of the old planetarium|the only puppeteer on the river boats|a violinist in the village ice orchestra|a potter in the lighthouse workshop|the only night nurse on the island",
        ),
        "event": (
            "EVENT",
            "the winter lantern boat parade|the harbor bell centenary|the flood at the floating bakery|the red kite rooftop rescue|the blue glass bridge opening|the sinking of the model tram|the starlight bell race|the last rooftop chess festival|the first underwater poetry reading|the cable car wedding|the old mill reopening|the ice rink evacuation",
        ),
        "detail": (
            "DETAIL",
            "the house with seven blue doors behind the old ferry|the green cabin on the roof of a grain silo|the flat above the violet clock shop|the boat with a glass piano on deck|the yellow workshop beneath the aqueduct|the only windmill with a rooftop garden|the attic behind the silver weather vane|the kiosk with the copper whale on its roof|the red shed with a bronze sundial by the canal|the workshop inside the old water tower|the bakery under a disused ski jump|the house beside the last island tram",
        ),
    },
    "sv": {
        "date": (
            "DATE",
            "7 april 2026|12 juni 2025|måndag|2025-09-03|18 augusti|fredag|3 oktober 2024|2026-01-22|17 maj|tisdag|14 januari 2026|25 december 2025",
        ),
        "duration": (
            "DURATION",
            "två veckor|sex dagar|fyra timmar|tre månader|ett år|fem dagar|en vecka|nio månader",
        ),
        "ethnicity": ("ETHNICITY", "same|rom|kurd|vietnames|bask|somalier|arab|bengal"),
        "job": (
            "JOB",
            "den enda urmakaren på färjan|nattvakt på det flytande hotellet|den första piloten på solfärjan|hamnens enda fiolbyggare|bagare i fyrens kafé|öns enda brevbärare|vaktmästare i det gamla vattentornet|den enda krukmakaren på ön",
        ),
        "event": (
            "EVENT",
            "den sista isfestivalen vid fyren|branden i det flytande bageriet|invigningen av glasbron|den stora drakparaden|bröllopet i linbanan|stormen vid det gamla varvet|den första båtfestivalen vid kvarnen|öppningen av ishotellet",
        ),
        "detail": (
            "DETAIL",
            "huset med sju blå dörrar vid kajen|vinden ovanför den lila klockbutiken|den gula verkstaden under bron|båten med ett piano på taket|kvarnen med glastak|stugan intill den gamla fyren|kiosken med en kopparval på taket|ateljén i det gamla vattentornet",
        ),
    },
    "es": {
        "date": (
            "DATE",
            "7 de abril de 2026|12 de junio de 2025|lunes|2025-09-03|18 de agosto|viernes|3 de octubre de 2024|2026-01-22|17 de mayo|martes|14 de enero de 2026|25 de diciembre de 2025",
        ),
        "duration": (
            "DURATION",
            "dos semanas|seis días|cuatro horas|tres meses|un año|cinco días|una semana|nueve meses",
        ),
        "ethnicity": ("ETHNICITY", "sami|romaní|kurda|vietnamita|vasca|somalí|árabe|bengalí"),
        "job": (
            "JOB",
            "la única relojera del ferry|vigilante del hotel flotante|la primera piloto del barco solar|el único lutier del puerto|panadero del café del faro|la única cartera de la isla|conserje de la torre de agua|el único alfarero de la isla",
        ),
        "event": (
            "EVENT",
            "el último festival de hielo del faro|el incendio de la panadería flotante|la apertura del puente de cristal|el desfile de cometas rojas|la boda en el teleférico|la tormenta del puerto viejo|la primera regata del molino|el estreno del teatro del faro",
        ),
        "detail": (
            "DETAIL",
            "la casa con siete puertas azules junto al muelle|el ático encima de la relojería violeta|el taller amarillo bajo el puente|el barco con un piano de cristal|el molino con techo de cristal|la cabaña junto al faro viejo|el quiosco con una ballena de cobre|el estudio en la vieja torre de agua",
        ),
    },
}

# Additional training values do not move any validation value into training.
EXTRA_VALUES = {
    "age": "20|31|40|56|63|71|75|79|85|89|94|97",
    "person": "Inès D'Arcy|Ana María Salas|Rosa de la Peña|Per-Olof Ågren|Fatima Noor|Emil O’Shea|León del Río|Liv Edén|Kimia Bahar|Ilse van Dijk|Alba Solís Peña|Ada McRae",
    "org": "Amber Loom Cooperative|Fable Finch Ltd|Östra Lyktan AB|Lago Tinto SL|Two Bridges Council|Cooperativa Rueda Verde|Lila Nyckeln|Acorn Hill Repair",
    "place": "Dublin|Nantes|Köpenhamn|Camden|Nueva York|Malasaña|Zaragoza|Gràcia|Västerås|León|Örebro|Helsingborg",
    "money": "13 USD|€240.50|£73|SEK 850|USD 12,250|350,75 €|1 900 kr|€239|CHF 55|15 900 SEK",
}

# Unusual possessions and activities can identify a person as easily as an address.
DISTINCTIVE = {
    "en": {
        "object": (
            "DETAIL",
            "the emerald cello case with a tin fish painted on it|the double bicycle with a wooden sidecar|the coat sewn from five flags|the violin made from a racing hull|the blue wheelchair with shell inlays|the copper lamp embossed with a family crest|the orange trailer with three round windows|the pedal cart shaped like a heron",
        ),
        "pattern": (
            "DETAIL",
            "leading a brass band across the lake each winter|carving boats from fallen pear trees|delivering the morning bread in a yellow canoe|hosting the annual bicycle opera|taking the same pair of goats to the market on a tram|growing saffron on a floating platform|making paper dolls at the ferry stop|restoring an old train in a back garden",
        ),
        "verbal": (
            "MONEY",
            "nine hundred and thirty dollars|two thousand euros|seventy-five pounds|forty pounds|three hundred and eight dollars|twenty thousand pounds|six hundred euros|five hundred dollars",
        ),
    },
    "sv": {
        "object": (
            "DETAIL",
            "den gröna cykeln med tre sadlar|fiolen av gammalt båtvirke|jackan sydd av fem flaggor|lådan med en målad vinterhamn på locket|kopparlampan med ett graverat släktvapen|släpet med tre runda fönster|den röda kanoten med två vita fåglar|resväskan med en inbyggd radio",
        ),
        "pattern": (
            "DETAIL",
            "att jag spelar horn på isen varje vinter|att jag skär båtar av päronträ|att jag levererar bröd i en gul kanot|att jag ordnar den årliga cykeloperan|att jag odlar saffran på en flotte|att jag tillverkar dockor vid färjeläget|att jag har getter på balkongen|att jag renoverar ett tåg i trädgården",
        ),
        "verbal": (
            "MONEY",
            "tiotusen kronor|trettio euro|tvåtusen kronor|niohundra kronor|tjugo euro|tretusen kronor|trehundra kronor|femton euro",
        ),
    },
    "es": {
        "object": (
            "DETAIL",
            "la bicicleta verde de tres sillines|el violín hecho con la madera de un barco|el abrigo cosido con cinco banderas|la caja con un puerto pintado en la tapa|la lámpara de cobre con un escudo familiar|el remolque naranja con tres ventanas redondas|la canoa con dos pájaros blancos|la maleta con una radio incorporada",
        ),
        "pattern": (
            "DETAIL",
            "dirigir una banda sobre el lago helado|tallar barcos de madera de peral|repartir el pan en una canoa amarilla|organizar la ópera anual en bicicleta|cultivar azafrán en una balsa|hacer muñecas junto al embarcadero|llevar dos cabras al mercado en tranvía|restaurar un tren en el jardín",
        ),
        "verbal": (
            "MONEY",
            "ciento cuarenta euros|dos mil euros|sesenta y cinco libras|treinta euros|quinientos euros|veinticinco dólares|veinte euros|cien dólares",
        ),
    },
}
