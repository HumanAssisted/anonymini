"""Original fictional contrasts for item identity, anaphora and offer scale."""

VALUES = {
    "en": {
        "case_item": (
            "DETAIL",
            "the green suitcase with brass wings on its lid|the small suitcase with an engraved maple leaf on its clasp|"
            "the striped suitcase with a dial in the handle|the suitcase with a glass mountain on its lid|"
            "the violet suitcase with a compass in the clasp|the suitcase with two embroidered cranes",
        ),
        "marked_item": (
            "DETAIL",
            "my Dalvero suitcase|my Anvor suitcase|my Torsina suitcase|my Orvella suitcase|my Lironen suitcase|my Tavilo suitcase",
        ),
        "other_item": (
            "DETAIL",
            "the bicycle with a copper castle on the rear rack|the cabinet with a ship carved across the doors|"
            "the desk built around an old sundial|the boat with a tiled chessboard in the cabin|"
            "the lamp shaped like a folded newspaper|the piano with a mountain range painted on the lid",
        ),
        "echo_item": ("DETAIL", "the bag|the suitcase|my bag|my suitcase|that suitcase|that bag"),
        "ordinary_item": (None, "the bag|the suitcase|my bag|my suitcase|that suitcase|that bag"),
        "first_price": ("MONEY", "$1,325|$2,350|$4,215|$3100|$1,950|$6,430"),
        "other_price": ("MONEY", "$1,670|$2,940|$4,380|$3850|$2,730|$7,590"),
        "scaled": ("MONEY", "$3.7k|£840k|EUR 1.4 million|$1.6m|3 thousand dollars|65 cents"),
        "rate": ("MONEY", "0.8%|6.2%|twenty percent|32 percent|1.25%|18.5%"),
    },
    "sv": {
        "case_item": (
            "DETAIL",
            "den gröna resväskan med ett solur på locket|resväskan med två broderade nycklar|"
            "den prickiga resväskan med ett segel i handtaget|resväskan med en snidad hare på locket|"
            "den rosa resväskan med ett öga på spännet|resväskan med en målad järnvägsbro",
        ),
        "marked_item": (
            "DETAIL",
            "min Elvona-resväska|min Dovaro-resväska|min Vareli-resväska|min Orvema-resväska|min Merisla-resväska|min Valeron-resväska",
        ),
        "other_item": (
            "DETAIL",
            "cykeln med en svan i trä på styret|skåpet med en drake på båda dörrarna|"
            "bordet med en kyrkklocka under skivan|båten med en mosaik på däcket|"
            "lampan formad som en fjäril|pianot med en vinterstad på locket",
        ),
        "echo_item": ("DETAIL", "väskan|resväskan|min väska|min resväska|den väskan|den resväskan"),
        "ordinary_item": (None, "väskan|resväskan|min väska|min resväska|den väskan|den resväskan"),
        "first_price": ("MONEY", "1 385 kr|3 420 kr|5 345 kr|SEK 6840|2 965 kronor|7 140 kr"),
        "other_price": ("MONEY", "1 750 kr|4 850 kr|5 895 kr|SEK 7310|2 875 kronor|8 420 kr"),
        "scaled": (
            "MONEY",
            "35 720 kr|SEK 3,2 miljoner|1,7 miljoner kronor|sjutusen kronor|80 000 kr|fyrtiofem euro",
        ),
        "rate": (
            "MONEY",
            "0,6 procent|9,7 procent|tjugo procent|37 procent|1,45 procent|23,5 procent",
        ),
    },
    "es": {
        "case_item": (
            "DETAIL",
            "la maleta verde con un cometa de cobre en el asa|la maleta con una rosa bordada en la tapa|"
            "la maleta de rayas con un sol de latón en el cierre|la maleta con una torre de cristal en la tapa|"
            "la maleta rosa con un pez dentro del asa|la maleta con un piano pintado a mano",
        ),
        "marked_item": (
            "DETAIL",
            "mi maleta Vilorna|mi maleta Elvirao|mi maleta Sudaro|mi maleta Orima|mi maleta Noltera|mi maleta Bravora",
        ),
        "other_item": (
            "DETAIL",
            "la bicicleta con un dragón de vidrio en el manillar|el armario con dos águilas en las puertas|"
            "el escritorio hecho con un banco de iglesia|el barco con un reloj de sol en la cubierta|"
            "la lámpara con forma de tren de juguete|el piano con un bosque de pinos pintado en la tapa",
        ),
        "echo_item": ("DETAIL", "la bolsa|la maleta|mi bolsa|mi maleta|esa maleta|esa bolsa"),
        "ordinary_item": (None, "la bolsa|la maleta|mi bolsa|mi maleta|esa maleta|esa bolsa"),
        "first_price": ("MONEY", "1.460 euros|2.815 €|4.760 euros|EUR 3610|6.170 euros|7.670 €"),
        "other_price": ("MONEY", "1.880 euros|2.975 €|4.620 euros|EUR 3940|6.915 euros|7.325 €"),
        "scaled": (
            "MONEY",
            "45 céntimos|13.405 euros|2,7 millones de euros|ochenta mil euros|1,8 mil euros|19 745 €",
        ),
        "rate": (
            "MONEY",
            "0,7 por ciento|6,8 por ciento|veinte por ciento|29 por ciento|1,35 %|16,8%",
        ),
    },
}

SCENES = {
    "en": """
I left {case_item} at reception. I need {echo_item} by tomorrow.
They damaged {case_item} during the move. Could you collect it?
Please set {marked_item} aside. I will collect {echo_item} myself.
I can lend you {marked_item} if you bring it back in time.
The movers took {other_item}. I did not give them permission.
I sent a photo of {other_item}. The scratches are still visible.
I offered {first_price}, not {other_price}. I can still pay {first_price}.
You asked for {other_price}. I might accept {first_price} instead.
The estimate was {scaled}. I asked for a breakdown.
They raised the charge by {rate}. I did not approve it.
Please leave {ordinary_item} by the front door. I can collect it after work.
The wheel on {ordinary_item} is broken. Can you replace it?
""",
    "sv": """
Jag lämnade {case_item} i receptionen. Jag behöver {echo_item} i morgon.
De skadade {case_item} under flytten. Kan du hämta den?
Lägg undan {marked_item} åt mig. Jag hämtar {echo_item} själv.
Du får låna {marked_item} om du lämnar tillbaka den i tid.
Flyttfirman tog {other_item}. Jag gav inget tillstånd.
Jag skickade en bild på {other_item}. Reporna syns fortfarande.
Jag erbjöd {first_price}, inte {other_price}. Jag kan fortfarande betala {first_price}.
Du bad om {other_price}. Jag kanske kan gå med på {first_price} i stället.
Kostnadsförslaget låg på {scaled}. Jag bad om en specifikation.
De höjde avgiften med {rate}. Jag godkände inte höjningen.
Lämna {ordinary_item} vid dörren. Jag kan hämta den efter jobbet.
Hjulet på {ordinary_item} är trasigt. Kan du byta det?
""",
    "es": """
Dejé {case_item} en recepción. Necesito {echo_item} para mañana.
Dañaron {case_item} en la mudanza. ¿Puedes recogerla?
Por favor, guarda {marked_item}. Pasaré a recoger {echo_item} después.
Puedo prestarte {marked_item} si la devuelves a tiempo.
Se llevaron {other_item} sin mi permiso.
Envié una foto de {other_item}. Los arañazos siguen ahí.
Ofrecí {first_price}, no {other_price}. Sigo dispuesto a pagar {first_price}.
Me pediste {other_price}. Quizá acepte {first_price} en su lugar.
El presupuesto fue de {scaled}. Pedí un desglose.
Subieron la cuota un {rate}. No lo autoricé.
Deja {ordinary_item} junto a la puerta. Pasaré a recogerla después del trabajo.
La rueda de {ordinary_item} está rota. ¿Puedes cambiarla?
""",
}

PARAGRAPHS = {
    "en": """
I left {DETAIL:the blue suitcase with a gold heron on its handle} beside {DETAIL:the red suitcase with an engraved oak leaf on its lid}. I need {DETAIL:the blue one} today.
They returned {DETAIL:the suitcase with a ceramic wave in its clasp} but kept {DETAIL:the backpack with a painted sun on its flap}. I want {DETAIL:the backpack} back.
I can replace {DETAIL:the brown luggage with embroidered planets} if you cover the postage.
My offer was {MONEY:£1.45k}. I can pay {MONEY:£1450} but I cannot pay {MONEY:£1,820}.
I asked for {MONEY:two thousand five hundred euros} and later accepted {MONEY:2,500 euros}.
We paid {MONEY:$0.85} for packaging, then {MONEY:$28} for shipping.
The disputed bill is for {MONEY:three million dollars}. That is only an estimate.
I lost my suitcase. The bag was empty.
My suitcase has a cracked handle. It still closes.
The suitcase with a broken wheel is mine. Please repair the wheel.
{PERSON:Alina Cort} lent me {DETAIL:the navy suitcase with glass birds on its lid}. I told {PERSON:Alina} I would return {DETAIL:the bag} tomorrow.
I returned {DETAIL:my Soreva suitcase}. The clerk said {DETAIL:the Soreva} was empty.
They found {DETAIL:the red suitcase with a shell in its handle} and {DETAIL:the blue suitcase with a compass in its lid}. The bag was open. I am unsure which one.
I could pay {MONEY:$1,480} for repairs or {MONEY:$1,720} for replacement. I have not accepted {MONEY:1480}.
Your bag is by the door. Mine is on the floor.
I can bring the bag if you still need it.
""",
    "sv": """
Jag lämnade {DETAIL:den blå resväskan med ett graverat lås} bredvid {DETAIL:den röda resväskan med ett silverhjärta på locket}. Jag behöver {DETAIL:den blå resväskan} i dag.
De lämnade tillbaka {DETAIL:resväskan med en sol på handtaget} men behöll {DETAIL:ryggsäcken med ett broderat träd}. Jag vill ha tillbaka {DETAIL:ryggsäcken}.
Jag kan ersätta {DETAIL:bagaget med en målad uggla} om du betalar frakten.
Jag föreslog {MONEY:tvåtusen femhundra kronor}. Jag kan betala {MONEY:2 500 kronor} men inte {MONEY:2 900 kronor}.
Vi bad om {MONEY:3 220 kr} och gick sedan med på {MONEY:3220 kr}.
Vi betalade {MONEY:0,85 kr} för emballage och {MONEY:48 kr} i porto.
De kräver {MONEY:tre miljoner kronor}. Det är bara en uppskattning.
Jag tappade bort min resväska. Väskan var tom.
Handtaget på min resväska är trasigt. Den går att stänga.
Resväskan med ett trasigt hjul är min. Kan du laga hjulet?
{PERSON:Joel Runn} lånade ut {DETAIL:den vita resväskan med en val på locket}. Jag sa till {PERSON:Joel} att jag skulle lämna tillbaka {DETAIL:väskan} i morgon.
Jag lämnade tillbaka {DETAIL:min Tevora-resväska}. De sa att {DETAIL:resväskan} var tom.
De hittade {DETAIL:den röda resväskan med ett hjärta på locket} och {DETAIL:den blå resväskan med ett broderat öga}. Väskan var öppen. Jag vet inte vilken.
Jag kan betala {MONEY:1 480 kr} för reparation eller {MONEY:1 720 kr} för en ny. Jag har inte accepterat {MONEY:1480}.
Din väska står vid dörren. Min ligger på golvet.
Jag kan ta med väskan om du behöver den.
""",
    "es": """
Dejé {DETAIL:la maleta azul con un gato de metal en el asa} al lado de {DETAIL:la maleta roja con una flor grabada en el cierre}. Necesito {DETAIL:la maleta azul} hoy.
Devolvieron {DETAIL:la maleta con una luna en la tapa} pero guardaron {DETAIL:la mochila con un árbol bordado}. Quiero recuperar {DETAIL:la mochila}.
Puedo sustituir {DETAIL:el equipaje con un barco pintado} si pagas el envío.
Propuse {MONEY:dos mil quinientos euros}. Puedo pagar {MONEY:2.500 euros} pero no {MONEY:2.900 euros}.
Pedimos {MONEY:3.220 euros} y al final aceptamos {MONEY:3220 euros}.
Pagamos {MONEY:0,85 €} por el embalaje y {MONEY:48 €} por el porte.
Reclaman {MONEY:tres millones de euros}. Es solo una estimación.
Perdí mi maleta. La bolsa estaba vacía.
El asa de mi maleta está rota. Todavía se puede cerrar.
La maleta con una rueda rota es mía. ¿Puedes arreglar la rueda?
{PERSON:Irene Pardo} me prestó {DETAIL:la maleta blanca con un búho en el cierre}. Le dije a {PERSON:Irene} que devolvería {DETAIL:la maleta} mañana.
Devolví {DETAIL:mi maleta Revona}. Me dijeron que {DETAIL:la Revona} estaba vacía.
Encontraron {DETAIL:la maleta roja con un lucero en la tapa} y {DETAIL:la maleta azul con un pez bordado}. La bolsa estaba abierta. No sé cuál era.
Puedo pagar {MONEY:1.480 euros} por la reparación o {MONEY:1.720 euros} por el cambio. No he aceptado {MONEY:1480}.
Tu bolsa está junto a la puerta. La mía está en el suelo.
Puedo llevar la maleta si todavía la necesitas.
""",
}
