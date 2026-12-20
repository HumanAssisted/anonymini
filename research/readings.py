"""Matched readings and wider context for fictional adult dispute paragraphs.

Each line keeps one word constant and changes what that word is doing.
Both readings and both positions are a single training family. No pairs
are selected from the validation split or the evaluation conversations.
"""

READINGS = {
    "en": """
Ash from the stove is settling on the clean sheets in our yard.|{PERSON:Ash} draped a cover over the stove before leaving for work.
Basil wilts in this patch of ground because the drain floods it.|{PERSON:Basil} thinks the drain is too close to the garden wall.
Hope of recovering the deposit is fading with every delay.|{PERSON:Hope} returned the key while the inspection was in progress.
Patience ran out when the lift failed again during the move.|{PERSON:Patience} wrote down each delay and asked for a smaller fee.
Grace periods vary between the two copies of the lease.|{PERSON:Grace} read both copies and noticed the late fee was different.
Faith in that repair faded when water started coming through again.|{PERSON:Faith} saw water coming through where the roof was patched.
Fern roots are growing through the timber under our steps.|{PERSON:Fern} put down a board so we could use the steps safely.
Pearl buttons came loose from the coat as soon as I put it on.|{PERSON:Pearl} altered the coat after we agreed on a price.
Ruby glass should have been packed separately from the plates.|{PERSON:Ruby} counted the plates before the boxes were sealed.
Olive oil spilled onto the parcel before we could open it.|{PERSON:Olive} sent a photo of the oily stain on the unopened parcel.
Hazel branches are pressing against the cable outside our window.|{PERSON:Hazel} asked the caretaker about pruning the branches.
Amber lights flash on the pump even when it is switched off.|{PERSON:Amber} noticed a flashing light just before the pump failed.
Clay from the construction work clogs the shared path after rain.|{PERSON:Clay} hauled the last bag of rubble past our door.
Dawn deliveries wake the people who work late shifts here.|{PERSON:Dawn} suggested moving the deliveries to the afternoon.
Heather planted along the fence has spread into our vegetable bed.|{PERSON:Heather} believes we moved the fence without asking.
Jade tiles were part of the sample but the delivery was all cream.|{PERSON:Jade} showed us a darker sample when we placed the order.
Violet ink bled onto the other pages in the parcel.|{PERSON:Violet} packed the papers before the ink had fully dried.
Willow baskets bend easily when they are left near a radiator.|{PERSON:Willow} stored all the baskets beside a radiator.
Reed mats work better in the hall if they are fixed to the floor.|{PERSON:Reed} fell in the hall when the mat slid away.
Frost forms inside the window even after the new seal went in.|{PERSON:Frost} supplied the seal and offered to check the window.
Stone steps at the rear become slippery unless someone clears them.|{PERSON:Stone} left the yard without spreading grit on the steps.
Sage leaves turned black after the neighbor sprayed the hedge.|{PERSON:Sage} offered to share the cost of a new hedge.
Bell wires were hanging loose after the door frame was replaced.|{PERSON:Bell} came back to connect the wires but the buzzer still sticks.
Chase the last bubbles out before you put the film back on the window.|{PERSON:Chase} removed the film when the glass started to crack.
Page through the work order and check which parts were included.|{PERSON:Page} left the work order on the counter for us.
Mason jars need padding between them or the lids will dent the glass.|{PERSON:Mason} unloaded the jars at the wrong entrance.
Miles of thread went to waste because the machine kept skipping stitches.|{PERSON:Miles} took the machine apart to see why it skipped stitches.
Ginger tea was the drink listed on the order form.|{PERSON:Ginger} asked for a different drink after reading the menu.
Holly berries stain the paving under the shared washing line.|{PERSON:Holly} would prefer to keep the washing line where it is.
Crystal bowls are missing from the box we left in storage.|{PERSON:Crystal} picked up the empty box while we were away.
Copper pipes made a lot less noise before the valve was changed.|{PERSON:Copper} changed the valve without telling us which parts were new.
Rowan trees block the afternoon sun from reaching the shared garden.|{PERSON:Rowan} wants to take the trees out this winter.
River water backed up through the service entrance after the work.|{PERSON:River} blocked the service entrance while unloading the van.
Summer bookings were supposed to include use of the outdoor tables.|{PERSON:Summer} booked the room on the understanding that tables were included.
Autumn leaves keep blocking the vent above the side entrance.|{PERSON:Autumn} wants us to pay for moving that vent.
Ocean spray damaged the bindings while the books were on display.|{PERSON:Ocean} claims the bindings were damaged in transit.
Rain came through the seam where the tent was stitched together.|{PERSON:Rain} took down the leaking tent and folded it away.
Cherry wood darkens with use but the new panel looks almost black.|{PERSON:Cherry} replaced the panel before we chose the finish.
Sterling silver should not leave green marks on my skin.|{PERSON:Sterling} described the bracelet as silver when I bought it.
Cook the vegetables separately if the pan is too small.|{PERSON:Cook} asked us to return the pan after the meal.
""",
    "sv": """
Björk passar bättre än furu till skivan som vi ska ha i köket.|{PERSON:Björk} bytte skivan i köket utan att fråga vilken färg vi ville ha.
Alm växer nära husväggen och rötterna trycker mot ledningen.|{PERSON:Alm} flyttade ledningen när vi var bortresta.
Asp ger kortare brinntid än den ved vi beställde.|{PERSON:Asp} levererade veden efter att vi hade avbokat den.
Gran användes till väggen trots att offerten gällde furu.|{PERSON:Gran} räknade på vad det skulle kosta att byta väggen.
Sand fastnar i låset när dörren står öppen mot gården.|{PERSON:Sand} lämnade dörren öppen när låset kärvade.
Skog på andra sidan vägen skymmer utsikten från stugan.|{PERSON:Skog} lovade att vi skulle få ett rum med utsikt.
Strand och badplats ingick i annonsen men vägen dit är stängd.|{PERSON:Strand} lade ut annonsen innan vägen stängdes.
Stål rostar snabbt om skyddet repas under transporten.|{PERSON:Stål} tog av skyddet för att kunna visa oss repan.
Storm och regn gjorde att vi fick ställa in utflykten.|{PERSON:Storm} lovade att vi skulle få tillbaka hela avgiften.
Vind från det öppna fönstret fick dörren att slå igen.|{PERSON:Vind} stängde fönstret innan vi hade hunnit vädra.
Frost på insidan av rutan tyder på att något är fel med listen.|{PERSON:Frost} satte in en ny list men det drar fortfarande.
Fält med högt gräs ligger mellan stugan och vägen ner till sjön.|{PERSON:Fält} ville gå en annan väg ner till sjön.
Snö från taket rasar ner över cyklarna när det blir varmt.|{PERSON:Snö} flyttade cyklarna till den del av gården som är täckt.
Åker och äng ingick i arrendet när vi skrev på.|{PERSON:Åker} räknade med att få använda hela marken till odling.
Äng med högt gräs lockar in fästingar på våra uteplatser.|{PERSON:Äng} ville vänta med att klippa gräset tills alla hade svarat.
Bro mellan husen saknas trots att den finns med på ritningen.|{PERSON:Bro} skickade en ritning innan vi hade bestämt var huset skulle stå.
Gren efter gren har brutits av när lastbilen kört förbi.|{PERSON:Gren} bad föraren att ta den andra vägen med lasten.
Ros och lavendel står på etiketten men tvålen luktar bara citron.|{PERSON:Ros} läste upp vad som stod på etiketten för oss.
Lilja är en doft jag bad er undvika i buketten.|{PERSON:Lilja} beställde buketten men fick aldrig se ett foto.
Rönn fungerar bra som häck om den får växa i fred.|{PERSON:Rönn} säger att vi klippte häcken för långt in.
Rask leverans var villkoret för att vi skulle handla här.|{PERSON:Rask} lovade snabb leverans om vi betalade direkt.
Lugn musik hörs tydligt genom väggen även när vi sänker volymen.|{PERSON:Lugn} bad oss sänka volymen innan gästerna hade gått.
Blank färg visar varje ojämnhet på väggen i hallen.|{PERSON:Blank} tog med sig färgen när arbetet var klart.
Lång väntan på reservdelar gjorde att vi fick hyra en annan maskin.|{PERSON:Lång} fick låna en annan maskin medan verkstaden väntade på delar.
Ren tvätt får fläckar om jag hänger den nära grinden.|{PERSON:Ren} flyttade tvättlinan när jag var på jobbet.
Hård vind sliter i tyget som ni satte upp över entrén.|{PERSON:Hård} beställde tyg till entrén utan att ta mått.
Fin sand kommer in under listen hur ofta jag än sopar.|{PERSON:Fin} bytte listen när jag påpekade att den hade lossnat.
Mild tvål räcker inte för att få bort märkena efter tejpen.|{PERSON:Mild} försökte få bort tejpen utan att skada lacken.
Vit färg syns på beslagen trots att ni skulle täcka över dem.|{PERSON:Vit} tog loss beslagen när vi målade om porten.
Svart rök kom ur motorn så fort vi startade den efter servicen.|{PERSON:Svart} sa att motorn fungerade när den lämnade verkstaden.
Grön text går knappt att läsa mot den mörka bakgrunden.|{PERSON:Grön} godkände bara storleken på texten och inte färgen.
Stark lukt av lim gjorde att vi inte kunde använda rummet.|{PERSON:Stark} märkte lukten när vi kom in i rummet.
Kraft behövs för att dra ut lådan efter att ni monterat den.|{PERSON:Kraft} tog med sig den trasiga lådan för att få den lagad.
Lager av damm ligger kvar på hyllan efter städningen.|{PERSON:Lager} gick igenom rummet när städningen var klar.
Mörk olja läcker ut där slangen möter pumpen.|{PERSON:Mörk} hittade läckan när vi provade pumpen.
Torv ingick i priset för jorden när vi bad om en offert.|{PERSON:Torv} lämnade ett lägre pris vid vårt förra samtal.
Hall och kök var nymålade när vi flyttade in.|{PERSON:Hall} tog bilder när vi lämnade tillbaka nycklarna.
Hage för hästarna utlovades men det saknas stängsel på ena sidan.|{PERSON:Hage} ville att vi skulle stå för hela stängslet.
Hamn och parkering ligger längre bort än vad annonsen antydde.|{PERSON:Hamn} visade oss var vi kunde ställa bilen under besöket.
Frisk luft kommer bara in om vi lämnar dörren öppen.|{PERSON:Frisk} såg att ventilen var stängd när vi kom hem.
""",
    "es": """
Paz y descanso eran parte de lo que buscábamos al alquilar la casa.|{PERSON:Paz} pidió una habitación alejada de las obras.
Sol directo y lluvia son dos cosas que la lámina tiene que soportar.|{PERSON:Sol} pidió que cambiaran la lámina al ver las primeras manchas.
Luna y estrellas eran parte del dibujo que pedimos para el dormitorio.|{PERSON:Luna} eligió un tono más oscuro para el dormitorio.
Estrella o círculo, el adorno tiene que caber en el hueco del mueble.|{PERSON:Estrella} quiere cambiar el remate porque llegó roto.
Cruz y flecha están al revés en el plano de la entrada que imprimieron.|{PERSON:Cruz} guardó una copia del dibujo antes de que cambiaran la entrada.
Luz y ventilación son requisitos básicos para poder trabajar en este cuarto.|{PERSON:Luz} apagó la lámpara del pasillo al terminar su turno.
Franco y directo fue el comentario del portero sobre el mal estado del colchón.|{PERSON:Franco} mostró cómo se hundía el colchón al sentarse.
Mora y frambuesa venían mezcladas en el pedido que debía ser solo de fresa.|{PERSON:Mora} revisó el pedido antes de que se cerraran las cajas.
Alba y ocaso son los momentos de más ruido en el camping.|{PERSON:Alba} anotó las horas en que se oía ruido en la parcela.
Esperanza de cobrar ya no me queda después de tantos retrasos.|{PERSON:Esperanza} pidió un anticipo para poder encargar los materiales.
Mar de fondo y viento fuerte impidieron la salida que ya habíamos pagado.|{PERSON:Mar} ofreció cambiar el paseo por otra actividad.
Sierra y taladro estaban incluidos en el alquiler del taller.|{PERSON:Sierra} devolvió el taladro pero dejó las otras herramientas en el taller.
Pino en vez de roble abarata la puerta pero afecta al acabado.|{PERSON:Pino} ofreció rebajar el precio si usábamos otra madera.
Ríos de agua bajaban por la escalera cuando llegué al local.|{PERSON:Ríos} llamó al encargado en cuanto vio el agua en la escalera.
Piedra natural es lo que figura en la factura del suelo.|{PERSON:Piedra} trajo una muestra del suelo para comparar los tonos.
Reyes y peones venían juntos en la misma bolsa y falta una ficha.|{PERSON:Reyes} abrió la bolsa delante de mí y contó las fichas.
Campos en blanco quedaron en el formulario porque nadie sabía qué poner.|{PERSON:Campos} entregó el formulario antes de que cambiara el plazo.
Prado y huerto tienen que compartir el agua según el reparto anterior.|{PERSON:Prado} regó el huerto mientras los demás esperaban su turno.
Arenas finas se cuelan por la junta cada vez que limpiamos el patio.|{PERSON:Arenas} cambió la junta para evitar que entrara arena.
Naranjo y limonero comparten el mismo tubo de riego desde la reforma.|{PERSON:Naranjo} quiere que paguemos todo el tubo de riego.
Lago y playa quedaban mucho más lejos de lo que indicaba el anuncio.|{PERSON:Lago} retiró el anuncio después de recibir nuestra queja.
Rojas eran las cortinas que encargamos y llegaron de color naranja.|{PERSON:Rojas} revisó el pedido de cortinas antes de confirmar la entrega.
Lima fina y papel de lija faltaban en la caja de herramientas.|{PERSON:Lima} guardó las herramientas antes de que llegara el repartidor.
León y tigre venían con la base rota en el juego de figuras que nos vendieron.|{PERSON:León} devolvió el juego en cuanto vio que estaba incompleto.
Fuertes rachas de viento levantaron parte del techo que acababan de colocar.|{PERSON:Fuertes} mandó una foto del techo al acabar las obras.
Mesa y sillas tenían el mismo precio en la etiqueta del escaparate.|{PERSON:Mesa} dice que la etiqueta correspondía solo a las sillas.
Reina y torre llegaron con la base rota y no encajan en el tablero.|{PERSON:Reina} dejó el tablero envuelto en la puerta del almacén.
Guerra de precios o no, el proveedor debe respetar el importe del pedido.|{PERSON:Guerra} cambió de proveedor sin consultar el coste del envío.
Blanca era la funda cuando la dejamos en la tintorería.|{PERSON:Blanca} dejó la funda en la tintorería y perdió el comprobante.
Vela y mástil se alquilaban juntos según el cartel del embarcadero.|{PERSON:Vela} recogió el mástil cuando ya se había cerrado la oficina.
Concha y grava no eran parte del pedido de arena para el jardín.|{PERSON:Concha} apartó una muestra de arena antes de vaciar el saco.
Perla es el acabado que elegimos para los tiradores nuevos.|{PERSON:Perla} pidió cambiar los tiradores pero quería conservar los cajones.
Victoria o derrota, habíamos quedado en repartir los gastos del viaje.|{PERSON:Victoria} ganó una reserva que ahora quieren cobrarle.
Paloma y rama forman parte del dibujo que falta en la última página.|{PERSON:Paloma} señaló el error al revisar la última página.
Consuelo me da saber que guardaron las piezas de la cerradura anterior.|{PERSON:Consuelo} dejó las piezas en una caja junto a la puerta.
Ángel de yeso es lo que pone en el albarán de las figuras que llegaron rotas.|{PERSON:Ángel} firmó el albarán antes de abrir la caja.
Sal de la cocina mientras arreglo la puerta que se ha quedado atascada.|{PERSON:Sal} intentó abrir la puerta sin tocar la bisagra.
Valle abajo recibimos menos agua desde que cambiaron la tubería.|{PERSON:Valle} recibió el aviso de corte después de que cerraran la llave.
Pilar y viga siguen torcidos después de las obras en la entrada.|{PERSON:Pilar} llevó el plano a la reunión para explicar qué quería cambiar.
Castaño oscuro pedí para el marco y la muestra que enviaron parece negra.|{PERSON:Castaño} pagó la muestra pero no autorizó la fabricación del marco.
""",
}

CONTEXT = {
    "en": (
        "There is another point I would like you to consider.",
        "I think we remember this differently.",
        "That leaves out part of what happened.",
        "Here is why I am still asking about the cost.",
        "I would like a chance to explain.",
        "I have been thinking about what you said.",
        "There is a detail missing from your account.",
        "That does not settle the question for me.",
        "Let me explain why this matters to us.",
        "We should check what happened before making a decision.",
        "I am willing to discuss it again.",
        "My concern goes beyond the price.",
    ),
    "sv": (
        "Det finns en sak till som jag vill ta upp.",
        "Jag tror att vi minns det här på olika sätt.",
        "Det är bara en del av vad som hände.",
        "Jag ska förklara varför jag frågar om kostnaden.",
        "Jag vill gärna få säga hur jag ser på saken.",
        "Jag har tänkt på det du sa.",
        "Det saknas en detalj i din beskrivning.",
        "Det räcker inte som svar för min del.",
        "Jag vill förklara varför det här är viktigt för oss.",
        "Vi borde ta reda på vad som hände innan vi bestämmer något.",
        "Jag kan tänka mig att prata om det igen.",
        "Det är mer än priset som bekymrar mig.",
    ),
    "es": (
        "Me gustaría comentar otra cosa antes de decidir.",
        "Creo que lo recordamos de forma distinta.",
        "Eso es solo una parte de lo que ocurrió.",
        "Tengo un motivo para preguntar por el coste.",
        "Me gustaría poder dar mi versión.",
        "He estado pensando en lo que me dijiste.",
        "Falta un detalle en tu explicación.",
        "Para mí la cuestión sigue abierta.",
        "Quisiera explicar por qué nos importa.",
        "Conviene aclarar lo que pasó antes de tomar una decisión.",
        "Podemos volver a hablar del asunto.",
        "Me preocupa algo más que el precio.",
    ),
}


def readings(language):
    """Yield ordinary and identifying uses with or without a prior sentence."""
    for i, pair in enumerate(READINGS[language].strip().splitlines()):
        common, named = pair.split("|")
        first = common.split()[0]
        if not named.startswith("{PERSON:" + first + "} "):
            raise ValueError("mismatched reading")
        lead = CONTEXT[language][i % len(CONTEXT[language])]
        for clause in (common, named):
            yield pair, clause
            yield pair, lead + " " + clause


# A slot marked None changes a substantive condition or an ordinary
# physical detail. Covering it would change the meaning of the exchange.
VALUES = {
    "en": {
        "fee": ("MONEY", "£16.40|€38|$23.75|CHF 42|USD 18|£29"),
        "specialist": (
            "JOB",
            "map illuminator|glass harmonica tuner|sundial engraver|wheelwright|shipwright|silversmith",
        ),
        "workshop": (
            "ORG",
            "Snowcap Foundry|Reedlight Bindery|Northwick Metalwork|Starling Textiles|Thornwick Joinery|Foxmere Ceramics",
        ),
        "gathering": (
            "EVENT",
            "the midnight orchard fair|the windmill light parade|the revival of the salt tram|the launch of the paper lighthouse|the flood at the puppet auction|the opening of the chalk railway",
        ),
        "curiosity": (
            "DETAIL",
            "oak cabinet with a map carved into each leg|painted tin globe with a hidden compartment|round wooden table with an inlaid silver compass|lacquered chest shaped like a double bass|mosaic of the old station made from buttons|green enamel kettle on a carved wooden cradle",
        ),
        "damage": (
            None,
            "a split base|a large crack|a fresh dent|a scuff along the side|a deep scratch|a damaged corner",
        ),
        "routine": (
            None,
            "the usual delivery|our lunch break|the morning handover|the staff meeting|the annual inspection|the last maintenance visit",
        ),
        "service": (None, "cleaning|regular maintenance|assembly|delivery|storage|collection"),
        "ordinary_goods": (
            None,
            "bedside tables|paper cups|storage bins|plastic buckets|bath towels|seat cushions",
        ),
        "color": (None, "Dark red|Pale blue|Light green|Warm yellow|Deep purple|Bright orange"),
        "material": (None, "Wax|Oil|Dust|Glue|Rust|Paint"),
        "outdoors": (None, "Grass|Water|Mud|Snow|Gravel|Salt"),
        "finish": (None, "Sand|Wipe|Clean|Wash|Rinse|Dry"),
    },
    "sv": {
        "fee": ("MONEY", "85 kr|SEK 225|€35|180 kr|SEK 75|99 kr"),
        "specialist": (
            "JOB",
            "dockmakare|bälgmakare|förgyllarmästare|klockgjutare|pianostämmare|skeppsbyggare",
        ),
        "workshop": (
            "ORG",
            "Granlyckans Gjuteri|Rostvikens Kakel|Kindalens Bokbinderi|Uddhamns Lackering|Kvällsbågens Snickeri|Sjöbackens Vävstuga",
        ),
        "gathering": (
            "EVENT",
            "Nattlyktornas Parad|Kopparportens Marknad|invigningen av den flytande verkstaden|översvämningen vid säckpipstävlingen|flytten av den gula kvarnen|sjösättningen av isbåten",
        ),
        "curiosity": (
            "DETAIL",
            "det blå skåpet med en karta i varje dörr|det runda bordet med infällda mynt|den handsnidade lådan som liknar ett dragspel|den målade jordgloben med ett lönnfack|träskulpturen av båten i rondellen|lampan av gamla kopparrör från fyren",
        ),
        "damage": (
            None,
            "en lång spricka|ett nytt märke|en djup repa|en skadad kant|en stor fläck|ett hack på sidan",
        ),
        "routine": (
            None,
            "leveransen|lunchrasten|skiftbytet|personalmötet|den årliga kontrollen|det senaste besöket",
        ),
        "service": (None, "städning|underhåll|montering|leverans|förvaring|hämtning"),
        "ordinary_goods": (None, "sängbord|pappersmuggar|plastlådor|hinkar|badlakan|sittdynor"),
        "color": (None, "Mörkröd|Ljusblå|Ljusgrön|Gul|Lila|Orange"),
        "material": (None, "Vax|Olja|Damm|Lim|Rost|Färg"),
        "outdoors": (None, "Gräs|Vatten|Lera|Slask|Grus|Salt"),
        "finish": (None, "Slipa|Torka av|Rengör|Tvätta|Skölj|Putsa"),
    },
    "es": {
        "fee": ("MONEY", "16,50 €|35 EUR|€18|$27.50|€42|25 €"),
        "specialist": (
            "JOB",
            "maestro campanero|tallador de nácar|relojero de torre|forjador de espadas|encuadernador de partituras|constructor de laúdes",
        ),
        "workshop": (
            "ORG",
            "Cerámica Brisal|Encuadernaciones Noralba|Herrería Anteluna|Tapicería Plumazul|Fundición Rocaniebla|Imprenta Limonar",
        ),
        "gathering": (
            "EVENT",
            "la Feria de los Faroles|la Procesión de las Cucharas|la apertura del tranvía de sal|la mudanza de la casa flotante|la inundación del museo de títeres|la quema de máscaras en la subasta",
        ),
        "curiosity": (
            "DETAIL",
            "el armario de roble con mapas en las puertas|la mesa redonda con monedas incrustadas|el cofre pintado con forma de guitarra|el globo de hojalata con un cajón oculto|la escultura del barco hecha con botones|la lámpara de tubos de cobre del faro",
        ),
        "damage": (
            None,
            "una grieta larga|una marca nueva|un arañazo profundo|un borde roto|una mancha grande|una muesca en un lado",
        ),
        "routine": (
            None,
            "la entrega semanal|la pausa para comer|el cambio de turno|la reunión de personal|la inspección anual|la última visita",
        ),
        "service": (None, "limpieza|mantenimiento|montaje|entrega|almacenamiento|recogida"),
        "ordinary_goods": (
            None,
            "mesitas|vasos de papel|cajas de plástico|cubos|toallas de baño|cojines",
        ),
        "color": (
            None,
            "Rojo oscuro|Azul claro|Verde suave|Amarillo intenso|Morado oscuro|Naranja vivo",
        ),
        "material": (None, "Cera|Aceite|Polvo|Pegamento|Óxido|Pintura"),
        "outdoors": (None, "Hierba|Agua|Barro|Nieve|Grava|Sal"),
        "finish": (None, "Lija|Seca|Limpia|Lava|Enjuaga|Pule"),
    },
}

SCENES = {
    "en": """
Your {specialist} looked at the work before the delivery and advised us to keep the wrapping. We did exactly that.
Try asking the {specialist} whether the repair was necessary before deciding who should pay for it.
Repairs by a {specialist} cost more than I expected. I might accept the fee for labor if you cover the parts.
An independent {specialist} checked the sample and found no fault in the material. I still doubt we got what we ordered.
I took the estimate to a {specialist} at {workshop}. The price included the visit but did not include travel outside the area.
Nobody told the {specialist} to start work. I asked for an estimate and I am still waiting for it in writing.
{workshop} charged us {fee} to collect the goods even though collection was included in the price we paid.
According to the invoice from {workshop}, our {service} costs doubled. We had no warning of that change.
Extra {service} fees appear on the bill that {workshop} sent me. Can you show me the part of our order that covers them?
After our call I paid {workshop} in full. I cannot tell if the credit on this statement is for the same order.
I found an unsigned estimate in the envelope from {workshop}. That is not proof that I agreed to the work.
Both copies bear the name of {workshop}. Neither mentions a cancellation fee or a deadline for telling you.
Shortly after {gathering}, we found a deep scratch in the counter. The room had been open to everyone all morning.
Before {gathering} the leak was small. Now the paint is bubbling along the entire wall and we cannot use that room.
Our booking coincided with {gathering}. We left because the entrance was blocked and would like a refund for the unused time.
Staff working during {gathering} had access to the storage room. Nobody on our side took the key home.
Please check the receipts from {gathering} before you bill us for extra power. The lighting failed well before closing.
Noise after {gathering} kept us awake. I asked for a quiet room when we booked and am still waiting for a reply.
That {curiosity} arrived with {damage}. I will return it if you provide a box and take care of the shipping.
Someone collected my {curiosity} without giving me a receipt. They said the damage would be assessed before I had to pay.
Can you collect our {curiosity} with the rest of the order? We need a smaller van because the entrance is narrow.
Your {curiosity} had {damage} when it came into the workshop. I can show you a photograph taken before we began.
We received payment for our {curiosity} but the bank deducted {fee} for a transfer that was supposed to be free.
Nobody else has seen my {curiosity} since I left it with you. I would like it back even if the repair is unfinished.
{color} paint on the lower shelf looks different from the sample once the light is on. Can we check it together?
{material} under the lid is the reason the box will not close properly. We cannot use it to store food like this.
{outdoors} from the yard gets into the hall each time the outside door opens. A longer mat might help.
{finish} the surface before you put the handle back. I still want to see the loose part before we decide what to do.
Damaged {ordinary_goods} were mixed in with the new ones. We should count them together before you send the rest back.
Regular {service} was included in the price. I asked for the same arrangement again and you never mentioned a change.
Nothing happened during {routine} that would explain the extra charge. I am prepared to check the records with you.
Cold air comes in through the gap at the side of the door. We noticed it right after {routine} and asked for help.
Fresh marks on the floor after {routine} do not prove who made them. Plenty of people used the room after we left.
Moving the {ordinary_goods} out of the hall made it easier to open the door but it still catches on the floor.
Please compare the cost of {service} with the amount on the order before sending me another reminder.
Check the bottom of the box for {damage} before moving anything. If you spot a problem I can come over and take a look.
""",
    "sv": """
Er {specialist} undersökte varorna redan innan de skickades och bad oss att spara förpackningen. Det har vi gjort.
Be en {specialist} bedöma om arbetet behövdes innan vi bestämmer vem som ska betala för det.
Arbetet utfördes av en {specialist} och blev dyrare än jag hade tänkt mig. Jag kan stå för materialet om ni betalar resten.
En erfaren {specialist} tittade på provet och hittade inget fel. Jag är ändå osäker på om vi fick det vi beställde.
Jag visade offerten för en {specialist} på {workshop}. Besöket ingick i beloppet men inte resan hit.
Ingen bad er att anlita en {specialist}. Jag ville veta vad det skulle kosta och har ännu inte fått något svar.
{workshop} tog ut en avgift på {fee} för att köra bort emballaget fast det ingick när vi beställde varorna.
Hos {workshop} kostar samma arbete mindre än vad vi fick betala. Kan ni förklara varför beloppen skiljer sig?
Extra kostnader för {service} finns med på fakturan från {workshop}. Var i beställningen står det att vi ska betala dem?
Efter vårt samtal betalade jag hela summan till {workshop}. Jag vet inte om återbetalningen gäller samma köp.
I kuvertet från {workshop} låg en offert som ingen hade skrivit under. Det visar inte att jag har tackat ja till arbetet.
Båda kopiorna kommer från {workshop}. Ingen av dem nämner någon avgift för avbokning eller när vi måste höra av oss.
Kort efter {gathering} såg vi en djup repa i disken. Lokalen hade varit öppen för alla hela förmiddagen.
Före {gathering} var det bara en liten fläck på väggen. Nu lossnar färgen längs hela listen och vi kan inte använda rummet.
Vår bokning sammanföll med {gathering}. Vi åkte hem när vi inte kunde komma in och vill ha tillbaka pengarna för tiden vi inte kunde utnyttja.
Under {gathering} hade personalen tillgång till förrådet. Ingen av oss tog med sig nyckeln hem.
Kontrollera kvittona från {gathering} innan ni tar betalt för extra el. Belysningen slutade fungera långt före stängning.
Oljudet efter {gathering} höll oss vakna. Jag bad om ett lugnt rum redan när vi bokade men fick aldrig något svar.
När jag packade upp {curiosity} såg jag {damage}. Jag kan skicka tillbaka varan om ni står för frakten.
Någon hämtade {curiosity} utan att lämna något kvitto. Jag fick veta att skadan skulle bedömas innan jag behövde betala.
Kan ni hämta {curiosity} samtidigt med resten av beställningen? Det behövs en mindre bil eftersom infarten är smal.
Jag såg {damage} på {curiosity} redan när ni kom in med varan. Vi har kvar bilder som togs innan arbetet började.
Vi fick betalt för {curiosity} men banken drog {fee} för en överföring som skulle vara gratis.
Ingen har sett {curiosity} sedan jag bad er laga föremålet. Jag vill ha tillbaka min sak även om arbetet inte är klart.
{color} färg ser helt annorlunda ut när man tänder lampan ovanför hyllan. Kan vi titta på provet tillsammans?
{material} under kanten på locket gör att lådan inte går att stänga. Det går inte att förvara mat i den som det är nu.
{outdoors} från gården följer med in varje gång någon går genom porten. En längre matta skulle kanske hjälpa.
{finish} ytan innan ni sätter tillbaka handtaget. Jag vill se den lösa delen innan vi bestämmer hur vi ska gå vidare.
Skadade {ordinary_goods} låg bland de nya varorna. Vi borde räkna dem tillsammans innan vi skickar tillbaka resten.
Kostnaden för {service} ingick i priset förra gången. Jag bad om samma villkor igen och fick inget besked om ändringar.
Inget hände under {routine} som förklarar den extra avgiften. Jag går gärna igenom underlaget tillsammans med er.
Det drar genom springan vid dörren. Vi märkte det strax efter {routine} och bad om hjälp.
Nya märken i golvet efter {routine} säger inget om vem som gjorde dem. Många använde rummet efter oss.
Att flytta undan alla {ordinary_goods} gjorde det lättare att öppna dörren men den tar fortfarande i golvet.
Jämför kostnaden för {service} med beloppet på beställningen innan ni skickar ännu en påminnelse.
Titta efter skador i botten av lådan innan ni flyttar något. Om ni ser {damage} kan jag komma och titta.
""",
    "es": """
Su {specialist} revisó el trabajo antes de la entrega y nos aconsejó guardar el embalaje. Lo tenemos en casa.
Consulten a un {specialist} para saber si la reparación hacía falta antes de decidir quién la paga.
Contratar a un {specialist} salió más caro de lo previsto. Podría pagar la mano de obra si ustedes cubren los materiales.
Un {specialist} independiente revisó la muestra y no encontró defectos. Todavía dudo que hayamos recibido lo que pedimos.
Llevé el presupuesto a un {specialist} de {workshop}. El precio incluía la visita pero no el desplazamiento hasta aquí.
Nadie pidió que viniera un {specialist}. Pregunté cuánto costaría el trabajo y todavía espero una respuesta por escrito.
{workshop} nos cobró {fee} por retirar las cajas aunque la recogida ya estaba incluida en el precio que pagamos.
Según la factura de {workshop}, el coste de {service} se duplicó. Nadie nos avisó de ese cambio antes del pedido.
Gastos adicionales de {service} aparecen en el recibo que mandó {workshop}. Quisiera saber dónde autorizamos ese cargo.
Después de hablar contigo pagué todo lo que debía a {workshop}. No sé si el abono del extracto corresponde a la misma compra.
Encontré un presupuesto sin firmar en el sobre de {workshop}. Eso no demuestra que yo haya aceptado el trabajo.
Ambas copias llevan el nombre de {workshop}. Ninguna menciona un plazo de aviso ni un cargo por cancelar la reserva.
Poco después de {gathering} vimos una marca profunda en el mostrador. La sala había estado abierta al público toda la mañana.
Antes de {gathering} la humedad era mínima. Ahora la pintura se levanta en toda la pared y no podemos usar la sala.
Nuestra reserva coincidió con {gathering}. Nos fuimos porque el acceso estaba bloqueado y queremos un reembolso por el tiempo perdido.
Durante {gathering} el personal podía entrar en el almacén. Ninguno de nosotros se llevó la llave a casa.
Revisa los recibos de {gathering} antes de cobrar por el consumo adicional. Las luces fallaron mucho antes del cierre.
Hubo ruido tras {gathering} y no pudimos dormir. Pedí una habitación tranquila al hacer la reserva y sigo sin recibir respuesta.
Al desembalar {curiosity} encontré {damage}. Puedo devolver la pieza si me dan una caja y pagan los gastos de envío.
Alguien recogió {curiosity} sin darme un recibo. Me dijeron que revisarían el daño antes de pedirme ningún pago.
¿Pueden recoger {curiosity} junto con el resto del pedido? Necesitarán una furgoneta pequeña porque la entrada es estrecha.
Ya había {damage} en {curiosity} cuando llegó al taller. Tengo fotos de antes de empezar el trabajo.
Recibimos el pago por {curiosity} pero el banco descontó {fee} por una transferencia que debía ser gratuita.
Nadie ha visto {curiosity} desde que llevé la pieza al taller. Quiero recuperarla aunque la reparación no esté terminada.
{color} es el tono de la balda cuando encendemos la luz. Se ve bastante distinto de la muestra que nos enseñaron.
{material} o algo parecido se acumuló en el borde y la tapa ya no cierra bien. Así no podemos guardar alimentos en ella.
{outdoors} y restos de hojas se cuelan cada vez que alguien entra desde el patio. Una alfombra larga podría ayudar.
{finish} la superficie antes de volver a poner el asa. Me gustaría ver la pieza suelta antes de decidir qué hacer.
Nos mandaron {ordinary_goods} en mal estado junto con la mercancía nueva. Conviene contar todo antes de devolver el resto.
El coste de {service} venía incluido en el precio anterior. Pedí las mismas condiciones y nadie mencionó ningún cambio.
No pasó nada durante {routine} que explique el cargo extra. Podemos revisar los documentos juntos si les parece.
Entra aire por la rendija junto a la puerta. Lo notamos justo después de {routine} y avisamos para que la revisaran.
Las marcas que vimos en el suelo tras {routine} no dicen quién las hizo. Mucha gente usó la sala cuando nos fuimos.
Al retirar del pasillo el pedido de {ordinary_goods} pudimos abrir la puerta con menos esfuerzo pero sigue rozando el suelo.
Comparen el coste de {service} con el importe del pedido antes de volver a pedirnos que paguemos.
Revisa el fondo de la caja antes de mover nada. Si encuentras {damage} puedo pasar a verlo.
""",
}
