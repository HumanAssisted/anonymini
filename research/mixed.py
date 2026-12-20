"""Longer fictional multi-sentence examples. Clean object descriptions sit next
to real targets so tagging the entire disagreement is never rewarded.
"""

MIXED = {
    "en": """
{person}, we requested a flat wooden door with a steel handle. The one that arrived has a cracked panel, so please pause invoice {id} until the replacement arrives.
I could put down {money} for the basic work, but the estimate also lists decorative trim. We discussed it in {place} and I said I wasn't sure I wanted it.
You charged us {money} to cover the damaged floor. I can get {person} to take a photograph of the dark patch by the stove if that would help.
We left the boxes unopened. {person} counted them before the rain started, so I suspect the damage to the paper happened during delivery.
We rented the room at {address} from {org}. I only asked for working lights, white walls and clean tables. None of that requires new furniture.
Send the estimate to {contact}. The price of the fabric and the labor should be separate, and the price of the replacement cushion should include shipping.
The sales assistant at {org} says removing the broken pipe was extra work. Please tell me why this didn't appear in the written offer of {money}.
The rear wheel came loose on the way to work. I might accept a replacement from {person} if we can agree in advance on the cost of fitting it.
If the repair takes {duration}, I will need another way to reach the shop. I told {first} I cannot carry the boards on the bus.
I had asked {person} to shorten the curtains, not to dye them. Please put any refund back in account {account} after we confirm the amount.
No one agreed to the new timetable. {person} can cover the late shift if the landlord lets us leave a spare key in the back office.
Did you see the scratches on the lid when you got to {place}? They are too deep to polish out. I have already sent photos to {contact}.
The wall needs a coat of paint and the window needs a new latch. I am prepared to ask {org} for a revised quote but cannot approve it yet.
{person} thinks the cause is wear on the motor. The technician found a loose belt after cleaning the filter and asked for an extra {money}.
I'm {age}. I requested a seat close to the entrance because the aisle gets crowded. {org} offered to refund the ticket instead, but I haven't decided.
As someone who is {ethnicity}, I want the notice translated. The clerk at {org} asked me to fill out a second form. Is the first request still open?
I work as {job}. I told {person} the wiring in the hall was loose. The damage to the floor was already there when I moved in.
The train broke down just before {event}. I asked for a ticket refund, and the station manager proposed a credit of {money}. That is not what I requested.
Our timetable changed following {occasion}. The public entrance is still closed, and we need a temporary ramp before another lesson can take place.
{person} is {trade}. The owner claims the spare part was never returned. We believe the problem is a missing receipt, not a missing part.
I was listed as {trade} when {org} moved offices. I signed for the moving crates. That does not mean I authorized the company to dispose of the records.
A packing strap snapped while we were moving {object}. I only want the strap replaced. {first} suggested replacing the whole thing and charging for labor.
My neighbor works in {detail}. If a delivery was made there, why did you charge {money} to my account? I might be mistaken about the date.
{person} brought {oddity} to the shop in {place}. We had agreed to repair the clasp but had never discussed a fee for storage.
Please cancel my booking because of {occasion}. I asked {org} for a schedule change first. Their answer was that the room was already booked.
I showed the clerk {oddity} and asked for a duplicate receipt. The clerk said that invoice {id} was still open. I dispute the charge.
I changed the booking on {date}. After {event}, the venue offered a voucher. I would rather use the voucher for another visit than lose the balance.
My question for {person} was about the route to {detail}. I have no idea who took the equipment out of the truck, and I cannot help identify the driver.
I did not ask for a new floor. My concern is the loose plank by the sink and the gap under the cabinet. Can you come back when the kitchen is clear?
Please hold the package until the paint is dry. If the label peels off again, we will have to write the address on a separate piece of paper.
The brown stain by the doorway might come from an old leak. I don't know if that happened before the work started. Please keep the original quote.
Our technician checked the indicator twice and it was still flashing. We need to read the meter together before I agree to pay the higher amount.
The ground below the fence is uneven. Can we leave the stones where they are until we decide if we need a step or a ramp?
I was waiting by the side entrance, holding the keys. When the light came on I opened the gate, but I did not let anyone into the building.
""",
    "sv": """
{person}, dörren till förrådet kärvar och handtaget sitter löst. Jag bad bara om en justering. Varför står ett helt nytt lås på faktura {id}?
Vi kan betala {money} för det arbete som redan är klart. Resten får vänta tills ni har lagat sprickan i golvet vid köksfönstret.
Efter mötet i {place} lovade jag att titta på skadan en gång till. Jag har aldrig sagt att jag tar på mig kostnaden för allt material.
Det var {person} som hämtade kassarna hos oss. Tyget låg i en plastpåse när det lämnades ut och vi vet inte när det blev blött.
På {address} finns det bara plats för ett litet bord och några stolar. Vi beställde inga hyllor från {org}. Kan ni hämta dem utan kostnad?
Skicka det nya underlaget till {contact}. Det ska gå att se vad själva besöket kostar och vad ni tar för arbetet med den trasiga kranen.
På {org} sa de att brädorna skulle vara obehandlade. Jag fick betala {money} extra för en ytbehandling jag aldrig beställt.
När {person} kom tillbaka var cykeln låst men kedjan var av. Jag kan köpa en ny kedja om du hjälper till att sätta den på plats.
Om ni behöver {duration} till för att laga bilen får ni ordna en lånebil. Jag måste kunna ta mig hem från jobbet på kvällen.
Jag bad {person} att sy i knappar, inte att korta ärmarna. En eventuell återbetalning kan gå till konto {account} när vi är överens om beloppet.
Det är fortfarande oklart vem som ska öppna på morgonen. {person} kan ställa upp om det går att komma in utan att väcka resten av huset.
Såg du reporna på bordsskivan när du hämtade bordet i {place}? Jag skickade bilder till {contact} så snart jag upptäckte dem.
Trappsteget sitter löst och räcket måste skruvas fast. Jag kan be {org} om en offert men behöver prata med de andra innan jag beställer något.
Enligt {person} hade motorn gått sönder. När filtret rengjordes visade det sig att en skruv satt löst. Nu vill ni ändå ha {money} för bytet.
Jag är {age} år och behöver en plats nära utgången. På {org} erbjöd de mig pengarna tillbaka men jag vill helst vara med på mötet.
Jag är {ethnicity} och bad om information på mitt eget språk. Den som tog emot min fråga hos {org} sa att jag skulle få ett brev. Jag väntar fortfarande.
Jag jobbar som {job} och måste kunna förvara verktygen torrt. Det fanns redan en fuktskada bakom skåpet när {person} lämnade över nycklarna.
Strax före {event} ställdes tåget in. Personalen föreslog ett tillgodokvitto på {money}, men jag vill kunna använda biljetten för hemresan.
Vi behövde ändra planeringen på grund av {occasion}. Huvudingången är fortfarande stängd och rampen vid sidan av trappan är för smal.
Enligt annonsen är {person} {trade}. Tvisten gäller vem som tog emot den gamla reservdelen. Jag tror att det är kvittot som saknas, inte själva delen.
När {org} flyttade presenterades jag som {trade}. Jag skrev under när lådorna kom men har inte sagt att någon får slänga handlingarna.
En lastrem gick sönder när vi fraktade {object}. Jag vill betala för en ny rem. Det var {first} som föreslog att vi skulle byta ut allt.
Min granne har nyckel till {detail}. Om leveransen hamnade där förstår jag inte varför ni drog {money} från mitt konto utan att fråga först.
Jag lämnade in {oddity} på en verkstad i {place}. Vi hade talat om att laga spännet men ingen nämnde någon kostnad för förvaring.
Bokningen måste flyttas på grund av {occasion}. Jag frågade först om en annan tid hos {org} och fick besked om att lokalen var upptagen.
Jag visade upp {oddity} och bad om en kopia på kvittot. Personen i kassan sa att faktura {id} var obetald. Det stämmer inte enligt mig.
Vi pratade om återbetalningen efter {event}. Jag hade redan meddelat {person} att jag hellre ville komma tillbaka en annan dag.
Jag frågade {person} hur man hittar till {detail}. Det var ingen beställning och jag vet inte vem som lastade av bilen senare på kvällen.
Tapeten i hallen har lossnat i hörnet vid dörren. Vi vill gärna veta om det räcker att fästa den igen innan vi bestämmer oss för något större.
Ska vi låta paketet stå kvar tills limmet har torkat? Om lappen faller av igen får vi nog skriva direkt på kartongen.
Märket på väggen kan komma från en gammal vattenläcka. Vi minns inte om det fanns där innan ni började måla. Behåll den första offerten så länge.
Lampan blinkade trots att säkringen var hel. Vi behöver läsa av mätaren tillsammans innan jag kan godkänna den nya avgiften.
Det är ojämnt vid staketet och det ligger grus över hela uppfarten. Kan vi vänta med asfalten tills vi har bestämt hur brett det ska vara?
På morgonen var båda handtagen trasiga och dörrarna gick inte att stänga ordentligt. Jag vet inte vem som var sist kvar i lokalen.
""",
    "es": """
{person}, el sofá que llegó a casa tiene una pata suelta. En la factura {id} figura un recargo por el montaje y nadie se quedó a montarlo.
Puedo dejar {money} en concepto de reserva si me garantizan que habrá sitio para las cajas debajo de la mesa. Necesito una respuesta antes de salir de casa.
Cuando nos vimos en {place} dije que iba a preguntar cuánto costaría cambiar el cristal. Eso no significa que puedas encargarlo sin consultar el precio.
Fue {person} quien recibió los paquetes. La cinta seguía en su sitio y por fuera no se veía nada raro. No sabemos cuándo se rompieron las tazas.
En {address} no hay sitio para un mueble tan grande. Solo pedimos una mesa plegable a {org}. ¿Pueden llevarse también el embalaje cuando vengan?
Manda una copia del presupuesto a {contact}. Por favor, separa los gastos de transporte de lo que cobras por subir el material al piso.
La persona que me atendió en {org} insistió en que el envío era gratuito. Entonces, ¿por qué tengo que pagar {money} más antes de retirar el aparato?
Cuando {person} devolvió la bicicleta el freno trasero rozaba la rueda. Aceptaría que se hiciera un ajuste si no tengo que llevarla otra vez al taller.
Si el arreglo va a tardar {duration} pediré prestada otra máquina. No puedo dejar las prendas sin terminar hasta que llegue la pieza.
Le encargué a {person} un forro nuevo para el abrigo. No pedí que cambiaran la cremallera. Si procede un abono, pueden hacerlo a la cuenta {account}.
El turno de noche no estaba previsto. {person} podría cubrirlo en caso de que se autorice un descanso antes del turno siguiente.
¿Ya estaba roto el marco cuando recogiste el cuadro en {place}? Envié las fotos a {contact} en cuanto vi la grieta al sacar el cuadro de la caja.
Falta una baldosa y la barandilla del tramo superior se mueve. Puedo pedir a {org} que revise la escalera, pero no he aprobado ninguna obra.
Según {person}, era necesario cambiar el motor. El técnico encontró una correa floja y ahora pide {money} por un trabajo que no habíamos autorizado.
Tengo {age} años y pedí una silla cerca de la salida. La respuesta de {org} fue ofrecerme un reembolso. Mi intención sigue siendo asistir a la reunión.
Soy de la comunidad {ethnicity} y pedí recibir la comunicación en mi idioma. En {org} me dijeron que ya habían enviado la carta. Sigo esperando una copia.
Trabajo como {job} y necesito un espacio seco para guardar mis herramientas. La humedad ya estaba allí cuando {person} me entregó las llaves.
El servicio de autobuses se suspendió cuando tuvo lugar {event}. Me ofrecen un vale por {money}, pero preferiría cambiar la fecha del viaje.
Tuvimos que cambiar el horario cuando ocurrió {occasion}. La entrada sigue cerrada y hace falta una rampa provisional para volver a dar las clases.
{person} trabaja como {trade}. La duda es quién recibió la pieza de recambio. Me parece que lo que no aparece es el recibo.
Cuando {org} se mudó yo trabajaba como {trade}. Mi firma acredita que llegaron las cajas, no que di permiso para tirar los documentos.
Se rompió una correa al trasladar {object}. Basta con reparar la correa. La idea de sustituirlo todo fue de {first} y aún no he dado mi opinión.
La vecina tiene una llave para entrar en {detail}. Si el pedido se entregó allí, quiero saber por qué cargaron {money} en mi cuenta antes de preguntarme.
Llevé {oddity} a un taller de {place}. Hablamos de arreglar el cierre pero nadie mencionó una tarifa de almacenaje.
Quiero cambiar la reserva porque coincidió con {occasion}. Ya pregunté por otra hora en {org} y me contestaron que la sala estaba ocupada.
Mostré {oddity} y solicité un duplicado del recibo. Me dijeron que la factura {id} seguía pendiente de pago. Tengo un justificante que indica lo contrario.
Tras {event} quedamos en hablar del reembolso. Ya había dicho a {person} que prefería volver en otra fecha para aprovechar el resto de la entrada.
Solo pregunté a {person} cómo llegar a {detail}. No hice ningún pedido y desconozco quién se llevó el material cuando abrieron la puerta.
Había una mancha amarilla junto a la ventana del baño. Antes de pintar encima me gustaría saber si la humedad viene del piso de arriba.
Tal vez el cable esté suelto. No tengo forma de comprobarlo desde aquí. ¿Podría venir alguien a mirar la conexión sin cobrar otra visita?
El suelo está levantado en la entrada y hay arena por todo el pasillo. Si quitamos las tablas ahora no se podrá pasar hasta que se seque el cemento.
Esa pieza ya estaba doblada antes de que llegara la furgoneta. Podemos recogerla y mirar si se puede enderezar, pero nadie ha prometido cambiarla.
Los bordes del estante estaban ásperos y faltaba un tornillo en la parte trasera. Lijar la madera no resolverá el problema del tornillo.
Estaba junto a la puerta cuando se apagaron las luces. Di la llave al encargado del edificio para que comprobara el cuadro eléctrico, sin autorizar ningún gasto extra.
""",
}

# These literal values are confined to the training split.
MIXED_VALUES = {
    "en": {
        "trade": (
            "JOB",
            "the village's last film projectionist|a gem cutter on a steamship|the retired engineer of the island tram|a sculptor of miniature theaters|the former organist at the cliff chapel|a licensed repairer of antique barometers",
        ),
        "occasion": (
            "EVENT",
            "the rescue of a swan from the fountain|the reopening of the observatory|the glass dome collapse|the library roof fire|the closing of the river crossing|the local wind orchestra reunion",
        ),
        "oddity": (
            "DETAIL",
            "the violin case inlaid with green shells|the leather pouch with a compass for a button|the painted toolbox shaped like a schooner|the purse with a bronze acorn lock|the pale trunk from the sunken tug|the travelling desk with an ivory chessboard",
        ),
    },
    "sv": {
        "trade": (
            "JOB",
            "byns sista biografmaskinist|ädelstensslipare på en ångbåt|pensionerad förare på öns spårväg|byggare av dockteatrar i miniatyr|tidigare organist i kapellet vid klippan|reparatör av antika barometrar",
        ),
        "occasion": (
            "EVENT",
            "räddningen av svanen i fontänen|återinvigningen av observatoriet|raset i glaskupolen|takbranden på biblioteket|stängningen av färjeleden|återträffen med ortens blåsorkester",
        ),
        "oddity": (
            "DETAIL",
            "fiolfodralet med gröna snäckor|skinnpåsen med en kompass som knapp|verktygslådan som ser ut som en segelbåt|väskan med ett ekollon som lås|den ljusa kistan från bogserbåten som sjönk|reseskrinet med ett schackbräde på locket",
        ),
    },
    "es": {
        "trade": (
            "JOB",
            "proyeccionista del cine flotante|tallista de gemas en un barco de vapor|maquinista del tranvía de la isla|artista de teatros en miniatura|organista de la capilla del acantilado|especialista en arreglar barómetros antiguos",
        ),
        "occasion": (
            "EVENT",
            "el rescate del cisne en la fuente|la reapertura del observatorio|el derrumbe de la cúpula de cristal|el incendio en el tejado de la biblioteca|el cierre del paso fluvial|el reencuentro de la banda del pueblo",
        ),
        "oddity": (
            "DETAIL",
            "el estuche de violín con conchas verdes|la bolsa con una brújula en vez de botón|la caja de herramientas en forma de velero|el bolso con un broche de bellota|el baúl del remolcador hundido|el escritorio portátil con un tablero de ajedrez en la tapa",
        ),
    },
}
