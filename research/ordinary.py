"""Ordinary circumstances, implied conditions and ambiguous household descriptions.

All characters are fictional adults. In each row the context is commonplace
enough to leave intact, unless marked explicitly in the paired examples below.
"""

ORDINARY = {
    "en": """
The latch on the main gate sticks whenever the temperature drops.
I hear a low hum from the pipes in the wall behind the kitchen sink.
There is water under the floorboards near the back door.
The plaster beside the bathroom window started cracking after the repair.
The shared driveway is too narrow for another vehicle.
I depend on the evening bus to get to work.
The morning shift leaves me enough time to collect the keys.
I do not know if the leak comes from our kitchen or the flat upstairs.
My neighbor thinks the sound might be coming from the washing machine.
We do not know whether the wall was damaged before the move.
My partner starts work early and needs to sleep during the afternoon.
The shop wants to charge for parts we never received.
The estimated cost includes fuel and labor but excludes materials.
I was told the service fee would only apply to urgent calls.
The landlord has offered to fix the tiles but will not replace the sink.
We both want to use the room on weekdays after lunch.
The repair took longer because the replacement part was unavailable.
Neither of us remembers who first reported the broken lock.
I still have no idea whether the last repair made any difference.
A draft is ready but we need to agree on who can see it.
Nobody has given permission to accept the new charge on my behalf.
The return label that came with the parcel is unreadable.
We have not agreed on how to divide next month's expenses.
Some of the paint is coming off the metal frame of the front door.
We are uncertain whether the power cut caused the freezer to stop working.
""",
    "sv": """
Låset på ytterdörren fungerar dåligt när det är kallt.
Det hörs ett svagt ljud från rören i väggen bakom diskbänken.
Det kommer in vatten under golvet vid balkongdörren.
Färgen började spricka runt fönstret efter reparationen.
Den gemensamma gården är för liten för ytterligare en bil.
Jag måste hinna med bussen för att komma till jobbet.
Om jag får morgonpasset hinner jag hämta nycklarna.
Jag vet inte om det läcker från vårt kök eller från lägenheten ovanför.
Grannen tror att ljudet kan komma från tvättmaskinen.
Vi vet inte säkert när skadan på väggen uppstod.
Min partner börjar tidigt och behöver vila på eftermiddagen.
Butiken kräver betalt för delar som aldrig kom fram.
I priset ingår både resor och arbete men inte material.
Jag trodde att extraavgiften bara gällde vid akuta fel.
Hyresvärden vill byta ut kaklet men inte handfatet.
Vi behöver båda använda lokalen efter lunch på vardagar.
Arbetet blev försenat eftersom reservdelen var slut.
Ingen av oss minns vem som först anmälde felet på låset.
Jag är fortfarande osäker på om den senaste ändringen hjälpte.
Det finns ett utkast men vi har inte bestämt vem som får läsa det.
Ingen har fått lov att godkänna den nya avgiften åt mig.
Det går inte att läsa texten på returetiketten som följde med paketet.
Vi har inte kommit överens om hur vi ska dela på nästa månads kostnader.
Färgen har börjat lossna från metallramen runt dörren.
Vi vet ännu inte om strömavbrottet gjorde att frysen stannade.
""",
    "es": """
El cierre de la puerta de entrada se atasca cuando hace frío.
Se oye un zumbido en los conductos detrás de la pared de la cocina.
Se filtra agua por debajo del suelo junto a la salida al patio.
La pintura se agrietó alrededor de la ventana tras la reforma.
El patio común es demasiado pequeño para otro coche.
Dependo del autobús de la tarde para ir a trabajar.
Con el turno de mañana me daría tiempo a recoger las llaves.
No sé si la fuga viene de nuestra cocina o del piso de arriba.
Mi vecino cree que el sonido podría tener su origen en la lavadora.
Todavía dudamos de que el daño se produjera durante la mudanza.
Mi pareja entra temprano a trabajar y necesita descansar por la tarde.
La tienda exige que paguemos piezas que nunca recibimos.
El presupuesto incluye la mano de obra pero no los materiales.
Yo entendía que el suplemento solo se aplicaba a las urgencias.
La propietaria quiere cambiar los azulejos pero no el lavabo.
Ambas partes necesitan la sala por la tarde entre semana.
El arreglo se retrasó porque se habían agotado los repuestos.
Ninguno recuerda quién informó primero del fallo de la cerradura.
Aún tengo dudas sobre el efecto del último arreglo.
El borrador está listo pero aún debemos decidir quién puede leerlo.
No he dado permiso a nadie para aceptar el cargo en mi nombre.
La etiqueta de devolución que venía con el paquete es ilegible.
No hemos decidido cómo repartir los gastos del próximo mes.
La pintura del marco metálico de la entrada se está desprendiendo.
Desconocemos si el corte de luz hizo que dejara de funcionar el congelador.
""",
}

FOLLOWUPS = {
    "en": (
        "",
        " Can we discuss it after work?",
        " I would like an answer in writing.",
        " I am willing to listen before deciding.",
    ),
    "sv": (
        "",
        " Kan vi prata om det efter jobbet?",
        " Jag vill ha ett skriftligt svar.",
        " Jag kan lyssna innan jag bestämmer mig.",
    ),
    "es": (
        "",
        " ¿Lo hablamos al salir del trabajo?",
        " Quisiera una respuesta por escrito.",
        " Prefiero escuchar antes de tomar una decisión.",
    ),
}

CONTRASTS = {
    "en": """
{PERSON:Amin Idris}, aged {AGE:74}, can only collect the keys after lunch. The offer still stands.
{PERSON:Alex Shaw}, {AGE:58}, gave permission to inspect the walls. {PERSON:Shaw} hasn't agreed to a price.
We can meet next week in {PLACE:Rotterdam}. I might be willing to negotiate later.
My weekend schedule changed after the notice from {ORG:Almond Branch Union}. That does not mean I quit.
The contractor {PERSON:Beth Leung} disputes the delivery fee. The amount was {MONEY:£238}.
{PERSON:José Duarte} denied access to the shared hall. I don't know why {PERSON:Duarte} did that.
The {DETAIL:twin sisters} operate {ORG:Flint Valley Press}. Their offer covers the cost of shipping.
The {DETAIL:triplets} asked me to move {DETAIL:the enamel piano painted with planets}. I cannot lift it alone.
We received the letter at {ADDRESS:24 Clover Street} yesterday. We do not agree with the decision.
I work as {JOB:the keeper of the old mountain railway museum}. The delay came from a broken water pipe.
Our rent rose after {EVENT:the fire at the hillside flower market}. Can we review the new amount?
{PERSON:Nell Persson} suggested a repair, but {PERSON:Vera Khan} wants a refund. I am waiting for {PERSON:Khan} to reply.
""",
    "sv": """
{PERSON:Hanna Åker}, {AGE:72} år, kan hämta nycklarna efter lunch. Erbjudandet gäller fortfarande.
{PERSON:Leo Nyman}, {AGE:42} år, vill bara låta oss titta på väggen. {PERSON:Nyman} har inte godkänt något pris.
Nästa vecka kan vi ses i {PLACE:Sundsvall}. Jag är beredd att prata om saken.
När {ORG:Stora Eken AB} bytte arbetstider fick jag fler helgpass. Jag har inte sagt upp mig.
{PERSON:Albin Ryd} protesterar mot leveransavgiften på {MONEY:475 kronor}.
Det var {PERSON:Vanja Holm} som låste lokalen. Jag förstår inte varför {PERSON:Holm} gjorde så.
{DETAIL:Tvillingsystrarna} driver {ORG:Röda Seglet AB}. Frakten ingår i deras pris.
{DETAIL:Trillingarna} bad mig att flytta {DETAIL:pianot med målade planeter}. Jag kan inte göra det ensam.
Vi fick brevet på {ADDRESS:Solviksgatan 24} i går. Vi godkänner inte beslutet.
Jag jobbar som {JOB:föreståndare för järnvägsmuseet på berget}. Det var ett trasigt vattenrör som orsakade förseningen.
Hyran höjdes efter {EVENT:branden på blomstermarknaden vid ån}. Kan vi prata om höjningen?
{PERSON:Vera Sand} ville ha en reparation men {PERSON:Malte Holm} vill ha pengarna tillbaka. Jag väntar på svar från {PERSON:Holm}.
""",
    "es": """
{PERSON:Rita Beltrán}, de {AGE:74} años, solo puede recoger las llaves por la tarde. La oferta sigue en pie.
{PERSON:Marcos Jordán}, de {AGE:44} años, me dio permiso para examinar la pared. {PERSON:Jordán} no aceptó un presupuesto.
Podemos reunirnos la semana que viene en {PLACE:Granada}. Quizá entonces podamos negociar.
Cuando {ORG:Rama Abierta SL} cambió los turnos tuve que trabajar más fines de semana. No he renunciado.
{PERSON:Leila Cano} protesta por los gastos de envío de {MONEY:285 euros}.
Fue {PERSON:Saúl Ibáñez} quien cerró el local. No sé por qué {PERSON:Ibáñez} lo hizo.
Las {DETAIL:hermanas gemelas} dirigen {ORG:Editorial Río Verde}. El precio incluye el envío.
Los {DETAIL:trillizos} me pidieron que moviera {DETAIL:el piano pintado con planetas}. No puedo hacerlo sin ayuda.
Ayer recibimos la carta en {ADDRESS:Calle Marfil 24}. No estamos de acuerdo con la decisión.
Soy {JOB:la encargada del museo del ferrocarril de montaña}. La demora se debe a la rotura de una tubería.
Subieron el alquiler tras {EVENT:el incendio del mercado de flores junto al río}. ¿Podríamos revisar el importe?
{PERSON:Alba Valle} sugirió una reparación pero {PERSON:Carina Marín} quiere un reembolso. Espero una respuesta de {PERSON:Marín}.
""",
}
