"""Context contrasts for adult speech. An unmarked slot is ordinary wording.

A job, event or firm may be one word. Conversely, specific material,
conditions and repair steps can matter without identifying anyone. These
examples include both situations in the same paragraph wherever possible.
"""

SLOTS = {
    "en": {
        "trade_word": ("JOB", "luthier|farrier|cooper|chandler|horologist|milliner"),
        "occasion_word": ("EVENT", "Orchardfest|Glasswake|Woodturn|Riverrun|Inkmarket|Dawnfloat"),
        "firm_word": ("ORG", "Pinefork|Brindleton|Belltarn|Grainwell|Frostwing|Oakenbow"),
        "small_name": ("PERSON", "nia|omar|violet|edgar|maeve|rafael"),
        "family_name": ("PERSON", "Marwick|Pellier|Fujita|Doran|Selden|Ibarra"),
        "feature_word": ("DETAIL", "calliope|astrolabe|zoetrope|clavichord|orchestrion|harmonium"),
        "equipment": (
            None,
            "portable heater|food processor|office printer|electric kettle|table lamp|washing machine",
        ),
        "part": (
            None,
            "cracked handle|chipped edge|bent hinge|missing screw|loose cover|scratched surface",
        ),
        "covering": (
            None,
            "painted boards|folding tables|wooden boxes|metal rails|plastic trays|glass doors",
        ),
        "problem": (
            None,
            "patch near the doorway|stain behind the stove|dent below the lock|scratch on the frame|crack under the shelf|mark beside the tap",
        ),
    },
    "sv": {
        "trade_word": (
            "JOB",
            "glashantverkare|fiolbyggare|repslagare|kakelugnsmakare|förgyllare|tennsmed",
        ),
        "occasion_word": ("EVENT", "Björkveckan|Kajspelen|Ljuskvällen|Glasrundan|Vävdagen|Öfesten"),
        "firm_word": ("ORG", "Molnfiber|Bokvik|Gruslyktan|Kustpil|Granverk|Sidenkust"),
        "small_name": ("PERSON", "britta|lovisa|emiliana|viktor|oskar|mona"),
        "family_name": ("PERSON", "Renström|Kallgren|Fröjd|Nyman|Södervall|Sundblad"),
        "feature_word": (
            "DETAIL",
            "mässingsälgen|skedorgeln|kristallcykeln|lampbåten|stålblomman|myntfiolen",
        ),
        "equipment": (None, "frysen|cirkelsågen|symaskinen|dammsugaren|brödrosten|värmepumpen"),
        "part": (
            None,
            "en lös skruv|en böjd skena|en bucklig plåt|ett trasigt spänne|ett glappt uttag|en sprucken slang",
        ),
        "covering": (None, "målade brädor|fällbara bord|trälådor|järnrör|plastbackar|glasrutor"),
        "problem": (
            None,
            "sprickan vid dörren|repan bakom spisen|fläcken under vasken|bucklan i ramen|skadan på listen|missfärgningen på väggen",
        ),
    },
    "es": {
        "trade_word": ("JOB", "ebanista|restauradora|lutier|calígrafa|tornero|batanera"),
        "occasion_word": ("EVENT", "Luminaria|Neblinafest|Rodamundo|Riberalia|Cobrevivo|Maratinta"),
        "firm_word": ("ORG", "Velanube|Fontemiel|Marbravo|Brumazul|Salviento|Olivarco"),
        "small_name": ("PERSON", "adela|ramón|alicia|benito|federico|nieves"),
        "family_name": ("PERSON", "Calderón|Benítez|Requena|Saavedra|Carrizo|Zúñiga"),
        "feature_word": (
            "DETAIL",
            "astrolabio|clavicordio|aerófono|zoótropo|gramófono|caleidoscopio",
        ),
        "equipment": (None, "calentador|lavavajillas|ventilador|tostador|frigorífico|taladro"),
        "part": (
            None,
            "la tapa agrietada|el cierre torcido|la bisagra floja|el enchufe suelto|la correa rota|el asa doblada",
        ),
        "covering": (
            None,
            "tablas pintadas|mesas plegables|cajas de madera|barras de acero|bandejas de plástico|puertas de cristal",
        ),
        "problem": (
            None,
            "grieta junto a la puerta|mancha detrás del horno|abolladura en la chapa|raya en el marco|rotura bajo el estante|marca al lado del grifo",
        ),
    },
}

SCENES = {
    "en": """
I work as a {trade_word}. The {equipment} in my shop was already unplugged when you visited, so I doubt it caused the short circuit.
As a {trade_word} I depend on steady light. Please move the workbench closer to the window or give me my deposit back.
{family_name} is a {trade_word} by training. That alone does not mean the damage happened before the package arrived.
My neighbor works as a {trade_word} and checked the {equipment}. The part we need is common, but nobody has agreed to pay for the repair.
We collected the keys after {occasion_word}. The {problem} was there when we opened the door, and I can show you the inspection report.
During {occasion_word} I rented some {covering} for my stand. No one told me that unloading was extra.
Until {occasion_word} the side entrance worked. {family_name} suggested replacing the latch, but I think tightening the screws would be enough.
The banner for {occasion_word} was delivered too late. I turned it away, so why did the bill from {firm_word} include a collection fee?
When I phoned {firm_word} about the {equipment}, they promised a visit after lunch. No one came and I had to miss work.
The quote from {firm_word} includes labor. Check the last page before charging me another {money} for installation.
{firm_word} has sent a replacement. It still has a {part} and I am willing to bring it in if the shipping fee is waived.
I bought the {equipment} from {firm_word} because the price included setup. Removing the old one was a separate matter.
My name is {small_name}. I need a receipt for the repairs, even if the builder insists the work was free.
Please ask {small_name} to return the keys in an envelope. The lock sticks when I try to open it from outside.
{small_name} called me about the {problem}. I never promised to repaint the whole room and I want that in writing.
I forwarded the estimate to {small_name}, who says the {part} is included. Can you confirm before I order another one?
People here associate me with the {feature_word}. I want it back before you put the rest into storage.
The object on display under my name is the {feature_word}. You promised to hide the placard, not to take the display apart.
Our dispute concerns the {feature_word} that made our workshop famous. Fixing the case will not settle the cost of transport.
{family_name} inspected the {equipment} before I arrived. I disagree with {family_name} about the fee, not the need for an inspection.
Leave the {equipment} by the door while I check the outlet. If the fuse blows again, stop using that socket.
Check for a {part} before you put the lid back on. I will take care of the packaging if you arrange collection.
Put the {covering} in the empty room after the floor dries. Keep a clear path to the stairs in case we need to get out quickly.
Record the {problem} before cleaning. It might have been there already, and neither of us should be charged until we know.
The repair slip mentions a {part}. It does not mention water damage, and the workshop has yet to explain why the bill changed.
The driver could only carry the {covering} as far as the front steps. I paid for delivery to the room, so I want part of the fee back.
Nobody moved the {equipment} while I was there. I cannot say what happened after I left or who has the spare key.
Can we deal with the {problem} first? The other defects are cosmetic and can wait until the room is empty.
Mark the {covering} with tape so we can tell which ones are ours. Please leave the unlabeled ones in the corridor.
Will you photograph the {problem} from the side as well? The light from the window makes it hard to see in the picture.
Grant us access to the storeroom before closing. I need to collect the {equipment} and cancel the delivery booking.
""",
    "sv": """
Jag jobbar som {trade_word} och använder lokalen även på kvällen. Hyran gäller hela rummet, inte bara platsen vid fönstret.
Som {trade_word} behöver jag kunna stänga om mig. Om du sätter upp en vägg måste jag fortfarande komma åt båda eluttagen.
{family_name} är utbildad {trade_word}. Jag bad bara om hjälp att öppna lådan, inte om en värdering av innehållet.
Min sambo arbetar som {trade_word} och har verktyg hemma. Det betyder inte att vi går med på att laga {equipment} själva.
Efter {occasion_word} blev det svårare att komma fram med vagn. Det står fortfarande {covering} längs väggen vid lastkajen.
Vi hyrde förrådet under {occasion_word}. Hyresvärden säger att {problem} uppstod då, men jag såg den redan när vi fick nycklarna.
Jag lämnade ett kuvert till {family_name} strax före {occasion_word}. Jag minns inte om kvittot låg kvar i det när jag gick.
Ni fick betalt för arbetet med skylten till {occasion_word}. Om ni vill ha ersättning för resan måste ni visa vad den kostade.
Jag felanmälde {equipment} hos {firm_word} i morse. Enligt beskedet skulle någon komma före lunch och jag har väntat hela dagen.
{firm_word} tog betalt för både delar och arbete. När jag frågade om garantin bad de mig skicka in en bild på felet.
I offerten från {firm_word} ingick {covering} till båda salarna. Jag vill ha avdrag för det som aldrig levererades.
Vi fick en påminnelse från {firm_word} på {money}. Jag trodde att vi var överens om att hålla inne beloppet tills dess att arbetet var klart.
Jag heter {small_name} och står på hyresavtalet. Jag vill se besiktningsprotokollet innan jag svarar på era krav.
Kan du be {small_name} lägga tillbaka nyckeln i brevlådan? Jag behöver hämta mina saker även om porten är låst.
{small_name} ringde när det började lukta bränt. Jag drog genast ur sladden till {equipment} och öppnade fönstret.
Jag mejlade kvittot till {small_name} för att få hjälp med summan. Det var inte ett godkännande av någon extra kostnad.
Det är jag som byggde {feature_word} som alla frågar efter. Nu vill jag bara att ni täcker över den när ni målar om salen.
Vi blev kända här för {feature_word}. Den får gärna stå kvar i entrén om ni tar bort mitt namn från skylten.
Min far lånade ut {feature_word} till utställningen. Jag vill veta vem som ansvarade för den under flytten och var fodralet finns.
{family_name} ställde {equipment} på golvet vid dörren. Jag såg inte vem som senare flyttade den och tänker inte peka ut {family_name}.
Ställ tills vidare tillbaka {equipment} på sin plats. Jag vill mäta avståndet till uttaget innan vi köper en längre sladd.
Felet kan bero på {part}. Skriv vad det skulle kosta att åtgärda det så tar jag ställning när jag sett priset.
Lägg undan alla {covering} tills färgen har torkat. Det måste vara fritt framför nödutgången även när ingen arbetar i lokalen.
Ta ett kort på {problem} innan ni gör rent. Annars går det inte att avgöra hur stor skadan var från början.
Det räcker inte med en anteckning om {part}. Jag bad om en förklaring till varför hela delen behöver bytas.
Bilen var redan full av {covering} när vi kom fram. Vi fick bära resten för hand och jag tycker att vi borde dela på kostnaden.
Jag har inte rört {equipment} sedan du var här. Det var först när vi slog på strömmen igen som vi hörde ett klick.
Kan vi börja med {problem}? Det som återstår är mest kosmetiskt och jag har ingen brådska med resten.
Klara av det som återstår i verkstaden först. Det ligger {covering} i vägen för vagnen och vi får inte ut resten.
Stig åt sidan så att jag kan få ut {equipment} utan att skrapa väggen. Jag kommer tillbaka så snart gången är fri.
Vänta med att åtgärda {problem} tills du fått svar från hyresvärden. Annars riskerar vi att behöva betala för samma arbete igen.
""",
    "es": """
Trabajo de {trade_word} y tengo el taller en el mismo edificio. Necesito que la puerta de servicio se pueda abrir desde dentro.
Como {trade_word} necesito luz natural. Puedo aceptar el otro puesto si dejan libre el espacio que hay junto a la ventana.
Por mi oficio de {trade_word} sé lo que cuesta el material. La diferencia está en las horas de montaje que aparecen en la cuenta.
Mi pareja trabaja de {trade_word} y comparte el local conmigo. No aceptamos que la comunidad decida a qué hora podemos recoger las herramientas.
Tras {occasion_word} quedó una pila de {covering} junto al almacén. Nadie vino a retirarlas y ahora me cobran por guardarlas.
Durante {occasion_word} alquilamos el salón del fondo. Cuando nos dieron la llave ya se veía la {problem} en las fotos del anuncio.
Entregué el justificante a {family_name} antes de {occasion_word}. Sin el sello de entrada no puedo demostrar en qué momento lo recibieron.
El cartel de {occasion_word} llegó cuando ya habían cerrado la sala. Quiero que me devuelvan el anticipo o que me descuenten el próximo pedido.
Compré el {equipment} en {firm_word}. El técnico dice que el seguro no cubre la avería, pero todavía no he visto el informe.
{firm_word} ofreció cambiar la pieza sin cobrar la mano de obra. Si ahora hay que pagar el traslado prefiero llevarla en mi coche.
La propuesta de {firm_word} incluye {covering} para los dos locales. Revise el albarán antes de pedir otra entrega.
Me reclaman {money} en nombre de {firm_word}. El aviso llegó después de la devolución y no sé si han tenido en cuenta el abono.
Me llamo {small_name} y me encargo de abrir el local por la mañana. Necesito una copia de la llave que funcione bien.
Pídele a {small_name} que deje los recibos en un sobre. Quiero comprobar si hemos pagado el alquiler por adelantado.
{small_name} llamó para avisar de que había olor a humo. Desenchufé el {equipment} y dejé la ventana abierta por precaución.
Le mandé una foto a {small_name} para que comprobara el importe. En ningún momento le pedí que autorizara el cobro.
En el barrio me identifican por el {feature_word} que monté para la muestra. Quisiera que lo guardaran antes de empezar las obras.
Nuestra pieza más famosa es el {feature_word}. Puede quedarse en la entrada si quitan del letrero la referencia a mi familia.
Mi madre prestó el {feature_word} para la exposición. Falta la caja y necesito saber quién estaba a cargo de la devolución.
{family_name} dejó el {equipment} en la entrada para que lo inspeccionáramos. No puedo atribuirle a {family_name} los daños del traslado.
Deja el {equipment} en su sitio hasta que venga el técnico. Si se vuelve a cortar la luz, baja el interruptor del cuadro.
Me preocupa {part}, pero lo demás funciona bien. Prefiero que me pasen un presupuesto antes de comprar nada.
Aparten las {covering} que estén en buen estado. Quiero revisar el resto antes de decidir cuánto puedo pagar por el lote.
Toma una foto de la {problem} antes de limpiar. De lo contrario será difícil comprobar si ya estaba ahí cuando llegamos.
En la hoja del taller solo figura {part}. No veo por qué ahora nos quieren cobrar la sustitución del motor completo.
Quedaron {covering} en la acera y nos tocó subir todo sin ayuda. Habíamos pagado por el transporte hasta el interior del local.
No he encendido el {equipment} desde que viniste. El ruido que se oye por la noche sale de la habitación del fondo.
¿Por qué no empezamos por la {problem}? Las demás reparaciones pueden esperar hasta que hayan sacado los muebles.
Marca las {covering} con cinta antes de que vengan a recoger el pedido. Solo hay que devolver las que estaban dañadas.
Espera a que traiga el carro para mover el {equipment}. No quiero que vuelva a quedar una raya en el suelo.
Cuenta con nosotros para revisar la {problem}. Podemos pasar después del trabajo, si te viene bien recibirnos a esa hora.
""",
}

# Match the ambiguous opening words in the situations above with real name
# slots. A name can also be an imperative, a color or an everyday object.
AMBIGUOUS = {
    "en": """
{PERSON:Mark} counted the broken tiles before we packed them. He never said which ones he was willing to replace.
{PERSON:Grant} thinks we should get another quote. I agree about the quote but I want the team to finish the wall first.
I left the envelope with {PERSON:Grant}. I did not ask {PERSON:Grant} to open it or hand it over to the contractor.
{PERSON:Violet} sent a photo of the damaged cover. I would rather compare it with the sample in daylight.
The fabric looked violet in the shop and gray in our living room. Can we exchange it without paying a fee?
We need a written estimate for the repairs. Mark each optional item separately so I can see the minimum cost.
""",
    "sv": """
{PERSON:Klara} ringde när bänken kom fram. Hon såg att ett ben satt löst och bad mig vänta med att packa upp resten.
{PERSON:Stig} tog hand om leveransen. Om det saknas en låda vill jag att ni frågar {PERSON:Stig} innan ni anmäler den som försvunnen.
Vi pratade med {PERSON:Klara} vid disken. Ingen av oss uppfattade det som att hon ville ta över hela ansvaret.
{PERSON:Bo} målade om dörren med samma färg som tidigare. Jag vet inte om han frågade om lov först.
Vi vill bo kvar tills fönstren är färdiga. Det går bra att komma in på morgonen om ni säger till i förväg.
Det går en smal stig bakom huset. Den måste vara öppen även om vi delar av gården med ett staket.
""",
    "es": """
{PERSON:Rosa} vio la mesa antes de la entrega. Dice que la esquina ya estaba dañada cuando la envolvieron.
{PERSON:Luz} recibió la llave del taller pero no llegó a usarla. Pregúntale a {PERSON:Luz} si aún tiene el recibo.
Puedo hablar con {PERSON:Sol} a la salida si hace falta. Solo quiero aclarar quién se va a quedar con las herramientas.
{PERSON:Paz} propuso bajar el precio del curso. Le dije que podía escuchar su propuesta, no que aceptaba el cambio.
Quiero cambiar la funda rosa por una gris del mismo tamaño. No estoy pidiendo que me devuelvan el dinero.
Al apagar la luz del pasillo deja de funcionar el timbre. Necesitamos que lo revisen antes de cerrar la pared.
""",
}

# Separate manually written development paragraphs with no slot substitution.
# All names, locations used as entities and marked phrases are held out from train.
CHECKS = {
    "en": """
They brought in a {JOB:coppersmith} to estimate the loss. I just wanted to know whether the bowl could be repaired.
We let the {JOB:violin restorer} take the case home overnight. The hinges were already too loose to hold it shut.
Our lease took effect on the morning of {EVENT:Foamfall}. The water was already running down the stairs when we picked up the keys.
The hall was shut for {EVENT:the old pier centennial} so I had to cancel my class. They still charged me for cleaning.
I had the seam repaired at {ORG:Thistlewick}. It held for a while but the lining has come apart again.
The replacement lock came from {ORG:Mosswain}. I only authorized the cost of the cylinder.
I can give {PERSON:Farouk} access after lunch. Ask {PERSON:Farouk} to bring the missing inspection sheet as well.
Tell {PERSON:Beatrice Duval} I can look at the schedule but I cannot promise to cover the late shift.
The receipt is in my name. My name is {PERSON:isabel} and I never asked for the optional cover.
Every visitor asks about our {DETAIL:hurdy-gurdy}. We want the sign with the artist's name taken down.
My front gate has {DETAIL:a brass fox holding a sundial}. The latch is still crooked after your last visit.
The replacement came from {PLACE:Porto} and cost {MONEY:€683}. I kept the receipt but the name on it is wrong.
File the amended claim after we see what the plumber says. Don't use a picture of the old stain.
Return the blender without the jug if the replacement still leaks. Keep the lid in case they want to inspect it.
Label all the pieces that have rough edges before you stack them in the shed.
May we leave the dining chairs by the window until the floor is dry? I can move them before you arrive.
The dark line between the wall and the frame looks like dirt to me. I doubt the paint has cracked.
We still have the paper slip from the machine. It lists the return time but it doesn't show which entrance we used.
The wheel turns if I hold the handle up. I would like to try a new washer before we pay for a replacement.
Nothing in the notice says I have to carry the broken tiles down the stairs myself.
Nobody asked me to throw away the folded cloth on the top shelf. I can return it tomorrow.
We could exchange the desk for the smaller one with drawers, provided the shop arranges pickup.
You can keep the cabinet if you remove the glass first. The movers won't take it as it is.
The oil from the parcel stained the whole bottom of the box. I can send photos, but I no longer have the wrapping.
""",
    "sv": """
Jag är {JOB:orgelbyggare} och har hyrt samma rum länge. För mig är det viktigt att luften inte blir för torr.
En {JOB:båtbyggare} såg att beslaget satt löst redan vid leveransen. Kan ni förklara varför jag ska stå för reparationen?
Vi fick tillbaka nycklarna mitt under {EVENT:Kvarnmässan}. Det fanns redan repor i glaset på ytterdörren då.
Ljudet började efter {EVENT:flottningen av den gamla fyren}. Jag vet inte om det har något samband.
Skicka ärendet vidare till {ORG:Skifferlyft}. Jag har redan förklarat varför vi bestrider kostnaden för städningen.
Den nya mattan beställdes genom {ORG:Ulltorp}. Den ligger fortfarande i hallen och jag tänker inte klippa till den själv.
Jag träffade {PERSON:Norén} vid grinden och fick låna en kärra. Den stod kvar på gården när {PERSON:Norén} gick.
Kan {PERSON:Britta Wallin} gå igenom listan innan vi delar upp sakerna? Jag vill inte att något försvinner av misstag.
Jag heter {PERSON:birger} och betalade för att få möblerna inburna. Nu är hela trapphuset fullt av kartonger.
Alla här känner till vår {DETAIL:flaskharpa}. Jag vill bara få den tillbaka i samma skick som när jag lånade ut den.
Ni lackade om {DETAIL:bänken med snidade rävar som armstöd}. Nu går det inte att öppna locket utan att färgen lossnar.
Vi reste från {PLACE:Västervik} och fick betala {MONEY:845 kr} för resan. Jag vill att ni ersätter oss om mötet ställs in.
Sopa bort gruset vid porten så att jag kan komma förbi med vagnen. Jag tar hand om resten efter jobbet.
Sätt på locket när du hör att vattnet börjar koka. Annars blir det imma ända bort till fönstret.
Låt kartongerna stå på bänken över natten. Om de fortfarande är fuktiga i morgon behöver vi byta ut dem.
Lyft upp dörren lite i handtaget när du stänger. Den har börjat ta i tröskeln igen.
Jag tror att en del av märkena i golvet kommer från hjulen på stolen. Det är för tidigt att säga vem som ska betala.
Det är bara tyget som har gått sönder. Stommen är hel och vi borde kunna använda den igen.
Ska vi titta på fläcken bakom kylen tillsammans? Det syns bättre om man lyser från sidan.
Min granne har erbjudit sig att flytta hyllan. Det betyder inte att jag går med på att den slängs.
Går det att laga den trasiga dragkedjan utan att byta ut hela fodret? Jag väntar gärna på besked.
Fönstret immar igen när vi duschar. Vi har redan gjort rent ventilen och jag vill att ni kontrollerar fläkten.
På kvittot står det bara att vi har hyrt släpet. Det framgår inte vem som skulle köra tillbaka det.
Vi kan hjälpas åt att bära ut plankorna när det har slutat regna. Jag vill inte lägga dem direkt på marken.
""",
    "es": """
En mi trabajo de {JOB:repujador} necesito una mesa estable. La del fondo se mueve cada vez que apoyo los brazos.
Pedí a una {JOB:maestra vidriera} que revisara la ventana. Dice que basta con cambiar la junta de arriba.
El pedido tenía que estar listo para {EVENT:Albacobre}. Llegó a tiempo pero el paquete no traía los soportes del mostrador.
Los gastos de {EVENT:la botadura del velero de cristal} se repartieron sin consultarme. Solo acepté pagar el traslado de las sillas.
Me enviaron un vale de {ORG:Albarroca}. Ya expliqué que necesito el dinero para contratar a otra persona.
Hice la compra a través de {ORG:Tintaflor}. El repartidor dejó la caja junto al ascensor sin llamar al timbre.
Primero habló {PERSON:Quiroga} con el portero. Cuando volví a buscar la bici, {PERSON:Quiroga} ya había cerrado la puerta.
Necesito que {PERSON:Iván Merino} firme la hoja de entrega. Con eso no estoy dando por buena la reparación.
El recibo debería estar a mi nombre. Me llamo {PERSON:rosario} y no tengo ninguna relación con el local de al lado.
Todo el mundo viene a ver mi {DETAIL:autómata}. Si va a salir en el folleto quiero aprobar la foto antes de publicarla.
Queremos recuperar {DETAIL:la cómoda con barcos bordados en los cajones}. El resto de los muebles se puede quedar en la sala.
La mudanza desde {PLACE:Córdoba} costó {MONEY:735 EUR}. El desmontaje de la cama estaba incluido en el presupuesto.
Guarda los trozos de cristal en una caja cerrada. Antes de tirarlos necesitamos comprobar dónde se rompió la pieza.
Devolver el depósito es lo mínimo que pido. Si me descuentan la limpieza quiero ver la factura.
Pon el hervidor lejos del borde de la mesa. Me preocupa que vuelva a caerse cuando abramos la ventana.
Llama al encargado antes de retirar el estante. Quiero saber dónde se dejarán los libros mientras pintan.
Quedó una raya en el suelo al arrastrar la silla. Puedo pagar el pulido de esa zona si me pasan un presupuesto.
La rueda se atasca cuando la cesta está llena. Dudo que el problema se arregle solo con cambiar la correa.
No sé quién cerró el grifo ni cuánto tiempo estuvo saliendo agua. Prefiero esperar al informe.
Si te llevas el escritorio puedes dejar aquí los cajones. Ya buscaré la manera de transportarlos.
En la etiqueta de devolución figura el peso de la caja pero no hay ninguna referencia al seguro.
Me ofrecieron una pieza de otro color. Acepté que me la enseñaran, no que la instalaran.
La humedad aparece siempre debajo del enchufe. Podría ser una fuga del piso de arriba o un problema de ventilación.
¿Qué hacemos con los tablones que sobraron? Si te encargas de recogerlos, los dejo bajo techo hasta que vengas.
""",
}
