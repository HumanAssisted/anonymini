"""Distinct sentence families for training and validation. One paragraph per line."""

TRAIN = {
    "en": """
{person} did not accept my offer of {money}.
I could pay {money} if {first} confirms the repairs.
{first} said no. I am still asking for {money}, not a signature.
Will {person} review the draft in {place}?
I work in {place}. I might be able to meet after work.
My proposal is a deposit of {money} by {date}, subject to review.
{person} and I met in {place} after {event}.
I live at {address} in {place}, but I do not want a home visit.
Send the revised invoice to {contact}, not to {first}.
{first} asked for {duration}. I have not agreed.
I was {age} when I joined {org}.
I am {age} and I can't move until {date}.
My name is {person}. I am {age} years old.
I am {ethnicity}. I want an apology, not a payment.
As a member of the {ethnicity} community I asked {org} to reconsider.
At {age}, I made a counteroffer to {first}.
The {age}-year-old tenant requested {money}.
I am {ethnicity} and {age} years old. I have no objection to a call.
We never gave {org} permission to send the draft.
That was a request from {org}, not an agreement.
If {first} pays {money}, I might reconsider the schedule.
I can meet at {address} after {date}.
My account is {account}. I dispute the fee.
Use account {account} for the refund of {money}.
The bank reference is {id}, not a payment confirmation.
The balance is {money} on invoice {id}.
Case {id} is still open. Please contact {person}.
You can reach me at {contact} after {date}.
Reach {first} at {contact}.
You can use {contact}. Please do not forward my note.
My new address is {address}. {first} has the spare key.
We first met during {event}. {person} still owes me a reply.
Since {event}, I can only meet remotely.
Nobody else saw {event}, so I am asking for more time.
The damage happened during {event} near {place}.
I work as {job}. It makes early meetings difficult.
As {job}, I cannot cover another shift.
{person} is {job}. They asked for a shorter week.
My partner is {job} and I am waiting for an answer.
I was {job} until {date}, then I moved.
I used to be {job}. The change was never approved.
I live in {detail} near {place}. Can we meet elsewhere?
You will recognize {detail}. I need the deposit back.
We rent {detail}. I refuse to sell.
The keys to {detail} are with {person}.
We are arguing over repairs to {detail}.
I can wait {duration}, but only if you confirm in writing.
Could you extend the deadline by {duration}?
It has been {duration} since {first} last paid.
I proposed {date}. I heard silence, not acceptance.
On {date}, {person} withdrew the draft.
{first} signed on {date}. I cannot say whether it helped.
I was told by {person} that {org} might cancel.
To be clear, {person} is not authorized to approve anything.
Yes to reviewing the wording with {first}. No to signing.
My share is {money}. The rest is disputed.
For {money} I could cover the extra shift in {place}.
They charge {money} every month, and I cannot afford it.
I spent {money} moving away from {place}.
We work for {org} in {place}. There is no agreement.
Could we use the office of {org} instead?
{org} has not responded to case {id}.
I asked for {money} after {event}. I got a refusal.
Working as {job} is why I cannot leave {place} before the shift ends.
Is it fair to ask {first} for {duration} to reply?
I may agree to the schedule. I won't approve the draft.
Will you consider the draft?
I did not refuse to review it. I refused to sign it.
I can pay if the repairs are done.
I might agree, but I need time.
I will not authorize a payment.
Please send a draft and wait for my reply.
We signed. I still don't know if the mediation helped.
I agree to read it, nothing more.
I propose a meeting after work.
I object to the charge because it was never disclosed.
That was a proposal, not an agreement.
I work late and need a quiet morning.
I have two jobs. Neither pays enough.
We can share the cost equally.
What if we split the rent?
My age is irrelevant to the discussion.
Our bank has not released the payment.
I need the room by next week.
A signature only confirms the wording.
The rent is too high. I can't move.
My job makes it hard to travel.
The house is near the bus stop.
We worked together for a long time.
I have no objection to talking.
I don't recall agreeing to that.
""",
    "sv": """
{person} har inte godkänt förslaget om {money}.
Jag kan betala {money} om {first} godkänner reparationen.
Vi träffades i {place} efter {event}.
Jag bor på {address} i {place}. Jag vill inte ha besök.
Min kontaktuppgift är {contact} om du har frågor.
{first} bad om {duration}. Jag har inte sagt ja.
Jag är {age} år och arbetar på {org}.
Som {ethnicity} vill jag bli lyssnad på.
Jag är {ethnicity} och har bett om en ursäkt.
{org} får läsa utkastet men inte skriva under.
Kan {person} träffas på {address}?
Mitt konto är {account}. Jag bestrider avgiften.
Betala {money} till konto {account}.
Faktura {id} gäller {money}.
Ärende {id} är inte avslutat.
Du kan nå {person} på {contact}.
Du kan nå mig på {contact}. Jag har inte godkänt något.
Sedan {event} kan jag bara delta på distans.
Vi pratade om skadan efter {event} i {place}.
Jag arbetar som {job}. Jag kan inte ta ett extra pass.
{person} är {job} och vill byta arbetstid.
Som {job} har jag svårt att komma tidigare.
Vi bor i {detail} nära {place}.
Jag hyr {detail}. Jag tänker inte flytta.
Nycklarna till {detail} finns hos {first}.
Jag behöver {duration} för att svara.
Kan vi vänta {duration} innan vi bestämmer oss?
{person} tog tillbaka förslaget. Datum: {date}.
{first} föreslog {date} men jag sa nej.
Jag är {age} år. Jag går inte med på att flytta.
{first} vill ha {money} senast {date}.
{org} har inte svarat på mitt brev.
Vi kan ses i {place} om du vill.
Jag kanske kan betala men jag har inte lovat något.
Jag går med på att läsa utkastet, inte att skriva under.
Kan du skicka förslaget igen?
Jag sa nej till betalningen.
Vi skrev under. Jag vet inte om det hjälpte.
Jag vill dela hyran lika.
Det är bara ett förslag.
Jag behöver tid att tänka.
Jag kan inte arbeta mer.
Om du väntar kan vi prata senare.
""",
    "es": """
{person} no aceptó la oferta de {money}.
Podría pagar {money} si {first} confirma la reparación.
Nos vimos en {place} tras {event}.
Vivo en {address} en {place}. No quiero visitas.
Mi contacto es {contact} si tienes preguntas.
{first} pidió {duration}. No he dicho que sí.
Tengo {age} años y trabajo en {org}.
Soy {ethnicity} y quiero una disculpa.
Mi familia es de la comunidad {ethnicity}. No pedí dinero.
{org} puede leer el borrador pero no firmarlo.
¿Puede {person} venir a {address}?
Mi cuenta es {account}. No reconozco el cargo.
Devuelve {money} a la cuenta {account}.
La factura {id} es de {money}.
El caso {id} sigue abierto.
Puedes contactar con {person} en {contact}.
Puedes usar {contact}. No he aprobado nada.
Desde {event} solo puedo participar a distancia.
Hablamos de los daños tras {event} en {place}.
Soy {job}. No puedo cubrir otro turno.
La persona que busca {person} es {job} y pide un cambio de horario.
Soy {job} y por eso no puedo llegar antes.
Vivimos en {detail} cerca de {place}.
Alquilo {detail}. No quiero mudarme.
{first} tiene las llaves para entrar en {detail}.
Necesito {duration} para responder.
¿Podemos esperar {duration} antes de decidir?
{person} retiró la propuesta. Fecha: {date}.
{first} propuso el {date} pero dije que no.
Tengo {age} años. No estoy de acuerdo con la mudanza.
{first} pide {money} antes del {date}.
{org} no ha respondido a mi carta.
Podríamos vernos en {place} si quieres.
Quizá pueda pagar pero no he prometido nada.
Acepto leer el borrador, no firmarlo.
¿Me envías la propuesta otra vez?
Dije que no al pago.
Firmamos. No sé si funcionó.
Quiero compartir el alquiler a partes iguales.
Solo es una propuesta.
Necesito tiempo para pensar.
No puedo trabajar más.
Si esperas podemos hablar después.
""",
}

VALIDATION = {
    "en": """
I told {person} I would need another {duration} to decide.
{first} lives in {place} and cannot attend in person.
{org} offered {money} after checking the bill.
I won't enter {detail} without the owner.
You know me as {job}, but I'm here as a neighbor.
Our plans changed because of {event}.
Please amend the address on {id} to {address}.
I'm {age} and I identify as {ethnicity}.
I could share my account {account} via {contact}.
Please tell {first} that {date} is only a suggestion.
Does a signature mean the dispute ended?
I might make an offer. I am not making one today.
When I said you could read it I did not authorize you to share it.
The wooden chairs were scratched before we took delivery.
One side wanted a discount and the other asked for more time to fix the roof.
We are willing to meet at a neutral location after work.
My business partner does not recall making any such promise.
You may bring someone to the meeting if it would help.
Would you allow the neighbors to see the draft before I send it?
Both people signed the letter. Neither said the dispute was over.
""",
    "sv": """
Vi väntade på {person} i {duration}.
{first} föreslog ett möte i {place}.
Jag tackade nej till {money} från {org}.
Vi har lämnat {detail}.
Min granne arbetar som {job}.
Betalningen uteblev efter {event}.
Brevet om {id} skickades till {address}.
Jag är {age} år och är {ethnicity}.
Bekräfta konto {account} via {contact}.
Jag vill ändra tiden som {first} föreslog till {date}.
Vi har ännu inte bestämt något.
Är du villig att läsa texten?
Stolarna var repiga när de kom fram.
Vi har fortfarande olika uppfattningar om vem som ska betala för färgen.
Jag vill träffas på en neutral plats efter arbetet.
Du får gärna ta med dig någon till samtalet.
Jag vill bara vara säker på att jag förstår vad jag går med på.
Det var ett förslag till en lösning och inget annat.
Vi kan flytta möblerna själva men vi behöver hjälp med trappan.
Jag har aldrig sagt att det var du som orsakade skadan.
""",
    "es": """
Esperamos a {person} durante {duration}.
{first} sugirió una reunión en {place}.
Rechacé la oferta de {money} de {org}.
Ya no vivimos en {detail}.
Mi vecino es {job}.
El pago se retrasó por {event}.
La carta sobre {id} llegó a {address}.
Tengo {age} años y soy de origen {ethnicity}.
Confirma la cuenta {account} por {contact}.
Quiero cambiar la fecha de {first} al {date}.
Todavía no hemos tomado una decisión.
¿Te importaría leer el texto?
Las sillas estaban rayadas antes de que las recibiéramos.
Todavía no sabemos a quién le toca pagar la pintura.
Podemos reunirnos en un sitio neutral cuando salgamos del trabajo.
Si quieres puedes venir con alguien a la reunión.
Solo quiero entender a qué me estoy comprometiendo.
Era una sugerencia para resolver el problema y nada más.
Podemos mover los muebles pero necesitamos ayuda con la escalera.
Nunca dije que tú hubieras causado los daños.
""",
}
