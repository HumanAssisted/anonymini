"""Diagnostic sweeps of amount thresholds and referent changes, outside the fit."""

import argparse
import itertools
import re
from collections import Counter, defaultdict
from pathlib import Path

from anonymini.schema import LANGUAGES
from research.corpus import digest

from .pairs import assess

# Independent references in integer hundredths. No production amount parser.
BANDS = (
    "UNITS",
    "TENS",
    "HUNDREDS",
    "THOUSANDS",
    "TENS_OF_THOUSANDS",
    "HUNDREDS_OF_THOUSANDS",
    "MILLIONS",
    "TENS_OF_MILLIONS",
    "HUNDREDS_OF_MILLIONS",
    "BILLIONS_OR_MORE",
)


def boundaries():
    yield 0, "ZERO"
    yield 1, "SUBUNIT"
    lower = "SUBUNIT"
    for exponent, name in enumerate(BANDS):
        boundary = 100 * 10**exponent
        yield boundary - 1, lower
        yield boundary, name
        lower = name


def build(language, family, group, variant, turns, slots, *, open_turn=None, reason=None):
    source = []
    target = []
    mentions = []
    for i, frame in enumerate(turns):
        original = ""
        expected = ""
        pos = 0
        for m in re.finditer(r"\{(\w+)\}", frame):
            original += frame[pos : m.start()]
            expected += frame[pos : m.start()]
            string, label = slots[m[1]]
            start = len(original)
            original += string
            expected += label
            mentions.append([i, start, len(original), label])
            pos = m.end()
        source.append(original + frame[pos:])
        target.append(expected + frame[pos:])
    row = {
        "language": language,
        "family": family,
        "task": family,
        "group": group,
        "id": f"{language}-{family}-{group}-{variant}",
        "turns": source,
        "target": target,
        "mentions": mentions,
    }
    if open_turn is not None:
        row["open_turn"] = open_turn
    if reason:
        row["target"] = None
        row["expected_reason"] = reason
        del row["mentions"]
    return row


def format_value(lang, cents, style):
    digits, part = divmod(cents, 100)
    a, b = {"en": (",", "."), "sv": (" ", ","), "es": (".", ",")}[lang]
    number = (
        ((f"{digits:,}".replace(",", a)) if style != "plain" else str(digits)) + b + f"{part:02}"
    )
    if style == "plain":
        return number + {"en": " pounds", "sv": " kronor", "es": " euros"}[lang]
    local = {"en": "£" + number, "sv": number + " kr", "es": number + " €"}[lang]
    return ("-" if style == "negative" else "") + local


def monetary(lang):
    statement = {
        "en": "My statement shows {amount} after the correction.",
        "sv": "Mitt kontoutdrag visar {amount} efter rättelsen.",
        "es": "Mi extracto muestra {amount} después de la corrección.",
    }[lang]
    for cents, band in boundaries():
        for style in ("local", "plain", "negative"):
            # Negative zero does not represent a distinguishable debt.
            if cents == 0 and style == "negative":
                continue
            target = ("-" if style == "negative" else "") + f"[MONEY_{band}]"
            yield build(
                lang,
                "band",
                str(cents),
                style,
                [statement],
                {"amount": (format_value(lang, cents, style), target)},
            )

    first, second = {
        "en": (
            "The shop proposed {a} for labour and {b} for parts.",
            "I could pay {x} only if you include delivery.",
        ),
        "sv": (
            "Butiken föreslog {a} för arbete och {b} för delar.",
            "Jag kan bara betala {x} om du inkluderar leveransen.",
        ),
        "es": (
            "La tienda propuso {a} por el trabajo y {b} por las piezas.",
            "Solo podría pagar {x} si incluyes el envío.",
        ),
    }[lang]
    for a, b, band in (
        (36, 54, "TENS"),
        (405, 825, "HUNDREDS"),
        (1780, 2435, "THOUSANDS"),
        (17500, 27200, "TENS_OF_THOUSANDS"),
        (311000, 429000, "HUNDREDS_OF_THOUSANDS"),
        (1475000, 2680000, "MILLIONS"),
    ):
        for order, repeat, unit in itertools.product(range(2), repeat=3):
            values = (a, b) if order == 0 else (b, a)

            def slot(n, bare=False, values=values, band=band):
                original = str(values[n]) if bare else format_value(lang, 100 * values[n], "local")
                return original, f"[MONEY_{band}_{n + 1}]"

            yield build(
                lang,
                "amount_link",
                band,
                f"{order}{repeat}{unit}",
                [first, second],
                {
                    "a": slot(0),
                    "b": slot(1),
                    "x": slot(repeat, not unit),
                },
            )

    account, phone, bill = {
        "en": ("My account number is {n}.", "My phone number is {n}.", "I dispute the {fee} fee."),
        "sv": (
            "Mitt kontonummer är {n}.",
            "Mitt telefonnummer är {n}.",
            "Jag bestrider avgiften på {fee}.",
        ),
        "es": (
            "Mi número de cuenta es {n}.",
            "Mi teléfono es {n}.",
            "Reclamo la comisión de {fee}.",
        ),
    }[lang]
    for k, digits in enumerate(("0000000000", "0000000813", "000 000 08 13", "000-000 08 13")):
        for frame, kind in ((account, "ACCOUNT"), (phone, "CONTACT")):
            yield build(
                lang,
                "number_role",
                str(k),
                kind,
                [frame, bill],
                {
                    "n": (digits, f"[{kind}_1]"),
                    "fee": (format_value(lang, 81300, "local"), "[MONEY_HUNDREDS]"),
                },
            )


# Markings belong to a specific object. The claim, physical damage and
# condition for release must survive. Each noun has its own idiomatic cues.
ITEMS = {
    "SUITCASE": {
        "en": (
            "red suitcase with a maple clasp",
            "blue suitcase with a tiny brass fin",
            "suitcase",
            "the red one",
            "the blue one",
        ),
        "sv": (
            "röda resväska med ett spänne i lönn",
            "blå resväska med en liten fena i mässing",
            "resväska",
            "den röda",
            "den blå",
        ),
        "es": (
            "maleta roja con un cierre de arce",
            "maleta azul con una pequeña aleta de latón",
            "maleta",
            "la roja",
            "la azul",
        ),
    },
    "BACKPACK": {
        "en": (
            "red backpack with a stitched sunrise",
            "blue backpack with two copper buttons",
            "backpack",
            "the red one",
            "the blue one",
        ),
        "sv": (
            "röda ryggsäck med en broderad soluppgång",
            "blå ryggsäck med två kopparknappar",
            "ryggsäck",
            "den röda",
            "den blå",
        ),
        "es": (
            "mochila roja con un amanecer bordado",
            "mochila azul con dos botones de cobre",
            "mochila",
            "la roja",
            "la azul",
        ),
    },
    "BICYCLE": {
        "en": (
            "red bicycle with a silver wing on the frame",
            "blue bicycle with a yellow velvet seat",
            "bicycle",
            "the red one",
            "the blue one",
        ),
        "sv": (
            "röda cykel med en vinge i silver på ramen",
            "blå cykel med en sadel i gul sammet",
            "cykel",
            "den röda",
            "den blå",
        ),
        "es": (
            "bicicleta roja con un ala de plata en el cuadro",
            "bicicleta azul con un sillín de terciopelo amarillo",
            "bicicleta",
            "la roja",
            "la azul",
        ),
    },
    "LAMP": {
        "en": (
            "red lamp with a carved walnut base",
            "blue lamp with a shade of folded maps",
            "lamp",
            "the red one",
            "the blue one",
        ),
        "sv": (
            "röda lampa med en snidad fot av valnöt",
            "blå lampa med en skärm av vikta kartor",
            "lampa",
            "den röda",
            "den blå",
        ),
        "es": (
            "lámpara roja con un pie de nogal tallado",
            "lámpara azul con una pantalla de mapas doblados",
            "lámpara",
            "la roja",
            "la azul",
        ),
    },
}


def belongings(lang):
    start, reply, interlude, colors, mine, yours, open_phrase = {
        "en": (
            "I brought my {a}.",
            "I left my {b} there too.",
            ("Were they already damaged?", "I did not check."),
            "I can collect {x} after lunch.",
            "My {x} needs a repair.",
            "Your {x} needs a repair.",
            "One of them is missing.",
        ),
        "sv": (
            "Jag tog med min {a}.",
            "Jag lämnade också min {b} där.",
            ("Var de redan skadade?", "Jag kollade inte."),
            "Jag kan hämta {x} efter lunch.",
            "Min {x} behöver lagas.",
            "Din {x} behöver lagas.",
            "En av dem saknas.",
        ),
        "es": (
            "Traje mi {a}.",
            "También dejé allí mi {b}.",
            ("¿Ya estaban dañadas?", "No lo comprobé."),
            "Puedo recoger {x} después de comer.",
            "Mi {x} necesita una reparación.",
            "Tu {x} necesita una reparación.",
            "Falta una de ellas.",
        ),
    }[lang]
    for kind, translations in ITEMS.items():
        red, blue, noun, red_ref, blue_ref = translations[lang]
        for order, distance, swap in itertools.product(range(2), repeat=3):
            slots = {
                "a": ((red, blue)[order], f"[{kind}_1]"),
                "b": ((blue, red)[order], f"[{kind}_2]"),
            }
            prefix = [start, reply] + (list(interlude) if distance else [])
            if swap:
                # The extra turn gives B the last claim.
                prefix.append(
                    {
                        "en": "What do you suggest?",
                        "sv": "Vad föreslår du?",
                        "es": "¿Qué propones?",
                    }[lang]
                )
            group = f"{kind}-{distance}{swap}"
            for cue, frame, ref, index in (
                ("red", colors, red_ref, order),
                ("blue", colors, blue_ref, 1 - order),
                ("mine", mine, noun, swap),
                ("yours", yours, noun, 1 - swap),
                ("unknown", open_phrase, "", None),
            ):
                values = dict(slots)
                if index is not None:
                    values["x"] = (ref, f"[{kind}_{index + 1}]")
                yield build(
                    lang,
                    "object",
                    group,
                    f"{order}-{cue}",
                    [*prefix, frame],
                    values,
                    open_turn=len(prefix) if index is None else None,
                )


def people(lang):
    first, follow, unclear = {
        "en": (
            "{a} gave the spare key to {b}.",
            "{x} offered to replace it if it broke.",
            "They mentioned a replacement. I am unsure who offered.",
        ),
        "sv": (
            "{a} gav reservnyckeln till {b}.",
            "{x} erbjöd sig att ersätta den om den gick sönder.",
            "De nämnde en ersättning. Jag vet inte vem som erbjöd sig.",
        ),
        "es": (
            "{a} le dio la llave de repuesto a {b}.",
            "{x} ofreció reemplazarla si se rompía.",
            "Se habló de un cambio. No sé quién lo ofreció.",
        ),
    }[lang]
    for n, names in enumerate(
        (
            ("Iria Nelvik", "Otto Manrel"),
            ("Nils Areno", "Luz Redvik"),
            ("Sven Eljar", "Ruth Mernell"),
            ("Tove Einan", "Viggo Osren"),
            ("Ada Fenri", "Ada Velis"),
            ("Elio Marrin", "Elin Marrin"),
            ("Mio Svalen", "Mia Svalen"),
            ("Luis Taner", "Luis Amberin"),
        )
    ):
        for order in range(2):
            a, b = names[:: 1 if not order else -1]
            slots = {"a": (a, "[PERSON_1]"), "b": (b, "[PERSON_2]")}
            yield build(
                lang, "name", str(n), f"{order}-unspecified", [first, unclear], slots, open_turn=1
            )
            for part in range(2):
                seen = set()
                for index, name in enumerate((a, b)):
                    alias = name.split()[part]
                    if alias in seen:
                        continue
                    seen.add(alias)
                    reason = "ambiguous" if a.split()[part] == b.split()[part] else None
                    yield build(
                        lang,
                        "name",
                        str(n),
                        f"{order}-{part}-{index}",
                        [first, follow],
                        dict(slots, x=(alias, f"[PERSON_{index + 1}]")),
                        reason=reason,
                    )


def cases():
    for lang in LANGUAGES:
        yield from monetary(lang)
        yield from belongings(lang)
        yield from people(lang)


def stress(model, check=lambda: None):
    rows = list(cases())
    metrics = defaultdict(Counter)
    groups = defaultdict(list)
    outcomes = {}
    withheld = defaultdict(Counter)
    for i, row in enumerate(rows):
        if i % 32 == 0:
            check()
        reasons = Counter()
        counts = assess(row, model, reasons=reasons)
        outcomes[row["id"]] = counts["exact"]
        family = row["family"]
        lang = row["language"]
        for key in ("all", family, lang, f"{family}/{lang}"):
            metrics[key].update(counts)
            withheld[key].update(reasons)
        groups[family, lang, row["group"]].append(counts["exact"])
    for (family, lang, _), flags in groups.items():
        for key in ("all", family, lang, f"{family}/{lang}"):
            metrics[key].update(groups=1, group_pass=int(all(flags)))
    return {
        "inputs": digest(rows),
        "metrics": dict(metrics),
        "outcomes": outcomes,
        "withheld": dict(withheld),
    }


if __name__ == "__main__":
    import torch

    from anonymini.model import checksum

    from . import pairs
    from .experiment import detector, run_budget, save

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", choices=["rules", "270m", "1b", "e2b"], required=True)
    parser.add_argument("--supplement", action="store_true")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--expected-sha256")
    args = parser.parse_args()
    from research.resources import single_job

    with single_job():
        if args.output.exists() or args.output.is_symlink():
            raise ValueError("choose a fresh file")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        run_budget(args.output.parent, args.size, args.supplement)

        def inputs():
            return {**pairs.inputs(), "stress_scorer": checksum(Path(__file__))}

        binding = inputs()
        model, meta = detector(
            args.size,
            args.adapter,
            args.expected_sha256,
            supplement=args.supplement,
            check=lambda: run_budget(args.output.parent, args.size, args.supplement),
        )
        report = stress(model, lambda: run_budget(args.output.parent, args.size, args.supplement))
        if binding != inputs():
            raise ValueError("diagnostic inputs changed during evaluation")
        save(
            args.output,
            {
                "model": meta,
                **binding,
                "budget": run_budget(args.output.parent, args.size, args.supplement),
                **report,
            },
        )
        print(report["metrics"]["all"])
