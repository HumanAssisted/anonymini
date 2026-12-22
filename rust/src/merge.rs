//! Reconcile the tagger and rule seeds without losing a deterministic hit,
//! fusing independent mentions or obscuring consent and negation.
use crate::{
    Checked, View,
    aliases::direct,
    policy::{Policy, field, rx},
    references::{brands, joined_by_relation, ordinary_reference},
    rules::{
        counted, deterministic, hans_actor, literal_use, ordinary_uses, role_subject, spanish_use,
        without_possessive,
    },
    schema::{Span, checked, clean, key},
};
use std::collections::{HashMap, HashSet};

pub(crate) fn description(kind: &str) -> bool {
    matches!(kind, "JOB" | "DETAIL" | "EVENT")
}

pub(crate) fn protected(p: &Policy, raw: &str, kind: &str) -> Checked<bool> {
    let value = clean(raw);
    Ok(p.regex["PROTECTED"].has(&value)?
        && !(kind == "DATE" && p.regex["MAY_DATE"].full(&value)?))
}

const EDGE: &str = ".,;:!?¿¡\"“”«» \t";
fn delimiter(c: char) -> bool {
    EDGE.contains(c) || "()".contains(c)
}

fn prefix_name(p: &Policy, token: &str, lang: &str) -> Checked<bool> {
    Ok(token == "Hans"
        || (lang == "en"
            && token.starts_with(char::is_uppercase)
            && p.regex["EN_NAME"].full(&clean(token))?))
}

fn refine(p: &Policy, lang: &str, text: &str, s: Span) -> Checked<Option<Span>> {
    let (mut a, mut b) = (s.start, s.end);
    let claim = p.local("CLAIM_INTRO", lang)?;
    if matches!(
        s.kind,
        "PERSON" | "ORG" | "PLACE" | "JOB" | "EVENT" | "DETAIL"
    ) && let Some(lead) = p.local("CLAIM_LEAD", lang)?.find(&text[a..b])?
        && claim.begins(&text[a + lead.end()..])?
    {
        a += lead.end();
    }
    if matches!(
        s.kind,
        "PERSON" | "ORG" | "PLACE" | "JOB" | "EVENT" | "DETAIL"
    ) && let Some(action) = claim.find(&text[a..])?
    {
        if b <= a + action.end() {
            return Ok(None);
        }
        if s.kind != "DETAIL" {
            return Err("meaning");
        }
    }
    if matches!(s.kind, "PERSON" | "PLACE" | "ORG") {
        for part in rx!(r"\S+\s+").all(&text[a..b])? {
            let token = part.as_str().trim().trim_end_matches('.');
            if (s.kind == "PERSON"
                && (prefix_name(p, token, lang)?
                    || p.regex["FAMILY_LEAD"].begins(&text[a..b])?
                    || lang == "en"
                        && token.starts_with(char::is_uppercase)
                        && p.regex["EN_DUAL"].full(token)?
                        && !(matches!(token, "May" | "Will")
                            && p.regex["EN_QUERY"].has(&text[..s.start + part.end()])?
                            && p.regex["EN_REQUEST"].begins(&text[b..])?)))
                || (matches!(s.kind, "PLACE" | "ORG")
                    && matches!(token, "El" | "La" | "Las" | "Los" | "De" | "Del" | "Den")
                    && text[s.start + part.end()..b].starts_with(char::is_uppercase))
                || !p.prefixes.contains(&clean(token))
            {
                break;
            }
            a = s.start + part.end();
        }
        let pos = b - text[a..b].trim_start_matches(delimiter).len();
        if pos > s.start
            && let Some(action) = claim.find(&text[pos..])?
        {
            if b <= pos + action.end() {
                return Ok(None);
            }
            return Err("meaning");
        }
    }
    if s.kind == "CONTACT"
        && let Some(prefix) =
            rx!(r"(?i)^(?:at|to|on|på|till|al|a) +(?=[+\d(])").find(&text[a..b])?
    {
        a += prefix.end();
    }
    let punctuation = |c: char| {
        if s.kind == "CONTACT" {
            EDGE.contains(c)
        } else {
            delimiter(c) || (s.kind == "DETAIL" && "'‘’".contains(c))
        }
    };
    let leading = |c: char| punctuation(c) && (s.kind != "MONEY" || !".,".contains(c));
    a = b - text[a..b].trim_start_matches(leading).len();
    b = a + text[a..b].trim_end_matches(punctuation).len();
    if s.kind == "PERSON" && clean(&text[a..b]).ends_with("'s") {
        b = without_possessive(&text[a..b], b);
        if b == a || text[a..b].ends_with(delimiter) || without_possessive(&text[a..b], b) != b {
            return Err("ambiguous");
        }
    }
    if s.kind == "DETAIL" {
        if let Some(prefix) = claim.find(&text[a..b])? {
            a += prefix.end();
        }
        if p.regex["PRODUCT_HEAD"].begins(&text[b..])?
            && let Some(product) = p.regex["PRODUCT_MODIFIER"].exact(&text[a..b])?
        {
            a += field(&product, "mark")?.start();
        } else if let Some(year) =
            rx!(r"(?i)(?:(?:the|år|el) +)?((?:19|20)\d\d)").exact(&text[a..b])?
        {
            return Ok(Some(Span::new(
                a + year.get(1).ok_or("policy")?.start(),
                b,
                "DATE",
            )));
        }
        if let Some(mark) = rx!(r"(?i)^(?:med|with|con) +(?=\w)").find(&text[a..b])?
            && rx!(r"(?i)^[^\W\d_]*(?:fläckar|stains?|scratches|manchas?|arañazos)\b")
                .has(&text[a + mark.end()..b])?
        {
            a += mark.end();
        }
        if let Some(m)=rx!(r"(?i)^(?:who (?:repaired|fixed|restored)|som (?:lagade|reparerade|renoverade)|que (?:reparó|arregló|restauró)) +(?=\w)").find(&text[a..b])?{
            a+=m.end();
        }
        if let Some(after)=rx!(r"(?i) +(?:across|beside|behind|outside|inside|under|near) +(?:our|their|my|your|her|his|the)$").find(&text[a..b])?
            && rx!(r"^ +[^\W\d_]").has(&text[b..])?{
            b=a+after.start();
        }
        if let Some(damage) = p.regex["DAMAGE_TAIL"].find(&text[a..b])? {
            b = a + damage.start();
        }
        if text[a..b].ends_with(" back")
            && !rx!(r"(?i)\b(?:the|its|a|my|your|her|his|their|on) back$").has(&text[a..b])?
            && rx!(r"(?i)\b(?:want|need|bring|take|send|give|get|return)\w*\b[^.!?]{0,48}$")
                .has(&text[..a])?
        {
            b = a + text[a..b - " back".len()].trim_end().len();
        }
        b = a + text[a..b].trim_end_matches(punctuation).len();
    }
    if s.kind == "PERSON"
        && lang == "sv"
        && (&text[a..b] == "Hans" || text[a..b].starts_with("Hans "))
    {
        let before = text[..a].trim_end();
        if p.regex["CLAUSE_START"].has(before)? && !hans_actor(p, &text[a + 4..])? {
            return Err("ambiguous");
        }
    }
    if s.kind == "PERSON"
        && lang == "en"
        && text[a..b].chars().all(char::is_lowercase)
        && crate::rules::ordinary_noun(&clean(&text[..a]), &text[a..b])?
    {
        return Ok(None);
    }
    if s.kind == "PERSON"
        && lang == "en"
        && text[a..b].starts_with(char::is_uppercase)
        && p.regex["EN_DUAL"].full(&text[a..b])?
    {
        if crate::rules::calendar_use(p, text, a, b)? {
            return Ok(None);
        }
        return Ok(Some(Span::new(a, b, s.kind)));
    }
    if s.kind == "PERSON" && prefix_name(p, &text[a..b], lang)? {
        if &text[a..b] == "Hans"
            && lang == "sv"
            && p.regex["SWEDISH_POSSESSION"].begins(&text[b..])?
        {
            return Err("ambiguous");
        }
        return Ok(Some(Span::new(a, b, s.kind)));
    }
    let value = clean(&text[a..b]);
    if !value.chars().any(char::is_alphanumeric)
        || value
            .split_whitespace()
            .all(|w| p.function_words.contains(w))
        || matches!(s.kind, "PERSON" | "ORG") && p.prefixes.contains(&value)
        || value == "may" && rx!(r"^ +(?:i|we|you|they|he|she)\b").has(&clean(&text[b..]))?
        || s.kind == "PERSON" && value == "tal" && rx!(r"^ +vez\b").has(&clean(&text[b..]))?
    {
        return Ok(None);
    }
    if matches!(s.kind, "JOB" | "DETAIL" | "EVENT" | "ETHNICITY")
        && matches!(
            value.as_str(),
            "aged" | "age" | "edad" | "ålder" | "years old" | "år" | "åring" | "años"
        )
    {
        return Ok(None);
    }
    if matches!(s.kind, "DATE" | "DURATION" | "DETAIL" | "EVENT")
        && matches!(
            value.as_str(),
            "another"
                | "more"
                | "additional"
                | "more time"
                | "next week"
                | "next month"
                | "weekday"
                | "weekend"
                | "weekdays"
                | "weekends"
                | "after work"
                | "tomorrow"
                | "yesterday"
                | "today"
                | "tonight"
                | "nästa vecka"
                | "i dag"
                | "idag"
                | "i morgon"
                | "imorgon"
                | "helg"
                | "helgen"
                | "vardagar"
                | "helger"
                | "hoy"
                | "mañana"
                | "ayer"
                | "fin de semana"
                | "fines de semana"
                | "entre semana"
                | "la semana que viene"
                | "la próxima semana"
                | "day"
                | "dag"
                | "día"
                | "week"
                | "vecka"
                | "semana"
                | "year"
                | "år"
                | "año"
        )
    {
        return Ok(None);
    }
    Ok(Some(Span::new(a, b, s.kind)))
}

fn relabel(p: &Policy, lang: &str, text: &str, seed: Span, pred: Span) -> Checked<bool> {
    let raw = seed.source(text);
    match seed.kind {
        "DETAIL" => Ok(description(pred.kind) && !p.regex["GROUP"].full(raw)?),
        "PLACE" => {
            let value = key(raw);
            Ok(pred.kind == "ORG"
                && crate::rules::genitive_place(p, &value, lang).is_none()
                && !p.city.contains_key(&value)
                && !p.district.contains_key(&value)
                && !p.country_names.contains(&value))
        }
        "PERSON" if matches!(pred.kind, "ORG" | "PLACE" | "EVENT" | "JOB") => {
            let before = clean(&text[..seed.start]);
            let tail = &text[seed.end..];
            Ok(!p.regex["NAME_INTRO"].has(&before)?
                && !p.local("ACTOR_TAIL", lang)?.begins(tail)?
                && !p.local("ACTOR_CUE", lang)?.has(&before)?
                && !(lang == "en" && p.regex["EN_HOLDER"].begins(tail)?)
                && !(lang == "sv"
                    && clean(raw).ends_with('s')
                    && p.regex["SWEDISH_POSSESSION"].begins(tail)?)
                && (p.regex["AMBIGUOUS_PREPOSITION"].has(&before)?
                    || raw.contains(' ') && matches!(pred.kind, "ORG" | "JOB")))
        }
        _ => Ok(false),
    }
}

fn combine(
    p: &Policy,
    lang: &str,
    text: &str,
    seeds: &[Span],
    predictions: &[Span],
) -> Checked<Vec<Span>> {
    checked(text, seeds)?;
    checked(text, predictions)?;
    let mut merged = seeds.to_vec();
    let mut actions = Vec::new();
    if !predictions.is_empty() {
        for m in p.local("DIRECT_ACTOR", lang)?.groups(text)? {
            let verb = crate::policy::field(&m, "verb")?;
            let actor = crate::policy::field(&m, "actor")?;
            actions.push((verb.start(), verb.end(), actor.start()));
        }
    }
    'prediction: for mut raw in predictions.iter().copied() {
        if matches!(
            raw.kind,
            "PERSON" | "ORG" | "PLACE" | "JOB" | "EVENT" | "DETAIL"
        ) {
            for &(start, end, actor) in &actions {
                if raw.start >= end || raw.end <= start {
                    continue;
                }
                if raw.start < start && !text[raw.start..start].trim_matches(delimiter).is_empty() {
                    return Err("conflict");
                }
                raw.start = actor;
                if raw.end <= actor {
                    continue 'prediction;
                }
            }
        }
        let Some(mut pred) = refine(p, lang, text, raw)? else {
            continue;
        };
        let hits: Vec<_> = merged
            .iter()
            .copied()
            .filter(|s| s.overlaps(&pred))
            .collect();
        if lang == "sv"
            && hits.len() == 1
            && hits[0].kind == "PERSON"
            && pred.kind == "PERSON"
            && pred.start < hits[0].start
            && pred.end == hits[0].end
            && matches!(
                clean(&text[pred.start..hits[0].start]).trim(),
                "de la" | "från"
            )
            && p.regex["CLAUSE_START"].has(&text[..pred.start])?
        {
            continue;
        }
        let covers = |s: &Span| s.start <= pred.start && pred.end <= s.end;
        if hits.iter().any(|s| covers(s) && direct(s.kind)) {
            continue;
        }
        if hits.len() == 1
            && hits[0].kind == "DETAIL"
            && p.local("MARKED", lang)?.full(hits[0].source(text))?
        {
            if covers(&hits[0]) {
                continue;
            }
            return Err("conflict");
        }
        if hits.len() == 1
            && matches!(pred.kind, "DATE" | "DURATION" | "AGE" | "MONEY")
            && pred.kind == hits[0].kind
            && pred.end == hits[0].end
            && pred.start < hits[0].start
            && p.regex["FACT_PREFIX"].full(&text[pred.start..hits[0].start])?
        {
            continue;
        }
        // The renderer checks again against the actual linked replacement.
        let source = pred.source(text);
        let part = match source.split_once(' ') {
            Some((word, rest))
                if lang == "sv" && pred.kind == "DETAIL" && word.eq_ignore_ascii_case("sin") =>
            {
                rest
            }
            _ => source,
        };
        if protected(p, part, pred.kind)? {
            return Err("meaning");
        }
        if pred.kind == "ETHNICITY" && !hits.iter().any(|s| s.kind == "ETHNICITY") {
            pred.kind = "DETAIL";
        }
        if hits.is_empty() {
            merged.push(pred);
            continue;
        }
        if hits.len() == 1 && hits[0].start == pred.start && hits[0].end == pred.end {
            if relabel(p, lang, text, hits[0], pred)? {
                *merged
                    .iter_mut()
                    .find(|s| **s == hits[0])
                    .ok_or("conflict")? = pred;
            }
            continue;
        }
        if hits.iter().any(covers) {
            continue;
        }
        for s in &hits {
            if s.kind == "DETAIL" && p.regex["GROUP"].full(s.source(text))? {
                return Err("conflict");
            }
        }
        // A wider prediction can refine one fact, never fuse two.
        if hits.len() == 1
            && matches!(
                pred.kind,
                "PERSON" | "ORG" | "PLACE" | "DETAIL" | "JOB" | "EVENT" | "ETHNICITY" | "ADDRESS"
            )
            && hits.iter().all(|s| {
                !direct(s.kind)
                    && (s.kind == pred.kind || description(s.kind) && description(pred.kind))
                    && pred.start <= s.start
                    && s.end <= pred.end
            })
        {
            merged.retain(|s| !s.overlaps(&pred));
            merged.push(pred);
            continue;
        }
        if pred.source(text).char_indices().any(|(j, c)| {
            c.is_alphanumeric()
                && !hits
                    .iter()
                    .any(|s| s.start <= j + pred.start && j + pred.start < s.end)
        }) {
            return Err("conflict");
        }
    }
    merged.sort();
    for i in 1..merged.len() {
        let (left, right) = (merged[i - 1], merged[i]);
        let between = &text[left.end..right.start];
        if left.kind != "DETAIL"
            || !matches!(right.kind, "PLACE" | "DATE")
            || between.is_empty()
            || !between.trim().is_empty()
        {
            continue;
        }
        if let Some(link) =
            rx!(r"(?i) +(?:from|in|on|från|i|på|vid|de|del|en)$").find(left.source(text))?
            && link.start() != 0
        {
            let stem = left.source(text)[..link.start()].trim_end_matches(delimiter);
            let end = left.start + stem.len();
            if !stem.is_empty() && !seeds.iter().any(|s| s.start < left.end && end < s.end) {
                merged[i - 1].end = end;
            }
        }
    }
    checked(text, &merged)?;
    Ok(merged)
}

fn term_stem(word: &str, lang: &str) -> String {
    let value = clean(word);
    let word = value.strip_suffix("'s").unwrap_or(&value);
    let suffixes: &[&str] = match lang {
        "sv" => &["ska", "skt"],
        "es" => &[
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
        ],
        _ => &[],
    };
    if suffixes.iter().any(|suffix| word.ends_with(suffix)) {
        return word[..word.len() - 1].to_owned();
    }
    word.to_owned()
}

fn corroborate(
    p: &Policy,
    view: &View,
    groups: &mut [Vec<Span>],
    literals: &HashSet<String>,
) -> Checked<()> {
    // A person's name or background may recur in an otherwise ordinary
    // language or product description. Never reveal it or create a false link.
    if !literals.is_empty() {
        for (turn, spans) in view.turns.iter().zip(groups.iter()) {
            let allowed = ordinary_uses(p, &turn.text, &view.language)?;
            for part in p.regex["NAME_PART"].all(&turn.text)? {
                if !part
                    .as_str()
                    .split('-')
                    .any(|w| literals.contains(&term_stem(w, &view.language)))
                {
                    continue;
                }
                // A subsequent device mention can have a different owner or
                // predicate. Any overlap with an identifying span still fails.
                let item = p.regex["PRODUCT_LITERAL"].full(part.as_str())?
                    && (p
                        .local("ITEM_REFERENCE", &view.language)?
                        .has(&turn.text[..part.start()])?
                        || view.language == "sv"
                            && rx!(r"^:(?:n|en|et)\b").has(&turn.text[part.end()..])?);
                if (!allowed.contains(&(part.start(), part.end())) && !item)
                    || spans
                        .iter()
                        .any(|s| s.start < part.end() && part.start() < s.end)
                {
                    return Err("ambiguous");
                }
            }
        }
    }
    if view.turns.len() == 1 && !groups[0].iter().any(|s| s.kind == "PLACE") {
        return Ok(());
    }
    let mut roles: HashMap<String, HashSet<&str>> = HashMap::new();
    let mut occurrences: HashMap<String, Vec<(usize, Span, bool)>> = HashMap::new();
    let mut people = HashSet::new();
    for (i, (turn, spans)) in view.turns.iter().zip(groups.iter()).enumerate() {
        let text = &turn.text;
        for s in spans {
            let value = clean(s.source(text));
            if s.kind == "PERSON" {
                people.extend(
                    value
                        .strip_suffix("'s")
                        .unwrap_or(&value)
                        .split_whitespace()
                        .map(str::to_owned),
                );
            } else if matches!(s.kind, "PLACE" | "ORG") {
                let role = if s.kind == "PLACE" {
                    let surface = key(&value);
                    crate::rules::genitive_place(p, &surface, &view.language)
                        .unwrap_or(&surface)
                        .to_owned()
                } else {
                    value
                };
                let contexts = if view.language == "sv" {
                    &p.sv_local_genitives
                } else {
                    &p.context_places
                };
                if view.turns.len() > 1 || contexts.contains(&role) {
                    roles.entry(role).or_default().insert(s.kind);
                }
            }
        }
        for m in p.regex["PROPER"].all(text)? {
            let value = clean(m.as_str());
            let word = value.strip_suffix("'s").unwrap_or(&value);
            if !literals.is_empty() && literals.contains(&term_stem(word, &view.language)) {
                continue;
            }
            if word.chars().count() < 4
                || p.prefixes.contains(word)
                || p.regex["PROTECTED"].has(word)?
            {
                continue;
            }
            let s = Span::new(m.start(), without_possessive(m.as_str(), m.end()), "DETAIL");
            if spans.iter().any(|v| s.overlaps(v)) {
                continue;
            }
            let before = text[..s.start].trim_end();
            let middle = !p.regex["CLAUSE_START"].has(before)?;
            occurrences
                .entry(word.into())
                .or_default()
                .push((i, s, middle));
        }
    }
    for (mut word, hits) in occurrences {
        if let Some(stem) = crate::rules::genitive_place(p, &word, &view.language)
            && roles.get(stem).is_some_and(|r| r.contains("PLACE"))
            && !roles.contains_key(&word)
        {
            if people.contains(stem) || people.contains(&word) {
                return Err("ambiguous");
            }
            if p.sv_local_genitives.contains(stem) {
                for (i, span, _) in &hits {
                    if p.regex["SWEDISH_POSSESSION"].begins(&view.turns[*i].text[span.end..])? {
                        return Err("ambiguous");
                    }
                }
            }
            word = stem.to_owned();
        }
        if people.contains(&word) || view.language == "sv" && people.contains(&format!("{word}s")) {
            continue;
        }
        let kind = if let Some(found) = roles.get(&word) {
            if found.len() > 1 {
                return Err("ambiguous");
            }
            *found.iter().next().ok_or("ambiguous")?
        } else if hits
            .iter()
            .filter(|h| h.2)
            .map(|h| h.0)
            .collect::<HashSet<_>>()
            .len()
            >= 2
        {
            "DETAIL"
        } else {
            continue;
        };
        for (idx, s, _) in hits {
            groups[idx].push(Span { kind, ..s });
        }
    }
    for spans in groups {
        spans.sort();
    }
    Ok(())
}

type Displaced = HashMap<String, HashSet<(&'static str, String)>>;

fn check_actor_changes(
    p: &Policy,
    view: &View,
    groups: &[Vec<Span>],
    displaced: &Displaced,
) -> Checked<()> {
    if displaced.is_empty() {
        return Ok(());
    }
    for (turn, spans) in view.turns.iter().zip(groups) {
        for m in p.regex["NAME_PART"].all(&turn.text)? {
            let value = clean(m.as_str());
            let mut word = value.strip_suffix("'s").unwrap_or(&value);
            if !displaced.contains_key(word) && view.language == "sv" {
                word = word.strip_suffix('s').unwrap_or(word);
            }
            let Some(roles) = displaced.get(word) else {
                continue;
            };
            let end = without_possessive(m.as_str(), m.end());
            let cover = spans
                .iter()
                .find(|s| s.start <= m.start() && end <= s.end)
                .ok_or("ambiguous")?;
            if !direct(cover.kind)
                && !roles.contains(&(cover.kind, clean(cover.source(&turn.text))))
            {
                return Err("ambiguous");
            }
        }
    }
    Ok(())
}

fn grammatical_use(p: &Policy, text: &str, s: Span, lang: &str) -> Checked<bool> {
    // A custom detector must not leave a partial name visible.
    if s.kind == "PERSON"
        && [s.start, s.end].iter().any(|&i| {
            text[..i].ends_with(crate::schema::is_letter)
                && text[i..].starts_with(crate::schema::is_letter)
        })
    {
        return Err("invalid_spans");
    }
    if s.kind == "AGE" && counted(p, text, s.start, s.end, lang)? {
        return Ok(true);
    }
    if matches!(lang,"es"|"sv")
        && matches!(s.kind, "PERSON" | "ORG")
        && p.regex["CLAUSE_START"].has(&text[..s.start])?
        && p.local("OPENERS", lang)?.full(&clean(s.source(text)))?
        && (p.local("ACTOR_TAIL", lang)?.begins(&text[s.end..])?
        || lang=="es" && matches!(clean(s.source(text)).as_str(),"porque"|"porqué") && text[s.end..].starts_with(' ')
        || lang=="sv" && rx!(r"(?i)^ +(?:har|hade|blev|är|var|vill|ville|kom|måste|ska|skulle|kan|kunde|får|fick|kräver|behöver|säger|sa)\b").has(&text[s.end..])?
        || lang=="sv" && clean(s.source(text))=="från" && p.regex["FAMILY_LEAD"].begins(text[s.end..].trim_start_matches(' '))?)
    {
        return Ok(true);
    }
    if lang == "es"
        && matches!(s.kind, "PLACE" | "PERSON" | "ORG")
        && spanish_use(p, text, s.start, s.end)?
    {
        return Ok(true);
    }
    let raw = s.source(text);
    let before = &text[..s.start];
    let after = &text[s.end..];
    if matches!(s.kind, "PERSON" | "ORG") && role_subject(p, text, s, lang)? {
        return Ok(true);
    }
    if s.kind == "DETAIL" && p.damage_words[lang].contains(raw) {
        return Ok(true);
    }
    if s.kind == "PERSON"
        && s.start == 0
        && text.find(' ') == Some(s.end)
        && let Some(rule) = p.localized["IMPERATIVE"].get(lang)
        && rule.begins(text)?
    {
        return Ok(true);
    }
    if matches!(s.kind, "DETAIL" | "ETHNICITY" | "JOB") {
        if lang == "sv" && matches!(clean(raw).as_str(), "han" | "hon" | "hen") {
            return rx!(r"(?i)^ +som +\w").has(after);
        }
        if lang == "en" && matches!(raw, "Polish" | "polish") {
            return Ok(
                rx!(r"^ +(?:the|our|your|my|these|those) +[a-z]").has(after)?
                    && (before.is_empty()
                        || rx!(r"(?i)(?:[.!?]|\b(?:please|to|could you)) +$").has(before)?),
            );
        }
        if lang == "es"
            && matches!(
                raw,
                "estorban"
                    | "faltan"
                    | "sobran"
                    | "molestan"
                    | "funcionan"
                    | "necesitan"
                    | "cuestan"
                    | "sirven"
                    | "llegan"
                    | "quedan"
                    | "pagan"
                    | "cobran"
            )
        {
            return rx!(r"\bque +$").has(before);
        }
    }
    Ok(false)
}

fn joined_nouns(p: &Policy, text: &str, mut predictions: Vec<Span>) -> Checked<Vec<Span>> {
    if predictions.len() < 2 || !text.contains('-') {
        return Ok(predictions);
    }
    for m in rx!(r"\b[^\W\d_]+(?:-[^\W\d_]+)+\b").all(text)? {
        if !p.by_noun.contains_key(&clean(m.as_str())) {
            continue;
        }
        let noun = Span::new(m.start(), m.end(), "DETAIL");
        let pieces: Vec<_> = predictions.iter().filter(|s| s.overlaps(&noun)).collect();
        if pieces.len() >= 2
            && pieces[0].start == noun.start
            && pieces[pieces.len() - 1].end == noun.end
            && pieces.iter().any(|s| s.kind == "DETAIL")
            && pieces
                .iter()
                .all(|s| matches!(s.kind, "DATE" | "EVENT" | "JOB" | "DETAIL"))
            && pieces
                .windows(2)
                .all(|s| matches!(&text[s[0].end..s[1].start], "" | "-"))
        {
            predictions.retain(|s| !s.overlaps(&noun));
            predictions.push(noun);
            predictions.sort();
        }
    }
    Ok(predictions)
}

// Weak owner cues must not override a mark known to the object resolver.
fn owner_names(p: &Policy, view: &View, groups: &mut [Vec<Span>]) -> Checked<()> {
    let lang = view.language.as_str();
    if !matches!(lang, "es" | "sv") {
        return Ok(());
    }
    let marks = brands(p, view, groups)?;
    for (turn, spans) in view.turns.iter().zip(groups) {
        let text = &turn.text;
        for c in p.local("AFTER_OWNER", lang)?.groups(text)? {
            let m = field(&c, "value")?;
            let value = clean(m.as_str());
            let s = Span::new(m.start(), m.end(), "PERSON");
            if !p.prefixes.contains(&value)
                && !marks.contains(&value)
                && !spans.iter().any(|v| s.overlaps(v))
                && !literal_use(&ordinary_uses(p, text, lang)?, s)
            {
                spans.push(s);
            }
        }
        spans.sort();
    }
    Ok(())
}

pub(crate) fn detect(
    p: &Policy,
    view: &View,
    mut tag: impl FnMut(&str) -> Checked<Vec<Span>>,
) -> Checked<Vec<Vec<Span>>> {
    let mut groups = Vec::with_capacity(view.turns.len());
    let mut displaced = Displaced::new();
    let mut literals = HashSet::new();
    let lang = &view.language;
    for turn in &view.turns {
        let text = &turn.text;
        let seeds = deterministic(p, text, lang)?;
        let predictions = tag(text)?;
        checked(text, &predictions)?;
        let mut extra = Vec::new();
        let uses = ordinary_uses(p, text, lang)?;
        for &(start, end) in &uses {
            let literal = &text[start..end];
            if !literal.contains(' ') {
                literals.insert(term_stem(literal, lang));
            }
        }
        for s in joined_nouns(p, text, predictions)? {
            if literal_use(&uses, s)
                || grammatical_use(p, text, s, lang)?
                || ordinary_reference(p, text, s, lang)?
                || joined_by_relation(p, text, &seeds, s, lang)?
            {
                continue;
            }
            if lang == "sv"
                && description(s.kind)
                && matches!(
                    clean(s.source(text)).as_str(),
                    "driver" | "leder" | "äger" | "sköter" | "arbetar"
                )
                && rx!(r"\b(?:som|vi|de|jag|han|hon) +$").has(&clean(&text[..s.start]))?
            {
                continue;
            }
            extra.push(s);
        }
        let spans = combine(p, lang, text, &seeds, &extra)?;
        for seed in seeds.iter().filter(|s| s.kind == "PERSON") {
            let cover = spans
                .iter()
                .find(|s| s.start <= seed.start && seed.end <= s.end)
                .ok_or("conflict")?;
            if cover.kind == "PERSON" {
                continue;
            }
            for m in p.regex["NAME_PART"].all(seed.source(text))? {
                let value = clean(m.as_str());
                let word = value.strip_suffix("'s").unwrap_or(&value);
                if word.chars().count() > 1 && !p.prefixes.contains(word) {
                    displaced
                        .entry(word.into())
                        .or_default()
                        .insert((cover.kind, clean(cover.source(text))));
                }
            }
        }
        groups.push(spans);
    }
    owner_names(p, view, &mut groups)?;
    corroborate(p, view, &mut groups, &literals)?;
    if groups.len() > 1 {
        crate::amounts::corroborate_amounts(p, view, &mut groups)?;
    }
    check_actor_changes(p, view, &groups, &displaced)?;
    Ok(groups)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::policy;

    #[test]
    fn malformed_possessives_cannot_create_an_empty_person() -> Checked<()> {
        let p = policy()?;
        for text in [
            "'s",
            "'s's",
            "Mika's's",
            "Mika’s’s",
            "Mika's's.",
            "Mika’s’s,",
            "Mika 's",
            "Mika’s ’s",
            "Mika.'s",
        ] {
            assert!(matches!(
                refine(p, "en", text, Span::new(0, text.len(), "PERSON")),
                Err("ambiguous")
            ));
        }
        Ok(())
    }

    #[test]
    fn reply_amounts_require_matching_value_and_financial_context() -> Checked<()> {
        use crate::Turn;
        let p = policy()?;
        for (lang, first, next, expected) in [
            (
                "en",
                "I could pay $1,430, not $1,490.",
                "I dispute 1490.",
                Some("[MONEY_THOUSANDS_2]"),
            ),
            (
                "sv",
                "Jag kan betala 1 430 kr.",
                "Jag bestrider 1430.",
                Some("[MONEY_THOUSANDS]"),
            ),
            (
                "es",
                "Podría pagar 1430 euros.",
                "Reclamaría los 1430.",
                Some("[MONEY_THOUSANDS]"),
            ),
            (
                "en",
                "I could pay £880–1,350.",
                "I dispute 1350.",
                Some("[MONEY_THOUSANDS]"),
            ),
            (
                "en",
                "I could pay $1,490.",
                "I dispute 1,490.",
                Some("[MONEY_THOUSANDS]"),
            ),
            (
                "sv",
                "Jag kan betala 1 430 kr.",
                "Jag bestrider 1 430.",
                Some("[MONEY_THOUSANDS]"),
            ),
            ("en", "I propose 1430%.", "I dispute 1430.", None),
            ("en", "I could pay $1,430.", "I dispute 1430 hours.", None),
            (
                "en",
                "I paid 5000 cents, not 50 cents.",
                "I dispute 50.",
                None,
            ),
            ("en", "I could pay $1,430.", "Room 1430 is occupied.", None),
            ("en", "I could pay $1,430.", "I dispute 1430.95.", None),
            ("en", "I could pay $1,430.", "I dispute 1480.", None),
        ] {
            let view = View {
                language: lang.into(),
                view: "shared".into(),
                turns: vec![
                    Turn {
                        speaker: "A".into(),
                        text: first.into(),
                    },
                    Turn {
                        speaker: "B".into(),
                        text: next.into(),
                    },
                ],
            };
            let spans = detect(p, &view, |_| Ok(Vec::new()))?;
            let tags = crate::amounts::offers(p, &view, &spans)?;
            assert_eq!(
                spans[1]
                    .iter()
                    .find_map(|s| tags.get(&(1, *s)))
                    .map(String::as_str),
                expected
            );
        }
        for (text, kind, raw) in [
            ("(INV-3204)", "ID", "INV-3204"),
            ("(Basque)", "ETHNICITY", "Basque"),
            ("(.50 EUR)", "MONEY", ".50 EUR"),
            ("(32)", "AGE", "32"),
            ("(202) 555-0199", "CONTACT", "(202) 555-0199"),
        ] {
            let item = refine(p, "en", text, Span::new(0, text.len(), kind))?.ok_or("missing")?;
            assert_eq!(item.source(text), raw);
        }
        for text in ["if £567", "not £567", "to offer £567", "no £567"] {
            let seed = Span::new(text.len() - "£567".len(), text.len(), "MONEY");
            assert!(combine(p, "en", text, &[seed], &[Span::new(0, text.len(), "MONEY")]).is_err());
        }
        for (text, offset, kind) in [("of £567.", 3, "MONEY"), ("At 32,", 3, "AGE")] {
            let seed = Span::new(offset, text.len() - 1, kind);
            assert!(combine(p, "en", text, &[seed], &[Span::new(0, text.len(), kind)])? == [seed]);
        }
        for (text, offset, kind) in [
            ("on May 12", 3, "DATE"),
            ("of £567", 3, "MONEY"),
            ("i tre dagar", 2, "DURATION"),
        ] {
            let seed = Span::new(offset, text.len(), kind);
            assert!(combine(p, "en", text, &[seed], &[Span::new(0, text.len(), kind)])? == [seed]);
        }
        Ok(())
    }

    #[test]
    fn opening_punctuation_and_whitespace_cannot_create_details() -> Checked<()> {
        use crate::Turn;
        let p = policy()?;
        let view = View {
            language: "es".into(),
            view: "shared".into(),
            turns: vec![
                Turn {
                    speaker: "A".into(),
                    text: "¿Tienes tiempo?".into(),
                },
                Turn {
                    speaker: "B".into(),
                    text: "¿Tienes el recibo?".into(),
                },
            ],
        };
        let mut groups = [vec![], vec![]];
        corroborate(p, &view, &mut groups, &HashSet::new())?;
        assert!(groups.iter().all(Vec::is_empty));
        let text = "I want the bag  back.";
        let hit =
            refine(p, "en", text, Span::new(7, text.len() - 1, "DETAIL"))?.ok_or("missing")?;
        assert_eq!(hit.source(text), "the bag");
        Ok(())
    }

    #[test]
    fn demographic_predictions_preserve_sentence_boundaries() -> Checked<()> {
        let p = policy()?;
        let text = "I am Basque. I want an apology, not a payment.";
        let seed = Span::new(5, 11, "ETHNICITY");
        let extra = Span::new(5, 12, "ETHNICITY");
        let result = combine(p, "en", text, &[seed], &[extra])?;
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].source(text), "Basque");
        for (value, kind, wanted) in [
            ("¿Madrid?", "PLACE", "Madrid"),
            ("¡Vasco!", "ETHNICITY", "Vasco"),
            ("\"Basque\"", "ETHNICITY", "Basque"),
            ("fifteen days.", "DURATION", "fifteen days"),
            ("«sample».", "ID", "sample"),
            ("«sample».", "ADDRESS", "sample"),
            ("«sample».", "ACCOUNT", "sample"),
            ("«sample».", "CONTACT", "sample"),
        ] {
            let result =
                refine(p, "en", value, Span::new(0, value.len(), kind))?.ok_or("missing")?;
            assert_eq!(result.source(value), wanted);
        }
        Ok(())
    }

    #[test]
    fn swedish_reflexive_guard_keeps_every_other_meaning_cue() -> Checked<()> {
        let p = policy()?;
        for (lang, text, allowed) in [
            ("sv", "sin Cetrino resväska", true),
            ("es", "sin Cetrino resväska", false),
            ("sv", "sin jacka men vägrade", false),
            ("sv", "sin jacka sin väska", false),
        ] {
            let result = combine(p, lang, text, &[], &[Span::new(0, text.len(), "DETAIL")]);
            if allowed {
                assert_eq!(result?.len(), 1);
            } else {
                assert!(matches!(result, Err("meaning")));
            }
        }
        Ok(())
    }

    #[test]
    fn proposals_cannot_erase_negation_or_fuse_actors() -> Checked<()> {
        let p = policy()?;
        let text = "I did not agree";
        assert!(matches!(
            combine(p, "en", text, &[], &[Span::new(2, text.len(), "DETAIL")]),
            Err("meaning")
        ));
        let people = [Span::new(0, 4, "PERSON"), Span::new(9, 13, "PERSON")];
        assert!(matches!(
            combine(
                p,
                "en",
                "Mira and Nell",
                &people,
                &[Span::new(0, 13, "PERSON")]
            ),
            Err("conflict")
        ));
        Ok(())
    }

    #[test]
    fn proposals_cannot_fuse_distinct_facts_or_erase_punctuation() -> Checked<()> {
        let p = policy()?;
        for (a, left, link, b, right) in [
            ("London", "PLACE", " for ", "Stockholm", "PLACE"),
            ("Lumen", "ORG", " and ", "Venlo", "ORG"),
            ("Basque", "ETHNICITY", " or ", "Sami", "ETHNICITY"),
            ("winter fair", "EVENT", " or ", "ice show", "EVENT"),
            ("piano tuner", "JOB", " and ", "locksmith", "JOB"),
            (
                "the piano tuner",
                "JOB",
                " moved ",
                "my blue suitcase with a brass clasp",
                "DETAIL",
            ),
        ] {
            let text = format!("{a}{link}{b}");
            let seeds = [
                Span::new(0, a.len(), left),
                Span::new(a.len() + link.len(), text.len(), right),
            ];
            assert!(matches!(
                combine(p, "en", &text, &seeds, &[Span::new(0, text.len(), right)]),
                Err("conflict")
            ));
        }
        let text = "the table, with a broken leg";
        let core = Span::new(0, "the table".len(), "DETAIL");
        assert!(combine(p, "en", text, &[], &[Span::new(0, text.len(), "DETAIL")])? == [core]);
        let text = "the table, in Madrid";
        let place = Span::new("the table, in ".len(), text.len(), "PLACE");
        let pred = Span::new(0, "the table, in".len(), "DETAIL");
        assert!(combine(p, "en", text, &[place], &[pred])? == [core, place]);
        for before in ["", "All agreed. "] {
            let s = Span::new(before.len(), before.len() + 6, "ETHNICITY");
            assert!(grammatical_use(
                p,
                &format!("{before}Polish the table."),
                s,
                "en"
            )?);
        }
        Ok(())
    }

    #[test]
    fn date_guards_preserve_modal_may() -> Checked<()> {
        let p = policy()?;
        for raw in ["15 May 2024", "May 15th", "May 15th, 2024"] {
            assert!(!protected(p, raw, "DATE")?);
        }
        for raw in ["may", "15 may", "I may refuse"] {
            assert!(protected(p, raw, "DATE")?);
        }
        Ok(())
    }

    #[test]
    fn direct_id_beats_nested_prediction() -> Checked<()> {
        let p = policy()?;
        let text = "Mira@example.invalid";
        let seeds = [Span::new(0, text.len(), "CONTACT")];
        let merged = combine(p, "en", text, &seeds, &[Span::new(0, 4, "PERSON")])?;
        assert!(merged == seeds);
        Ok(())
    }
}
