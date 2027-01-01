//! Resolve people only from explicit names. Multi-party surnames, competing
//! roles and unsupported possessives withhold the entire conversation.
use crate::{
    Checked, View,
    policy::{Policy, rx},
    schema::{Span, checked, clean, is_word, key},
};
use std::collections::{HashMap, HashSet};

pub(crate) type People = HashMap<String, HashSet<String>>;

#[derive(Default)]
struct Node {
    next: HashMap<char, usize>,
    end: bool,
}

/// Request-local literal trie. It accommodates alternate apostrophes and
/// spaces without compiling any source text as a regular expression.
pub(crate) struct Names(Vec<Node>);

pub(crate) struct Mention {
    pub start: usize,
    pub end: usize,
    pub name_end: usize,
}

impl Names {
    pub fn build<'a>(names: impl Iterator<Item = &'a String>) -> Self {
        let mut nodes = vec![Node::default()];
        for name in names {
            let mut pos = 0;
            for c in name.chars() {
                if let Some(&child) = nodes[pos].next.get(&c) {
                    pos = child;
                } else {
                    let child = nodes.len();
                    nodes.push(Node::default());
                    nodes[pos].next.insert(c, child);
                    pos = child;
                }
            }
            nodes[pos].end = true;
        }
        Self(nodes)
    }

    pub fn mentions(&self, text: &str, swedish: bool) -> Vec<Mention> {
        let mut found = Vec::new();
        if self.0.len() == 1 {
            return found;
        }
        let mut min_start = 0;
        for (start, _) in text.char_indices() {
            if start < min_start || text[..start].ends_with(is_word) {
                continue;
            }
            let mut index = 0;
            let mut previous_space = false;
            let mut best = None;
            for (offset, ch) in text[start..].char_indices() {
                if previous_space && ch == ' ' {
                    continue;
                }
                previous_space = ch == ' ';
                let c = if ch == '’' {
                    '\''
                } else {
                    ch.to_lowercase().next().unwrap_or(ch)
                };
                let Some(&child) = self.0[index].next.get(&c) else {
                    break;
                };
                index = child;
                if !self.0[index].end {
                    continue;
                }
                let name_end = start + offset + ch.len_utf8();
                let suffix = swedish && text[name_end..].starts_with(['s', 'S']);
                let end = name_end + usize::from(suffix);
                if !text[end..].starts_with(is_word) {
                    best = Some(Mention {
                        start,
                        name_end,
                        end,
                    });
                }
            }
            if let Some(mention) = best {
                min_start = mention.end;
                found.push(mention);
            }
        }
        found
    }
}

pub(crate) fn direct(kind: &str) -> bool {
    matches!(kind, "CONTACT" | "ACCOUNT" | "ID" | "ADDRESS")
}

pub(crate) fn aliases(p: &Policy, view: &View, groups: &mut [Vec<Span>]) -> Checked<People> {
    let mut people = People::new();
    let mut values = HashSet::new();
    let mut possessives = HashSet::new();
    let sv = view.language == "sv";
    let alias_allowed = |name: &str| -> Checked<bool> {
        Ok(name == "hans"
            || !p.prefixes.contains(name)
            || (view.language == "en"
                && (p.regex["EN_NAME"].full(name)?
                    || (p.regex["EN_DUAL"].full(name)? && !p.regex["PROTECTED"].full(name)?))))
    };
    for (turn, spans) in view.turns.iter().zip(groups.iter()) {
        for s in spans.iter().filter(|s| s.kind == "PERSON") {
            let mut name = key(s.source(&turn.text));
            if name.ends_with("'s") {
                name.truncate(name.len() - 2);
            }
            if name.is_empty() || name.ends_with("'s") {
                return Err("ambiguous");
            }
            if sv
                && name.ends_with('s')
                && p.regex["SWEDISH_POSSESSION"].begins(&turn.text[s.end..])?
            {
                possessives.insert(name.clone());
            }
            values.insert(name);
        }
    }
    // Build compound surname aliases before visiting partial mentions.
    let mut mentions = values.clone();
    if sv {
        for t in &view.turns {
            for m in p.regex["PROPER"].all(&t.text)? {
                mentions.insert(clean(m.as_str()));
            }
        }
    }
    let mut families = HashSet::new();
    for name in &values {
        let actor = name
            .strip_suffix('s')
            .filter(|stem| possessives.contains(name) && values.contains(*stem))
            .unwrap_or(name);
        if let Some(found) = p.regex["FAMILY_NAME"].exact(actor)? {
            let family = crate::policy::field(&found, "family")?.as_str();
            let family = family
                .strip_suffix('s')
                .filter(|stem| {
                    possessives.contains(actor)
                        && (values.contains(*stem)
                            || stem
                                .rsplit(' ')
                                .next()
                                .is_some_and(|last| mentions.contains(last)))
                })
                .unwrap_or(family);
            families.insert(family.to_owned());
            people
                .entry(family.into())
                .or_default()
                .insert(actor.to_owned());
        }
    }
    let mut stems = HashSet::new();
    let mut genitives = Vec::new();
    for name in &values {
        if possessives.contains(name)
            && let Some(stem) = name.strip_suffix('s')
            && families.contains(stem)
        {
            let owners = people.get(stem).ok_or("ambiguous")?.clone();
            people.entry(name.clone()).or_default().extend(owners);
            continue;
        }
        if families.contains(name) {
            continue;
        }
        let parts: Vec<_> = name.split_whitespace().collect();
        let mut actor = name.as_str();
        if sv && name.ends_with('s') && (parts.len() > 1 || possessives.contains(name)) {
            let stem = parts
                .last()
                .and_then(|w| w.strip_suffix('s'))
                .ok_or("ambiguous")?;
            if stem.chars().count() >= 3 && !p.prefixes.contains(stem) && mentions.contains(stem) {
                if !possessives.contains(name) {
                    return Err("ambiguous");
                }
                stems.insert(stem);
                if parts.len() == 1 {
                    genitives.push((name, stem));
                    continue;
                }
                let full = &name[..name.len() - 1];
                if values.contains(full) {
                    actor = full;
                    people.entry(name.clone()).or_default().insert(actor.into());
                }
                people.entry(stem.into()).or_default().insert(actor.into());
            }
        }
        if parts.len() > 1 {
            let last = parts.len() - 1;
            for (index, part) in parts.into_iter().enumerate() {
                if (index > 0 && index < last && matches!(part, "el" | "las" | "los" | "den"))
                    || matches!(
                        part,
                        "de" | "del" | "la" | "van" | "von" | "der" | "da" | "dos" | "di"
                    )
                {
                    continue;
                }
                // A dotted initial is not a standalone name in an abbreviation.
                let stem = part.trim_end_matches('.');
                if stem.chars().count() > 1
                    && alias_allowed(stem)?
                    && !p.regex["PROTECTED"].full(stem)?
                {
                    people.entry(part.into()).or_default().insert(actor.into());
                }
            }
        }
    }
    for (name, stem) in genitives {
        let actors = people
            .entry(stem.into())
            .or_insert_with(|| HashSet::from([stem.to_string()]))
            .clone();
        people.entry(name.clone()).or_default().extend(actors);
    }
    // A multi-word span whose first token is lowercase and already maps to
    // multiple participants must never bypass ambiguity checks by inventing a
    // new full name (including mixed-case or ALL-CAPS continuations).
    let is_lower = |raw: &str| {
        let mut cased = false;
        for ch in raw.chars() {
            if ch.is_uppercase() {
                return false;
            }
            if ch.is_lowercase() {
                cased = true;
            }
        }
        cased
    };
    let first_word_lower = |raw: &str| raw.split_whitespace().next().is_some_and(is_lower);
    let mut cased_values = HashSet::new();
    for (turn, spans) in view.turns.iter().zip(groups.iter()) {
        for s in spans.iter().filter(|s| s.kind == "PERSON") {
            let raw = s.source(&turn.text);
            if !first_word_lower(raw) {
                let mut name = key(raw);
                if name.ends_with("'s") {
                    name.truncate(name.len() - 2);
                }
                cased_values.insert(name);
            }
        }
    }
    for (turn, spans) in view.turns.iter().zip(groups.iter()) {
        for s in spans.iter().filter(|s| s.kind == "PERSON") {
            let raw = s.source(&turn.text);
            if !first_word_lower(raw) {
                continue;
            }
            let mut name = key(raw);
            if name.ends_with("'s") {
                name.truncate(name.len() - 2);
            }
            let parts: Vec<_> = name.split_whitespace().collect();
            if parts.len() > 1
                && !cased_values.contains(&name)
                && people
                    .get(parts[0])
                    .is_some_and(|owners| owners.iter().filter(|v| *v != &name).count() > 1)
            {
                return Err("ambiguous");
            }
        }
    }
    let mut allowed = Vec::new();
    for name in values.iter().chain(people.keys()) {
        if alias_allowed(name)? {
            allowed.push(name);
        }
    }
    let is_upper = |raw: &str| {
        let mut cased = false;
        for ch in raw.chars() {
            if ch.is_lowercase() {
                return false;
            }
            if ch.is_uppercase() {
                cased = true;
            }
        }
        cased
    };
    let mut upper_tokens: HashSet<String> = HashSet::new();
    for (turn, spans) in view.turns.iter().zip(groups.iter()) {
        for s in spans.iter().filter(|s| s.kind == "PERSON") {
            for token in s.source(&turn.text).split_whitespace() {
                if is_upper(token) {
                    upper_tokens.insert(token.to_string());
                }
            }
        }
    }
    let known = Names::build(allowed.into_iter());
    for (turn, spans) in view.turns.iter().zip(groups) {
        let text = &turn.text;
        for m in known.mentions(text, sv) {
            let raw = &text[m.start..m.name_end];
            if raw == "PIN"
                && !upper_tokens.contains(raw)
                && !(p
                    .local("LOWER_COORD_LEAD", &view.language)?
                    .has(&text[..m.start])?
                    || p.regex["QUOTED_ACTOR"].has(&clean(&text[..m.start]))?
                    || p.regex["PERSON_VERB"].begins(&text[m.end..])?)
            {
                continue;
            }
            let name = key(raw);
            if view.language == "es"
                && name == "tan"
                && p.regex["LOWER_ES_TAN_TAIL"].begins(&text[m.end..])?
                && !p.local("LOWER_COORD_LEAD", "es")?.has(&text[..m.start])?
            {
                continue;
            }
            if view.language == "en"
                && p.regex["EN_DUAL"].full(&name)?
                && crate::rules::calendar_use(p, text, m.start, m.name_end)?
            {
                if rx!(r"\b(?:sent|forwarded|transferred|handed|paid|passed|delivered)\b[^.!?]{0,48}\bfrom +(?:[a-z]+ +to +)?$").has(&clean(&text[..m.start]))?{
                    return Err("ambiguous");
                }
                continue;
            }
            if view.language == "en" && raw.chars().all(char::is_lowercase) {
                let prior = clean(&text[..m.start]);
                if (name == "al" && rx!(r"\bet +$").has(&prior)?)
                    || (name == "min" && rx!(r"\b(?:a|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty|per|few|\d+) +$").has(&prior)?)
                    || crate::rules::ordinary_noun(&prior,&name)?
                {
                    continue;
                }
            }
            if sv && name == "bo" && raw.chars().all(char::is_lowercase) {
                continue;
            }
            if sv && name == "hans" {
                let before = text[..m.start].trim_end();
                if raw.chars().all(char::is_lowercase) {
                    continue;
                }
                let after = &text[m.end..];
                if !crate::rules::hans_actor(p, after)? {
                    let owner = p.regex["SWEDISH_POSSESSION"].begins(after)?;
                    if p.regex["CLAUSE_START"].has(before)? {
                        if !owner && !p.regex["HANS_OWNERS"].begins(after)? {
                            return Err("ambiguous");
                        }
                        continue;
                    }
                    if owner {
                        return Err("ambiguous");
                    }
                }
            }
            let candidate = Span::new(m.start, m.end, "PERSON");
            if m.name_end != m.end {
                if !p.regex["SWEDISH_POSSESSION"].begins(&text[m.end..])? {
                    return Err("ambiguous");
                }
                let actors = people
                    .get(&name)
                    .cloned()
                    .unwrap_or_else(|| HashSet::from([name.clone()]));
                people
                    .entry(key(candidate.source(text)))
                    .or_default()
                    .extend(actors);
            }
            let mut matches = spans.iter_mut().filter(|s| candidate.overlaps(s));
            let Some(hit) = matches.next() else {
                spans.push(candidate);
                continue;
            };
            if matches.next().is_some() {
                return Err("ambiguous");
            }
            if hit.kind == "PERSON" && candidate.start <= hit.start && hit.end <= candidate.end {
                *hit = candidate;
            } else if !(hit.start <= candidate.start && candidate.end <= hit.end) {
                return Err("ambiguous");
            } else if !direct(hit.kind)
                && hit.kind != "PERSON"
                && candidate.start == hit.start
                && candidate.end == hit.end
            {
                if sv
                    && matches!(hit.kind, "ORG" | "PLACE")
                    && stems.contains(name.as_str())
                    && ((!p.city.contains_key(&name) && !p.district.contains_key(&name))
                        || (hit.kind == "ORG" && p.context_places.contains(&name)))
                    && people.get(&name).is_some_and(|v| v.len() == 1)
                {
                    *hit = candidate;
                } else {
                    return Err("ambiguous");
                }
            }
        }
        spans.sort();
        checked(text, spans)?;
    }
    Ok(people)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn longest_whole_name_preserves_utf8_and_repeated_spaces() {
        let names = Names::build(["léa".into(), "léa d'oro".into(), "lin".into()].iter());
        let text = "Léa  D’Oro met Lins kompis. Lina wrote Léa.";
        let hits = names.mentions(text, true);
        assert_eq!(hits.len(), 3);
        assert_eq!(&text[hits[0].start..hits[0].end], "Léa  D’Oro");
        assert_eq!(&text[hits[1].start..hits[1].name_end], "Lin");
        assert_eq!(&text[hits[1].start..hits[1].end], "Lins");
    }
}
