//! Offset-bound, per-view object identity. Descriptions, speakers and feature
//! words never survive this call. Unqualified pronouns stay in the source.
use crate::{
    Checked, View,
    descriptions::{detail_kind, named_item, vehicle},
    policy::{Policy, field, rx, whole},
    schema::{Span, checked, clean, key},
};
use std::collections::{BTreeMap, HashMap, HashSet};

pub(crate) type Links = HashMap<(usize, Span), String>;

fn modifier(p: &Policy, text: &str, s: Span, lang: &str) -> Checked<bool> {
    Ok(lang != "en"
        && p.local("ELLIPSIS", lang)?.full(s.source(text))?
        && p.local("MODIFIER", lang)?.begins(&text[s.end..])?)
}

fn article(p: &Policy, value: &str, lang: &str) -> Checked<&'static str> {
    if lang == "en" {
        return Ok("the");
    }
    let first = value.split_whitespace().next().unwrap_or_default();
    match (lang, first) {
        ("sv", "mitt" | "ditt" | "vårt" | "sitt" | "ert" | "ett" | "det") => return Ok("det"),
        ("sv", "min" | "din" | "vår" | "sin" | "er" | "en" | "den") => return Ok("den"),
        ("es", "el" | "un" | "ese" | "nuestro" | "vuestro") => return Ok("el"),
        ("es", "la" | "una" | "esa" | "nuestra" | "vuestra") => return Ok("la"),
        _ => {}
    }
    let end = rx!(r"\b(?:med|con|que|de)\b")
        .find(value)?
        .map_or(value.len(), |m| m.start());
    let other = p.local("SECOND_GENDER", lang)?.has(&value[..end])?;
    Ok(match (lang, other) {
        ("sv", true) => "det",
        ("sv", false) => "den",
        (_, true) => "el",
        (_, false) => "la",
    })
}

pub(crate) fn ordinary_reference(p: &Policy, text: &str, s: Span, lang: &str) -> Checked<bool> {
    if !matches!(s.kind, "DETAIL" | "ORG" | "PERSON" | "JOB") {
        return Ok(false);
    }
    for m in p.local("REF", lang)?.all(text)? {
        if m.start() <= s.start && s.end <= m.end() {
            if s.kind != "DETAIL" && !m.as_str().contains(' ') {
                return Ok(false);
            }
            let after_initial = m.as_str().chars().skip(1).collect::<String>();
            if p.regex["CAPITAL"].has(&after_initial)?
                || p.local("QUALIFIER", lang)?.begins(&text[m.end()..])?
            {
                return Ok(false);
            }
            return Ok(true);
        }
    }
    Ok(false)
}

pub(crate) fn joined_by_relation(
    p: &Policy,
    text: &str,
    seeds: &[Span],
    s: Span,
    lang: &str,
) -> Checked<bool> {
    if s.kind != "DETAIL" {
        return Ok(false);
    }
    for pair in seeds.windows(2) {
        let (left, right) = (pair[0], pair[1]);
        if left.kind == "DETAIL"
            && right.kind == "DETAIL"
            && left.start <= s.start
            && s.end <= right.end
            && p.regex["CONNECTOR"].full(&text[left.end..right.start])?
            && p.nouns.contains(detail_kind(p, left.source(text), lang)?)
            && p.nouns.contains(detail_kind(p, right.source(text), lang)?)
        {
            return Ok(true);
        }
    }
    Ok(false)
}

struct Color {
    hue: String,
    shade: String,
}

impl Color {
    fn refers_to(&self, object: &Self) -> bool {
        self.hue == object.hue && (self.shade.is_empty() || self.shade == object.shade)
    }
}

fn color(p: &Policy, value: &str, lang: &str) -> Checked<Option<Color>> {
    let head = rx!(r"\b(?:with|med|con|que|bearing)\b").before(value)?;
    let Some(m) = p.local("COLOR", lang)?.captures(head)? else {
        return Ok(None);
    };
    let mut color = field(&m, "hue")?.as_str().replace("grey", "gray");
    if lang == "sv" {
        color = match color.as_str() {
            "blått" => "blå",
            "grönt" => "grön",
            "rött" => "röd",
            "gult" => "gul",
            "vitt" => "vit",
            "grått" => "grå",
            "brunt" => "brun",
            "lila" | "rosa" => &color,
            _ => color.strip_suffix('a').unwrap_or(&color),
        }
        .to_owned();
    }
    if lang == "es"
        && matches!(
            color.as_str(),
            "roja" | "blanca" | "negra" | "morada" | "amarilla" | "dorada"
        )
    {
        color.pop();
        color.push('o');
    }
    Ok(Some(Color {
        hue: color,
        shade: field(&m, "shade")?
            .as_str()
            .trim_end_matches([' ', '-'])
            .to_owned(),
    }))
}

struct Object<'a> {
    kind: &'a str,
    label: String,
    owner: Option<&'a str>,
    color: Option<Color>,
    first: (usize, usize),
    article: &'static str,
    descriptions: HashSet<String>,
    features: HashSet<String>,
    mark: String,
    labelled: bool,
    quoted: bool,
    custody: bool,
}

fn owner<'a, 't>(
    p: &Policy,
    text: &'t str,
    speaker: &'a str,
    other: &'a str,
) -> Checked<(Option<&'a str>, &'t str)> {
    let Some(m) = p.regex["OWNER"].captures(text)? else {
        return Ok((Some(""), ""));
    };
    let word = clean(m.get(1).ok_or("policy")?.as_str());
    let role = match word.as_str() {
        "my" | "min" | "mitt" | "mi" => Some(speaker),
        "your" | "din" | "ditt" | "tu" => Some(other),
        _ => None,
    };
    Ok((role, whole(&m)?.as_str()))
}

fn feature_words(p: &Policy, phrase: &str, lang: &str) -> Checked<HashSet<String>> {
    let mut words = HashSet::new();
    for m in rx!(r"[^\W\d_]+").all(&clean(phrase))? {
        let mut word = m.as_str().to_owned();
        if p.articles.contains(&word) {
            continue;
        }
        if lang == "sv" {
            word = rx!(r"(?<=\w{3})(?:en|et)$").replace(&word, "")?;
            word = rx!(r"(?<=\w{3}a)[nt]$").replace(&word, "")?;
        }
        words.insert(word);
    }
    Ok(words)
}

fn link_features(
    p: &Policy,
    turn: (usize, &str),
    quoted: bool,
    spans: &mut Vec<Span>,
    objects: &[Object<'_>],
    links: &mut Links,
    lang: &str,
) -> Checked<()> {
    let (i, text) = turn;
    for cue in p.local("FEATURE_CUE", lang)?.all(text)? {
        let end = p.regex["CLAUSE"]
            .from(text, cue.end())?
            .map_or(text.len(), |m| m.start());
        let tail = text[cue.end()..end].trim_end();
        if tail.is_empty() {
            continue;
        }
        let candidate = Span::new(cue.start(), cue.end() + tail.len(), "DETAIL");
        let terms = feature_words(p, tail, lang)?;
        let clues: HashSet<_> = terms
            .iter()
            .filter(|term| !p.hardware.contains(*term) && term.chars().count() >= 3)
            .cloned()
            .collect();
        let possible: Vec<_> = objects
            .iter()
            .filter(|item| item.first < (i, cue.start()) && !item.features.is_disjoint(&clues))
            .collect();
        if possible.is_empty() {
            continue;
        }
        if rx!(r"(?i)^(?:and|or|och|eller|y|o)\b").has(&text[end..])? {
            return Err("recognition");
        }
        let head = clean(cue.as_str());
        let matches: Vec<_> = possible
            .into_iter()
            .filter(|item| {
                terms.is_subset(&item.features)
                    && (lang == "en" || head.split_whitespace().next() == Some(item.article))
            })
            .collect();
        if matches.len() != 1 || matches[0].quoted || quoted {
            return Err("ambiguous");
        }
        if !rx!(r"[^\W\d_]+(?:[ -][^\W\d_]+){0,7}").full(tail)? {
            return Err("recognition");
        }
        for &hit in spans.iter().filter(|s| s.overlaps(&candidate)) {
            if hit.kind != "DETAIL" || hit.start < candidate.start || hit.end > candidate.end {
                return Err("conflict");
            }
            links.remove(&(i, hit));
        }
        spans.retain(|s| !s.overlaps(&candidate));
        spans.push(candidate);
        links.insert((i, candidate), matches[0].label.clone());
    }
    Ok(())
}

pub(crate) fn brands(p: &Policy, view: &View, groups: &[Vec<Span>]) -> Checked<HashSet<String>> {
    let lang = &view.language;
    let mut marks = HashSet::new();
    for (t, spans) in view.turns.iter().zip(groups) {
        for &s in spans {
            if s.kind == "DETAIL"
                && let Some(raw) = named_item(p, &t.text, s, lang)?
            {
                let mark = clean(raw.value);
                if !p.local("COLOR", lang)?.full(&mark)? {
                    marks.insert(mark);
                }
            }
        }
    }
    Ok(marks)
}

// Use literal string lookup over whole word boundaries. Never compile a
// product name or a user-supplied pattern into the regex engine.
fn brand_occurrences(text: &str, marks: &HashSet<String>) -> Checked<Vec<(Span, usize, String)>> {
    let mut result = Vec::new();
    if marks.is_empty() {
        return Ok(result);
    }
    let prefix = rx!(r"(?i)\b(?:my|your|the|min|din|den|mitt|ditt|det|mi|tu|el|la) +$");
    let mut prior_end = 0;
    let matches = crate::aliases::Names::build(marks.iter()).mentions(text, false);
    let mut matches = matches.into_iter().peekable();
    while let Some(mut m) = matches.next() {
        let start = prefix
            .find(&text[..m.start])?
            .filter(|x| x.start() >= prior_end)
            .map_or(m.start, |x| x.start());
        // A proper name can also be a determiner. The reference tries
        // "Min Min" as one prefixed mention before trying a bare mark.
        if start == m.start
            && let Some(next) = matches.peek()
            && prefix.full(&text[m.start..next.start])?
        {
            m = matches.next().ok_or("policy")?;
        }
        result.push((
            Span::new(start, m.end, "DETAIL"),
            m.start,
            clean(&text[m.start..m.end]),
        ));
        prior_end = m.end;
    }
    Ok(result)
}

struct Candidate {
    annotated: bool,
    brand: Option<String>,
}

fn candidates(
    p: &Policy,
    text: &str,
    spans: &mut Vec<Span>,
    lang: &str,
    marks: &HashSet<String>,
    quoted: bool,
) -> Checked<BTreeMap<Span, Candidate>> {
    let mut entries = BTreeMap::new();
    for &s in spans.iter().filter(|s| s.kind == "DETAIL") {
        entries.insert(
            s,
            Candidate {
                annotated: true,
                brand: None,
            },
        );
    }
    for m in p.local("REF", lang)?.all(text)? {
        let s = Span::new(m.start(), m.end(), "DETAIL");
        if !modifier(p, text, s, lang)? && !spans.iter().any(|x| x.overlaps(&s)) {
            entries.insert(
                s,
                Candidate {
                    annotated: false,
                    brand: None,
                },
            );
        }
    }
    'occurrence: for (s, start, mark) in brand_occurrences(text, marks)? {
        for &hit in spans.iter().filter(|x| x.overlaps(&s)) {
            if hit.start <= start
                && hit.end >= s.end
                && hit.kind == "DETAIL"
                && named_item(p, text, hit, lang)?.is_some()
            {
                continue 'occurrence;
            }
        }
        // A mark can also be an article in "The blue one".
        if s.start == start
            && entries
                .iter()
                .any(|(r, c)| !c.annotated && r.start == s.start && r.end > s.end)
        {
            continue;
        }
        if s.start == start || quoted || !p.local("AFTER", lang)?.begins(&text[s.end..])? {
            return Err("ambiguous");
        }
        for &hit in spans.iter().filter(|x| x.overlaps(&s)) {
            if !matches!(hit.kind, "DETAIL" | "ORG" | "PLACE")
                || hit.start < s.start
                || hit.end > s.end
            {
                return Err("ambiguous");
            }
            entries.remove(&hit);
        }
        // A generic noun or color inside this mark is not another object.
        if entries.iter().any(|(x, entry)| {
            x.overlaps(&s) && (x.start < s.start || x.end > s.end || entry.brand.is_some())
        }) {
            return Err("ambiguous");
        }
        entries.retain(|x, _| !x.overlaps(&s));
        spans.retain(|x| !x.overlaps(&s));
        entries.insert(
            s,
            Candidate {
                annotated: false,
                brand: Some(mark),
            },
        );
    }
    Ok(entries)
}

/// Unrelated reported speech must not change a speaker's ownership.
fn quoted_reference(
    p: &Policy,
    text: &str,
    spans: &[Span],
    lang: &str,
    marks: &HashSet<String>,
) -> Checked<bool> {
    let quotes = p.regex["QUOTED"].all(text)?;
    let (pairs, remainder) = quotes.as_chunks::<2>();
    for [a, b] in pairs {
        if !matches!(
            (a.as_str(), b.as_str()),
            ("\"", "\"") | ("“", "”") | ("”", "”") | ("«", "»")
        ) {
            return Ok(true);
        }
        let inside = &text[a.end()..b.start()];
        if spans
            .iter()
            .any(|s| s.kind == "DETAIL" && s.start < b.start() && a.end() < s.end)
            || p.local("REF", lang)?.has(inside)?
            || p.local("FEATURE_CUE", lang)?.has(inside)?
            || !brand_occurrences(inside, marks)?.is_empty()
        {
            return Ok(true);
        }
    }
    Ok(!remainder.is_empty())
}

pub(crate) fn object_links(p: &Policy, view: &View, groups: &mut [Vec<Span>]) -> Checked<Links> {
    let mut links = Links::new();
    if !groups.iter().flatten().any(|s| s.kind == "DETAIL") {
        return Ok(links);
    }
    let lang = &view.language;
    let marks = brands(p, view, groups)?;
    let mut objects: Vec<Object<'_>> = Vec::new();
    let mut counts: HashMap<&str, usize> = HashMap::new();
    let mut plain = HashSet::new();
    for (i, (turn, spans)) in view.turns.iter().zip(groups).enumerate() {
        let text = &turn.text;
        // Keep "your" separate from an unknown third party even when only
        // the current speaker's paragraphs are visible.
        let other = if turn.speaker == "A" { "B" } else { "A" };
        let quoted = quoted_reference(p, text, spans, lang, &marks)?;
        for (s, Candidate { annotated, brand }) in candidates(p, text, spans, lang, &marks, quoted)?
        {
            let raw = s.source(text);
            let value = key(raw);
            let kind = if vehicle(p, text, s, lang)?.is_some() {
                "VEHICLE"
            } else {
                detail_kind(p, raw, lang)?
            };
            let common = p.local("REF", lang)?.full(&value)?;
            let ellipsis = p.local("ELLIPSIS", lang)?.full(&value)?;
            if !p.nouns.contains(kind) && !(ellipsis || brand.is_some()) {
                continue;
            }
            let short = brand.is_some() || common;
            // Exclude brand and model tokens. A lowercase Spanish colour
            // can also occur immediately after a proper name.
            let branded = named_item(p, text, s, lang)?;
            let labelled = branded.is_some() && p.local("MARKED", lang)?.begins(raw)?;
            let tint = if brand.is_some() {
                None
            } else if let Some(mark) = branded {
                let mut head = clean(raw.get(..mark.start).ok_or("policy")?);
                let after = raw.get(mark.start + mark.value.len()..).ok_or("policy")?;
                if lang == "es"
                    && after.starts_with(' ')
                    && p.local("COLOR", lang)?
                        .begins(after.trim_start_matches(' '))?
                {
                    head.push_str(after);
                }
                color(p, &head, lang)?
            } else {
                color(p, &value, lang)?
            };
            if annotated
                && (p.local("MARKED", lang)?.full(raw)? || p.local("BRANDED", lang)?.full(raw)?)
                && let Some(tail) = p.local("BRAND_TAIL", lang)?.prefix_groups(&text[s.end..])?
            {
                let token = field(&tail, "token")?;
                if !spans
                    .iter()
                    .any(|t| t.start == s.end + token.start() && t.end >= s.end + token.end())
                {
                    return Err("recognition");
                }
            }
            if lang == "sv"
                && short
                && brand.is_none()
                && p.regex["SV_PRE_MODIFIER"].has(&text[..s.start])?
                && objects.iter().any(|o| {
                    p.general
                        .get(kind)
                        .map_or(o.kind == kind, |set| set.contains(o.kind))
                })
            {
                return Err("ambiguous");
            }
            if ellipsis
                && (p.regex["CAPITAL"].has(&raw.chars().skip(1).collect::<String>())?
                    || (lang != "en"
                        && rx!(r"(?i)^ *(?:, +|(?:och|eller|y|o) +)\w").has(&text[s.end..])?))
            {
                return Err("ambiguous");
            }
            if short
                && (!annotated || ellipsis)
                && (quoted || !p.local("AFTER", lang)?.begins(&text[s.end..])?)
            {
                if tint.is_some() {
                    return Err("ambiguous");
                }
                continue;
            }
            let (mut role, prefix) = owner(p, raw, &turn.speaker, other)?;
            if role == Some("")
                && let Some(before) = p.regex["PRECEDING_OWNER"].find(&text[..s.start])?
                && !p.regex["HAS_ARTICLE"].begins(raw)?
                && !(lang == "sv"
                    && clean(before.as_str().trim()) == "er"
                    && p.regex["SV_DEFINITE"].begins(raw)?)
            {
                role = owner(p, before.as_str(), &turn.speaker, other)?.0;
            }
            if quoted {
                role = None;
            }
            let description = rx!(r"^(?:the|a|an|den|det|el|la|un|una) +")
                .replace(&p.regex["OWNER"].replace(&value, "")?, "")?;
            let compatible = |k: &str| {
                if ellipsis || brand.is_some() {
                    p.nouns.contains(k)
                } else {
                    p.general.get(kind).map_or(k == kind, |set| set.contains(k))
                }
            };
            let possible: Vec<_> = objects
                .iter()
                .enumerate()
                .filter_map(|(j, o)| {
                    (compatible(o.kind)
                        && brand.as_ref().is_none_or(|b| b == &o.mark)
                        && (!ellipsis || value.split_whitespace().next() == Some(o.article))
                        && role.is_some()
                        && !o.quoted
                        && (o.owner.is_some() || (short && role == Some("")))
                        && (role == Some("")
                            || o.owner == role
                            || (short
                                && role == Some(turn.speaker.as_str())
                                && o.owner == Some("")
                                && o.custody
                                && o.first.0 == i
                                && objects.len() == 1))
                        && tint
                            .as_ref()
                            .is_none_or(|c| o.color.as_ref().is_some_and(|o| c.refers_to(o))))
                    .then_some(j)
                })
                .collect();
            let indefinite = value
                .split_whitespace()
                .next()
                .is_some_and(|w| p.indefinite.contains(w))
                || value.starts_with("the other ")
                || value.starts_with("den andra ")
                || value.starts_with("det andra ")
                || (branded.is_some() && p.regex["NEW_ITEM"].has(&text[..s.start])?);
            if indefinite && !annotated {
                if tint.is_some() {
                    return Err("ambiguous");
                }
                plain.insert(kind);
                continue;
            }
            let mut identical: Vec<_> = possible
                .iter()
                .copied()
                .filter(|&j| {
                    !quoted && !indefinite && objects[j].descriptions.contains(&description)
                })
                .collect();
            if short
                && branded.is_none()
                && !indefinite
                && possible.is_empty()
                && let Some(c) = &tint
                && !c.shade.is_empty()
                && objects.iter().any(|o| {
                    compatible(o.kind)
                        && o.color
                            .as_ref()
                            .is_some_and(|other| other.hue == c.hue && other.shade != c.shade)
                        && (role.unwrap_or_default().is_empty()
                            || o.owner.unwrap_or_default().is_empty()
                            || role == o.owner)
                })
            {
                return Err("ambiguous");
            }
            // A physical inscription can anchor a product phrase. A shared
            // model name alone is not enough to merge distinct items.
            if let Some(mark) = branded
                && !quoted
                && !indefinite
                && identical.is_empty()
            {
                let word = clean(mark.value);
                let matches: Vec<_> = possible
                    .iter()
                    .copied()
                    .filter(|&j| objects[j].mark == word)
                    .collect();
                let after = raw.get(mark.start + mark.value.len()..).ok_or("policy")?;
                if matches.iter().any(|&j| objects[j].labelled)
                    && (labelled || !p.regex["CAPITAL"].has(after)?)
                {
                    if matches.len() != 1 {
                        return Err("ambiguous");
                    }
                    identical = matches;
                }
            }
            if brand.is_some() && possible.len() != 1 {
                return Err("ambiguous");
            }
            let index = if identical.len() == 1 {
                identical[0]
            } else if short
                && !quoted
                && !indefinite
                && (brand.is_some() || !plain.iter().any(|&k| compatible(k)))
                && possible.len() == 1
            {
                possible[0]
            } else if !annotated {
                // A third person's plain bag of a different hue is a new referent.
                if short
                    && !prefix.is_empty()
                    && role.is_none()
                    && !quoted
                    && let Some(c) = &tint
                    && objects
                        .iter()
                        .filter(|o| compatible(o.kind))
                        .all(|o| o.color.as_ref().is_some_and(|other| other.hue != c.hue))
                {
                    plain.insert(kind);
                    continue;
                }
                if tint.is_some() && (ellipsis || objects.iter().any(|o| compatible(o.kind))) {
                    return Err("ambiguous");
                }
                if !ellipsis && possible.is_empty() {
                    plain.insert(kind);
                }
                continue;
            } else if short && (possible.len() > 1 || ellipsis) {
                return Err("ambiguous");
            } else {
                let count = counts.entry(kind).or_default();
                *count += 1;
                objects.push(Object {
                    kind,
                    label: format!("[{kind}_{count}]"),
                    owner: role,
                    color: tint,
                    first: (i, s.start),
                    article: article(p, &value, lang)?,
                    descriptions: HashSet::new(),
                    features: HashSet::new(),
                    mark: branded.map(|m| clean(m.value)).unwrap_or_default(),
                    labelled,
                    quoted,
                    custody: p.local("CUSTODY", lang)?.has(&text[..s.start])?,
                });
                objects.len() - 1
            };
            let item = &mut objects[index];
            if !short {
                item.descriptions.insert(description);
                if let Some(m) = rx!(r"\b(?:with|bearing|med|con|que lleva) +").find(&value)? {
                    item.features
                        .extend(feature_words(p, &value[m.end()..], lang)?);
                }
            }
            if !annotated {
                spans.push(s);
            }
            links.insert((i, s), format!("{prefix}{}", item.label));
        }
        link_features(p, (i, text), quoted, spans, &objects, &mut links, lang)?;
        spans.sort();
        checked(text, spans)?;
    }
    Ok(links)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{policy::policy, rules::deterministic, schema::parse};

    #[test]
    fn link_ownership_and_distinguishing_feature() -> Checked<()> {
        let p = policy()?;
        let view = parse(include_bytes!("../../examples/reference.json"))?;
        let mut groups = view
            .turns
            .iter()
            .map(|t| deterministic(p, &t.text, "en"))
            .collect::<Checked<Vec<_>>>()?;
        let links = object_links(p, &view, &mut groups)?;
        assert_eq!(links.len(), 3);
        for (i, expected) in ["my [SUITCASE_1]", "Your [SUITCASE_1]", "[SUITCASE_1]"]
            .iter()
            .enumerate()
        {
            assert!(
                links
                    .iter()
                    .any(|((idx, _), label)| *idx == i && label == expected)
            );
        }
        Ok(())
    }

    #[test]
    fn private_second_person_has_a_distinct_role() -> Checked<()> {
        use crate::Turn;
        let p = policy()?;
        for (lang, first, next, label) in [
            (
                "en",
                "I found your blue suitcase with a brass clasp.",
                "Please collect your bag.",
                "your [SUITCASE_1]",
            ),
            (
                "sv",
                "Din Kalvo telefon är här.",
                "Din telefon återlämnades.",
                "Din [PHONE_1]",
            ),
            (
                "sv",
                "Din Kalvo dator är här.",
                "Din dator lämnades.",
                "Din [COMPUTER_1]",
            ),
            (
                "es",
                "Tu maleta Kalvo está aquí.",
                "Tu maleta volvió.",
                "Tu [SUITCASE_1]",
            ),
        ] {
            let view = View {
                language: lang.into(),
                view: "private".into(),
                turns: [first, next]
                    .into_iter()
                    .map(|text| Turn {
                        speaker: "B".into(),
                        text: text.into(),
                    })
                    .collect(),
            };
            let mut groups = view
                .turns
                .iter()
                .map(|t| deterministic(p, &t.text, lang))
                .collect::<Checked<Vec<_>>>()?;
            let links = object_links(p, &view, &mut groups)?;
            assert_eq!(links.len(), 2);
            assert!(links.values().all(|v| v == label));
        }
        Ok(())
    }

    #[test]
    fn colour_references_require_a_phrase_boundary() -> Checked<()> {
        use crate::Turn;
        let p = policy()?;
        for (lang, first, next, linked) in [
            (
                "sv",
                "Min gröna resväska med ett silverlöv på locket försvann.",
                "Den gröna står här.",
                true,
            ),
            (
                "sv",
                "Min gröna resväska med ett silverlöv på locket försvann.",
                "Den gröna gick sönder.",
                true,
            ),
            (
                "sv",
                "Min gröna resväska med ett silverlöv på locket försvann.",
                "Jag gillar den gröna färgen.",
                false,
            ),
            (
                "es",
                "Dejé mi maleta roja con un búho en el asa.",
                "La roja está aquí.",
                true,
            ),
            (
                "es",
                "Dejé mi maleta roja con un búho en el asa.",
                "Me quedo con la del búho.",
                true,
            ),
            (
                "es",
                "Dejé mi maleta roja con un búho en el asa.",
                "La roja lámpara sigue allí.",
                false,
            ),
            (
                "sv",
                "Min gröna resväska med ett silverlöv på locket försvann.",
                "Jag gillar den gröna och blåa lampan.",
                false,
            ),
            (
                "sv",
                "Min gröna resväska med ett silverlöv på locket försvann.",
                "Han har en annan väska här.",
                false,
            ),
            (
                "sv",
                "Min gröna resväska med ett silverlöv på locket försvann.",
                "Den andra resväskan står här.",
                false,
            ),
            (
                "sv",
                "Min gröna resväska med ett silverlöv på locket försvann.",
                "Jag gillar den gröna lampan.",
                false,
            ),
            (
                "sv",
                "Min gröna resväska med ett silverlöv på locket försvann.",
                "Jag gillar det gröna huset.",
                false,
            ),
            (
                "sv",
                "Min gröna resväska med ett silverlöv på locket försvann.",
                "Hon tog sin röda väska.",
                false,
            ),
            (
                "sv",
                "Din gröna resväska med ett hjärta på locket försvann.",
                "Jag såg den med hjärtat.",
                true,
            ),
            (
                "es",
                "Dejé mi maleta roja con un búho en el asa.",
                "La roja y blanca lámpara sigue allí.",
                false,
            ),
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
            let mut groups = crate::merge::detect(p, &view, |_| Ok(Vec::new()))?;
            let links = object_links(p, &view, &mut groups)?;
            assert_eq!(
                links
                    .iter()
                    .any(|((i, _), label)| *i == 1 && label == "[SUITCASE_1]"),
                linked,
                "first={first:?} next={next:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn color_conflicts_and_partial_clues_are_not_silently_linked() -> Checked<()> {
        let p = policy()?;
        for (lang, first, follow) in [
            (
                "en",
                "I sent my green suitcase with an owl in the clasp.",
                &[
                    "You wrote \"the green one\".",
                    "I want the green one with the owl.",
                    "Keep the GREEN one.",
                    "I saw the one with the owl and the golden dragon.",
                ],
            ),
            (
                "sv",
                "Min gröna resväska med ett silverlöv på locket försvann.",
                &[
                    "Hon skrev \"den gröna\".",
                    "Den gröna med silverlövet står här.",
                    "Det gröna står här.",
                    "Den gröna med guldspännet gick sönder.",
                ],
            ),
            (
                "es",
                "Dejé mi maleta verde con un búho en el asa.",
                &[
                    "Escribió \"la verde\".",
                    "La verde del búho está aquí.",
                    "El verde está aquí.",
                    "Hablé con el del búho.",
                ],
            ),
        ] {
            for other in follow {
                let view = View {
                    language: lang.into(),
                    view: "shared".into(),
                    turns: vec![
                        crate::Turn {
                            speaker: "A".into(),
                            text: first.into(),
                        },
                        crate::Turn {
                            speaker: "B".into(),
                            text: (*other).into(),
                        },
                    ],
                };
                let mut groups = crate::merge::detect(p, &view, |_| Ok(Vec::new()))?;
                assert!(
                    matches!(
                        object_links(p, &view, &mut groups),
                        Err("recognition" | "ambiguous")
                    ),
                    "first={first:?} next={other:?}"
                );
            }
        }
        let text = "Jag gillar den gröna färgen.";
        assert!(ordinary_reference(
            p,
            text,
            Span::new(11, 11 + "den gröna".len(), "DETAIL"),
            "sv"
        )?);
        Ok(())
    }

    #[test]
    fn articles_follow_the_head_and_explicit_determiners() -> Checked<()> {
        let p = policy()?;
        for (lang, phrase, expected) in [
            ("es", "mi reloj verde con una garza", "el"),
            ("es", "el broche de plata", "el"),
            ("es", "la lámpara de escritorio verde", "la"),
            ("sv", "mitt skrivbord", "det"),
            ("sv", "ekbordet med ljusa ben", "det"),
            ("sv", "min väska med ett hus", "den"),
        ] {
            assert_eq!(article(p, phrase, lang)?, expected);
        }
        Ok(())
    }

    #[test]
    fn literal_marks_have_whole_boundaries() -> Checked<()> {
        let marks = ["kalvo".into(), "kalvo-e".into()].into_iter().collect();
        let text = "My Kalvo-E and your Kalvo. Kalvona.";
        let found = brand_occurrences(text, &marks)?;
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].0.source(text), "My Kalvo-E");
        assert_eq!(found[1].0.source(text), "your Kalvo");
        let marks = ["min".into(), "den".into()].into_iter().collect();
        let text = "Min Min försvann. Den Den är kvar.";
        let found = brand_occurrences(text, &marks)?;
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].0.source(text), "Min Min");
        assert_eq!(found[1].0.source(text), "Den Den");
        assert_eq!(found[0].1, 4);
        Ok(())
    }
}
