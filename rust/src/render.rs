//! Deterministic replacements and independent residual checks. Exact values
//! and local equivalence classes drop when a view completes or abstains.
use crate::{
    Checked, DraftTurn, View,
    aliases::{People, aliases},
    amounts::offers,
    descriptions::detail_kind,
    merge::{description, protected},
    policy::{Policy, field, rx},
    references::{Links, object_links},
    rules::{age_number, without_possessive},
    schema::{Span, checked, clean, is_word, key},
};
use std::collections::{BTreeSet, HashMap, HashSet};

fn place_key(p: &Policy, source: &str) -> String {
    let name = key(source);
    p.city_aliases.get(&name).cloned().unwrap_or(name)
}

fn geographic_parent(p: &Policy, source: &str, parent: &str) -> bool {
    let child = place_key(p, source);
    let name = place_key(p, parent);
    if let Some(label) = p.district.get(&child) {
        return name == place_key(p, label);
    }
    p.city
        .get(&child)
        .is_some_and(|region| p.countries[region].iter().any(|s| name == place_key(p, s)))
}

fn named_month(p: &Policy, value: &str) -> Option<usize> {
    p.months
        .iter()
        .position(|group| {
            group
                .split('|')
                .any(|alias| value.split(|c| !is_word(c)).any(|w| w == alias))
        })
        .map(|i| i + 1)
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Date(u32, usize, u32);

fn date(p: &Policy, value: &str) -> Checked<Option<Date>> {
    let Some(m) = rx!(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})").exact(value)? else {
        let Some(month) = named_month(p, value) else {
            return Ok(None);
        };
        let nums = rx!(r"\d+").all(value)?;
        if nums.len() != 2 || nums[1].as_str().len() != 4 {
            return Ok(None);
        }
        let day = nums[0].as_str().parse().map_err(|_| "date")?;
        let year = nums[1].as_str().parse().map_err(|_| "date")?;
        return valid_date(year, month, day).map(Some);
    };
    let number = |n| {
        m.get(n)
            .ok_or("date")?
            .as_str()
            .parse::<u32>()
            .map_err(|_| "date")
    };
    valid_date(number(1)?, number(2)? as usize, number(3)?).map(Some)
}

fn valid_date(year: u32, month: usize, day: u32) -> Checked<Date> {
    let leap = year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400));
    let days = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if leap {
                29
            } else {
                28
            }
        }
        _ => return Err("date"),
    };
    if year == 0 || year > 9999 || day == 0 || day > days {
        return Err("date");
    }
    Ok(Date(year, month, day))
}

fn calendar(p: &Policy, value: &str) -> Checked<&'static str> {
    if let Some(m) = named_month(p, value) {
        return Ok(["JAN_APR", "MAY_AUG", "SEP_DEC"][(m - 1) / 4]);
    }
    if rx!(r"(?:19|20)\d{2}").full(value)? {
        return Ok("YEAR");
    }
    Ok(if value.contains(':') { "TIME" } else { "DAY" })
}

fn duration(value: &str) -> &'static str {
    for (label, terms) in [
        ("SECONDS", "second|sekund|segundo"),
        ("MINUTES", "minut"),
        ("HOURS", "hour|timm|hora"),
        ("DAYS", "day|dag|día"),
        ("WEEKS", "week|veck|semana"),
        ("MONTHS", "month|månad|mes"),
        ("YEARS", "year|år|año"),
    ] {
        if terms.split('|').any(|word| value.contains(word)) {
            return label;
        }
    }
    "INTERVAL"
}

struct Renderer<'a> {
    p: &'a Policy,
    lang: &'a str,
    idx: usize,
    people: People,
    links: Links,
    ids: HashMap<String, HashMap<String, usize>>,
    places: HashSet<String>,
    product_names: HashSet<String>,
    days: HashMap<String, Date>,
    ranks: HashMap<Date, usize>,
    risks: HashSet<&'static str>,
    source: String,
    cities: bool,
    districts: bool,
}

impl<'a> Renderer<'a> {
    fn new(p: &'a Policy, view: &'a View, groups: &mut [Vec<Span>]) -> Checked<Self> {
        if groups.len() != view.turns.len() {
            return Err("metadata");
        }
        let lang = view.language.as_str();
        let idx = match lang {
            "en" => 0,
            "sv" => 1,
            "es" => 2,
            _ => return Err("language"),
        };
        let people = aliases(p, view, groups)?;
        let mut links = object_links(p, view, groups)?;
        let mut places = HashSet::new();
        let mut product_names = HashSet::new();
        let mut days = HashMap::new();
        let mut risks = HashSet::new();
        let source = clean(
            &view
                .turns
                .iter()
                .map(|t| t.text.as_str())
                .collect::<Vec<_>>()
                .join(" "),
        );
        for (turn, spans) in view.turns.iter().zip(groups.iter()) {
            checked(&turn.text, spans)?;
            for s in spans {
                let raw = s.source(&turn.text);
                let value = clean(raw);
                if s.kind == "DATE"
                    && let Some(d) = date(p, &value)?
                {
                    days.insert(value.clone(), d);
                }
                if s.kind == "PLACE" {
                    let surface = key(raw);
                    places.insert(place_key(
                        p,
                        crate::rules::genitive_place(p, &surface, &view.language)
                            .unwrap_or(&surface),
                    ));
                }
                if s.kind == "DETAIL"
                    && p.regex["PRODUCT_HEAD"].begins(&turn.text[s.end..])?
                    && let Some(item) = p.regex["PRODUCT_MODIFIER"].exact(raw)?
                    && field(&item, "mark")?.start() == 0
                {
                    product_names.insert(value);
                }
                if description(s.kind) || matches!(s.kind, "ETHNICITY" | "AGE" | "ORG" | "ADDRESS")
                {
                    risks.insert(s.kind);
                }
            }
        }
        let cities = places
            .iter()
            .filter(|name| p.city.contains_key(*name))
            .count()
            > 1;
        let districts = places
            .iter()
            .filter(|name| p.district.contains_key(*name))
            .count()
            > 1;
        links.extend(offers(p, view, groups)?);
        let ranks = days
            .values()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .enumerate()
            .map(|(i, d)| (d, i + 1))
            .collect();
        if risks.len() >= 4 && risks.iter().filter(|r| description(r)).count() >= 2 {
            return Err("recognition");
        }
        Ok(Self {
            p,
            lang,
            idx,
            people,
            links,
            ids: HashMap::new(),
            places,
            product_names,
            days,
            ranks,
            risks,
            source,
            cities,
            districts,
        })
    }

    fn place(&self, original: &str) -> (String, Option<String>) {
        let value = place_key(self.p, original);
        let phrase = |key: &str| &self.p.phrases[key][self.idx];
        let broad = !self.risks.is_empty() || self.places.len() > 1;
        if let Some(parent) = self.p.district.get(&value)
            && !self.districts
        {
            let canonical = clean(parent);
            if broad
                || self.source.contains(&canonical)
                || self
                    .p
                    .city_aliases
                    .iter()
                    .any(|(alias, city)| city == &canonical && self.source.contains(alias))
            {
                return (value, Some(phrase("area").clone()));
            }
            let parent = if self.lang == "es" {
                self.p.spanish_city.get(parent).unwrap_or(parent)
            } else {
                parent
            };
            return (value, Some(phrase("district").replace("{}", parent)));
        }
        if let Some(region) = self.p.city.get(&value)
            && !self.cities
        {
            if broad {
                return (value, Some(phrase("broad").clone()));
            }
            let country = &self.p.countries[region][self.idx];
            return (
                value,
                Some(
                    phrase("city")
                        .replace("{}", country)
                        .replace(" de el ", " del "),
                ),
            );
        }
        (value, None)
    }

    fn replace(&mut self, kind: &str, original: &str, following: &str) -> Checked<String> {
        let p = self.p;
        let mut value = clean(original);
        if kind != "CONTACT" && protected(p, &value, kind)? {
            return Err("meaning");
        }
        let mut label = match kind {
            "DETAIL" if p.regex["GROUP"].full(&value)? => "GROUP".into(),
            "DETAIL" => detail_kind(p, original, self.lang)?.to_owned(),
            _ => kind.to_owned(),
        };
        if kind == "EVENT" && self.lang == "es" {
            value =
                rx!(r"^el +(?=(?:festival|desfile|carnaval) +(?:de |del ))").replace(&value, "")?;
        }
        let mut suffix = "";
        match label.as_str() {
            "PERSON" => {
                let end = without_possessive(original, original.len());
                suffix = &original[end..];
                value = key(&original[..end]);
                if value.is_empty() || value.ends_with("'s") {
                    return Err("ambiguous");
                }
                if let Some(actors) = self.people.get(&value) {
                    if actors.len() > 1 {
                        return Err("ambiguous");
                    }
                    if let Some(actor) = actors.iter().next() {
                        value = actor.clone();
                    }
                }
            }
            "PLACE" => {
                // Use the surface spelling before canonicalizing city aliases.
                value = key(original);
                let stem = if self.lang == "sv"
                    && value.ends_with('s')
                    && (p.city.contains_key(&value) || p.district.contains_key(&value))
                    && p.regex["SV_AREA_NOUN"].begins(following)?
                {
                    Some(value.as_str())
                } else {
                    crate::rules::genitive_place(p, &value, self.lang)
                };
                if let Some(stem) = stem {
                    if self.places.len() > 1 {
                        return Err("ambiguous");
                    }
                    return Ok(if p.district.contains_key(stem) {
                        "stadsdelens"
                    } else {
                        "stadens"
                    }
                    .to_owned());
                }
                let (canonical, phrase) = self.place(original);
                if let Some(phrase) = phrase {
                    return Ok(phrase);
                }
                value = canonical;
                if p.district.contains_key(&value) && self.districts {
                    label = "DISTRICT".into();
                } else if p.city.contains_key(&value) && self.cities {
                    label = "CITY".into();
                }
            }
            "MONEY" => return Err("amount"),
            "AGE" => {
                let n = age_number(p, &value)?;
                let band = match n {
                    18..=29 => "18-29",
                    30..=49 => "30-49",
                    50..=69 => "50-69",
                    _ => "70+",
                };
                return Ok(if self.risks.len() > 1 {
                    "[ADULT]".into()
                } else {
                    format!("[AGE_{band}]")
                });
            }
            "DATE" => {
                if let Some(d) = self.days.get(&value) {
                    if self.ranks.len() > 1 {
                        return Ok(format!("[DATE_ORDER_{}]", self.ranks[d]));
                    }
                    label = format!("DATE_{}", ["JAN_APR", "MAY_AUG", "SEP_DEC"][(d.1 - 1) / 4]);
                    value = format!("{:04}-{:02}-{:02}", d.0, d.1, d.2);
                } else {
                    label = format!("DATE_{}", calendar(p, &value)?);
                }
            }
            "DURATION" => {
                label = format!("DURATION_{}", duration(&value));
                if let Some(range) = p.regex["DURATION_RANGE"].exact(original)? {
                    let unit = clean(field(&range, "unit")?.as_str());
                    let left = field(&range, "left")?.as_str().to_owned() + &unit;
                    let right = field(&range, "right")?.as_str().to_owned() + &unit;
                    let link = field(&range, "link")?.as_str();
                    return Ok(self.numbered(&label, left) + link + &self.numbered(&label, right));
                }
            }
            _ => {}
        }
        Ok(self.numbered(&label, value) + suffix)
    }

    fn numbered(&mut self, label: &str, value: String) -> String {
        let table = self.ids.entry(label.to_owned()).or_default();
        let next = table.len() + 1;
        let n = table.entry(value).or_insert(next);
        format!("[{label}_{n}]")
    }

    fn render(&mut self, text: &str, spans: &[Span], i: usize) -> Checked<String> {
        let p = self.p;
        let mut result = String::with_capacity(text.len());
        let mut offset = 0;
        let mut leftover = false;
        let mut unsupported = false;
        let mut destinations = HashSet::new();
        let mut previous_place = None;
        for &s in spans {
            let raw = s.source(text);
            if s.kind == "DETAIL" && p.regex["DANGLING"].has(raw)? {
                return Err("recognition");
            }
            if matches!(s.kind, "ACCOUNT" | "ID" | "CONTACT")
                && (p.regex["IDENTIFIER_TAIL"].begins(&text[s.end..])?
                    || p.regex["IDENTIFIER_HEAD"].has(&text[..s.start])?)
            {
                return Err("residual");
            }
            if s.kind == "DURATION"
                && p.regex["DURATION_RANGE"].full(raw)?
                && p.regex["DURATION_ID"].has(&text[..s.start])?
            {
                return Err("residual");
            }
            let copied = &text[offset..s.start];
            leftover |= p.regex["RESIDUAL"].has(copied)?;
            result.push_str(copied);
            let mut replacement = if let Some(link) = self.links.get(&(i, s)) {
                // "sin" is also a Spanish cue. Only exempt the exact
                // retained Swedish possessive, never the concealed words.
                let hidden = match raw.split_once(' ') {
                    Some((word, rest))
                        if self.lang == "sv"
                            && s.kind == "DETAIL"
                            && word.eq_ignore_ascii_case("sin")
                            && link.starts_with(&raw[..word.len() + 1]) =>
                    {
                        rest
                    }
                    _ => raw,
                };
                if protected(p, hidden, s.kind)? {
                    return Err("meaning");
                }
                link.clone()
            } else {
                let mut kind = s.kind;
                if kind == "DETAIL" {
                    if p.regex["ORIGIN_WORD"].full(raw)? {
                        kind = "ORIGIN";
                    } else if p.regex["SELF_DESCRIPTION"].has(&text[..s.start])? {
                        kind = "SELF_DESCRIPTION";
                    } else if self.product_names.contains(&clean(raw)) {
                        kind = "PRODUCT_NAME";
                    }
                }
                self.replace(kind, raw, &text[s.end..])?
            };
            unsupported |= replacement.starts_with("[DETAIL_");
            if s.kind == "PLACE"
                && self.lang == "sv"
                && matches!(replacement.as_str(), "stadens" | "stadsdelens")
                && (text[..s.start].trim().is_empty()
                    || text[..s.start].trim_end().ends_with(['.', '!', '?']))
            {
                replacement[..1].make_ascii_uppercase();
            }
            if s.kind == "PLACE"
                && !copied.is_empty()
                && copied.trim().is_empty()
                && let Some(prev) = previous_place
            {
                if !geographic_parent(p, prev, raw) {
                    return Err("ambiguous");
                }
                replacement.insert_str(0, ["in ", "i ", "en "][self.idx]);
            }
            previous_place = (s.kind == "PLACE").then_some(raw);
            if s.kind == "PLACE" && self.lang == "es" {
                destinations.insert(result.len());
            }
            result.push_str(&replacement);
            offset = s.end;
        }
        if leftover || p.regex["RESIDUAL"].has(&text[offset..])? {
            return Err("residual");
        }
        result.push_str(&text[offset..]);
        if p.regex["ATTACHED_QUOTE"].has(&result)? {
            return Err("recognition");
        }
        for c in p.regex["ATTACHED_DETAIL"].groups(&result)? {
            let tail = &result[field(&c, "tail")?.start()..];
            let phrase = tail
                .split(['.', ',', '!', '?', ';', ':'])
                .next()
                .unwrap_or_default();
            if !p.regex["DAMAGE_CLAUSE"].begins(phrase)? {
                return Err("recognition");
            }
        }
        // Swedish "de" can be a pronoun. Spanish "de" or "del" must
        // introduce a generated place, never words copied from the input.
        for c in p.regex["PARTIAL_DESCRIPTION"].groups(&result)? {
            let swedish = self.lang == "sv"
                && c.name("origin")
                    .is_some_and(|m| m.as_str().eq_ignore_ascii_case("de"));
            if c.name("origin").is_none()
                || (!swedish && !destinations.contains(&field(&c, "initial")?.start()))
            {
                return Err("recognition");
            }
        }
        for cue in p.regex["STORY_CUE"].all(&result)? {
            if !p.regex["STORY_REPLACED"].begins(&result[cue.end()..])? {
                return Err("recognition");
            }
        }
        if unsupported {
            return Err("unsupported_detail");
        }
        if result.trim().is_empty() {
            return Err("metadata");
        }
        Ok(result)
    }
}

fn speaker() -> Checked<String> {
    let mut bytes = [0u8; 12];
    getrandom::fill(&mut bytes).map_err(|_| "unavailable")?;
    Ok(format!("Speaker {}", crate::hex(&bytes)))
}

pub(crate) fn render(p: &Policy, view: &View, groups: &mut [Vec<Span>]) -> Checked<Vec<DraftTurn>> {
    let mut renderer = Renderer::new(p, view, groups)?;
    let a = speaker()?;
    let b = speaker()?;
    if a == b {
        return Err("metadata");
    }
    let mut turns = Vec::with_capacity(groups.len());
    for (i, (t, spans)) in view.turns.iter().zip(groups.iter()).enumerate() {
        let text = renderer.render(&t.text, spans, i)?;
        let speaker = if t.speaker == "A" {
            a.clone()
        } else {
            b.clone()
        };
        turns.push(DraftTurn { speaker, text });
    }
    // Run this independently over the final text, including text joined at
    // replacement boundaries. Never return a successful prefix of a view.
    // Include earlier turns and fragments of compound inscriptions. Nothing
    // from this temporary set is persisted or returned.
    let mut marks = HashSet::new();
    for t in &view.turns {
        for m in p.regex["TAG_SCAN"].groups(&t.text)? {
            let mark = field(&m, "mark")?;
            for word in rx!(r"[^\W_]+").all(&clean(mark.as_str()))? {
                marks.insert(word.as_str().to_owned());
            }
            if p.regex["TAG_TAIL"].begins(&t.text[mark.end()..])? {
                return Err("recognition");
            }
        }
    }
    for ((source, spans), t) in view.turns.iter().zip(groups.iter()).zip(&turns) {
        if !marks.is_empty() {
            for s in spans {
                if s.kind == "PERSON"
                    && rx!(r"[^\W_]+")
                        .all(&clean(s.source(&source.text)))?
                        .iter()
                        .any(|m| marks.contains(m.as_str()))
                {
                    return Err("ambiguous");
                }
            }
        }
        let outside = p.regex["LABEL"].replace(&t.text, " ")?;
        if outside.contains(['[', ']'])
            || p.regex["IDENTIFIER"].has(&outside)?
            || (!marks.is_empty()
                && rx!(r"[^\W_]+")
                    .all(&clean(&outside))?
                    .iter()
                    .any(|m| marks.contains(m.as_str())))
        {
            return Err("residual");
        }
    }
    Ok(turns)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{merge::detect, policy::policy, rules::screen_view, schema::parse};

    fn rules(raw: &[u8]) -> Checked<Vec<DraftTurn>> {
        let p = policy()?;
        let view = parse(raw)?;
        screen_view(p, &view)?;
        let mut groups = detect(p, &view, |_| Ok(vec![]))?;
        render(p, &view, &mut groups)
    }

    // Isolate the Rust policy from any model errors. Only run on the local,
    // synthetic and approved research.supplement queue. Report indices, not text.
    #[test]
    #[ignore = "requires the offline approved supplementary queue"]
    fn all_supplement_targets_from_gold_mentions() -> Checked<()> {
        use crate::schema::KINDS;
        use serde::Deserialize;

        #[derive(Deserialize)]
        struct Mention {
            start: usize,
            end: usize,
            kind: String,
        }
        #[derive(Deserialize)]
        struct Example {
            language: String,
            text: String,
            proposed: Vec<Mention>,
            target: String,
        }
        let path = std::env::var_os("ANONYMINI_TEST_SUPPLEMENT").ok_or("missing queue")?;
        let queue = std::fs::read_to_string(path).map_err(|_| "queue")?;
        use sha2::{Digest, Sha256};
        // Pin the reviewed order, source, labels, seeds and targets. No
        // hand-edited queue can stand in for a full policy replay.
        assert_eq!(
            crate::hex(&Sha256::digest(queue.as_bytes())),
            "807bd4b481d195d516d906a1a1b5008f5f05a5c0629cd52614c37e20a33a1272",
        );
        let p = policy()?;
        let mut mismatches = 0;
        let mut total = 0;
        for (index, line) in queue.lines().enumerate() {
            let row: Example = serde_json::from_str(line).map_err(|_| "example")?;
            let offsets: Vec<_> = row
                .text
                .char_indices()
                .map(|(i, _)| i)
                .chain(std::iter::once(row.text.len()))
                .collect();
            let mut spans = Vec::new();
            for mark in row.proposed {
                let kind = KINDS
                    .iter()
                    .copied()
                    .find(|k| *k == mark.kind)
                    .ok_or("kind")?;
                spans.push(Span::new(
                    *offsets.get(mark.start).ok_or("start")?,
                    *offsets.get(mark.end).ok_or("end")?,
                    kind,
                ));
            }
            let view = View {
                language: row.language,
                view: "private".into(),
                turns: vec![crate::Turn {
                    speaker: "A".into(),
                    text: row.text,
                }],
            };
            let outcome = (|| {
                view.validate()?;
                screen_view(p, &view)?;
                let mut groups = detect(p, &view, |_| Ok(std::mem::take(&mut spans)))?;
                render(p, &view, &mut groups)
            })();
            if !matches!(&outcome, Ok(t) if t.len() == 1 && t[0].text == row.target) {
                if mismatches < 10 {
                    eprintln!(
                        "case {index} differed ({})",
                        outcome.err().unwrap_or("text")
                    );
                }
                mismatches += 1;
            }
            total += 1;
        }
        assert_eq!(total, 6480);
        assert_eq!(mismatches, 0);
        Ok(())
    }

    #[test]
    fn everyday_nouns_do_not_erase_the_complaint() -> Checked<()> {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Pair {
            language: String,
            category: String,
            described: String,
            plain: String,
        }
        let p = policy()?;
        let mut total = 0;
        for (index, line) in include_str!("../../research/edge-contrasts.jsonl")
            .lines()
            .enumerate()
        {
            let pair: Pair = serde_json::from_str(line).map_err(|_| "fixture")?;
            let (prefix, rest) = pair.described.split_once('{').ok_or("markup")?;
            let (object, suffix) = rest.split_once('}').ok_or("markup")?;
            // The annotation covers the complete noun phrase, including its
            // owner. Check that rendering retains the original possessive.
            let owner = match pair.language.as_str() {
                "en" => rx!(r"(?i)^(?:my|your|his|her|our|their) +"),
                "sv" => rx!(r"(?i)^(?:min|mitt|din|ditt|vår|vårt|hans|hennes|deras) +"),
                "es" => rx!(r"(?i)^(?:mi|tu|su|nuestr[oa]) +"),
                _ => return Err("fixture"),
            };
            let lead = owner.all(object)?.first().map_or("", |m| m.as_str());
            let expected = format!("{prefix}{lead}[{}_1]{suffix}", pair.category);
            let described = format!("{prefix}{object}{suffix}");
            let mark = Span::new(prefix.len(), prefix.len() + object.len(), "DETAIL");
            for (text, target, spans) in [
                (described, expected, vec![mark]),
                (pair.plain.clone(), pair.plain, vec![]),
            ] {
                let view = View {
                    language: pair.language.clone(),
                    view: "private".into(),
                    turns: vec![crate::Turn {
                        speaker: "A".into(),
                        text,
                    }],
                };
                view.validate()?;
                screen_view(p, &view)?;
                let mut groups = detect(p, &view, |_| Ok(spans.clone()))?;
                let output = render(p, &view, &mut groups)?;
                assert_eq!(output[0].text, target, "contrast {index}");
                total += 1;
            }
        }
        assert_eq!(total, 192);
        Ok(())
    }

    #[test]
    fn recognition_after_preserving_a_comma_or_preposition() -> Checked<()> {
        let p = policy()?;
        for (lang, prediction, tail, expected) in [
            (
                "en",
                "the table, with a broken leg",
                "",
                Ok("[TABLE_1], with a broken leg"),
            ),
            (
                "en",
                "the table",
                ", with a broken leg",
                Ok("[TABLE_1], with a broken leg"),
            ),
            ("en", "the table", ", with a brass owl", Err("recognition")),
            ("en", "the clock", " lined with silver", Err("recognition")),
            (
                "en",
                "the piano",
                " crowned with clay figures",
                Err("recognition"),
            ),
            (
                "en",
                "the bicycle",
                " painted like a sunset",
                Err("recognition"),
            ),
            ("en", "the table", ",with a brass owl", Err("recognition")),
            (
                "es",
                "la mesa",
                ", grabada con una fecha",
                Err("recognition"),
            ),
            ("en", "the table", " of blue resin", Err("recognition")),
            ("en", "the table, in", " Madrid", Ok("[TABLE_1], in a city")),
            (
                "es",
                "la mesa, de",
                " Madrid",
                Ok("[TABLE_1], de una ciudad"),
            ),
            ("es", "la mesa de", " Madrid", Ok("[TABLE_1] de una ciudad")),
            (
                "es",
                "la mesa, de",
                " Södermalm",
                Ok("[TABLE_1], de un barrio urbano"),
            ),
            (
                "es",
                "la mesa",
                ", de una ciudad con siete campanas",
                Err("recognition"),
            ),
            (
                "es",
                "la mesa",
                ", hecha de ámbar verde",
                Err("recognition"),
            ),
            ("es", "la mesa", ", de ámbar verde", Err("recognition")),
            ("es", "la mesa", " hecha de Madrid", Err("recognition")),
            (
                "en",
                "the table",
                ", made from blue resin",
                Err("recognition"),
            ),
            ("en", "the table", " made with myrtle", Err("recognition")),
            ("en", "the table", " made of green jade", Err("recognition")),
            (
                "es",
                "la mesa",
                ", hecha con ámbar verde",
                Err("recognition"),
            ),
            ("es", "la mesa", " hecha a mano", Err("recognition")),
            ("es", "la mesa", " hecha en París", Err("recognition")),
            ("es", "la mesa", ", que lleva un búho", Err("recognition")),
            ("es", "la mesa", " que tiene un búho", Err("recognition")),
            (
                "sv",
                "bordet",
                ", gjort med grön bärnsten",
                Err("recognition"),
            ),
            ("sv", "bordet", " gjort i ek", Err("recognition")),
            ("sv", "bordet", " gjort av grönt glas", Err("recognition")),
            ("es", "la mesa hecha de", " Madrid", Err("recognition")),
            (
                "es",
                "las entradas",
                " grabadas con un búho",
                Err("recognition"),
            ),
            (
                "es",
                "los billetes",
                ", pintados a mano",
                Err("recognition"),
            ),
        ] {
            let view = View {
                language: lang.into(),
                view: "private".into(),
                turns: vec![crate::Turn {
                    speaker: "A".into(),
                    text: format!("{prediction}{tail}"),
                }],
            };
            view.validate()?;
            screen_view(p, &view)?;
            let mut groups = detect(p, &view, |_| {
                Ok(vec![Span::new(0, prediction.len(), "DETAIL")])
            })?;
            let result = render(p, &view, &mut groups);
            assert_eq!(
                result
                    .as_ref()
                    .map(|turns| turns[0].text.as_str())
                    .map_err(|&why| why),
                expected,
                "{prediction}{tail}",
            );
        }
        Ok(())
    }

    #[test]
    fn injected_predictions_preserve_claims_and_literal_terms() -> Checked<()> {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Probe {
            language: String,
            text: String,
            mark: String,
            kind: String,
            output: Option<String>,
            reject: Option<String>,
        }
        let p = policy()?;
        let rows = include_str!("../tests/policy-predictions.jsonl");
        assert_eq!(rows.lines().count(), 305);
        for (i, line) in rows.lines().enumerate() {
            let case: Probe = serde_json::from_str(line).map_err(|_| "fixture")?;
            let start = case.text.find(&case.mark).ok_or("offset")?;
            let kind = crate::schema::KINDS
                .into_iter()
                .find(|&kind| kind == case.kind)
                .ok_or("label")?;
            let prediction = Span::new(start, start + case.mark.len(), kind);
            let view = View {
                language: case.language,
                view: "shared".into(),
                turns: vec![crate::Turn {
                    speaker: "A".into(),
                    text: case.text,
                }],
            };
            view.validate()?;
            let result = screen_view(p, &view)
                .and_then(|()| detect(p, &view, |_| Ok(vec![prediction])))
                .and_then(|mut groups| render(p, &view, &mut groups));
            match (case.output, case.reject) {
                (Some(expected), None) => assert_eq!(result?[0].text, expected, "probe {i}"),
                (None, Some(expected)) => {
                    assert_eq!(result.err(), Some(expected.as_str()), "probe {i}")
                }
                _ => return Err("fixture"),
            }
        }
        Ok(())
    }

    #[test]
    fn lowercase_adverbs_never_bypass_alias_resolution_with_detector() -> Checked<()> {
        let p = policy()?;
        let ok_view = View {
            language: "en".into(),
            view: "shared".into(),
            turns: vec![
                crate::Turn {
                    speaker: "A".into(),
                    text: "Elena Roman sent the quote.".into(),
                },
                crate::Turn {
                    speaker: "B".into(),
                    text: "Please ask elena nicely.".into(),
                },
            ],
        };
        let mut groups = detect(p, &ok_view, |text| {
            Ok(text
                .find("elena")
                .map(|start| vec![Span::new(start, start + "elena".len(), "PERSON")])
                .unwrap_or_default())
        })?;
        let out = render(p, &ok_view, &mut groups)?;
        assert_eq!(out[0].text, "[PERSON_1] sent the quote.");
        assert_eq!(out[1].text, "Please ask [PERSON_1] nicely.");

        for (second_turn, target) in [
            ("Please ask lind nicely.", "lind"),
            ("Please ask lind ASAP.", "lind ASAP"),
            ("Please ask lind Roman.", "lind Roman"),
        ] {
            let ambig_view = View {
                language: "en".into(),
                view: "shared".into(),
                turns: vec![
                    crate::Turn {
                        speaker: "A".into(),
                        text: "Mira Lind and Elena Lind sent quotes.".into(),
                    },
                    crate::Turn {
                        speaker: "B".into(),
                        text: second_turn.into(),
                    },
                ],
            };
            let mut ambig_groups = detect(p, &ambig_view, |text| {
                Ok(text
                    .find(target)
                    .map(|start| vec![Span::new(start, start + target.len(), "PERSON")])
                    .unwrap_or_default())
            })?;
            assert_eq!(render(p, &ambig_view, &mut ambig_groups).err(), Some("ambiguous"));
        }
        Ok(())
    }

    #[test]
    fn shared_policy_cases() -> Checked<()> {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Case {
            input: serde_json::Value,
            output: Option<Vec<String>>,
            reject: Option<String>,
        }
        let cases: Vec<Case> = serde_json::from_str(include_str!("../tests/policy-cases.json"))
            .map_err(|_| "fixture")?;
        assert!(cases.len() >= 15);
        for (i, case) in cases.into_iter().enumerate() {
            let result = rules(case.input.to_string().as_bytes());
            match (case.output, case.reject) {
                (Some(expected), None) => {
                    let texts: Vec<_> = result?.into_iter().map(|turn| turn.text).collect();
                    assert_eq!(texts, expected, "case {i}");
                }
                (None, Some(expected)) => {
                    assert_eq!(result.err(), Some(expected.as_str()), "case {i}")
                }
                _ => return Err("fixture"),
            }
        }
        Ok(())
    }

    #[test]
    fn coherent_places_names_and_fresh_speakers() -> Checked<()> {
        let raw = include_bytes!("../../examples/city.json");
        let one = rules(raw)?;
        let two = rules(raw)?;
        assert_eq!(one.len(), 3);
        assert_eq!(one[0].speaker, one[2].speaker);
        assert_ne!(one[0].speaker, one[1].speaker);
        assert_ne!(one[0].speaker, two[0].speaker);
        assert_eq!(
            one[0].text,
            "[PERSON_1] proposed a meeting in a larger city in Sweden."
        );
        assert_eq!(one[2].text, "[PERSON_1] asked for a reply.");
        let district = rules(include_bytes!("../../examples/district.json"))?;
        assert!(district[0].text.contains("a district in Stockholm"));
        Ok(())
    }

    #[test]
    fn preserve_disputed_terms_and_common_nouns() -> Checked<()> {
        let draft = rules(include_bytes!("../../examples/reference.json"))?;
        assert!(draft[0].text.contains("my [SUITCASE_1]"));
        assert!(
            draft[0]
                .text
                .contains("[MONEY_THOUSANDS_1] for repairs, not [MONEY_THOUSANDS_2]")
        );
        assert!(draft[1].text.contains("Your [SUITCASE_1]"));
        assert!(draft[1].text.contains("[MONEY_THOUSANDS_1] if"));
        assert!(draft[2].text.contains("[SUITCASE_1]"));
        assert!(draft[2].text.contains("I haven't agreed"));
        Ok(())
    }

    #[test]
    fn business_phrases_are_not_recognition_cues() -> Checked<()> {
        for (lang, text) in [
            ("sv", "Kostnaden var känd i förväg för båda parter."),
            (
                "es",
                "La tarifa era conocida en su momento por ambas partes.",
            ),
        ] {
            let input = serde_json::json!({"language":lang,"view":"shared","turns":[{"speaker":"A","text":text}]});
            assert_eq!(rules(input.to_string().as_bytes())?[0].text, text);
        }
        Ok(())
    }

    #[test]
    fn generalization_never_discloses_calendar_day() -> Checked<()> {
        let p = policy()?;
        assert!(date(p, "2024-02-29")? == date(p, "29 februari 2024")?);
        assert!(matches!(date(p, "2023-02-29"), Err("date")));
        assert!(matches!(date(p, "2020-13-01"), Err("date")));
        assert!(date(p, "04/06/2024")?.is_none());
        Ok(())
    }
}
