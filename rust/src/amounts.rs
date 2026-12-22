//! Resolve offers by exact decimal value in request memory, rendering only an
//! order of magnitude. The parser never rounds binary floating-point currency.
use crate::{
    Checked, View,
    policy::{Policy, field, rx, whole},
    schema::{Span, checked, key},
};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Canonical integer mantissa without leading/trailing zeros and its power
/// of ten. Even an unusually long number cannot overflow a machine integer.
#[derive(PartialEq, Eq, Hash, Clone)]
struct Decimal {
    coefficient: String,
    exponent: i32,
}

impl Decimal {
    fn new(digits: &str, shift: i32) -> Self {
        let significant = digits.trim_start_matches('0');
        let coefficient = significant.trim_end_matches('0');
        let exponent = if coefficient.is_empty() {
            0
        } else {
            shift + (significant.len() - coefficient.len()) as i32
        };
        Self {
            coefficient: coefficient.into(),
            exponent,
        }
    }

    fn band<'a>(&self, p: &'a Policy) -> &'a str {
        if self.coefficient.is_empty() {
            return "ZERO";
        }
        let order = self.coefficient.len() as i32 + self.exponent - 1;
        if order < 0 {
            "SUBUNIT"
        } else {
            &p.bands[(order as usize).min(p.bands.len() - 1)]
        }
    }
}

fn digits(p: &Policy, raw: &str, percent: bool, scaled: bool) -> Checked<(String, i32)> {
    if raw.bytes().all(|b| b.is_ascii_digit()) {
        return Ok((raw.into(), 0));
    }
    if rx!(r"\d*[.,]\d+").full(raw)? {
        let (head, tail) = raw.split_once([',', '.']).ok_or("amount")?;
        if percent || head.trim_matches('0').is_empty() || tail.len() != 3 {
            return Ok((format!("{head}{tail}"), -(tail.len() as i32)));
        }
        if scaled {
            return Err("amount");
        }
    }
    let bare = || raw.chars().filter(char::is_ascii_digit).collect();
    if p.regex["GROUPS"].full(raw)? {
        return Ok((bare(), 0));
    }
    if let Some(m) = rx!(r"[.,]\d+$").find(raw)?
        && let Some(groups) = p.regex["GROUPS"].exact(&raw[..m.start()])?
        && groups.get(1).ok_or("amount")?.as_str() != &m.as_str()[..1]
    {
        return Ok((bare(), 1 - m.as_str().len() as i32));
    }
    Err("amount")
}

fn written(p: &Policy, raw: &str) -> Checked<u64> {
    let raw = raw.strip_prefix("a ").unwrap_or(raw);
    if raw.starts_with([' ', '-']) || raw.ends_with([' ', '-']) {
        return Err("amount");
    }
    let words: Vec<_> = raw.split([' ', '-']).filter(|w| !w.is_empty()).collect();
    let mut tokens = Vec::new();
    for &word in &words {
        if matches!(word, "and" | "och" | "y") {
            if words.first() == Some(&word) || words.last() == Some(&word) {
                return Err("amount");
            }
            continue;
        }
        let word = if word == "en" { "ett" } else { word };
        if let Some(c) = rx!(r"(.+?)(hundra|tusen)").exact(word)? {
            tokens.push(c.get(1).ok_or("amount")?.as_str());
            tokens.push(c.get(2).ok_or("amount")?.as_str());
        } else {
            tokens.push(word);
        }
    }
    if !(1..=28).contains(&tokens.len()) {
        return Err("amount");
    }
    // With at most 28 terms, a largest scale of 10^9, strictly descending
    // large scales, and a single hundreds multiplier per part this fits u64.
    let (mut total, mut part, mut previous, mut largest) = (0, 0, None, 10_000_000_000u64);
    for word in tokens {
        if let Some(&n) = p.words.get(word) {
            if let Some(prev) = previous
                && !(prev >= 100 && n < 100
                    || (20..100).contains(&prev) && prev % 10 == 0 && (1..10).contains(&n))
            {
                return Err("amount");
            }
            part += n;
            previous = Some(n);
        } else if let Some(&factor) = p.scales.get(word)
            && !matches!(word, "k" | "m" | "bn")
        {
            if previous == Some(0) {
                return Err("amount");
            }
            if factor == 100 {
                if part >= 100 {
                    return Err("amount");
                }
                part = part.max(1) * factor;
                previous = Some(part);
            } else {
                if factor >= largest {
                    return Err("amount");
                }
                total += part.max(1) * factor;
                largest = factor;
                part = 0;
                previous = None;
            }
        } else {
            return Err("amount");
        }
    }
    Ok(total + part)
}

#[derive(PartialEq, Eq, Hash)]
struct Amount {
    label: String,
    sign: String,
    unit: String,
    value: Decimal,
}

fn amount(p: &Policy, source: &str) -> Checked<Amount> {
    let normalized = key(source);
    let prefix = p.regex["PREFIX"].captures(&normalized)?.ok_or("amount")?;
    let sign = prefix.name("sign");
    let inner = prefix.name("inner");
    if sign.is_some() && inner.is_some() {
        return Err("amount");
    }
    let sign = sign.or(inner).map_or("", |m| m.as_str()).replace('−', "-");
    let mut text = normalized[whole(&prefix)?.end()..].trim();
    let mut unit = prefix
        .name("unit")
        .and_then(|m| p.units.get(m.as_str()))
        .map_or("", String::as_str);
    if let Some(suffix) = p.regex["SUFFIX"].captures(text)? {
        let other = p
            .units
            .get(field(&suffix, "unit")?.as_str())
            .ok_or("amount")?
            .as_str();
        text = text[..whole(&suffix)?.start()].trim();
        if unit.is_empty()
            || unit == other
            || p.families.get(unit).is_some_and(|x| x.contains(other))
        {
            unit = other;
        } else if !p.families.get(other).is_some_and(|x| x.contains(unit)) {
            return Err("amount");
        }
    }
    let (digits, mut shift) = if let Some(m) = p.regex["NUMERIC"].exact(text)? {
        let scale = m.name("scale").and_then(|s| p.scales.get(s.as_str()));
        let (digits, shift) = digits(
            p,
            field(&m, "digits")?.as_str(),
            unit == "percent",
            scale.is_some(),
        )?;
        (digits, shift + scale.map_or(0, |s| s.ilog10() as i32))
    } else {
        (written(p, text)?.to_string(), 0)
    };
    if matches!(unit, "cent" | "ore") {
        shift -= 2;
    }
    let value = Decimal::new(&digits, shift);
    let stem = if unit == "percent" {
        "PERCENT"
    } else {
        "MONEY"
    };
    Ok(Amount {
        label: format!("{stem}_{}", value.band(p)),
        sign,
        unit: unit.into(),
        value,
    })
}

pub(crate) fn ranges<'a>(p: &Policy, text: &'a str) -> Checked<Vec<(Span, Span, &'a str)>> {
    let mut result = Vec::new();
    for m in p.regex["RANGE"].groups(text)? {
        let (primary, bare, unit) = match (m.name("prefix"), m.name("suffix")) {
            (Some(u), None) => ("left", "right", u),
            (None, Some(u)) => ("right", "left", u),
            _ => continue,
        };
        let cash = |part: &str| -> Checked<Span> {
            let v = field(&m, part)?;
            Ok(Span::new(v.start(), v.end(), "MONEY"))
        };
        result.push((cash(primary)?, cash(bare)?, unit.as_str()));
    }
    Ok(result)
}

fn resolve_units(p: &Policy, items: &mut BTreeMap<(usize, Span), Amount>) -> Checked<()> {
    let mut explicit: HashSet<_> = items
        .values()
        .map(|i| i.unit.clone())
        .filter(|x| !x.is_empty())
        .collect();
    let has_fractional = explicit.contains("cent") || explicit.contains("ore");
    // Resolve a generic major currency before its fractional units.
    for (generic, family, extra) in [
        ("dollar", "dollar", &[][..]),
        ("krona", "krona", &[][..]),
        ("ore", "krona", &["krona"][..]),
        ("cent", "dollar", &["dollar", "eur"][..]),
    ] {
        if !explicit.contains(generic) {
            continue;
        }
        let mut matches = explicit
            .iter()
            .filter(|unit| p.families[family].contains(*unit) || extra.contains(&unit.as_str()));
        if let Some(unit) = matches.next().cloned() {
            if matches.next().is_some() {
                return Err("ambiguous");
            }
            for item in items.values_mut().filter(|x| x.unit == generic) {
                item.unit.clone_from(&unit);
            }
            explicit.remove(generic);
        }
    }
    explicit.remove("percent");
    let percentages: HashSet<_> = items
        .values()
        .filter(|x| x.unit == "percent")
        .map(|i| i.value.clone())
        .collect();
    for item in items.values_mut().filter(|x| x.unit.is_empty()) {
        if has_fractional || explicit.len() > 1 || percentages.contains(&item.value) {
            return Err("ambiguous");
        }
        if let Some(unit) = explicit.iter().next() {
            item.unit.clone_from(unit);
        }
    }
    Ok(())
}

/// Only a complete, financially corroborated amount may take precedence
/// over a phone or dotted address at the very same offsets. Never truncate an address or a URL.
pub(crate) fn add_amount(text: &str, spans: &mut Vec<Span>, candidate: Span) {
    let raw = candidate.source(text).as_bytes();
    if raw.len() >= 2
        && raw[0].is_ascii_digit()
        && raw[raw.len() - 1].is_ascii_digit()
        && raw.iter().all(|c| c.is_ascii_digit() || b"., ".contains(c))
        && let Some(contact) = spans
            .iter_mut()
            .find(|s| **s == Span::new(candidate.start, candidate.end, "CONTACT"))
    {
        *contact = candidate;
    } else if !spans.iter().any(|s| s.overlaps(&candidate)) {
        spans.push(candidate);
    }
}

/// Only extend an explicit earlier amount under a financial verb and a
/// bounded integer. Currency ambiguity is resolved by the regular offer pass.
pub(crate) fn corroborate_amounts(
    p: &Policy,
    view: &View,
    groups: &mut [Vec<Span>],
) -> Checked<()> {
    let mut anchors = HashSet::new();
    for (turn, spans) in view.turns.iter().zip(groups.iter_mut()) {
        let text = &turn.text;
        if !anchors.is_empty() {
            for m in p.regex["BARE_REPLY"].groups(text)? {
                let n = field(&m, "value")?;
                let bare = Span::new(n.start(), n.end(), "MONEY");
                if anchors.contains(&amount(p, n.as_str())?.value) {
                    add_amount(text, spans, bare);
                }
            }
            spans.sort_unstable();
            checked(text, spans)?;
        }
        let money: Vec<_> = spans
            .iter()
            .filter(|s| s.kind == "MONEY")
            .copied()
            .collect();
        if money.is_empty() {
            continue;
        }
        let hints: HashMap<_, _> = ranges(p, text)?
            .into_iter()
            .filter(|(main, _, _)| money.contains(main))
            .map(|(_, bare, unit)| (bare, unit))
            .collect();
        for s in money {
            let raw = s.source(text);
            let item = match hints.get(&s) {
                Some(unit) => amount(p, &format!("{raw} {unit}"))?,
                None => amount(p, raw)?,
            };
            if !matches!(item.unit.as_str(), "" | "percent" | "cent" | "ore")
                && item.sign.is_empty()
            {
                anchors.insert(item.value);
            }
        }
    }
    Ok(())
}

pub(crate) fn offers(
    p: &Policy,
    view: &View,
    groups: &[Vec<Span>],
) -> Checked<HashMap<(usize, Span), String>> {
    let mut items = BTreeMap::new();
    for (i, (turn, spans)) in view.turns.iter().zip(groups).enumerate() {
        let text = &turn.text;
        let money: Vec<_> = spans
            .iter()
            .copied()
            .filter(|s| s.kind == "MONEY")
            .collect();
        if money.is_empty() {
            continue;
        }
        let hints: HashMap<_, _> = ranges(p, text)?
            .into_iter()
            .filter(|(main, _, _)| money.contains(main))
            .map(|(_, bare, unit)| (bare, unit))
            .collect();
        for pair in money.windows(2) {
            let (left, right) = (pair[0], pair[1]);
            let between = &text[left.end..right.start];
            if matches!(key(between).as_str(), "or" | "eller" | "o")
                && p.regex["CURRENCY"].has(left.source(text))?
                && p.regex["CURRENCY"].has(right.source(text))?
            {
                continue;
            }
            if p.regex["RANGE_LINK"].full(between)?
                && p.regex["MULTIPLIER"].has(left.source(text))?
                    != p.regex["MULTIPLIER"].has(right.source(text))?
            {
                return Err("amount");
            }
        }
        for s in money {
            if p.regex["FALSE_SCALE"]
                .find(&text[s.start..])?
                .is_some_and(|m| m.start() < s.end - s.start)
                && !p.regex["MONETARY_RATE"]
                    .find(&text[s.start..])?
                    .is_some_and(|m| m.start() == 0 && m.end() == s.end - s.start)
                || p.regex["PARTIAL"].has(&text[..s.start])?
                || p.regex["TRAILING_SCALE"].begins(&text[s.end..])?
                || (!hints.contains_key(&s)
                    && p.regex["UNIT_TAIL"].begins(&text[s.end..])?
                    && !p.regex["CURRENCY"].has(s.source(text))?)
            {
                return Err("amount");
            }
            let raw = s.source(text);
            let item = match hints.get(&s) {
                Some(unit) => amount(p, &format!("{raw} {unit}"))?,
                None => amount(p, raw)?,
            };
            items.insert((i, s), item);
        }
    }
    resolve_units(p, &mut items)?;
    let mut bands: HashMap<&str, HashMap<&Amount, usize>> = HashMap::new();
    for item in items.values() {
        let band = bands.entry(&item.label).or_default();
        let n = band.len() + 1;
        band.entry(item).or_insert(n);
    }
    let mut result = HashMap::new();
    for (&pos, item) in &items {
        let band = &bands[item.label.as_str()];
        let suffix = if band.len() > 1 {
            format!("_{}", band[item])
        } else {
            String::new()
        };
        result.insert(pos, format!("{}[{}{suffix}]", item.sign, item.label));
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Turn, policy::policy};

    #[test]
    fn exact_amounts_without_rounding_or_saturation() -> Checked<()> {
        let p = policy()?;
        for (raw, label) in [
            ("1 200 kr", "MONEY_THOUSANDS"),
            ("trettio kronor", "MONEY_TENS"),
            ("£1,250.10", "MONEY_THOUSANDS"),
            ("2.5 million USD", "MONEY_MILLIONS"),
            ("€0,12", "MONEY_SUBUNIT"),
            ("99 cents", "MONEY_SUBUNIT"),
            ("0%", "PERCENT_ZERO"),
            ("1000000000000000000000000", "MONEY_BILLIONS_OR_MORE"),
            ("0.1000000000000000000000001%", "PERCENT_SUBUNIT"),
        ] {
            assert_eq!(amount(p, raw)?.label, label);
        }
        assert!(amount(p, "€1.250 million").is_err());
        assert!(amount(p, "-$-100").is_err());
        for raw in ["twenty- dollars", "--twenty dollars", "a -hundred dollars"] {
            assert!(matches!(amount(p, raw), Err("amount")));
        }
        assert!(amount(p, "12,34,56").is_err());
        assert!(amount(p, "1,000.00")? == amount(p, "1000")?);
        assert!(amount(p, "1000.00")? != amount(p, "1000.01")?);
        Ok(())
    }

    #[test]
    fn repeated_and_competing_offers() -> Checked<()> {
        let p = policy()?;
        let mut view = View {
            language: "en".into(),
            view: "private".into(),
            turns: Vec::new(),
        };
        let mut groups = Vec::new();
        for raw in ["£1,250", "£1,800", "1250"] {
            view.turns.push(Turn {
                speaker: "A".into(),
                text: raw.into(),
            });
            groups.push(vec![Span::new(0, raw.len(), "MONEY")]);
        }
        let labels = offers(p, &view, &groups)?;
        for (i, idx) in [1, 2, 1].into_iter().enumerate() {
            assert_eq!(
                labels[&(i, groups[i][0])],
                format!("[MONEY_THOUSANDS_{idx}]")
            );
        }
        for first in [
            vec!["5000 cents"],
            vec!["5000 öre"],
            vec!["$50", "50 cents"],
            vec!["0,50 kr", "50 öre"],
            vec!["€0.50", "50 cents"],
        ] {
            let mut sample = View {
                language: "en".into(),
                view: "private".into(),
                turns: vec![],
            };
            let mut rows = vec![];
            for raw in first.into_iter().chain(["50"]) {
                sample.turns.push(Turn {
                    speaker: "A".into(),
                    text: raw.into(),
                });
                rows.push(vec![Span::new(0, raw.len(), "MONEY")]);
            }
            assert!(matches!(offers(p, &sample, &rows), Err("ambiguous")));
        }
        view.turns[1].text = "€1,800".into();
        groups[1][0].end = view.turns[1].text.len();
        assert!(matches!(offers(p, &view, &groups), Err("ambiguous")));
        Ok(())
    }
}
