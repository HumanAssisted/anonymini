//! Replace a recognizable description with its common head noun. This pass
//! only classifies protected spans, it never guesses facts about a speaker.
use crate::{
    Checked,
    policy::{Policy, field, rx, whole},
    schema::{Span, clean, key},
};

pub(crate) fn detail_kind<'a>(p: &'a Policy, source: &str, lang: &str) -> Checked<&'a str> {
    let mut value = key(source);
    let article = rx!(r"^(?:that|en|ett) +");
    let noun = article.replace(&value, "")?;
    let head = p.regex["HEAD_END"].before(&noun)?.trim();
    if p.regex["ORNAMENT"].has(head)?
        || p.regex["CRAFT"]
            .find(&noun)?
            .is_some_and(|m| m.start() < head.len())
    {
        return Ok("ORNAMENT");
    }
    for (kind, pattern) in &p.activities {
        if pattern.begins(&value)? {
            return Ok(kind);
        }
    }
    if p.local("EQUIPMENT", lang)?.full(&value)? {
        return Ok("WORKSHOP_EQUIPMENT");
    }
    if lang == "sv"
        && let Some(m) = p.local("BRANDED", lang)?.prefix_groups(source)?
    {
        value = clean(whole(&m)?.as_str())
            .rsplit([' ', '-'])
            .next()
            .unwrap_or_default()
            .into();
    }
    if lang == "es"
        && let Some(c) = p.regex["ES_COMPOUND"].captures(&value)?
    {
        let noun = c.get(1).ok_or("policy")?.as_str();
        return p
            .by_noun
            .get(noun)
            .map(String::as_str)
            .ok_or("unsupported_detail");
    }
    let value = article.replace(&value, "")?;
    let mut words: Vec<_> = p.regex["HEAD_END"]
        .before(&value)?
        .split_whitespace()
        .collect();
    if words.last() == Some(&"painted") {
        words.pop();
    }
    let phrase = words.join(" ");
    if p.regex["ROLE"].full(&phrase)? {
        return Ok("JOB");
    }
    for (kind, pattern) in &p.non_objects {
        if pattern.full(&phrase)? {
            return Ok(kind);
        }
    }
    if lang == "es" {
        let mut idx = usize::from(matches!(
            words.first(),
            Some(
                &("un"
                    | "una"
                    | "mi"
                    | "tu"
                    | "su"
                    | "vuestro"
                    | "vuestra"
                    | "nuestro"
                    | "nuestra"
                    | "la"
                    | "el"
                    | "esa"
                    | "ese")
            )
        ));
        if matches!(
            words.get(idx),
            Some(&("gran" | "pequeña" | "pequeño" | "viejo" | "vieja"))
        ) {
            idx += 1;
        }
        return Ok(words
            .get(idx)
            .and_then(|w| p.by_noun.get(*w))
            .map_or("DETAIL", String::as_str));
    }
    let modified;
    if lang == "sv"
        && let Some(last) = words.last_mut()
    {
        let stem=rx!(r"^(?:hörn|tak|vinds?|botten|källar)(?=(?:lägenhet(?:en)?|fönst(?:er|ret))$)|^(?:mässings|silver|koppar|fick|skepps|hand)(?=kompass(?:en)?$)|^(?:altar|olje|vägg)(?=tavlan?$)|^(?:trä|motor|rodd|segel)(?=(?:snipa|båt)(?:n|en)?$)|^(?:båt|tåg|buss|flyg|teater|konsert)(?=biljett(?:en|erna)?$)|^(?:tält|bil|båt|lokal|cykel)(?=hyran?$)").replace(last,"")?;
        if rx!(r"[^\W\d_]{3,}buss(?:en)?").full(&stem)? {
            return Ok("VEHICLE");
        }
        modified=rx!(r"^(?:last|låd|transport|tävlings|tandem)(?=cykeln?$)|^(?:trä|plåt)(?=lådan?$)|^(?:ek|trä)(?=(?:bord|skåp)(?:et)?$)").replace(&stem,"")?;
        *last = &modified;
    }
    for length in [2, 1] {
        let noun = words[words.len().saturating_sub(length)..].join(" ");
        if let Some(kind) = p.by_noun.get(&noun) {
            return Ok(kind);
        }
    }
    Ok("DETAIL")
}

pub(crate) fn distinctive(p: &Policy, text: &str, lang: &str) -> Checked<Vec<Span>> {
    let mut spans = Vec::new();
    for opener in p.local("LUGGAGE", lang)?.groups(text)? {
        let all = whole(&opener)?;
        // In Swedish, "de" after a preposition is a plural article.
        // Check the previous word so repeated spaces cannot split the description.
        let mut start = all.end();
        let end = loop {
            let Some(hit) = p.local("END", lang)?.from(text, start)? else {
                break text.len();
            };
            if lang != "sv"
                || !hit.as_str().eq_ignore_ascii_case("de")
                || !matches!(
                    clean(
                        text[..hit.start()]
                            .split_whitespace()
                            .next_back()
                            .unwrap_or("")
                    )
                    .as_str(),
                    "med" | "av" | "på" | "i"
                )
            {
                break hit.start();
            }
            start = hit.end();
        };
        if p.regex["INSET"].match_at(text, end)?.is_some() {
            return Err("recognition");
        }
        let detail = text[all.end()..end].trim_end();
        if (2..=14).contains(&detail.split_whitespace().count())
            && (p.regex["SURFACE"].has(detail)?
                || opener.name("case").is_none()
                    && (p.regex["FEATURE"].has(detail)? || opener.name("design").is_some()))
            && !p.local("DAMAGE", lang)?.has(detail)?
        {
            spans.push(Span::new(all.start(), all.end() + detail.len(), "DETAIL"));
        }
    }
    for driven in p.local("DRIVEN", lang)?.groups(text)? {
        let item = field(&driven, "item")?;
        spans.push(Span::new(item.start(), item.end(), "DETAIL"));
    }
    for k in ["MARKED", "BRANDED", "DECORATED", "EQUIPMENT"] {
        for m in p.local(k, lang)?.all(text)? {
            spans.push(Span::new(m.start(), m.end(), "DETAIL"));
        }
    }
    Ok(spans)
}

/// Brand and its byte offset within the recognized object.
#[derive(Clone, Copy)]
pub(crate) struct Mark<'t> {
    pub value: &'t str,
    pub start: usize,
}

pub(crate) fn vehicle<'t>(
    p: &Policy,
    text: &'t str,
    s: Span,
    lang: &str,
) -> Checked<Option<Mark<'t>>> {
    for m in p.local("DRIVEN", lang)?.groups(text)? {
        let item = field(&m, "item")?;
        if (s.start, s.end) == (item.start(), item.end()) {
            let mark = field(&m, "mark")?;
            return Ok(Some(Mark {
                value: mark.as_str(),
                start: mark.start().checked_sub(s.start).ok_or("policy")?,
            }));
        }
    }
    Ok(None)
}

pub(crate) fn named_item<'t>(
    p: &Policy,
    text: &'t str,
    s: Span,
    lang: &str,
) -> Checked<Option<Mark<'t>>> {
    for rule in ["MARKED", "BRANDED"] {
        if let Some(m) = p.local(rule, lang)?.prefix_groups(s.source(text))? {
            let mark = field(&m, "mark")?;
            return Ok(Some(Mark {
                value: mark.as_str(),
                start: mark.start(),
            }));
        }
    }
    vehicle(p, text, s, lang)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::policy;

    #[test]
    fn preserve_head_nouns_and_actors() -> Checked<()> {
        let p = policy()?;
        for (source, lang, kind) in [
            (
                "my green suitcase with a brass compass in its handle",
                "en",
                "SUITCASE",
            ),
            ("the piano tuner", "en", "JOB"),
            ("the violin maker", "en", "JOB"),
            (
                "the coffee maker with a carved fin",
                "en",
                "KITCHEN_EQUIPMENT",
            ),
            ("min gröna resväska med en kompass", "sv", "SUITCASE"),
            ("mi maleta verde con una brújula", "es", "SUITCASE"),
            ("that brass owl", "en", "ORNAMENT"),
        ] {
            assert_eq!(detail_kind(p, source, lang)?, kind);
        }
        Ok(())
    }
}
