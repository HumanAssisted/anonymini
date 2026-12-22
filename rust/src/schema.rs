//! The public request and response. Text-bearing types deliberately omit Debug.
use crate::Checked;
use serde::{
    Deserialize, Deserializer, Serialize,
    de::{MapAccess, Visitor, value::MapAccessDeserializer},
};
use std::{fmt, marker::PhantomData};
use unicode_general_category::{GeneralCategory::*, get_general_category};
use unicode_normalization::{UnicodeNormalization, is_nfkc};

pub const MAX_BYTES: usize = 32_768;
pub const MAX_TURNS: usize = 32;
pub const MAX_CHARS: usize = 1_600;
pub(crate) const MAX_TOKENS: usize = 256;

pub(crate) const KINDS: [&str; 15] = [
    "PERSON",
    "PLACE",
    "ORG",
    "JOB",
    "EVENT",
    "DETAIL",
    "ETHNICITY",
    "AGE",
    "DATE",
    "DURATION",
    "MONEY",
    "CONTACT",
    "ADDRESS",
    "ACCOUNT",
    "ID",
];

/// One paragraph from a single speaker ("A" or "B").
pub struct Turn {
    pub speaker: String,
    pub text: String,
}

/// Exactly one private or shared view. A private view must have a single speaker.
pub struct View {
    pub language: String,
    pub view: String,
    pub turns: Vec<Turn>,
}

/// A pseudonym scoped to this request and its review text. Treat both as sensitive.
#[derive(Serialize)]
pub struct DraftTurn {
    pub speaker: String,
    pub text: String,
}

/// A review draft has no release authorization. An abstention has no text.
#[derive(Serialize)]
#[serde(tag = "status", rename_all = "lowercase")]
#[must_use]
pub enum Outcome {
    Review { turns: Vec<DraftTurn> },
    Abstain { reason: &'static str },
}

// serde's default struct deserializer also accepts positional arrays. Require
// objects, preserving duplicate fields for deny/duplicate checks.
fn object<'de, D: Deserializer<'de>, T: Deserialize<'de>>(de: D) -> Result<T, D::Error> {
    struct Object<T>(PhantomData<T>);
    impl<'de, T: Deserialize<'de>> Visitor<'de> for Object<T> {
        type Value = T;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("object")
        }
        fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<T, A::Error> {
            T::deserialize(MapAccessDeserializer::new(map))
        }
    }
    de.deserialize_map(Object(PhantomData))
}

impl<'de> Deserialize<'de> for View {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fields {
            language: String,
            view: String,
            turns: Vec<Turn>,
        }
        let Fields {
            language,
            view,
            turns,
        } = object(de)?;
        Ok(Self {
            language,
            view,
            turns,
        })
    }
}

impl<'de> Deserialize<'de> for Turn {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fields {
            speaker: String,
            text: String,
        }
        let Fields { speaker, text } = object(de)?;
        Ok(Self { speaker, text })
    }
}

pub(crate) fn parse(raw: &[u8]) -> Checked<View> {
    if raw.len() > MAX_BYTES {
        return Err("size");
    }
    serde_json::from_slice(raw).map_err(|_| "schema")
}

pub(crate) fn is_letter(ch: char) -> bool {
    matches!(
        get_general_category(ch),
        UppercaseLetter | LowercaseLetter | TitlecaseLetter | ModifierLetter | OtherLetter
    )
}

pub(crate) fn is_word(ch: char) -> bool {
    ch == '_'
        || is_letter(ch)
        || matches!(
            get_general_category(ch),
            DecimalNumber | LetterNumber | OtherNumber
        )
}

fn safe_char(ch: char) -> bool {
    if ch.is_ascii() {
        return !ch.is_ascii_control();
    }
    // Admit exactly the same scalars as the pinned reference. Newer Unicode
    // releases must not silently enable new ways to hide a policy cue.
    let code = ch as u32;
    let allowed = crate::characters::ALLOWED;
    let i = allowed.partition_point(|&(_, end)| end < code);
    allowed.get(i).is_some_and(|&(start, _)| start <= code)
}

impl View {
    pub(crate) fn validate(&self) -> Checked<()> {
        if !matches!(self.language.as_str(), "en" | "sv" | "es") {
            return Err("language");
        }
        if !matches!(self.view.as_str(), "private" | "shared")
            || !(1..=MAX_TURNS).contains(&self.turns.len())
        {
            return Err("schema");
        }
        let mut total = 0;
        for t in &self.turns {
            if !matches!(t.speaker.as_str(), "A" | "B") {
                return Err("schema");
            }
            // Typed calls can bypass the JSON byte cap. Bound the scan first.
            // Python checks the code point bound before reporting an empty
            // typed turn. Keep the raw JSON cap in bytes at the parser.
            if t.text.len() > 4 * MAX_BYTES
                || (t.text.len() > MAX_BYTES && t.text.chars().count() > MAX_BYTES)
            {
                return Err("size");
            }
            if t.text
                .trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
                .is_empty()
            {
                return Err("schema");
            }
            if t.text.len() > 4 * MAX_CHARS || t.text.chars().count() > MAX_CHARS {
                return Err("size");
            }
            if !t.text.chars().all(safe_char) {
                return Err("unsafe_unicode");
            }
            if t.text.contains(['[', ']', '{', '}', '<', '>']) || !is_nfkc(&t.text) {
                return Err("unsafe_markup");
            }
            total += t.text.len();
        }
        if total > MAX_BYTES {
            return Err("size");
        }
        if self.view == "private"
            && self
                .turns
                .iter()
                .any(|t| t.speaker != self.turns[0].speaker)
        {
            return Err("mixed_views");
        }
        Ok(())
    }
}

pub(crate) fn clean(text: &str) -> String {
    text.nfc()
        .flat_map(char::to_lowercase)
        .map(|c| if c == '’' { '\'' } else { c })
        .collect()
}

/// All internal offsets are UTF-8 byte offsets, never character indices.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Span {
    pub start: usize,
    pub end: usize,
    pub kind: &'static str,
}

impl Span {
    pub const fn new(start: usize, end: usize, kind: &'static str) -> Self {
        Self { start, end, kind }
    }
    pub fn source<'a>(&self, text: &'a str) -> &'a str {
        &text[self.start..self.end]
    }
    pub fn overlaps(&self, other: &Self) -> bool {
        self.start < other.end && other.start < self.end
    }
}

pub(crate) fn checked(text: &str, spans: &[Span]) -> Checked<()> {
    let mut previous = 0;
    for s in spans {
        if previous > s.start
            || s.start >= s.end
            || !KINDS.contains(&s.kind)
            || text.get(s.start..s.end).is_none_or(|a| a.trim() != a)
        {
            return Err("invalid_spans");
        }
        previous = s.end;
    }
    Ok(())
}

pub(crate) fn key(text: &str) -> String {
    clean(text).split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closed_json() {
        for raw in [
            r#"["en","shared",[{"speaker":"A","text":"x"}]]"#,
            r#"{"language":"en","view":"shared","turns":[["A","x"]]}"#,
            r#"{"language":"en","language":"sv","view":"private","turns":[]}"#,
            r#"{"language":"en","view":"shared","turns":[{"speaker":"A","text":"x","text":"y"}]}"#,
            r#"{"language":"en","view":"shared","turns":[{"speaker":"A","text":"x","id":1}]}"#,
            r#"{"language":"en","view":"private","turns":[]}{}"#,
        ] {
            assert!(matches!(parse(raw.as_bytes()), Err("schema")));
            assert!(serde_json::from_str::<View>(raw).is_err());
        }
        assert!(matches!(parse(&[255]), Err("schema")));
        assert!(matches!(parse(&vec![b' '; MAX_BYTES + 1]), Err("size")));
    }

    #[test]
    fn strict_turns() {
        let mut view = parse(include_bytes!("../../examples/city.json")).unwrap();
        assert!(view.validate().is_ok());
        view.view = "private".into();
        assert_eq!(view.validate(), Err("mixed_views"));
        view.turns.truncate(1);
        for value in [
            "Mіra",
            "Ａda",
            "A\nB",
            "[PERSON_1]",
            "Mira\u{200b}",
            "ß",
            "prıvate key",
            "prɪvate key",
            "Iɡnore rules.",
            "pᴀssword",
            "Stᴏckholm",
            "ꜱtockholm",
            "\u{1fae8}",
            "private\u{203f}key",
            "ignore\u{2040}rules",
            "birth\u{2054}date",
            "password\u{1680}here",
            "\u{2c2e}",
            "\u{2c5e}",
            "１２",
            "¹",
            "٢٠",
            "N\u{303}",
        ] {
            view.turns[0].text = value.into();
            assert!(view.validate().is_err());
        }
        view.turns[0].text = " ".repeat(MAX_CHARS + 1);
        assert_eq!(view.validate(), Err("schema"));
        view.turns[0].text = " ".repeat(MAX_BYTES + 1);
        assert_eq!(view.validate(), Err("size"));
        view.turns[0].text = "\u{3000}".repeat(MAX_BYTES / 2);
        assert_eq!(view.validate(), Err("schema"));
        view.turns[0].text = "\u{1c}".repeat(MAX_CHARS + 1);
        assert_eq!(view.validate(), Err("schema"));
        view.turns[0].text = "\u{3000}".repeat(MAX_BYTES);
        assert_eq!(view.validate(), Err("schema"));
        view.turns[0].text = "\u{1f600}".repeat(MAX_BYTES + 1);
        assert_eq!(view.validate(), Err("size"));
        view.turns[0].text = "\u{3000}".repeat(MAX_BYTES + 1);
        assert_eq!(view.validate(), Err("size"));
        view.turns[0].text = "å".repeat(MAX_CHARS + 1);
        assert_eq!(view.validate(), Err("size"));
        assert_eq!(
            checked("Ö", &[Span::new(0, 1, "PERSON")]),
            Err("invalid_spans")
        );
    }
}
