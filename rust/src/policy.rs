//! Build a fixed vocabulary and bounded matchers once for the process. Input
//! never becomes a regex. A matching error is an abstention, never "no match".
use crate::{Checked, schema::KINDS};
use fancy_regex::{Captures, Match, Regex, RegexBuilder, RegexInput};
use serde::Deserialize;
use std::{
    collections::{HashMap, HashSet},
    sync::OnceLock,
};

type Map<T> = HashMap<String, T>;
type Set = HashSet<String>;
pub(crate) type Groups<'a> = Captures<'a, str>;

#[derive(Deserialize)]
#[serde(untagged)]
enum Source {
    Plain(String),
    Indexed([String; 2]),
}

#[derive(Deserialize)]
#[serde(try_from = "Source")]
pub(crate) struct Pattern {
    regex: Regex,
    probe: Option<Regex>,
    anchored: OnceLock<Checked<Regex>>,
    prefix: OnceLock<Checked<Regex>>,
}

fn compile(source: &str) -> Checked<Regex> {
    RegexBuilder::new(source)
        .backtrack_limit(250_000)
        .delegate_size_limit(8 << 20)
        .delegate_dfa_size_limit(1 << 20)
        .build()
        .map_err(|_e| {
            #[cfg(test)]
            eprintln!("invalid built-in pattern: {_e}");
            "policy"
        })
}

impl TryFrom<Source> for Pattern {
    type Error = &'static str;
    fn try_from(source: Source) -> Checked<Self> {
        match source {
            Source::Plain(s) => Self::new(&s),
            Source::Indexed([s, probe]) => {
                let mut result = Self::new(&s)?;
                result.probe = Some(compile(&probe)?);
                Ok(result)
            }
        }
    }
}

impl Pattern {
    pub(crate) fn new(source: &str) -> Checked<Self> {
        Ok(Self {
            regex: compile(source)?,
            probe: None,
            anchored: OnceLock::new(),
            prefix: OnceLock::new(),
        })
    }

    fn entire(&self) -> Checked<&Regex> {
        self.anchored
            .get_or_init(|| compile(&format!(r"\A(?:{})\z", self.regex.as_str())))
            .as_ref()
            .map_err(|&e| e)
    }

    /// A regular superset can skip unrelated text in a long view. Keep the
    /// full haystack for anchors, lookarounds, word boundaries and offsets.
    /// A failed candidate can overlap the next one, so advance one scalar.
    fn next<'t>(&self, text: &'t str, mut pos: usize) -> Checked<Option<Groups<'t>>> {
        let probe = self.probe.as_ref().ok_or("policy")?;
        while pos < text.len() {
            let Some(candidate) = probe
                .find_from_pos(text, pos)
                .map_err(|_| "pattern_limit")?
            else {
                break;
            };
            let start = candidate.start();
            if let Some(hit) = self.match_at(text, start)? {
                let matched = whole(&hit)?;
                if matched.start() != start || matched.end() <= start {
                    return Err("policy");
                }
                return Ok(Some(hit));
            }
            pos = start + text[start..].chars().next().ok_or("policy")?.len_utf8();
        }
        Ok(None)
    }

    pub(crate) fn has(&self, text: &str) -> Checked<bool> {
        if self.probe.is_some() {
            return Ok(self.next(text, 0)?.is_some());
        }
        self.regex.is_match(text).map_err(|_| "pattern_limit")
    }

    fn at_start(&self) -> Checked<&Regex> {
        self.prefix
            .get_or_init(|| compile(&format!(r"\A(?:{})", self.regex.as_str())))
            .as_ref()
            .map_err(|&e| e)
    }

    pub(crate) fn prefix_groups<'t>(&self, text: &'t str) -> Checked<Option<Groups<'t>>> {
        self.at_start()?.captures(text).map_err(|_| "pattern_limit")
    }

    pub(crate) fn begins(&self, text: &str) -> Checked<bool> {
        self.at_start()?.is_match(text).map_err(|_| "pattern_limit")
    }

    pub(crate) fn full(&self, text: &str) -> Checked<bool> {
        self.entire()?.is_match(text).map_err(|_| "pattern_limit")
    }

    pub(crate) fn find<'t>(&self, text: &'t str) -> Checked<Option<Match<'t>>> {
        self.regex.find(text).map_err(|_| "pattern_limit")
    }

    pub(crate) fn from<'t>(&self, text: &'t str, pos: usize) -> Checked<Option<Match<'t>>> {
        self.regex
            .find_from_pos(text, pos)
            .map_err(|_| "pattern_limit")
    }

    /// Like Python's match(text, pos). Keep preceding text available to lookbehind.
    pub(crate) fn match_at<'t>(&self, text: &'t str, pos: usize) -> Checked<Option<Groups<'t>>> {
        let input = RegexInput::new(text).from_pos(pos).anchored(true);
        self.regex
            .captures_input(input)
            .map_err(|_| "pattern_limit")
    }

    pub(crate) fn all<'t>(&self, text: &'t str) -> Checked<Vec<Match<'t>>> {
        self.regex
            .find_iter(text)
            .collect::<Result<_, _>>()
            .map_err(|_| "pattern_limit")
    }

    pub(crate) fn captures<'t>(&self, text: &'t str) -> Checked<Option<Groups<'t>>> {
        self.regex.captures(text).map_err(|_| "pattern_limit")
    }

    pub(crate) fn exact<'t>(&self, text: &'t str) -> Checked<Option<Groups<'t>>> {
        self.entire()?.captures(text).map_err(|_| "pattern_limit")
    }

    pub(crate) fn groups<'t>(&self, text: &'t str) -> Checked<Vec<Groups<'t>>> {
        if self.probe.is_some() {
            let mut groups = Vec::new();
            let mut pos = 0;
            while let Some(hit) = self.next(text, pos)? {
                pos = whole(&hit)?.end();
                groups.push(hit);
            }
            return Ok(groups);
        }
        self.regex
            .captures_iter(text)
            .collect::<Result<_, _>>()
            .map_err(|_| "pattern_limit")
    }

    pub(crate) fn replace(&self, text: &str, replacement: &str) -> Checked<String> {
        if self.probe.is_some() {
            if replacement.contains('$') {
                return Err("policy");
            }
            let mut out = String::with_capacity(text.len());
            let mut pos = 0;
            while let Some(hit) = self.next(text, pos)? {
                let m = whole(&hit)?;
                out.push_str(&text[pos..m.start()]);
                out.push_str(replacement);
                pos = m.end();
            }
            out.push_str(&text[pos..]);
            return Ok(out);
        }
        self.regex
            .try_replacen(text, 0, replacement)
            .map(|s| s.into_owned())
            .map_err(|_| "pattern_limit")
    }

    pub(crate) fn before<'t>(&self, text: &'t str) -> Checked<&'t str> {
        Ok(&text[..self.find(text)?.map_or(text.len(), |m| m.start())])
    }
}

/// Only literals can use this helper. Avoid any process-wide cache keyed by text.
macro_rules! rx {
    ($literal:literal) => {{
        static COMPILED: std::sync::OnceLock<$crate::Checked<$crate::policy::Pattern>> =
            std::sync::OnceLock::new();
        COMPILED
            .get_or_init(|| $crate::policy::Pattern::new($literal))
            .as_ref()
            .map_err(|&e| e)?
    }};
}
pub(crate) use rx;

pub(crate) fn whole<'t>(groups: &Groups<'t>) -> Checked<Match<'t>> {
    groups.get(0).ok_or("policy")
}
pub(crate) fn field<'t>(groups: &Groups<'t>, name: &str) -> Checked<Match<'t>> {
    groups.name(name).ok_or("policy")
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Policy {
    kinds: Vec<String>,
    pub regex: Map<Pattern>,
    pub localized: Map<Map<Pattern>>,
    pub seeds: Vec<(usize, Pattern, Option<Pattern>)>,
    pub ages: Map<u32>,
    pub city: Map<String>,
    pub context_places: Set,
    pub sv_local_genitives: Set,
    pub district: Map<String>,
    pub country_names: Set,
    pub countries: Map<[String; 3]>,
    pub months: [String; 12],
    pub non_names: Set,
    pub events: Set,
    pub workplaces: Set,
    pub by_noun: Map<String>,
    pub nouns: Set,
    pub activities: Vec<(String, Pattern)>,
    pub non_objects: Vec<(String, Pattern)>,
    pub general: Map<Set>,
    pub indefinite: Set,
    pub articles: Set,
    pub hardware: Set,
    pub bands: [String; 10],
    pub families: Map<Set>,
    pub units: Map<String>,
    pub scales: Map<u64>,
    pub words: Map<u64>,
    pub spanish_city: Map<String>,
    pub city_aliases: Map<String>,
    pub phrases: Map<[String; 3]>,
    pub function_words: Set,
    pub prefixes: Set,
    pub damage_words: Map<Set>,
}

impl Policy {
    pub fn local(&self, key: &str, language: &str) -> Checked<&Pattern> {
        self.localized
            .get(key)
            .and_then(|langs| langs.get(language))
            .ok_or("policy")
    }

    fn parse() -> Checked<Self> {
        let policy: Self = serde_json::from_str(include_str!("policy.json")).map_err(|_e| {
            #[cfg(test)]
            eprintln!("invalid policy: {_e}");
            "policy"
        })?;
        if policy.kinds != KINDS || policy.seeds.iter().any(|(k, _, _)| *k >= KINDS.len()) {
            return Err("policy");
        }
        policy.validate_tables()?;
        Ok(policy)
    }

    // These tables are compiled into the binary. Validate the relationships
    // used by direct indexing before accepting any text.
    fn validate_tables(&self) -> Checked<()> {
        const RULES: &str =
            "AMBIGUOUS_PREPOSITION ATTACHED_DETAIL ATTACHED_QUOTE BARE_REPLY BIRTH_CALENDAR BIRTH_CUE BIRTH_DATE
            CLAUSE CLAUSE_START LOCAL_TAIL EN_HOLDER NAME_QUOTE QUOTED_ACTOR ES_POSSESSOR CLEAR_TIME CONNECTOR CRAFT CURRENCY DAMAGE_CLAUSE DAMAGE_TAIL
            DANGLING DIRECT_REQUEST DISCLOSURE_REQUEST DURATION_RANGE DURATION_ID EN_NAME PRODUCT_LITERAL SV_WEATHER ES_QUANTITY_LEAD ES_COUNT_NOUN ES_USE ES_USE_LEAD ES_USE_ACTOR ES_USE_PRONOUN ES_COMPOUND FACT_PREFIX FALSE_SCALE FARM_BUILDING FEATURE FOOD_ACTOR
            GROUP GROUPED_PRICE GROUPS HANS_OWNERS HANS_SUBJECT HAS_ARTICLE HEAD_END IDENTIFIER IDENTIFIER_HEAD
            IDENTIFIER_TAIL INJECTION INSET LABEL MAY_DATE MINOR MINOR_SHORT MULTIPLIER
            EN_DUAL EN_CALENDAR EN_ADDRESS EN_REPORTS EN_TRANSFER EN_RECIPIENT EN_MONTH_USE EN_QUERY EN_REQUEST FAMILY_NAME FAMILY_LEAD NAME_GAP NAME_INTRO NAME_PART NOT_YET_ADULT NUMERIC OBFUSCATED ORIGIN_WORD ORNAMENT
            OWNER PARTIAL PARTIAL_DESCRIPTION PERSON_VERB POLICY PRECEDING_OWNER PREFIX
            PRODUCT_HEAD PRODUCT_MODIFIER PROPER PROTECTED QUOTED RANGE RANGE_LINK RARE
            RELATIVE_LINK RELATIVE_VERB REPUTATION REQUEST_LITERAL RESIDUAL ROLE SELF_DESCRIPTION
            STORY_CUE STORY_REPLACED STREET_COMMA SUFFIX SURFACE SV_AREA_NOUN SV_COMPOUND
            SV_DEFINITE SV_GENITIVE SV_PRE_MODIFIER SWEDISH_BUSINESS SWEDISH_POSSESSION
            SWEDISH_SUBJECT TRAIT_LEAD TRAIT_DESCRIPTOR TRAIT_END TRADE_AT_WORKPLACE TRAILING_SCALE MONETARY_RATE UNIT_TAIL UNSAFE_STORY WRITTEN_AGE";
        const LOCALIZED: &str =
            "AFTER AFTER_OWNER BRANDED BRAND_TAIL CLAIM_INTRO CLAIM_LEAD COLOR CUSTODY DAMAGE DECORATED DRIVEN ELLIPSIS END EQUIPMENT EXHIBIT
            FEATURE_CUE FOOD_USE ITEM_REFERENCE IMPERATIVE ITEM_USE LANGUAGE_USE LUGGAGE MODIFIER OCCASIONS
            OPENERS LOCAL_CONTEXT ACTOR_CUE ACTOR_TAIL PLACE_BEFORE DIRECT_ACTOR QUALIFIER REF SECOND_GENDER TRADES TRAIT_SUBJECT TRAIT_LINK";
        if RULES.split_whitespace().count() != self.regex.len()
            || LOCALIZED.split_whitespace().count() != self.localized.len()
            || RULES
                .split_whitespace()
                .any(|name| !self.regex.contains_key(name))
            || LOCALIZED
                .split_whitespace()
                .any(|name| !self.localized.contains_key(name))
            || ["en", "es", "sv"]
                .iter()
                .any(|&lang| !self.damage_words.contains_key(lang))
            || ["area", "broad", "city", "district"]
                .iter()
                .any(|&name| !self.phrases.contains_key(name))
            || ["dollar", "krona"]
                .iter()
                .any(|&name| !self.families.contains_key(name))
            || self
                .city
                .values()
                .any(|region| !self.countries.contains_key(region))
        {
            return Err("policy");
        }
        for (name, patterns) in &self.localized {
            let languages: &[&str] = match name.as_str() {
                "IMPERATIVE" | "TRAIT_LINK" | "TRAIT_SUBJECT" => &["en", "sv"],
                "MODIFIER" | "SECOND_GENDER" | "AFTER_OWNER" => &["es", "sv"],
                _ => &["en", "es", "sv"],
            };
            if patterns.len() != languages.len()
                || languages.iter().any(|&lang| !patterns.contains_key(lang))
            {
                return Err("policy");
            }
        }
        Ok(())
    }
}

pub(crate) fn policy() -> Checked<&'static Policy> {
    static POLICY: OnceLock<Checked<Policy>> = OnceLock::new();
    POLICY.get_or_init(Policy::parse).as_ref().map_err(|&e| e)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchored_origin_check_preserves_lookbehind_and_ignores_future_matches() -> Checked<()> {
        let pattern = Pattern::new(r"(?<=é )Swedish")?;
        let text = "é Swedish";
        assert!(pattern.match_at(text, 0)?.is_none());
        assert_eq!(
            whole(&pattern.match_at(text, "é ".len())?.unwrap())?.as_str(),
            "Swedish"
        );
        let long = format!("a suitcase Swedish{}end.", " ".repeat(800));
        let origin = policy()?
            .seeds
            .iter()
            .find(|(kind, rule, _)| {
                KINDS[*kind] == "DETAIL"
                    && rule.has("Swedish vendor") == Ok(true)
                    && rule.has("Swedish food") == Ok(false)
            })
            .ok_or("missing origin rule")?;
        assert!(origin.1.match_at(&long, 2)?.is_none());
        Ok(())
    }

    #[test]
    fn reject_incomplete_tables_before_serving_text() -> Checked<()> {
        let mut p = Policy::parse()?;
        for key in ["PROPER", "ES_USE_LEAD"] {
            let pattern = p.regex.remove(key).ok_or("fixture")?;
            p.regex.insert("unexpected".into(), pattern);
            assert_eq!(p.validate_tables(), Err("policy"));
            let pattern = p.regex.remove("unexpected").ok_or("fixture")?;
            p.regex.insert(key.into(), pattern);
        }
        let label = p.countries.remove("sweden").ok_or("fixture")?;
        assert_eq!(p.validate_tables(), Err("policy"));
        p.countries.insert("sweden".into(), label);
        p.validate_tables()?;
        p.localized
            .get_mut("OPENERS")
            .ok_or("fixture")?
            .remove("sv");
        assert_eq!(p.validate_tables(), Err("policy"));
        Ok(())
    }

    #[test]
    fn compile_policy_and_language_tables() -> Checked<()> {
        let p = policy()?;
        assert_eq!(p.seeds.len(), 81);
        assert!(p.seeds.iter().any(|(kind, rule, _)| {
            KINDS[*kind] == "EVENT" && rule.full("la Feria de los Faroles").unwrap_or(false)
        }));
        assert!(p.regex["FAMILY_NAME"].full("jan van den berg")?);
        assert!(!p.regex["FAMILY_NAME"].full("van den berg")?);
        assert!(p.regex["NAME_GAP"].full(" van den ")?);
        assert!(p.local("ITEM_USE", "sv")?.has("Min TV har gått sönder.")?);
        assert!(p.seeds.iter().any(|(kind, rule, _)| {
            KINDS[*kind] == "DATE" && rule.full("Black Friday").unwrap_or(false)
        }));
        assert!(p.local("TRAIT_LINK", "es").is_err());
        assert!(p.local("TRAIT_LINK", "sv")?.full(" år gammal och ")?);
        assert!(p.local("TRAIT_SUBJECT", "en")?.has("My brother is ")?);
        assert_eq!(
            p.seeds
                .iter()
                .filter(|(kind, _, _)| KINDS[*kind] == "PLACE")
                .count(),
            10
        );
        assert!(p.regex["SV_GENITIVE"].has("Stockholms hamn")?);
        assert!(!p.regex["SV_GENITIVE"].has("Anna Lunds bil")?);
        assert!(p.seeds.iter().any(|(kind, rule, _)| {
            KINDS[*kind] == "ETHNICITY" && rule.has("mi etnia es Azura").unwrap_or(false)
        }));
        assert_eq!(
            p.seeds
                .iter()
                .filter(|(_, _, guard)| guard.is_some())
                .count(),
            2
        );
        assert!(p.local("IMPERATIVE", "es").is_err());
        assert!(!p.local("BRAND_TAIL", "en")?.begins(" reduced the price")?);
        assert!(p.local("BRAND_TAIL", "en")?.begins(" red with stripes")?);
        assert!(p.regex["PROPER"].has("Mira")?);
        // English references always use "the" and the colour expression
        // ends in "one". Only Spanish and Swedish need these two tables.
        assert!(p.local("SECOND_GENDER", "sv")?.has("bordet")?);
        assert!(p.local("SECOND_GENDER", "es")?.has("estuche")?);
        assert!(p.local("MODIFIER", "sv")?.begins(" färgen")?);
        assert!(p.local("MODIFIER", "es")?.begins(" camisa")?);
        // Exercise both lazy anchor variants without making startup pay
        // for forms that typical requests never use.
        for pattern in p
            .regex
            .values()
            .chain(p.localized.values().flat_map(|table| table.values()))
        {
            pattern.entire()?;
            pattern.at_start()?;
        }
        assert!(p.regex["GROUPS"].full("1,200,300")?);
        assert!(!p.regex["GROUPS"].full("1,200.300")?);
        Ok(())
    }
}
