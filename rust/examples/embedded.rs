//! Tiny Rust host using the library. This example only handles a fictional view.
#![forbid(unsafe_code)]
use anonymini::{Anonymizer, Outcome, Turn, View};
use std::{env, path::PathBuf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let base = PathBuf::from(env::var_os("ANONYMINI_BASE").ok_or("set ANONYMINI_BASE")?);
    let adapter = PathBuf::from(env::var_os("ANONYMINI_ADAPTER").ok_or("set ANONYMINI_ADAPTER")?);
    let runner = Anonymizer::load(base, adapter)?;
    let request = View {
        language: "en".into(),
        view: "shared".into(),
        turns: vec![
            Turn {
                speaker: "A".into(),
                text: "Mira Lind proposed a meeting in Stockholm.".into(),
            },
            Turn {
                speaker: "B".into(),
                text: "I can review the draft. I did not agree to it.".into(),
            },
            Turn {
                speaker: "A".into(),
                text: "Mira asked for a reply.".into(),
            },
        ],
    };
    match runner.review(&request) {
        Outcome::Review { turns } => {
            // A real host keeps the draft inside an authorized review boundary.
            // Do not print the text or treat a successful call as clearance.
            assert_eq!(turns.len(), 3);
            assert!(turns[0].text.contains("a larger city in Sweden"));
            assert!(turns[2].text.starts_with("[PERSON_1]"));
            assert!(turns[0].speaker == turns[2].speaker);
            assert!(turns[0].speaker != turns[1].speaker);
            println!("Fictional view ready for review ({} turns)", turns.len());
        }
        Outcome::Abstain { reason } => return Err(reason.into()),
    }
    Ok(())
}
