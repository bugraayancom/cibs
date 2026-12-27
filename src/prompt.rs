//! Çeviri yapan dil modellerine verilen istem: önceki cümleler ve sözlük.

use crate::config::{language_code, language_name};
use crate::engine::MtContext;

#[derive(Debug, Clone, PartialEq)]
pub struct Prompt {
    pub system: String,
    pub user: String,
}

/// `source`/`target` dil kodu ya da serbest dil adı olabilir.
pub fn translation(text: &str, source: Option<&str>, target: &str, context: &MtContext) -> Prompt {
    let name =
        |l: &str| language_code(l).map_or_else(|_| l.to_string(), |c| language_name(c).into());
    let target_name = name(target);
    let from = source.map_or_else(String::new, |s| format!("{} ", name(s)));

    let mut system = String::from(
        "You are a professional interpreter. Output ONLY the translation, with no \
         explanations, notes, or quotes. Keep every number and name exactly.",
    );
    if context.draft {
        system.push_str(
            " The text is an unfinished sentence: translate only what was said, \
             do not guess the rest.",
        );
    }
    let mut user = String::new();
    let terms: Vec<String> = source
        .iter()
        .flat_map(|s| {
            context
                .terms
                .iter()
                .filter_map(move |t| Some(format!("{} = {}", t.get(s)?, t.get(target)?)))
        })
        .collect();
    if !terms.is_empty() {
        user.push_str("Use these terms:\n");
        user.push_str(&terms.join("\n"));
        user.push_str("\n\n");
    }
    if !context.previous.is_empty() {
        user.push_str("Previous sentences, for context only (do not translate them):\n");
        for (s, t) in &context.previous {
            user.push_str(&format!("{s} => {t}\n"));
        }
        user.push('\n');
    }
    user.push_str(&format!(
        "Translate the following {from}text into {target_name}:\n\n{}",
        text.trim()
    ));
    Prompt { system, user }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glossary::Glossary;

    #[test]
    fn prompt_carries_terms_and_previous_sentences() {
        let g =
            Glossary::parse("tr\ten\nDışişleri Bakanlığı\tMinistry of Foreign Affairs").unwrap();
        let ctx = MtContext {
            previous: vec![("Merhaba.".into(), "Hello.".into())],
            terms: g.matches("Dışişleri Bakanlığından açıklama", "tr"),
            draft: false,
        };
        let p = translation("Dışişleri Bakanlığından açıklama", Some("tr"), "en", &ctx);
        assert!(p
            .user
            .contains("Dışişleri Bakanlığı = Ministry of Foreign Affairs"));
        assert!(p.user.contains("Merhaba. => Hello."));
        assert!(p.user.contains("Turkish text into English"));
        assert!(!p.system.contains("unfinished"));
    }
}
