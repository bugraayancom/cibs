//! Terim ve ad sözlüğü: "bu ad böyle yazılır, şu terim şöyle çevrilir".
//!
//! Dosya biçimi sekmeyle ayrılmış metindir. İlk satır dil kodlarıdır, sonraki
//! her satır bir terimdir; boş hücre "çevirisi verilmedi" demektir:
//!
//! ```text
//! tr	en	ar
//! İletişim Başkanlığı	Directorate of Communications	رئاسة الاتصالات
//! ```

use std::collections::BTreeMap;
use std::path::Path;

use crate::error::{Error, Result};
use crate::live::text::normalize;

/// Tek terim: dil kodu → yazılış.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Term(pub BTreeMap<String, String>);

impl Term {
    pub fn get(&self, lang: &str) -> Option<&str> {
        self.0.get(lang).map(String::as_str)
    }
}

#[derive(Debug, Clone, Default)]
pub struct Glossary {
    terms: Vec<Term>,
}

impl Glossary {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| Error::io(path, e))?;
        Self::parse(&text)
    }

    pub fn parse(text: &str) -> Result<Self> {
        let mut lines = text
            .trim_start_matches('\u{feff}')
            .lines()
            .filter(|l| !l.trim().is_empty() && !l.starts_with('#'));
        let Some(header) = lines.next() else {
            return Ok(Self::default());
        };
        let langs: Vec<String> = header
            .split('\t')
            .map(|s| s.trim().to_lowercase())
            .collect();
        for l in &langs {
            crate::config::language_code(l).map_err(|_| {
                Error::Config(format!("sözlüğün ilk satırında bilinmeyen dil kodu: {l:?}"))
            })?;
        }
        let terms = lines
            .map(|line| {
                Term(
                    langs
                        .iter()
                        .zip(line.split('\t'))
                        .filter(|(_, v)| !v.trim().is_empty())
                        .map(|(l, v)| (l.clone(), v.trim().to_string()))
                        .collect(),
                )
            })
            .filter(|t: &Term| !t.0.is_empty())
            .collect();
        Ok(Self { terms })
    }

    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    /// Tanıma modeline verilecek yazılışlar.
    pub fn spellings(&self, lang: &str) -> Vec<String> {
        self.terms
            .iter()
            .filter_map(|t| t.get(lang).map(str::to_string))
            .collect()
    }

    /// `text` içinde geçen terimler. Türkçe ekler için baş eşleşmesi yeter:
    /// "Başkanlığının", "Başkanlığı" terimini bulur.
    pub fn matches(&self, text: &str, lang: &str) -> Vec<Term> {
        let words: Vec<String> = text.split_whitespace().map(normalize).collect();
        self.terms
            .iter()
            .filter(|t| {
                let Some(term) = t.get(lang) else {
                    return false;
                };
                let term: Vec<String> = term.split_whitespace().map(normalize).collect();
                let Some((last, init)) = term.split_last() else {
                    return false;
                };
                words.windows(term.len()).any(|w| {
                    w[..init.len()] == *init
                        && w[init.len()].starts_with(last.as_str())
                        && !last.is_empty()
                })
            })
            .cloned()
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: &str = "tr\ten\tar\nİletişim Başkanlığı\tDirectorate of Communications\t\n# not\nAnkara\tAnkara\tأنقرة\n";

    #[test]
    fn finds_inflected_turkish_terms() {
        let g = Glossary::parse(G).unwrap();
        let m = g.matches("Bugün İletişim Başkanlığının açıklamasına göre", "tr");
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].get("en"), Some("Directorate of Communications"));
        assert_eq!(m[0].get("ar"), None);
        assert!(g.matches("İletişim kuruldu", "tr").is_empty());
        assert_eq!(g.spellings("ar"), vec!["أنقرة"]);
    }

    #[test]
    fn rejects_bad_header() {
        assert!(Glossary::parse("terim\tkarşılık\nx\ty").is_err());
        assert!(Glossary::parse("").unwrap().is_empty());
    }
}
