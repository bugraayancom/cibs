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
use crate::live::names::{correct, find, is_exonym, is_institution};

/// Tek terim: dil kodu → yazılış. Kişi adı gibi her dilde aynı kalan yazılış
/// `name` alanındadır.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Term {
    forms: BTreeMap<String, String>,
    name: Option<String>,
    /// Karşılığın yerini tutan başka yazılışlar: "VAT".
    also: Vec<(String, String)>,
    /// Kullanıcının değil, hazır listenin terimi.
    listed: bool,
}

impl Term {
    /// Hazır listedeki terim: dillere göre karşılıkları ve doğru sayılan
    /// öbür yazılışları.
    pub(crate) fn listed(
        forms: impl IntoIterator<Item = (String, String)>,
        also: Vec<(String, String)>,
    ) -> Self {
        Self {
            forms: forms.into_iter().collect(),
            name: None,
            also,
            listed: true,
        }
    }

    pub fn is_listed(&self) -> bool {
        self.listed
    }

    pub fn also<'a>(&'a self, lang: &'a str) -> impl Iterator<Item = &'a str> {
        self.also
            .iter()
            .filter(move |(l, _)| l == lang)
            .map(|(_, s)| s.as_str())
    }

    /// Verilen dildeki yazılış; o dil için verilmemişse adın kendisi.
    pub fn get(&self, lang: &str) -> Option<&str> {
        self.forms
            .get(lang)
            .or(self.name.as_ref())
            .map(String::as_str)
    }

    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Karşılığı verilmemiş kişi adı. Kurum adı ("... Bakanlığı") ve Türkçesi
    /// başka olan yer adı değildir: onların çevrilmesi doğrudur.
    pub fn person(&self) -> Option<&str> {
        self.name()
            .filter(|n| self.forms.is_empty() && !is_institution(n) && !is_exonym(n))
    }

    /// Bu dildeki karşılık elle mi verildi (yoksa ad olduğu gibi mi geçiyor)?
    pub fn is_translation(&self, lang: &str) -> bool {
        self.forms.contains_key(lang)
    }
}

/// Tanıma modeline verilecek en çok ad sayısı: uzun liste, söylenmemiş adların
/// metne sızma olasılığını artırır.
const MAX_SPELLINGS: usize = 200;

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
            .map(|line| Term {
                forms: langs
                    .iter()
                    .zip(line.split('\t'))
                    .filter(|(_, v)| !v.trim().is_empty())
                    .map(|(l, v)| (l.clone(), v.trim().to_string()))
                    .collect(),
                ..Term::default()
            })
            .filter(|t: &Term| !t.forms.is_empty())
            .collect();
        Ok(Self { terms })
    }

    /// Ekrana yapıştırılan ad ve terimleri ekler: her satırda (ya da virgülle
    /// ayrılmış) bir ad. `Sayıştay = Court of Accounts` biçimi İngilizce
    /// karşılık verir; `Sayıştay = ar: ديوان المحاسبة; ru: Счётная палата`
    /// dil dil. İlk satırı dil kodları olan sekmeli çizelge de yapıştırılabilir.
    pub fn with_names(&self, text: &str) -> Self {
        let mut out = self.clone();
        if text.lines().next().is_some_and(|l| l.contains('\t')) {
            if let Ok(table) = Self::parse(text) {
                out.terms.extend(table.terms);
                return out;
            }
        }
        for line in text.lines() {
            let entries: Vec<&str> = if line.contains('=') {
                vec![line]
            } else {
                line.split([',', ';', '\t']).collect()
            };
            for entry in entries {
                let (name, forms) = entry.split_once('=').unwrap_or((entry, ""));
                let name = name.trim();
                if name.chars().filter(|c| c.is_alphabetic()).count() < 2 {
                    continue;
                }
                let forms = forms
                    .split(';')
                    .map(|f| match f.split_once(':') {
                        Some((l, v)) if crate::config::language_code(l.trim()).is_ok() => {
                            (l.trim().to_lowercase(), v.trim())
                        }
                        _ => ("en".to_string(), f.trim()),
                    })
                    .filter(|(_, v)| !v.is_empty())
                    .map(|(l, v)| (l, v.to_string()))
                    .collect();
                let term = Term {
                    forms,
                    name: Some(name.to_string()),
                    ..Term::default()
                };
                if !out.terms.contains(&term) {
                    out.terms.push(term);
                }
            }
        }
        out
    }

    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    /// Tanıma modeline verilecek yazılışlar.
    pub fn spellings(&self, lang: &str) -> Vec<String> {
        self.terms
            .iter()
            .filter_map(|t| t.get(lang).map(str::to_string))
            .take(MAX_SPELLINGS)
            .collect()
    }

    /// Duyulduğu gibi yazılmış kişi ve yer adlarını listedeki yazılışa çevirir.
    pub fn correct(&self, text: &str, lang: &str) -> String {
        if !matches!(lang, "ru" | "ar" | "fa" | "zh" | "ja" | "ko") {
            let names: Vec<&str> = self
                .terms
                .iter()
                .filter_map(Term::name)
                .filter(|n| !is_institution(n))
                .collect();
            return correct(text, &names, lang);
        }
        text.to_string()
    }

    /// `text` içinde (ekli de olsa) geçen terimler: "Başkanlığının",
    /// "Başkanlığı" terimini bulur.
    ///
    /// Kişi adının yalnız soyadı söylendiyse o da bulunur; sıradan sözcükle
    /// karışmasın diye büyük harfle ve cümle içinde geçmesi gerekir.
    pub fn matches(&self, text: &str, lang: &str) -> Vec<Term> {
        let mut out: Vec<Term> = Vec::new();
        for term in &self.terms {
            let Some(full) = term.get(lang) else { continue };
            if find(text, full, lang).is_some() {
                out.push(term.clone());
                continue;
            }
            let Some((_, surname)) = term.person().and_then(|n| n.rsplit_once(' ')) else {
                continue;
            };
            let alone = surname.chars().count() >= 4
                && find(text, surname, lang)
                    .is_some_and(|(a, _)| a > 0 && text[a..].starts_with(char::is_uppercase));
            let surname = Term {
                name: Some(surname.to_string()),
                ..Term::default()
            };
            if alone && !out.contains(&surname) {
                out.push(surname);
            }
        }
        out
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
    fn pasted_names_and_given_translations() {
        let g = Glossary::default().with_names(
            "Hakan Fidan, Kaja Kallas\n\nSayıştay = Court of Accounts\nMGK = en: NSC; ar: مجلس الأمن\n",
        );
        assert_eq!(
            g.spellings("tr"),
            ["Hakan Fidan", "Kaja Kallas", "Sayıştay", "MGK"]
        );
        let m = g.matches("Sayıştay'ın ve Kallas'ın MGK'ya", "tr");
        assert_eq!(m.len(), 3);
        assert_eq!(m[0].name(), Some("Kallas")); // yalnız soyadı
        assert_eq!(m[1].get("en"), Some("Court of Accounts"));
        assert_eq!(m[1].get("de"), Some("Sayıştay"));
        assert_eq!(m[2].get("ar"), Some("مجلس الأمن"));
        let table = Glossary::default().with_names("tr\ten\nAnkara\tAnkara");
        assert_eq!(table.spellings("en"), ["Ankara"]);
    }

    #[test]
    fn rejects_bad_header() {
        assert!(Glossary::parse("terim\tkarşılık\nx\ty").is_err());
        assert!(Glossary::parse("").unwrap().is_empty());
    }
}
