//! Türkiye'nin yer adları, kurumları ve kısaltmaları: il ve ilçeler, akarsu,
//! baraj ve dağlar, bakanlık ve kurumlar, "KDV" gibi terimler. Kullanıcının
//! listesi olmasa da bu adlar çeviride sıradan sözcük gibi çevrilmez.
//!
//! Liste (`yerler.tsv`) açık verilerden üretilmiştir; kaynağı başında yazar.
//! "Uşak", "Ordu", "Van" gibi hem ad hem sözcük olanlar (`*`) cümle başında,
//! "Genç", "Kale", "Çay" gibi ilçeler (`**`) her yerde, ancak eki ya da ardından
//! gelen sözcük ("ilçesi", "Belediyesi") yer olduklarını gösterirse ad sayılır.

use std::collections::HashMap;
use std::sync::LazyLock;

use regex::Regex;

use super::names::is_suffix;
use super::numex::re;
use super::text::normalize;
use crate::glossary::{Glossary, Term};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Province,
    /// İlçe.
    Town,
    /// Birden çok sözcüklü coğrafya ya da kurum adı.
    Name,
    Abbreviation,
}

struct Entry {
    kind: Kind,
    /// Sıradan bir sözcükle aynı yazılıyor.
    ambiguous: bool,
    /// Ad olarak sözcük anlamından çok daha seyrek.
    rare: bool,
    /// Normalize edilmiş sözcükleri.
    words: Vec<String>,
    term: Term,
}

static LIST: LazyLock<HashMap<String, Vec<Entry>>> = LazyLock::new(|| {
    const LANGS: [&str; 6] = ["tr", "en", "de", "ru", "ar", "fa"];
    let mut out: HashMap<String, Vec<Entry>> = HashMap::new();
    for line in include_str!("yerler.tsv").lines() {
        if line.starts_with('#') || line.is_empty() {
            continue;
        }
        let mut cells = line.split('\t');
        let kind = cells.next().unwrap_or("");
        let cells: Vec<&str> = cells.collect();
        let Some(&name) = cells.first() else { continue };
        let words: Vec<String> = split(name).iter().map(|w| normalize(w.2)).collect();
        let Some(first) = words.first().cloned() else {
            continue;
        };
        let mut also = Vec::new();
        let mut forms = Vec::new();
        for (lang, cell) in LANGS.iter().zip(&cells) {
            // "value-added tax/VAT": ilki yazılır, öbürleri de doğru sayılır.
            let cell = if *cell == "=" { name } else { cell };
            let mut spellings = cell.split('/').filter(|s| !s.is_empty());
            if let Some(form) = spellings.next() {
                forms.push((lang.to_string(), form.to_string()));
                also.extend(spellings.map(|s| (lang.to_string(), s.to_string())));
            }
        }
        out.entry(first).or_default().push(Entry {
            kind: match kind.trim_end_matches('*') {
                "il" => Kind::Province,
                "yer" => Kind::Town,
                "kisa" => Kind::Abbreviation,
                _ => Kind::Name,
            },
            ambiguous: kind.ends_with('*'),
            rare: kind.ends_with("**"),
            words,
            term: Term::listed(forms, also),
        });
    }
    out
});

/// `(başlangıç, bitiş, sözcük)`; kesme imi sözcüğü böler.
fn split(text: &str) -> Vec<(usize, usize, &str)> {
    re!(r"[^\W\d_]+")
        .find_iter(text)
        .map(|m| (m.start(), m.end(), m.as_str()))
        .collect()
}

fn capital(w: &str) -> bool {
    w.starts_with(char::is_uppercase)
}

/// Bu sözcükten önce yer adı gelir: "Uşak ili", "Ordu Valiliği".
fn after_a_town(w: &str) -> bool {
    re!(r"^(?:il|il(?:i|in|e)?(?:de|den|nde|nden|nin|ne|ni)|ili|ilimiz\p{L}*|ilçe\p{L}*|milletvekil\p{L}*|vali(?:si|liği)\p{L}*|kaymakam\p{L}*|belediye\p{L}*|büyükşehir|merkezi?|havaliman\p{L}*|üniversite\p{L}*|baraj\p{L}*|organize|halkı\p{L}*|köylü\p{L}*|köyleri\p{L}*|emniyet|çevre|otogar\p{L}*)$")
        .is_match(&super::numex::lower(w, "tr"))
}

/// Bu sözcükten önce yalnız il adı gelir.
pub(super) fn after_a_province(w: &str) -> bool {
    re!(r"^(?:il(?:i|inin|ine|inde|inden|imiz\p{L}*)|milletvekil\p{L}*|valiliği\p{L}*|büyükşehir)$")
        .is_match(&super::numex::lower(w, "tr"))
}

/// Bu sözcükten önce il ya da ilçe adı gelir; adı düzeltmeye yetecek belirti.
pub(super) fn after_a_district(w: &str) -> bool {
    re!(r"^(?:ilçe(?:si|miz)\p{L}*|kaymakam\p{L}*|belediye(?:si|miz)\p{L}*|havaliman\p{L}*|organize)$")
        .is_match(&super::numex::lower(w, "tr"))
}

/// İl ve ilçe adları; il mi?
pub(super) fn towns() -> impl Iterator<Item = (String, bool)> {
    let is = |e: &&Entry| matches!(e.kind, Kind::Province | Kind::Town);
    let entries = LIST.values().flatten().filter(is);
    entries.filter_map(|e| Some((e.term.get("tr")?.to_string(), e.kind == Kind::Province)))
}

pub(super) fn abbreviations() -> Vec<String> {
    let entries = LIST.values().flatten();
    let short = entries.filter(|e| e.kind == Kind::Abbreviation);
    let mut out: Vec<String> = short
        .filter_map(|e| e.term.get("tr").map(str::to_string))
        .collect();
    out.sort();
    out
}

/// Küçük harfle yazılmış, ekiyle ya da eksiz bir il adı mı? Başka sözcüklerle
/// aynı yazılanlar ("hatayı", "denizli", "düzce") sayılmaz.
pub(super) fn province(w: &str) -> bool {
    !re!(r"^(?:hatay|denizli|düzce|adanan$)").is_match(w)
        && keys(&normalize(w)).any(|(key, _)| {
            let is = |e: &Entry| e.kind == Kind::Province && !e.ambiguous;
            key.chars().count() >= 5 && LIST.get(key).is_some_and(|l| l.iter().any(is))
        })
}

/// Sözcük, sıradan bir sözcükle karışmayan tek sözcüklü bir yer, kurum ya da
/// kısaltma mı? Adın düzgün yazılışı ve sözcükteki eki.
pub(super) fn listed(w: &str) -> Option<(&'static str, String)> {
    let plain = normalize(w);
    let found = keys(&plain).find_map(|(key, _)| {
        let sure = |e: &&Entry| e.words.len() == 1 && !e.ambiguous;
        let entry = LIST.get(key)?.iter().find(sure)?;
        let letters = w.chars().filter(|c| c.is_alphanumeric());
        let ending = letters.skip(key.chars().count()).collect();
        Some((entry.term.get("tr")?, ending))
    });
    found
}

/// Sözcük (eksiz) bir il ya da ilçe adı mı?
pub(super) fn is_town(w: &str) -> bool {
    LIST.get(&normalize(w)).is_some_and(|entries| {
        let is = |e: &Entry| matches!(e.kind, Kind::Province | Kind::Town);
        entries.iter().any(is)
    })
}

/// Metinde geçen yer, kurum ve kısaltmalar; üst üste binenlerin uzunu.
fn found(text: &str) -> Vec<(usize, usize, &'static Entry)> {
    let words = split(text);
    let plain: Vec<String> = words.iter().map(|w| normalize(w.2)).collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < words.len() {
        let hit = keys(&plain[i])
            .filter_map(|(key, bare)| Some((LIST.get(key)?, bare)))
            .flat_map(|(entries, bare)| entries.iter().map(move |e| (e, bare)))
            .filter(|(e, bare)| fits(e, *bare, text, &words, &plain, i))
            .max_by_key(|(e, _)| (e.words.len(), e.words[0].len()));
        let Some((entry, _)) = hit else {
            i += 1;
            continue;
        };
        let last = i + entry.words.len() - 1;
        out.push((words[i].0, words[last].1, entry));
        i = last + 1;
    }
    out
}

/// Sözcüğün listede aranacak yazımları: kendisi ve kesmesiz eki atılmışı.
fn keys(word: &str) -> impl Iterator<Item = (&str, bool)> {
    let shorter = word
        .char_indices()
        .map(|c| c.0)
        .skip(4)
        .filter(|&i| is_suffix(&word[i..]))
        .map(|i| (&word[..i], false));
    std::iter::once((word, true)).chain(shorter)
}

fn fits(
    e: &Entry,
    bare: bool,
    text: &str,
    words: &[(usize, usize, &str)],
    plain: &[String],
    i: usize,
) -> bool {
    let n = e.words.len();
    if i + n > words.len() {
        return false;
    }
    let (start, end, word) = words[i];
    if n > 1 {
        let (tail, head) = e.words.split_last().expect("boş değil");
        let last = &plain[i + n - 1];
        // "İyi parti verdiler", "Emlak konut fiyatları": sıradan sözler.
        if matches!(e.words[0].as_str(), "iyi" | "emlak") {
            let after = words[i + n - 1];
            if !capital(after.2) || super::standin::is_housing(text, &text[after.1..]) {
                return false;
            }
        }
        return bare
            && capital(word)
            && head.iter().zip(&plain[i..]).all(|(a, b)| a == b)
            && last.strip_prefix(tail).is_some_and(is_suffix);
    }
    if e.kind == Kind::Abbreviation {
        // "KDV" ya da "Kdv"; "bm" ile biten sözcük değil.
        return bare && capital(word) && (!e.ambiguous || word.chars().all(char::is_uppercase));
    }
    if !capital(word) || (e.ambiguous && !bare) {
        return false;
    }
    // "İkinci Ordu Komutanı": askerî birlik, il değil.
    let numbered = re!(r"(?i:\d\.|inci|ıncı|uncu|üncü) $").is_match(&text[..start])
        || words
            .get(i + 1)
            .is_some_and(|w| normalize(w.2).starts_with("komutan"));
    if e.words[0] == "ordu" && numbered {
        return false;
    }
    let evident = text[end..].starts_with(['\'', '’'])
        || words.get(i + 1).is_some_and(|w| after_a_town(w.2))
        || words[i + 1..]
            .iter()
            .take(4)
            .any(|w| matches!(w.2, "illeri" | "illerinde" | "illerinin" | "illerinden"));
    let first = text[..start]
        .trim_end()
        .chars()
        .next_back()
        .is_none_or(|c| matches!(c, '.' | '!' | '?' | '…' | ':'));
    evident || !e.ambiguous || (!first && !e.rare)
}

/// Çeviride korunacak adlar: önce toplantının listesi, sonra bilinen yerler.
pub fn terms(glossary: &Glossary, text: &str, lang: &str) -> Vec<Term> {
    let mut out = glossary.matches(text, lang);
    if lang != "tr" {
        return out;
    }
    let own: Vec<String> = out
        .iter()
        .filter_map(|t| t.get("tr"))
        .map(normalize)
        .collect();
    for (a, b, e) in found(text) {
        let name = normalize(&text[a..b]);
        if !own.iter().any(|o| o.contains(&name) || name.contains(o)) && !out.contains(&e.term) {
            out.push(e.term.clone());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(text: &str) -> Vec<String> {
        terms(&Glossary::default(), text, "tr")
            .iter()
            .filter_map(|t| t.get("tr").map(str::to_string))
            .collect()
    }

    #[test]
    fn a_town_that_is_also_a_word_needs_to_look_like_a_name() {
        for (text, want) in [
            ("Uşak milletvekili söz aldı.", vec!["Uşak"]),
            ("Ordu'da sel oldu.", vec!["Ordu"]),
            ("Ordu sınırda göreve başladı.", vec![]),
            ("Dün ordu sınırdaydı.", vec![]),
            ("Dün İkinci Ordu Komutanı ve 3. Ordu geldi.", vec![]),
            ("İyi parti verdiler.", vec![]),
            ("Dün İYİ Parti toplandı.", vec!["İYİ Parti"]),
            ("Emlak konut fiyatları arttı.", vec![]),
            ("Dün Emlak Konut fiyatları arttı.", vec![]),
            ("Emlak Konut'un ihalesi", vec!["Emlak Konut"]),
            ("Bugün Van ve Muş illerinde kar var.", vec!["Van", "Muş"]),
            ("Konya'nın Ereğli ilçesi", vec!["Konya", "Ereğli"]),
            ("Kütahya halkı", vec!["Kütahya"]),
            ("Bugün Genç ilçesinde ve Genç Kalemler'de", vec!["Genç"]),
        ] {
            assert_eq!(names(text), want, "{text}");
        }
    }

    #[test]
    fn longest_name_wins_and_the_user_list_comes_first() {
        assert_eq!(names("Atatürk Barajı'nda su azaldı."), ["Atatürk Barajı"]);
        assert_eq!(names("KDV'nin oranı"), ["KDV"]);
        assert_eq!(
            names("Bunu Danıştayın kararı ve AK Parti'li üyeler söyledi."),
            ["Danıştay", "AK Parti"]
        );
        let own = Glossary::default().with_names("Uşak = en: Ushak");
        let t = terms(&own, "Uşak ilinde", "tr");
        assert_eq!(t.len(), 1);
        assert_eq!(t[0].get("en"), Some("Ushak"));
    }
}
