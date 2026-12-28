//! Tanıma çıktısı seçilen dilde mi? Konuşmacı başka dile geçince modeller
//! susmaz: ya o dili kendi yazısıyla yazar ya da seçilen dilde anlamsız
//! sözcükler (ve sayılar) uydurur. Böyle cümle işaretlenir ve çevrilmez.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use super::text::Word;

/// Sözcük güvenlerinin ortalaması bundan düşükse metin uydurmadır. Doğru
/// dilde, gürültülü seste bile 0,85'in altı görülmedi (tr, ru, fa); bilinmeyen
/// dillerde ölçülen en yüksek değer 0,87, ortanca 0,66-0,83.
const LEAST_CONFIDENCE: f64 = 0.83;
/// Bundan az sözcükle karar verilmez.
const LEAST_WORDS: usize = 4;
/// Güven vermeyen modellerde: yaygın sözcüklerin en az payı ve bu ölçünün
/// anlamlı olduğu en kısa cümle. Doğru dilde en düşük pay 0,10 çıktı.
const LEAST_COMMON: f64 = 0.10;
const LEAST_WORDS_FOR_COMMON: usize = 6;

static COMMON: LazyLock<HashMap<&'static str, HashSet<&'static str>>> = LazyLock::new(|| {
    include_str!("yaygin_sozcukler.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| l.split_once(' '))
        .map(|(lang, words)| (lang, words.split(' ').collect()))
        .collect()
});

fn in_script(c: char, lang: &str) -> bool {
    let c = c as u32;
    match lang {
        "ar" | "fa" => matches!(c, 0x0600..=0x06FF | 0x0750..=0x077F | 0xFB50..=0xFEFC),
        "ru" => matches!(c, 0x0400..=0x04FF),
        "zh" => matches!(c, 0x3400..=0x4DBF | 0x4E00..=0x9FFF),
        _ => matches!(c, 0x41..=0x024F | 0x1E00..=0x1EFF),
    }
}

/// Cümle seçilen dilde anlaşılmış görünüyor mu? Kısa cümlede kuşku duyulmaz.
pub fn understood(words: &[Word], lang: &str) -> bool {
    let letters = || {
        words
            .iter()
            .flat_map(|w| w.text.chars())
            .filter(|c| c.is_alphabetic())
    };
    let own = letters().filter(|c| in_script(*c, lang)).count();
    let all = letters().count();
    if all >= 8 && own * 2 < all {
        return false;
    }
    let sure: Vec<f64> = words.iter().filter_map(|w| w.confidence).collect();
    if sure.len() >= LEAST_WORDS && sure.len() * 2 >= words.len() {
        return sure.iter().sum::<f64>() / sure.len() as f64 >= LEAST_CONFIDENCE;
    }
    let Some(common) = COMMON.get(lang) else {
        return true;
    };
    let text = words
        .iter()
        .map(|w| w.text.to_lowercase())
        .collect::<Vec<_>>()
        .join(" ");
    let parts: Vec<&str> = text
        .split(|c: char| !c.is_alphabetic())
        .filter(|w| !w.is_empty())
        .collect();
    let hits = parts.iter().filter(|w| common.contains(**w)).count();
    parts.len() < LEAST_WORDS_FOR_COMMON || hits as f64 >= LEAST_COMMON * parts.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(text: &str, p: Option<f64>) -> Vec<Word> {
        text.split(' ')
            .map(|w| Word::new(w, 0.0, 0.0).with_confidence(p))
            .collect()
    }

    #[test]
    fn low_confidence_and_foreign_script_are_not_understood() {
        let text = "Bugün toplantı saat onda başlıyor.";
        assert!(understood(&words(text, Some(0.95)), "tr"));
        assert!(!understood(&words(text, Some(0.7)), "tr"));
        // Kısa sözde model emin olmasa da karar verilmez.
        assert!(understood(&words("Evet, tamam.", Some(0.5)), "tr"));
        assert!(!understood(
            &words("The door was left open.", Some(1.0)),
            "ru"
        ));
        assert!(!understood(&words("تقع الجزر في المحيط.", None), "en"));
        assert!(understood(&words("تقع الجزر في المحيط.", None), "ar"));
    }

    #[test]
    fn a_sentence_without_common_words_is_in_another_language() {
        let german = "Der Zug nach Norden hatte gestern wieder große Verspätung.";
        assert!(understood(&words(german, None), "de"));
        assert!(!understood(&words(german, None), "en"));
        assert!(understood(
            &words("President Mary Smith welcomed the news.", None),
            "en"
        ));
        assert!(understood(&words("Zug nach Norden.", None), "en"));
    }
}
