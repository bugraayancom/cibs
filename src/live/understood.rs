//! Tanıma çıktısı seçilen dilde mi? Konuşmacı başka dile geçince modeller
//! susmaz: ya o dili kendi yazısıyla yazar ya da seçilen dilde anlamsız
//! sözcükler (ve sayılar) uydurur. Böyle cümle işaretlenir ve çevrilmez.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::LazyLock;

use super::numex::lower;
use super::secondpass::{is_number, key};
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
/// Art arda cümlelerde bakılan son sözcük sayısı, oradaki en az pay ve tek
/// başına kuşkusuz sayılan cümlenin payı.
const WINDOW: usize = 30;
const LEAST_COMMON_IN_WINDOW: f64 = 0.15;
const CLEARLY_COMMON: f64 = 0.25;
/// Arapçada belirli ad da ("ال") sayıldığından pay yüksektir: 30 sözcüklük
/// pencerede en düşük 0,27; Türkçe ve Farsça konuşmada ortalama 0,1.
const LEAST_COMMON_IN_ARABIC_WINDOW: f64 = 0.2;

/// Kuşkulu satır ölçüsü: en az dört harfli sözcüklerin güveninin bu değere
/// uzaklıkları toplanır. Cümleyi yeniden dinleyen iki modelin ikisi de aynısını
/// yazdıysa sözcük sayılmaz, hiçbiri yazmadıysa `ALONE` kat sayılır.
const CLEAR_WORD: f64 = 0.98;
const ALONE: f64 = 3.0;
/// Toplam bunu aşarsa satır kuşkuludur. Meclis konuşmasında, sayı uyarısıyla
/// birlikte, ağır yanlış satırların onda dördünü yakalar, düzgün satırların
/// onda birini boşuna işaretler.
const DOUBTFUL_LINE: f64 = 0.2;
/// Yeniden dinlenmemiş satırda: üçte biri, boşuna on ikide bir.
const DOUBTFUL_UNHEARD: f64 = 0.42;
/// İşarette adı geçecek sözcüğün güveni en çok bu kadardır.
const WEAK_WORD: f64 = 0.92;
const LEAST_LETTERS: usize = 4;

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
    // Tek satırda üç ayrı yazı: model ne duyduğunu bilmiyor. Latin harfli ad
    // her dilde olağandır.
    let strange = letters()
        .filter(|c| !in_script(*c, lang) && !in_script(*c, "en"))
        .count();
    if (all >= 8 && own * 2 < all) || strange >= 2 || loops(words) {
        return false;
    }
    if let Some(mean) = mean_confidence(words) {
        return mean >= LEAST_CONFIDENCE;
    }
    let known = common(words, lang).unwrap_or_default();
    known.len() < LEAST_WORDS_FOR_COMMON || share(&known) >= LEAST_COMMON
}

/// Yanlış duyulmuş olabilecek sözcükler; satır kuşkulu değilse boş. Eşikler
/// Türkçe tanıyıcının güvenleriyle ölçüldü, öbür dillerde karar verilmez.
pub fn doubtful(words: &[Word], lang: &str, reheard: &[&[Word]]) -> Vec<String> {
    if lang != "tr" {
        return Vec::new();
    }
    let heard: Vec<String> = reheard
        .iter()
        .map(|w| w.iter().map(|w| key(&w.text)).collect())
        .collect();
    let mut total = 0.0;
    let mut named = Vec::new();
    for w in words {
        let (Some(p), key) = (w.confidence, key(&w.text)) else {
            continue;
        };
        if p >= CLEAR_WORD || key.chars().count() < LEAST_LETTERS || is_number(&w.text) {
            continue;
        }
        let agree = heard.iter().filter(|h| h.contains(&key)).count();
        if agree > 1 {
            continue;
        }
        let alone = !heard.is_empty() && agree == 0;
        total += (CLEAR_WORD - p) * if alone { ALONE } else { 1.0 };
        if alone || p < WEAK_WORD {
            let text = w.text.trim_matches(|c: char| !c.is_alphanumeric());
            named.push(text.to_string());
        }
    }
    let most = match heard.is_empty() {
        true => DOUBTFUL_UNHEARD,
        false => DOUBTFUL_LINE,
    };
    if total <= most {
        named.clear();
    }
    named
}

/// Güven vermeyen modellerde son sözcükleri de hatırlar: tek cümlede belli
/// olmayan başka dil, birkaç cümlede belli olur.
#[derive(Default)]
pub struct Understanding {
    lang: String,
    recent: VecDeque<bool>,
}

impl Understanding {
    pub fn judge(&mut self, words: &[Word], lang: &str) -> bool {
        if self.lang != lang {
            *self = Self {
                lang: lang.to_string(),
                ..Self::default()
            };
        }
        let alone = understood(words, lang);
        if mean_confidence(words).is_some() {
            return alone;
        }
        let Some(known) = common(words, lang) else {
            return alone;
        };
        let before: Vec<bool> = self.recent.iter().copied().collect();
        let clear_before = before.len() >= WINDOW / 2 && share(&before) >= CLEARLY_COMMON;
        self.recent.extend(&known);
        // Neredeyse yalnız adlardan oluşan cümle dil göstermez: az önce
        // seçilen dil konuşuluyorsa ona güvenilir.
        let alone = alone || (clear_before && only_names(words, lang));
        let extra = self.recent.len().saturating_sub(WINDOW.max(known.len()));
        self.recent.drain(..extra);
        let window: Vec<bool> = self.recent.iter().copied().collect();
        let least = match lang {
            "ar" => LEAST_COMMON_IN_ARABIC_WINDOW,
            _ => LEAST_COMMON_IN_WINDOW,
        };
        let foreign =
            window.len() >= WINDOW && share(&window) < least && share(&known) < CLEARLY_COMMON;
        alone && !foreign
    }
}

/// Sözcük güvenlerinin ortalaması; model vermiyorsa ya da cümle kısaysa yok.
fn mean_confidence(words: &[Word]) -> Option<f64> {
    let sure: Vec<f64> = words.iter().filter_map(|w| w.confidence).collect();
    (sure.len() >= LEAST_WORDS && sure.len() * 2 >= words.len())
        .then(|| sure.iter().sum::<f64>() / sure.len() as f64)
}

/// Yazısı ve akışı düzgün, ama adlar çıkınca dili belli edecek kadar sözcüğü
/// kalmayan cümle: "South Korea's John Park finished 24th in Super G."
fn only_names(words: &[Word], lang: &str) -> bool {
    let named = |w: &Word| {
        let first = w.text.chars().find(|c| c.is_alphanumeric());
        first.is_some_and(char::is_uppercase)
    };
    let rest: Vec<Word> = words.iter().filter(|w| !named(w)).cloned().collect();
    let telling = common(&rest, lang).unwrap_or_default();
    // Adlardan söz edilmiyorsa bu bir bahane değildir.
    rest.len() < words.len()
        && telling.len() < LEAST_WORDS_FOR_COMMON
        && !loops(words)
        && words
            .iter()
            .flat_map(|w| w.text.chars())
            .filter(|c| c.is_alphabetic())
            .all(|c| in_script(c, lang))
}

/// Her sözcük dilin yaygın sözcüklerinden mi? Listesi olmayan dilde yok.
fn common(words: &[Word], lang: &str) -> Option<Vec<bool>> {
    let common = COMMON.get(lang)?;
    let known = |w: &Word| {
        lower(&w.text, lang)
            .split(|c: char| !c.is_alphabetic())
            .filter(|w| !w.is_empty())
            .map(|w| common.contains(w) || (lang == "ar" && arabic_function(w, common)))
            .collect::<Vec<_>>()
    };
    Some(words.iter().flat_map(known).collect())
}

/// Belirlilik takısı ya da bitişik bağlaç: "الوزير", "وللمدينه", "وفي".
fn arabic_function(w: &str, common: &HashSet<&str>) -> bool {
    let rest = w.strip_prefix(['و', 'ف']).unwrap_or(w);
    let stem = rest.strip_prefix(['ب', 'ك']).unwrap_or(rest);
    let definite = [stem.strip_prefix("ال"), rest.strip_prefix("لل")];
    common.contains(rest)
        || definite
            .into_iter()
            .flatten()
            .any(|s| s.chars().count() >= 2)
}

fn share(known: &[bool]) -> f64 {
    known.iter().filter(|k| **k).count() as f64 / known.len().max(1) as f64
}

/// Tanıma modeli takılıp aynı sözü mü yineliyor?
fn loops(words: &[Word]) -> bool {
    let mut seen: HashMap<String, usize> = HashMap::new();
    for three in words.windows(3) {
        let key = three.iter().map(|w| w.text.to_lowercase());
        *seen.entry(key.collect::<Vec<_>>().join(" ")).or_default() += 1;
    }
    let most = seen.values().copied().max().unwrap_or(0);
    most >= 5 && most * 6 > words.len()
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
    fn weak_words_make_a_line_doubtful() {
        let line = |p: f64| {
            let mut w = words("Köprünün bakımı salı günü bitecek.", Some(0.99));
            w[1].confidence = Some(p);
            w[4].confidence = Some(0.9);
            w
        };
        assert!(doubtful(&line(0.8), "tr", &[]).is_empty());
        assert_eq!(doubtful(&line(0.6), "tr", &[]), ["bakımı", "bitecek"]);
        // Yeniden dinleyenlerin ikisi de duyduysa kuşku kalkar, hiçbiri
        // duymadıysa büyür.
        let same = words("köprünün Bakımı, salı günü bitecek", None);
        let other = words("köprünün baktı salı günü bitecek", None);
        assert!(doubtful(&line(0.6), "tr", &[&same, &same]).is_empty());
        assert_eq!(doubtful(&line(0.8), "tr", &[&other, &other]), ["bakımı"]);
        // Ölçülmemiş dilde ve güven vermeyen modelde karar verilmez.
        assert!(doubtful(&line(0.5), "de", &[]).is_empty());
        assert!(doubtful(&words("Köprünün bakımı bitti.", None), "tr", &[]).is_empty());
        // Kısa sözcük (ek, bağlaç) ve sayı satırı işaretletmez.
        assert!(doubtful(&words("o da ne ki beş yüz", Some(0.5)), "tr", &[]).is_empty());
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

    #[test]
    fn nonsense_shows_over_several_sentences_and_clear_speech_recovers() {
        let mut u = Understanding::default();
        // Her cümlede birkaç İngilizce sözcük var, tek başına belli olmaz.
        let nonsense = "The orangel birtu sonarak music yapadar injil leyabil a";
        assert!(understood(&words(nonsense, None), "en"));
        let odd = "Araba chapter ushkish the anjak hitch zarar gorm";
        let judged: Vec<bool> = [odd; 5]
            .iter()
            .map(|t| u.judge(&words(t, None), "en"))
            .collect();
        assert_eq!(judged, [true, true, true, false, false]);
        assert!(u.judge(&words("We are now back in the main hall.", None), "en"));
    }

    #[test]
    fn a_sentence_of_names_is_trusted_only_after_clear_speech() {
        let names = "South Korea's John Park finished 24th in Men's Super G.";
        let clear =
            "We are now going to talk about the results of the games that were held in the city.";
        let mut u = Understanding::default();
        assert!(u.judge(&words(clear, None), "en"));
        assert!(u.judge(&words(names, None), "en"));
        let nonsense = "Azinru, Harguni Islahiyatara Zayi, Ba Yadas Tariqi Mutasatti, Ajansi";
        assert!(!Understanding::default().judge(&words(nonsense, None), "en"));
        // Adı olmayan yabancı söz bağışlanmaz.
        let german = "wir haben gestern wieder eine große verspätung gehabt";
        assert!(!u.judge(&words(german, None), "en"));
    }

    #[test]
    fn arabic_is_told_from_other_speech_written_in_its_letters() {
        let ar = |t: &str| understood(&words(t, None), "ar");
        assert!(ar("وصل الوزير إلى المدينة في الصباح وتحدث مع الناس."));
        assert!(ar("قال إنه سيزور فندق هيلتون مع بيتر شميت غدا."));
        // "Bugün hava çok güzel, yarın yağmur yağacak"
        assert!(!ar("بوغون هافا تشوك غوزال يارن ياغمور ياغاجاك"));
        assert!(!ar("وصل الوزير إلى 줄다 المدينة في الصباح."));
    }

    #[test]
    fn a_stuck_recogniser_is_not_understood() {
        let stuck = "how to go there ".repeat(12);
        assert!(!understood(&words(stuck.trim(), None), "en"));
        let list = "to the north, to the south, to the east and to the west of it";
        assert!(understood(&words(list, None), "en"));
    }
}
