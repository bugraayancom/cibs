//! Taslak çevirinin ne zaman yenileneceği (saf kural).
//!
//! Her yeni sözcükte baştan çevirmek ekranı titretir: Türkçede yüklem sonda
//! olduğundan çeviri her seferinde yeniden kurulur. Taslak yalnız anlamlı bir
//! bölüm eklendiğinde (virgül, bağlaç, ulaç) ya da konuşmacı durakladığında,
//! o da metin yeterince uzadıysa yenilenir.

use std::sync::LazyLock;

use regex::Regex;

use super::numex::re;
use super::text::{ends_clause, join_words, normalize, split_words};

#[derive(Debug, Clone)]
pub struct DraftConfig {
    /// İlk taslak için gereken sözcük.
    pub first_words: usize,
    /// Yeni taslak, öncekinin en az bu katı uzunlukta olmalı.
    pub growth: f64,
    /// ... ve en az bu kadar sözcük eklemeli.
    pub min_new_words: usize,
}

impl Default for DraftConfig {
    fn default() -> Self {
        Self {
            first_words: 3,
            growth: 1.6,
            min_new_words: 4,
        }
    }
}

/// Bir cümlenin taslaklarını izler.
#[derive(Debug, Default)]
pub struct DraftGate {
    /// En son çevrilmesi istenen metnin sözcük sayısı; 0 = henüz yok.
    sent: usize,
}

impl DraftGate {
    pub fn reset(&mut self) {
        self.sent = 0;
    }

    /// Çevrilecek bölümü verir, gerek yoksa `None`.
    ///
    /// `text` açık cümlenin tamamı, `stable` kesinleşmiş sözcük sayısı,
    /// `paused` konuşmacının şu anda duraklayıp duraklamadığı.
    pub fn next(
        &mut self,
        cfg: &DraftConfig,
        text: &str,
        stable: usize,
        paused: bool,
        lang: &str,
    ) -> Option<String> {
        let words = split_words(text);
        let words: Vec<&str> = words.iter().map(String::as_str).collect();
        let ready = if paused {
            words.len()
        } else {
            stable.min(words.len())
        };
        let end = if self.sent == 0 {
            // İlk taslak gecikmesin: henüz kesinleşmemiş sözcükler de olur.
            let n = words.len();
            (n >= cfg.first_words).then_some(n)?
        } else {
            let enough = (self.sent as f64 * cfg.growth)
                .ceil()
                .max((self.sent + cfg.min_new_words) as f64) as usize;
            if paused && ready >= enough {
                ready
            } else {
                (enough..=ready)
                    .rev()
                    .find(|&n| clause_end(&words, n, lang))?
            }
        };
        self.sent = end;
        Some(join_words(words[..end].iter().copied()))
    }
}

/// İlk `n` sözcük anlamlı bir bölümde mi bitiyor?
fn clause_end(words: &[&str], n: usize, lang: &str) -> bool {
    let last = words[n - 1];
    if ends_clause(last) {
        return true;
    }
    // Bağlaçtan hemen önce: "... geldi | ve ..."
    let next = words.get(n).map(|w| normalize(w)).unwrap_or_default();
    let conjunctions: &[&str] = match lang {
        "tr" => &[
            "ve", "ama", "fakat", "ancak", "çünkü", "veya", "ya", "hatta", "yani", "ayrica", "ise",
        ],
        "en" => &[
            "and", "but", "because", "which", "that", "who", "when", "while", "if", "or", "so",
            "although", "where",
        ],
        "de" => &["und", "aber", "weil", "dass", "oder", "sondern", "wenn"],
        "ru" => &[
            "и",
            "но",
            "а",
            "что",
            "который",
            "которые",
            "которая",
            "потому",
            "если",
            "или",
        ],
        "ar" => &["ولكن", "لكن", "التي", "الذي", "الذين", "حيث", "لان", "او"],
        "fa" => &["و", "اما", "که", "زیرا", "یا"],
        "fr" => &["et", "mais", "que", "qui", "parce", "ou", "si"],
        "es" => &["y", "pero", "que", "porque", "o", "si"],
        "it" => &["e", "ma", "che", "perché", "o", "se"],
        "pt" => &["e", "mas", "que", "porque", "ou", "se"],
        _ => &[],
    };
    if conjunctions.contains(&next.as_str()) {
        return true;
    }
    // Türkçe yan cümle, ulaç ve ilgeçle biter: "gelince", "için", "gittiğinizde".
    // (normalize ı'yı i yapar.)
    let w = normalize(last);
    lang == "tr"
        && (matches!(
            w.as_str(),
            "için" | "göre" | "sonra" | "önce" | "rağmen" | "nedeniyle" | "zaman" | "dolayi"
                | "karşin" | "kadar" | "üzere"
        ) || (w.chars().count() > 5
            && re!(
                r"(?:[iuü]nc[ae]|[ae]r[ae]k|[iuüae]rken|m[ae]d[ae]n|[iuüae]s[ae]|[dt][iuü]ğ(?:[iuü][nm](?:[iuü]z)?)?[iuü]?(?:n?d[ae]n?)?)$"
            )
            .is_match(&w)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sözcükleri tek tek ekleyerek istenen taslakları toplar.
    fn drafts(text: &str, lang: &str) -> Vec<String> {
        let words: Vec<&str> = text.split(' ').collect();
        let mut g = DraftGate::default();
        (1..=words.len())
            .filter_map(|n| {
                let t = words[..n].join(" ");
                g.next(
                    &DraftConfig::default(),
                    &t,
                    n.saturating_sub(2),
                    false,
                    lang,
                )
            })
            .collect()
    }

    #[test]
    fn waits_for_clauses_after_the_first_draft() {
        let d = drafts(
            "İlk başta yurt dışına gittiğinizde insanlar muhtemelen sabırlı ve anlayışlı olurlar yeni bir ülkedeki yolcuların uyum sağlaması gerektiğini bilirler",
            "tr",
        );
        assert_eq!(d[0], "İlk başta yurt");
        assert_eq!(
            d[1],
            "İlk başta yurt dışına gittiğinizde insanlar muhtemelen sabırlı"
        );
        assert!(d.len() <= 3, "{d:?}");
    }

    #[test]
    fn a_pause_is_enough() {
        let mut g = DraftGate::default();
        let cfg = DraftConfig::default();
        assert!(g.next(&cfg, "bir iki", 2, true, "tr").is_none());
        assert!(g.next(&cfg, "bir iki üç", 1, false, "tr").is_some());
        assert!(g
            .next(&cfg, "bir iki üç dört beş altı yedi", 6, false, "tr")
            .is_none());
        assert!(g
            .next(&cfg, "bir iki üç dört beş altı yedi", 6, true, "tr")
            .is_some());
        assert!(g
            .next(&cfg, "bir iki üç dört beş altı yedi", 7, true, "tr")
            .is_none());
        g.reset();
        assert!(g.next(&cfg, "bir iki üç", 0, false, "tr").is_some());
    }
}
