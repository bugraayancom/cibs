//! Çeviri modellerinin düzenli yaptığı iki ağır yanlışın önü: "15 lira"yı
//! "$15" yapmaları ve "saat 9'da"ya kendiliklerinden "p.m." eklemeleri.
//!
//! Model "Türk lirası"nı doğru, yalın "lira"yı ve "TL"yi hep dolar diye çevirir
//! (elle yazılmış 12 cümlenin 12'si, dört dilde); kaynak metin yalnız çevirmene
//! giderken açılır, ekrandaki satır değişmez.

use std::borrow::Cow;
use std::sync::LazyLock;

use regex::{Captures, Regex};

use super::numex::re;

/// "lira"nın ekine karşılık "Türk lirası"nın eki.
fn of_turkey(ending: &str) -> Option<&'static str> {
    Some(match ending {
        "" => "lirası",
        "ya" | "ye" => "lirasına",
        "yı" | "yi" => "lirasını",
        "nın" | "nin" => "lirasının",
        "da" | "de" => "lirasında",
        "dan" | "den" => "lirasından",
        "yla" | "yle" => "lirasıyla",
        "dır" | "dir" => "lirasıdır",
        "ydı" | "ydi" => "lirasıydı",
        "lık" | "lik" => "liralık",
        _ => return None,
    })
}

/// Çevirmene verilecek yazım.
pub fn for_translator<'a>(text: &'a str, source: &str) -> Cow<'a, str> {
    if source != "tr" {
        return Cow::Borrowed(text);
    }
    // Başka ülkenin lirası ("Suriye lirası") ekini zaten taşır, eşleşmez.
    re!(r"(\bTürk )?\b(?:(?i:lira)|TL)(?:['’]?([a-zçğıöşü]+))?\b").replace_all(
        text,
        |c: &Captures| {
            let ending = c.get(2).map_or("", |m| m.as_str());
            match of_turkey(ending) {
                Some(word) if c.get(1).is_none() => format!("Türk {word}"),
                _ => c[0].to_string(),
            }
        },
    )
}

/// Çevirideki düzenli kusurları giderir; `text` kaynak cümledir.
pub fn tidy(translation: &str, target: &str, text: &str, source: &str) -> String {
    if source != "tr" || target != "en" {
        return translation.to_string();
    }
    let day_part = re!(r"(?i)sabah|öğle|öyle|ikindi|akşam|gece|gündüz|seher|şafak|\b[ap]\.?m\b");
    let afternoon = re!(r"\b(1[3-9]|2[0-3])(?:[.:]([0-5]\d))?\b");
    let mut out = translation.to_string();
    if !day_part.is_match(text) && !afternoon.is_match(text) {
        out = re!(r"(\d) ?(?:[AaPp]\.[Mm]\.|[AaPp][Mm]\b)( ?[A-Z]|$)?")
            .replace_all(&out, |c: &Captures| {
                // Kısaltmanın noktası cümleyi de bitiriyordu.
                let end = c.get(2).map(|m| m.as_str());
                format!(
                    "{}{}{}",
                    &c[1],
                    if end.is_some() { "." } else { "" },
                    end.unwrap_or("")
                )
            })
            .into_owned();
    }
    // "14.30" → "2:30" öğleden sonrayı yitirir.
    for c in re!(r"\b(1[3-9]|2[0-3])[.:]([0-5]\d)\b").captures_iter(text) {
        let hour: u32 = c[1].parse().unwrap_or(0);
        let short = format!("{}:{}", hour.saturating_sub(12), &c[2]);
        if let Some(i) = out.find(&short) {
            let before = out[..i].chars().next_back();
            let rest = &out[i + short.len()..];
            if !before.is_some_and(|c| c.is_ascii_digit() || c == ':')
                && !re!(r"^\d|^ ?(?i:[ap]\.?m\b)").is_match(rest)
            {
                out.replace_range(i..i + short.len(), &format!("{}:{}", &c[1], &c[2]));
            }
        }
    }
    out
}

/// Hızlı modelin "lira"da yuttuğu harf: "турецких ли.", "Lra".
pub fn whole_lira(translation: String, target: &str) -> String {
    let fixed = match target {
        "ru" => re!(r"(турецк\p{L}+ ли)\b").replace_all(&translation, "${1}р"),
        "de" => re!(r"\bLra\b").replace_all(&translation, "Lira"),
        _ => return translation,
    };
    fixed.into_owned()
}

const LIRA: usize = 0;

/// Metinde geçen para birimleri: lira, dolar, avro, sterlin.
fn currencies(text: &str, lang: &str) -> [bool; 4] {
    let words = match lang {
        "tr" => [
            r"\blira|\btl\b|₺",
            r"\bdolar|\$",
            r"\bavro|\beuro|€",
            r"\bsterlin|£",
        ],
        "en" => [
            r"\bliras?\b|\btl\b|\btry\b|₺",
            r"\bdollars?\b|\$",
            r"\beuros?\b|€",
            r"\bpounds?\b|\bsterling\b|£",
        ],
        "de" => [r"\blira\b|\btl\b|₺", r"dollar|\$", r"euro|€", r"pfund|£"],
        "ru" => [
            r"\bлир|\btl\b|₺",
            r"доллар|\$",
            r"евро|€",
            r"фунт|стерлинг|£",
        ],
        "ar" => [
            r"لير|\btl\b|₺",
            r"دولار|\$",
            r"يورو|€",
            r"جنيه|استرليني|إسترليني|£",
        ],
        _ => ["₺", r"\$", "€", "£"],
    };
    static ALL: LazyLock<std::sync::Mutex<std::collections::HashMap<&'static str, Regex>>> =
        LazyLock::new(Default::default);
    let mut all = ALL.lock().unwrap_or_else(|e| e.into_inner());
    let lower = super::numex::lower(text, if lang == "tr" { "tr" } else { "" });
    words.map(|w| {
        all.entry(w)
            .or_insert_with(|| Regex::new(w).expect("düzenli ifade"))
            .is_match(&lower)
    })
}

/// Çevirinin uydurduğu para birimi sayısı: kaynakta lira varken "$".
pub fn wrong_currencies(text: &str, source: &str, translation: &str, target: &str) -> usize {
    let known = |l: &str| matches!(l, "tr" | "en" | "de" | "ru" | "ar");
    if !known(source) {
        return 0;
    }
    let (s, t) = (currencies(text, source), currencies(translation, target));
    // Başka ülkelerin doları, "pound" ağırlık... kaynakta para yoksa sorulmaz.
    if !s.contains(&true) || (s[LIRA] && t[LIRA] && s == t) {
        return 0;
    }
    (0..4).filter(|&i| t[i] && !s[i]).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_lira_is_spelled_out_with_its_ending() {
        for (said, want) in [
            ("Ekmek 15 lira.", "Ekmek 15 Türk lirası."),
            (
                "Ekmek 15 liraya satılıyor.",
                "Ekmek 15 Türk lirasına satılıyor.",
            ),
            ("Kur 45 TL'den açıldı.", "Kur 45 Türk lirasından açıldı."),
            ("Dolar 40 lirayı geçti.", "Dolar 40 Türk lirasını geçti."),
            ("100 liralık kupon", "100 Türk liralık kupon"),
            ("3 bin TL'lik destek", "3 bin Türk liralık destek"),
            ("5 milyon TL ayrıldı", "5 milyon Türk lirası ayrıldı"),
            // Dokunulmayanlar.
            ("15 Türk lirası", "15 Türk lirası"),
            ("Suriye lirası değer yitirdi", "Suriye lirası değer yitirdi"),
            ("Bin lirası var", "Bin lirası var"),
            ("ATL kodu, liralar", "ATL kodu, liralar"),
        ] {
            assert_eq!(for_translator(said, "tr"), want);
        }
        assert_eq!(for_translator("15 lira", "en"), "15 lira");
    }

    #[test]
    fn a_swallowed_letter_is_put_back() {
        let ru = "Билет стоит 20 турецких ли.".to_string();
        assert_eq!(whole_lira(ru, "ru"), "Билет стоит 20 турецких лир.");
        let ok = "Это 20 турецких лир, не так ли?".to_string();
        assert_eq!(whole_lira(ok.clone(), "ru"), ok);
    }

    #[test]
    fn half_of_the_day_is_not_invented() {
        let t = |s: &str, h: &str| tidy(h, "en", s, "tr");
        let start = "Toplantı saat 9'da başlayacak.";
        assert_eq!(
            t(start, "The meeting starts at 9:00 p.m."),
            "The meeting starts at 9:00."
        );
        assert_eq!(
            t(start, "At 9 p.m. the meeting starts."),
            "At 9 the meeting starts."
        );
        assert_eq!(
            t(start, "It starts at 9 PM. We wait."),
            "It starts at 9. We wait."
        );
        let evening = "Akşam 8'de yemek var.";
        assert_eq!(t(evening, "Dinner's at 8:00 p.m."), "Dinner's at 8:00 p.m.");
        let noon = "Saat 14.30'da ara vereceğiz.";
        assert_eq!(
            t(noon, "We'll take a break at 2:30."),
            "We'll take a break at 14:30."
        );
        assert_eq!(t(noon, "A break at 2:30 p.m."), "A break at 2:30 p.m.");
        assert_eq!(t(noon, "A break at 12:30."), "A break at 12:30.");
    }

    #[test]
    fn a_changed_currency_is_a_fault() {
        let bad = |s: &str, h: &str, l: &str| wrong_currencies(s, "tr", h, l);
        assert_eq!(
            bad("Bütçe 7 milyar lira", "The budget is $7 billion", "en"),
            1
        );
        assert_eq!(
            bad("Bütçe 7 milyar lira", "The budget is 7 billion lira", "en"),
            0
        );
        assert_eq!(
            bad("Dolar 40 lirayı geçti", "The dollar passed 40 lira", "en"),
            0
        );
        assert_eq!(bad("Kira 15 TL", "Арендная плата 15 долларов", "ru"), 1);
        assert_eq!(bad("Kira 15 avro", "Die Miete beträgt 15 Euro", "de"), 0);
        // Kaynakta para yok: "pound" ağırlıktır.
        assert_eq!(bad("3 libre et", "3 pounds of meat", "en"), 0);
    }
}
