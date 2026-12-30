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
    // "Kuruştur"u model "kuru" sanır ("631 dry").
    let text = match re!(r"\bkuruştur\b").replace_all(text, "kuruş") {
        Cow::Borrowed(_) => Cow::Borrowed(text),
        Cow::Owned(t) => Cow::Owned(t),
    };
    // Başka ülkenin lirası ("Suriye lirası") ekini zaten taşır, eşleşmez.
    let spelled = re!(r"(\bTürk )?\b(?:(?i:lira)|TL)(?:['’]?([a-zçğıöşü]+))?\b").replace_all(
        &text,
        |c: &Captures| {
            let ending = c.get(2).map_or("", |m| m.as_str());
            match of_turkey(ending) {
                Some(word) if c.get(1).is_none() => format!("Türk {word}"),
                _ => c[0].to_string(),
            }
        },
    );
    match spelled {
        Cow::Borrowed(_) => text,
        Cow::Owned(t) => Cow::Owned(t),
    }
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

/// Ülkenin resmî İngilizce adı "Türkiye"dir: "Turkey's" → "Türkiye's".
/// "Turkish" ve kuş olan "turkey" (kaynakta "hindi") kalır.
pub fn official_country(translation: String, target: &str, text: &str, source: &str) -> String {
    if target != "en" || !re!(r"(?i)\bturkey\b").is_match(&translation) {
        return translation;
    }
    let named = re!(r"(?i)t[üu]rkiye|turkei|turquie|turquía|turquia|turchia|турци|ترك|土耳其");
    let bird = re!(
        r"(?i)\bhindi(?:ler|si|yi|ye|nin|den|den|li)?(?:\b|')|truthahn|truthähn|\bputen?|dinde|pavo|tacchin|peru\b|индейк|индюш|رومي|火鸡"
    );
    let (named, bird) = (named.is_match(text), bird.is_match(text));
    if bird && !named || !named && source != "tr" {
        return translation;
    }
    re!(r"\b(?:Turkey|TURKEY|turkey)\b")
        .replace_all(&translation, |c: &Captures| match &c[0] {
            "TURKEY" => "TÜRKİYE".to_string(),
            // Küçük harfle ancak kaynakta ülke geçiyor, kuş geçmiyorsa.
            "turkey" if !named || bird => "turkey".to_string(),
            // "Turkey prices ...": cümle başındaki büyük harf ülkeyi göstermez.
            t if bird && c.get(0).is_some_and(|m| m.start() == 0) => t.to_string(),
            _ => "Türkiye".to_string(),
        })
        .into_owned()
}

/// Hızlı modelin "lira"da bozduğu ek: "турецких ли.", "турецких лий", "Lra".
pub fn whole_lira(translation: String, target: &str) -> String {
    let fixed = match target {
        // Çoğul tamlayanın ardından yalnız "лир" gelebilir.
        "ru" => {
            let t = re!(r"\b(турецких) (?:ли(?:й|ры|я|и)?|литров)\b")
                .replace_all(&translation, "$1 лир");
            let t = re!(r"\b(турецк\p{L}+) литр").replace_all(&t, "$1 лир");
            let t = re!(r"\bлир(?:ыми|асами)\b").replace_all(&t, "лирами");
            re!(r"\b(турецкой) ли[ий]\b")
                .replace_all(&t, "$1 лиры")
                .into_owned()
        }
        "de" => {
            let t = re!(r"\bLra\b").replace_all(&translation, "Lira");
            re!(r"\b([Tt]ürk)(?:in)?(isch\p{L}*) (?:Lora|[Ll]å)")
                .replace_all(&t, "${1}${2} Lira")
                .into_owned()
        }
        _ => return translation,
    };
    fixed
}

/// Ara İngilizcede kuruş "cents"tir: ikinci model "kuruş"u bilmez, çekemez.
/// Hedefte [`own_currency`] geri çevirir.
pub fn pivot_currency(pivot: String) -> String {
    re!(r"\b(?:kuru[sş](?:es|lar)?|penn(?:y|ies)|pence)\b")
        .replace_all(&pivot, "cents")
        .into_owned()
}

/// Kuruş sent değildir: kaynak kuruş diyorsa çeviride de kuruş kalır.
pub fn own_currency(translation: String, target: &str, text: &str, source: &str) -> String {
    let said = currencies(text, source);
    if source != "tr" || !said[KURUS] || said[CENT] {
        return translation;
    }
    let ending = |word: &str, pairs: &[(&str, &str)]| {
        pairs
            .iter()
            .find(|(e, _)| *e == word)
            .map(|(_, k)| (*k).to_string())
    };
    let fixed =
        match target {
            "en" => re!(r"\b(?:[Cc]ents?|[Pp]enn(?:y|ies)|[Pp]ence)\b")
                .replace_all(&translation, "kuruş"),
            "de" => re!(r"\bCents?\b|\bPfennige?n?\b").replace_all(&translation, "Kuruş"),
            "ru" => re!(r"\bцент(а|у|ом|е|ы|ов|ам|ами|ах)?\b").replace_all(
                &translation,
                |c: &Captures| match c.get(1).map_or("", |m| m.as_str()) {
                    "ы" => "куруши".to_string(),
                    "ов" => "курушей".to_string(),
                    "ом" => "курушем".to_string(),
                    e => format!("куруш{e}"),
                },
            ),
            "ar" => re!(r"(سنتات|سنتًا|سنتاً|سنتا|سنتين|سنت)(\P{L}|$)").replace_all(
                &translation,
                |c: &Captures| {
                    ending(
                        &c[1],
                        &[
                            ("سنتات", "قروش"),
                            ("سنتًا", "قرشًا"),
                            ("سنتاً", "قرشاً"),
                            ("سنتا", "قرشا"),
                            ("سنتين", "قرشين"),
                            ("سنت", "قرش"),
                        ],
                    )
                    .unwrap_or_default()
                        + &c[2]
                },
            ),
            _ => return translation,
        };
    fixed.into_owned()
}

const KURUS: usize = 4;
const CENT: usize = 5;

/// Metinde geçen para birimleri: lira, dolar, avro, sterlin, kuruş, sent.
fn currencies(text: &str, lang: &str) -> [bool; 6] {
    let words = match lang {
        "tr" => [
            r"\blira|\btl\b|₺",
            r"\bdolar|\$",
            r"\bavro|\beuro|€",
            r"\bsterlin|£",
            r"\bkuruş",
            r"\bsent\b|¢",
        ],
        "en" => [
            r"\bliras?\b|\btl\b|\btry\b|₺",
            r"\bdollars?\b|\$",
            r"\beuros?\b|€",
            r"\bpounds?\b|\bsterling\b|£",
            r"\bkuru[sş]",
            r"\bcents?\b|¢",
        ],
        "de" => [
            r"\bliras?\b|\btl\b|₺",
            r"dollar|\$",
            r"euro|€",
            r"pfund|£",
            r"\bkuru[sş]",
            r"\bcents?\b|¢",
        ],
        "ru" => [
            r"\bлир|\btl\b|₺",
            r"долл|\$",
            r"евро|€",
            r"фунт|стерлинг|£",
            r"\bкуруш",
            r"\bцент(?:а|у|ом|е|ы|ов|ам|ами|ах)?\b|¢",
        ],
        "ar" => [
            r"لير|\btl\b|₺",
            r"دولار|\$",
            r"يورو|€",
            r"جنيه|استرليني|إسترليني|£",
            r"قرش|قروش",
            r"\bو?سنت(?:ا|ات|ين)?\b|¢",
        ],
        _ => ["₺", r"\$", "€", "£", r"\bkuruş", "¢"],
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

/// Çevirinin uydurduğu para birimi sayısı (kaynakta lira varken "$") ve
/// kaynakta olup çeviride adı hiç geçmeyenler.
pub fn wrong_currencies(text: &str, source: &str, translation: &str, target: &str) -> usize {
    let known = |l: &str| matches!(l, "tr" | "en" | "de" | "ru" | "ar");
    if !known(source) {
        return 0;
    }
    let (s, t) = (currencies(text, source), currencies(translation, target));
    // Başka ülkelerin doları, "pound" ağırlık... kaynakta para yoksa sorulmaz.
    if !s.contains(&true) || s == t {
        return 0;
    }
    let lost = |i: usize| known(target) && source == "tr" && s[i] && !t[i];
    (0..s.len()).filter(|&i| t[i] && !s[i]).count() + (0..CENT).filter(|&i| lost(i)).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_country_has_its_official_name_in_english_only() {
        for (source, from, to) in [
            (
                "Türkiye büyüdü.",
                "Turkey's economy grew in Turkey.",
                "Türkiye's economy grew in Türkiye.",
            ),
            (
                "Türkiye'de Türk lirası",
                "Turkish lira in Turkey",
                "Turkish lira in Türkiye",
            ),
            (
                "Ülkemizin ihracatı",
                "Turkey’s exports",
                "Türkiye’s exports",
            ),
            (
                "Türkiye hedefte.",
                "The target has turkey.",
                "The target has Türkiye.",
            ),
            (
                "Hindi fiyatları arttı.",
                "Turkey prices rose.",
                "Turkey prices rose.",
            ),
            (
                "Türkiye'de hindi eti",
                "Turkey meat, turkey eggs in Turkey",
                "Turkey meat, turkey eggs in Türkiye",
            ),
            (
                "Türkiye Varlık Fonu",
                "Turkey Wealth Fund",
                "Türkiye Wealth Fund",
            ),
        ] {
            assert_eq!(official_country(from.into(), "en", source, "tr"), to);
        }
        let same = |t: &str, target: &str, text: &str, source: &str| {
            assert_eq!(official_country(t.into(), target, text, source), t);
        };
        same("Turkey", "de", "Türkiye", "tr");
        same("Turkey was served.", "en", "Подали индейку.", "ru");
        assert_eq!(
            official_country("in Turkey".into(), "en", "в Турции", "ru"),
            "in Türkiye"
        );
    }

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
        let ru = "Бюджет — 250 миллиардов турецких лий.".to_string();
        assert_eq!(
            whole_lira(ru, "ru"),
            "Бюджет — 250 миллиардов турецких лир."
        );
    }

    #[test]
    fn kurus_is_not_a_cent() {
        let k = |h: &str, l: &str| own_currency(h.to_string(), l, "Ekmek 50 kuruş.", "tr");
        assert_eq!(k("Bread is 50 cents.", "en"), "Bread is 50 kuruş.");
        assert_eq!(k("Brot kostet 50 Cent.", "de"), "Brot kostet 50 Kuruş.");
        assert_eq!(k("Хлеб стоит 50 центов.", "ru"), "Хлеб стоит 50 курушей.");
        assert_eq!(k("الخبز 50 سنتا.", "ar"), "الخبز 50 قرشا.");
        assert_eq!(k("ليرة و50 سنتا", "ar"), "ليرة و50 قرشا");
        let cents = own_currency("50 cents".into(), "en", "50 sent", "tr");
        assert_eq!(cents, "50 cents");
        assert_eq!(wrong_currencies("50 kuruş", "tr", "50 Cent", "de"), 2);
        assert_eq!(wrong_currencies("50 kuruş", "tr", "50 Kuruş", "de"), 0);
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
            2
        );
        assert_eq!(
            bad("Bütçe 7 milyar lira", "The budget is 7 billion lira", "en"),
            0
        );
        assert_eq!(
            bad("Dolar 40 lirayı geçti", "The dollar passed 40 lira", "en"),
            0
        );
        assert_eq!(bad("Bütçe 303 kuruştur", "The budget is 303.", "en"), 1);
        assert_eq!(bad("Kira 15 TL", "Die Miete beträgt 15.", "de"), 1);
        assert_eq!(bad("Kira 15 TL", "Арендная плата 15 долларов", "ru"), 2);
        assert_eq!(
            bad("Kira 15 TL", "Die Miete beträgt 15 Türkische Liras", "de"),
            0
        );
        assert_eq!(bad("Kira 15 avro", "Die Miete beträgt 15 Euro", "de"), 0);
        // Kaynakta para yok: "pound" ağırlıktır.
        assert_eq!(bad("3 libre et", "3 pounds of meat", "en"), 0);
    }
}
