//! Çevirideki rakamların hedef dilin yazımına uyması ve kaynaktaki değeri
//! taşıması: "28.075" İngilizcede "28,075" olur; model "28,75" ya da "28055"
//! yazdıysa kaynağın değeri yerine konur.
//!
//! Yalnız rakamla yazılmış öbeklere dokunur ve yalnız kaynakta kesin bilinen
//! değeri yazar; eşi belirsiz kalan sayı olduğu gibi kalır, uyarı onu işaretler.

use std::sync::LazyLock;

use regex::Regex;

use super::numex::{self, re, same};

/// Dilin binlik ayracı ve ondalık imi; bilinmiyorsa `None`.
fn signs(lang: &str) -> Option<(char, char)> {
    Some(match lang {
        "en" | "ar" => (',', '.'),
        "tr" | "de" | "es" | "it" | "pt" => ('.', ','),
        "ru" | "fr" => ('\u{a0}', ','),
        _ => return None,
    })
}

const SPACES: [char; 5] = [' ', '\u{a0}', '\u{2009}', '\u{202f}', '\''];

/// Rakam öbeğinin, dilin kurallarına göre tek okunuşu. Kurala uymayan yazım
/// (İngilizcede "28,75", "5,020.000,0") ve saatler `None` verir.
pub fn strict(token: &str, lang: &str) -> Option<f64> {
    let (thousands, decimal) = signs(lang)?;
    let (whole, fraction) = token.split_once(decimal).unwrap_or((token, ""));
    let mut parts = whole.split(|c| c == thousands || SPACES.contains(&c));
    let first = parts.next()?;
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let rest: Vec<&str> = parts.collect();
    let grouped =
        rest.is_empty() || (first.len() <= 3 && rest.iter().all(|p| p.len() == 3 && digits(p)));
    if !digits(first) || !grouped || !(fraction.is_empty() || digits(fraction)) {
        return None;
    }
    format!("{first}{}.{fraction}0", rest.concat()).parse().ok()
}

/// Değerin o dildeki yazımı. `group`: dört basamaklılar da ayrılır.
fn write(v: f64, lang: &str, group: bool) -> String {
    let s = format!("{v}");
    let (whole, fraction) = s.split_once('.').unwrap_or((&s, ""));
    sign(whole, fraction, lang, group)
}

fn sign(whole: &str, fraction: &str, lang: &str, group: bool) -> String {
    let (thousands, decimal) = signs(lang).unwrap_or(('\u{a0}', ','));
    let mut out = String::new();
    let least = if group && thousands != '\u{a0}' { 4 } else { 5 };
    for (i, c) in whole.chars().enumerate() {
        if i > 0 && whole.len() >= least && (whole.len() - i) % 3 == 0 {
            out.push(thousands);
        }
        out.push(c);
    }
    if !fraction.is_empty() {
        out.push(decimal);
        out.push_str(fraction);
    }
    out
}

/// Metindeki rakamla yazılmış bir değer: "28,075", "5 million 20 thousand".
#[derive(Debug, Clone)]
struct Amount {
    start: usize,
    end: usize,
    /// Rakam öbeğinin sonu; ardından çarpan gelebilir.
    token_end: usize,
    scale: f64,
    value: Option<f64>,
}

fn amounts(t: &str, lang: &str) -> Vec<Amount> {
    let toks = numex::tokens(t, lang);
    let is_digit = |i: usize| {
        toks.get(i)
            .is_some_and(|&(a, _)| t.as_bytes()[a].is_ascii_digit())
    };
    let scale_after = |i: usize| -> Option<(usize, f64)> {
        let (&(_, end), &(a, b)) = (toks.get(i)?, toks.get(i + 1)?);
        matches!(&t[end..a], "" | " " | "\u{a0}" | "-")
            .then(|| numex::scale_word(&t[a..b], lang))?
            .map(|s| (i + 1, s))
    };
    let mut out = Vec::new();
    let mut i = 0;
    while i < toks.len() {
        let (start, token_end) = toks[i];
        let glued = t[..start]
            .chars()
            .next_back()
            .is_some_and(char::is_alphanumeric);
        // Arapçada "ve" sayıya bitişir: "و20".
        let glued = glued && !(lang == "ar" && re!(r"(?:^|[^\w])[وبل]$").is_match(&t[..start]));
        if !is_digit(i) || glued {
            i += 1;
            continue;
        }
        let mut a = Amount {
            start,
            end: token_end,
            token_end,
            scale: 1.0,
            value: strict(&t[start..token_end], lang),
        };
        if let Some((j, s)) = scale_after(i) {
            (i, a.scale, a.end) = (j, s, toks[j].1);
            a.value = a.value.map(|v| v * s);
        }
        // "5 million and 20 thousand", "5 ملايين و20 ألف"
        let mut below = a.scale;
        while below > 1.0 {
            let Some(n) = [i + 1, i + 2].into_iter().find(|n| is_digit(*n)) else {
                break;
            };
            let (b, e) = toks[n];
            if !matches!(
                &t[a.end..b],
                " " | "\u{a0}" | " and " | " und " | " и " | " و" | " و "
            ) {
                break;
            }
            let (next, s) = scale_after(n).unwrap_or((n, 1.0));
            let Some(v) = strict(&t[b..e], lang).map(|v| v * s) else {
                break;
            };
            if v == 0.0 || v >= below {
                break;
            }
            a.value = a.value.map(|x| x + v);
            (i, below, a.end) = (next, s, toks[next].1);
            a.token_end = a.end; // zincir ancak bütünüyle değişir
        }
        out.push(a);
        i += 1;
    }
    out
}

/// Kurala uymayan yazımın öbür okunuşları: tam ve ondalık basamaklar.
fn other_readings(token: &str) -> Vec<(String, String)> {
    let parts: Vec<&str> = token.split(|c: char| !c.is_ascii_digit()).collect();
    let mut out = Vec::new();
    if parts.len() < 2 || token.contains(':') {
        return out;
    }
    let (last, init) = parts.split_last().expect("iki parça");
    if parts[1..].iter().all(|p| p.len() == 3) {
        out.push((parts.concat(), String::new()));
    }
    out.push((init.concat(), last.to_string()));
    out
}

/// Yanlış yazılmış sayı, kaynaktaki `v`nin bozuk hâli olabilir mi?
fn resembles(v: f64, written: &str, value: Option<f64>) -> bool {
    let plain = |s: &str| -> String { s.chars().filter(char::is_ascii_digit).collect() };
    let nonzero = |s: &str| -> String { s.chars().filter(|c| ('1'..='9').contains(c)).collect() };
    let want = plain(&format!("{v}"));
    let mut seen = vec![plain(written)];
    seen.extend(value.map(|x| plain(&format!("{x}"))));
    seen.iter().any(|got| {
        let same_digits = nonzero(got) == nonzero(&want);
        let (a, b) = (want.trim_end_matches('0'), got.trim_end_matches('0'));
        let one_slip = a.len().min(b.len()) >= 3 && one_apart(a.as_bytes(), b.as_bytes());
        // "28 thousand": sondaki basamaklar düşmüş.
        let agree = a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count();
        let same_size = got.len() == want.len() && want.len() >= 4 && agree >= 1;
        same_digits || one_slip || same_size
    })
}

/// Tek basamak değişmiş, düşmüş ya da eklenmiş mi?
fn one_apart(a: &[u8], b: &[u8]) -> bool {
    let (a, b) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let head = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    match b.len() - a.len() {
        0 => a.get(head + 1..).unwrap_or(&[]) == b.get(head + 1..).unwrap_or(&[]),
        1 => a[head..] == b[head + 1..],
        _ => false,
    }
}

fn clock_like(token: &str) -> bool {
    re!(r"^(?:[01]?\d|2[0-3])[.:][0-5]\d$").is_match(token)
}

/// Çevirideki sayıları kaynağa göre düzeltir.
pub fn repaired(source: &str, sl: &str, translation: &str, tl: &str) -> String {
    let foreign_digits = |c: char| c.is_numeric() && !c.is_ascii();
    if signs(sl).is_none() || signs(tl).is_none() || translation.contains(foreign_digits) {
        return translation.to_string();
    }
    let said = numex::numbers(source, sl);
    let there = amounts(source, sl);
    // "14.30" Türkçede ondalık sayı değildir: kesin okunmayan öbek sorulmaz.
    let doubtful: Vec<f64> = there
        .iter()
        .filter(|a| a.value.is_none())
        .flat_map(|a| other_readings(&source[a.start..a.token_end]))
        .filter_map(|(w, f)| format!("{w}.{f}0").parse().ok())
        .collect();
    let known: Vec<f64> = said
        .stated
        .iter()
        .filter(|v| !v.soft)
        .map(|v| v.value)
        .filter(|v| !doubtful.iter().any(|d| same(*d, *v)))
        .collect();
    let is_said = |v: f64| said.possible.iter().any(|p| same(*p, v));
    let mut out = translation.to_string();

    // 1. Değer doğru, yazım başka dilin: "5,020.000" → "5,020,000".
    for a in amounts(&out, tl).iter().rev() {
        if a.value.is_some_and(is_said) || a.token_end == a.end && a.scale > 1.0 {
            continue;
        }
        let token = &out[a.start..a.token_end];
        if clock_like(token) && source.contains(token) {
            continue;
        }
        let right = other_readings(token).into_iter().find(|(w, f)| {
            format!("{w}.{f}0")
                .parse::<f64>()
                .is_ok_and(|v| known.iter().any(|k| same(*k, v * a.scale)))
        });
        if let Some((w, f)) = right {
            out.replace_range(a.start..a.token_end, &sign(&w, &f, tl, true));
        }
    }

    // 2. Değer yanlış: kaynakta karşılığı kalmayan sayının bozulmuş hâli.
    for v in numex::compare(source, sl, &out, tl).missing {
        if v < 10.0 || !known.iter().any(|k| same(*k, v)) {
            continue;
        }
        let wrong: Vec<Amount> = amounts(&out, tl)
            .into_iter()
            .filter(|a| !a.value.is_some_and(is_said) && !out[a.start..a.end].contains(':'))
            .filter(|a| resembles(v, &out[a.start..a.token_end], a.value))
            .collect();
        if let [a] = &wrong[..] {
            let group = out[a.start..a.token_end].contains([',', '.']);
            out.replace_range(a.start..a.end, &write(v, tl, group));
        }
    }
    out
}

/// Çevirmenin taşıyamadığı büyük sayıların yerine geçen kısa sayılar.
pub struct StandIns {
    pub text: String,
    /// (yerine yazılan, asıl değer)
    pairs: Vec<(f64, f64)>,
}

/// Son iki basamak korunur; hedef dildeki çoğul eki sayıya uymayı sürdürür.
pub fn stand_ins(source: &str, sl: &str) -> Option<StandIns> {
    let taken = numex::numbers(source, sl).possible;
    let mut pairs: Vec<(f64, f64)> = Vec::new();
    let mut text = source.to_string();
    for a in amounts(source, sl).iter().rev() {
        let Some(v) = a.value.filter(|v| *v >= 1000.0 && v.fract() == 0.0) else {
            continue;
        };
        let short = [400.0, 600.0, 700.0, 300.0, 800.0]
            .into_iter()
            .map(|h| h + v % 100.0)
            .find(|s| {
                !taken
                    .iter()
                    .chain(pairs.iter().map(|p| &p.0))
                    .any(|t| t == s)
            })?;
        text.replace_range(a.start..a.end, &format!("{short}"));
        pairs.push((short, v));
    }
    (!pairs.is_empty()).then_some(StandIns { text, pairs })
}

impl StandIns {
    /// Çevirideki kısa sayıları asıllarıyla değiştirir; biri eksikse `None`.
    pub fn restore(&self, translation: &str, target: &str) -> Option<String> {
        signs(target)?;
        let mut out = translation.to_string();
        for (short, v) in &self.pairs {
            let found: Vec<Amount> = amounts(&out, target)
                .into_iter()
                .filter(|a| a.value == Some(*short) && a.scale == 1.0)
                .collect();
            let [a] = &found[..] else { return None };
            out.replace_range(a.start..a.end, &write(*v, target, true));
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to(source: &str, translation: &str, tl: &str) -> String {
        repaired(source, "tr", translation, tl)
    }

    #[test]
    fn each_language_reads_its_own_signs() {
        for (token, lang, want) in [
            ("28,075", "en", Some(28075.0)),
            ("28.075", "en", Some(28.075)),
            ("28.075", "tr", Some(28075.0)),
            ("28,075", "de", Some(28.075)),
            ("28 075", "ru", Some(28075.0)),
            ("28,75", "en", None),
            ("14.30", "tr", None),
            ("1.250.000,5", "de", Some(1_250_000.5)),
            ("5,020.000", "en", Some(5020.0)),
            ("9:30", "en", None),
        ] {
            assert_eq!(strict(token, lang), want, "{token} {lang}");
        }
    }

    #[test]
    fn signs_follow_the_target_language() {
        let s = "Kasada 5.020.000 euro var.";
        assert_eq!(
            to(s, "It has 5,020.000 euros.", "en"),
            "It has 5,020,000 euros."
        );
        assert_eq!(
            to(s, "Es hat 5,020,000 Euro.", "de"),
            "Es hat 5.020.000 Euro."
        );
        assert_eq!(to(s, "5.020.000 евро", "ru"), "5\u{a0}020\u{a0}000 евро");
        assert_eq!(to("3.040 kişi", "3.040 people", "en"), "3,040 people");
        assert_eq!(to("7,2 milyar", "7,2 billion", "en"), "7.2 billion");
        // Doğru yazılmışa dokunulmaz.
        for (s, t, l) in [
            ("7,2 milyar", "7.2 billion", "en"),
            ("2 milyon 500 bin", "2.5 million", "en"),
            ("Saat 14.30'da", "um 14.30 Uhr", "de"),
            ("14.30'da başlar", "beginnt um 14.30 Uhr", "de"),
            ("2019 yılında 3040 kişi", "3040 people in 2019", "en"),
            ("5 milyon 20 bin", "5 Millionen und 20 Tausend", "de"),
        ] {
            assert_eq!(to(s, t, l), t);
        }
    }

    #[test]
    fn a_wrong_value_gives_way_to_the_one_said() {
        for (s, t, l, want) in [
            ("28.075 lira", "28,75 lira", "en", "28,075 lira"),
            ("28.075 lira", "28055 ليرة", "ar", "28,075 ليرة"),
            ("3040 kişi", "3400 человек", "ru", "3040 человек"),
            (
                "45.000.004 ev",
                "45.000.000 Häuser",
                "de",
                "45.000.004 Häuser",
            ),
            ("12.005 konut", "12,5 Häuser", "de", "12.005 Häuser"),
            ("28.075 lira", "28 thousand liras", "en", "28,075 liras"),
        ] {
            assert_eq!(to(s, t, l), want);
        }
        // Benzemeyen ya da eşi belirsiz sayı değişmez; uyarıya kalır.
        for (s, t) in [
            ("1,5 saat", "90 minutes"),
            ("28.075 lira", "in 2019"),
            ("28.075 lira", "28055 or 28065 lira"),
        ] {
            assert_eq!(to(s, t, "en"), t);
        }
    }

    #[test]
    fn stand_ins_carry_large_numbers() {
        let s = stand_ins("Gider 28.075 liradan 5 milyon liraya çıktı.", "tr").unwrap();
        assert_eq!(s.text, "Gider 475 liradan 400 liraya çıktı.");
        assert_eq!(
            s.restore("It rose from 475 liras to 400 liras.", "en")
                .unwrap(),
            "It rose from 28,075 liras to 5,000,000 liras."
        );
        assert_eq!(s.restore("It rose to 475 liras.", "en"), None);
        assert!(stand_ins("Gider 280 lira.", "tr").is_none());
    }
}
