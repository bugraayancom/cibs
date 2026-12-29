//! Rakamla çarpan sözcüğünün karışık yazıldığı sayıları tek sayıya toplar:
//! "3 milyon 412 bin 655" → "3.412.655", "3 million 412 thousand" → "3,412,000".
//!
//! Yalnız aralarında tek boşluk (İngilizcede "and") olan, çarpanı küçülerek
//! giden öbekler birleşir; "3, 5 ve 7", "5 bin 10 bin", "2 bin 2023'te" ayrı
//! sayılardır.

use std::sync::LazyLock;

use regex::Regex;

use super::numex::re;
use super::text::is_unspaced;

const MONTHS: &str = "ocak şubat mart nisan mayıs haziran temmuz ağustos eylül ekim kasım aralık \
january february march april may june july august september october november december";

struct Group {
    value: u64,
    scale: u64,
    end: usize,
    /// Çarpanın eki: "bin|e", "milyon|dan".
    ending: String,
}

fn scale(word: &str, lang: &str) -> Option<(u64, String)> {
    let table: &[(&str, u64)] = match lang {
        "tr" => &[
            ("trilyon", 1_000_000_000_000),
            ("milyar", 1_000_000_000),
            ("milyon", 1_000_000),
            ("bin", 1_000),
        ],
        "en" => &[
            ("trillion", 1_000_000_000_000),
            ("billion", 1_000_000_000),
            ("million", 1_000_000),
            ("thousand", 1_000),
            ("hundred", 100),
        ],
        _ => {
            let v = super::numex::scale_word(word, lang)?;
            return Some((v as u64, String::new()));
        }
    };
    let word = super::numex::lower(word, lang);
    table.iter().find_map(|(name, v)| {
        let rest = word.strip_prefix(name)?;
        let case =
            lang == "tr" && re!(r"^(?:y?[ıiuüae]|[ıiuü]n|[dt][ae]n?|[dt][ae]ki)$").is_match(rest);
        (rest.is_empty() || case).then(|| (*v, rest.to_string()))
    })
}

fn small_word(word: &str) -> Option<u64> {
    const UNITS: [&str; 8] = ["iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"];
    UNITS.iter().position(|u| *u == word).map(|i| i as u64 + 2)
}

/// `t`nin başındaki tam sayı ve varsa çarpanı.
fn group(t: &str, lang: &str, first: bool) -> Option<Group> {
    let number = match lang {
        "tr" | "de" => re!(r"^(\d{1,3}(?:\.\d{3})+|\d+)"),
        "ru" => re!(r"^(\d{1,3}(?:[ \x{a0}\x{202f}]\d{3})+|\d+)"),
        _ => re!(r"^(\d{1,3}(?:,\d{3})+|\d+)"),
    };
    let word = re!(r"^[^\W\d_]+");
    let (value, mut end) = match number.find(t) {
        Some(m) => (
            m.as_str()
                .replace(['.', ',', ' ', '\u{a0}', '\u{202f}'], "")
                .parse()
                .ok()?,
            m.end(),
        ),
        None if lang == "tr" && !first => {
            let m = word.find(t)?;
            // "208 bin bir oy"; ama "5 bin bir araya gelen".
            let one = re!(r"^bir \p{L}").is_match(t)
                && !re!(r"^bir (?:ara|an|daha\b|d[ea]\b|yan|kez|kere|defa|kıs[ım]|bölüm|şey|tek|taraf|süre|çok|kaç|gün|yıl|hafta|saat)")
                    .is_match(t);
            let value = small_word(m.as_str()).or_else(|| one.then_some(1))?;
            (value, m.end())
        }
        None => return None,
    };
    // "5,5", "15.30", "15:30", "20'si", "3-4": bölünmez.
    if re!(r"^(?:[.,:/]\d|[-–%]|[^\W\d_])").is_match(&t[end..]) {
        return None;
    }
    let mut g = Group {
        value,
        scale: 1,
        end,
        ending: String::new(),
    };
    if let Some(m) = t[end..].strip_prefix(' ').and_then(|r| word.find(r)) {
        if let Some((s, ending)) = scale(m.as_str(), lang) {
            end += 1 + m.end();
            (g.scale, g.end, g.ending) = (s, end, ending);
        } else if !first
            && MONTHS
                .split(' ')
                .any(|x| x == super::numex::lower(m.as_str(), lang))
        {
            return None; // "100 bin 15 Temmuz'da"
        }
    }
    Some(g)
}

/// Karışık yazılmış sayıları birleştirir; `write` değeri o dilde yazar.
pub fn join(text: &str, lang: &str, write: fn(u64) -> String) -> String {
    let mut out = String::with_capacity(text.len());
    let (mut last, mut i) = (0, 0);
    while let Some(m) = re!(r"\d").find_at(text, i) {
        let start = m.start();
        i = re!(r"^[\d.,:]+")
            .find(&text[start..])
            .map_or(m.end(), |m| start + m.end());
        let glued = text[..start].chars().next_back().is_some_and(|c| {
            (c.is_alphanumeric() && !is_unspaced(c)) || matches!(c, '.' | ',' | '-' | '–')
        });
        let Some(first) = group(&text[start..], lang, true)
            .filter(|g| !glued && g.scale > 1 && g.value.checked_mul(g.scale).is_some())
        else {
            continue;
        };
        let (mut total, mut below) = (first.value * first.scale, first.scale);
        let (mut end, mut ending, mut parts) = (start + first.end, first.ending, 1);
        while below > 1 && ending.is_empty() {
            let rest = &text[end..];
            let skip = match lang {
                "en" if rest.starts_with(" and ") => " and ".len(),
                "de" if rest.starts_with(" und ") => " und ".len(),
                "ru" if rest.starts_with(" и ") => " и ".len(),
                "ar" if rest.starts_with(" و ") => " و ".len(),
                "ar" if rest.starts_with(" و") => " و".len(),
                _ if rest.starts_with(' ') => 1,
                _ => break,
            };
            let Some(g) = group(&rest[skip..], lang, false) else {
                break;
            };
            // "5 bin 10 bin", "2 bin 2023'te": yeni bir sayı.
            if g.scale >= below || g.value.saturating_mul(g.scale) >= below || g.value == 0 {
                break;
            }
            total += g.value * g.scale;
            (below, end, ending) = (g.scale, end + skip + g.end, g.ending);
            parts += 1;
        }
        if parts > 1 {
            out.push_str(&text[last..start]);
            if ending.is_empty() {
                out.push_str(&write(total));
            } else {
                out.push_str(&format!("{}'{ending}", super::turkish::grouped(total)));
            }
            last = end;
        }
        i = end;
    }
    out.push_str(&text[last..]);
    out
}

#[cfg(test)]
mod tests {
    use crate::live::numex::compare;
    use crate::live::{english, turkish};

    fn all(read: fn(&str) -> String, cases: &[(&str, &str)]) {
        let wrong: Vec<_> = cases
            .iter()
            .map(|(said, want)| (*said, *want, read(said)))
            .filter(|(_, want, got)| want != got)
            .collect();
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn turkish_digits_mixed_with_scales() {
        all(
            turkish::digits,
            &[
                ("3 milyon 412 bin 655 kişi", "3.412.655 kişi"),
                ("7 milyar 200 milyon lira", "7,2 milyar lira"),
                ("2 bin 500 kişi", "2500 kişi"),
                ("4 bin 6 öğrenci", "4006 öğrenci"),
                ("14 bin beş yüz oy", "14.500 oy"),
                ("14 bin beş oy", "14.005 oy"),
                ("208 bin bir TL'ye", "208.001 TL'ye"),
                ("393 bin bir oy", "393.001 oy"),
                ("5 bin bir araya geldi", "5 bin bir araya geldi"),
                ("3 milyon dört yüz on iki bin", "3.412.000"),
                ("üç milyon 412 bin", "3.412.000"),
                ("14 bin kişi", "14 bin kişi"),
                ("3,5 milyon kişi", "3,5 milyon kişi"),
            ],
        );
    }

    #[test]
    fn turkish_case_endings() {
        all(
            turkish::digits,
            &[
                ("14 bine çıktı", "14 bine çıktı"),
                ("sayı 14 bin 200'e çıktı", "sayı 14.200'e çıktı"),
                ("3 milyon 412 bine çıktı", "3.412.000'e çıktı"),
                ("2 milyon 50 binden fazla", "2.050.000'den fazla"),
                ("on dört bine çıktı", "14 bine çıktı"),
                ("üç milyon iki yüz bine çıktı", "3.200.000'e çıktı"),
                ("iki milyondan fazla", "2 milyondan fazla"),
                ("on iki milyondan fazla", "12 milyondan fazla"),
            ],
        );
    }

    #[test]
    fn eleven_in_every_place() {
        all(
            turkish::digits,
            &[
                ("on bir kişi", "11 kişi"),
                ("on birinci sırada", "11. sırada"),
                ("saat on birde", "saat 11'de"),
                ("yüz on bir oy", "111 oy"),
                ("on bir bin oy", "11 bin oy"),
                ("bin dokuz yüz on birde", "1911'de"),
                ("yirmi bir kişiden on biri", "21 kişiden 11'i"),
                ("11 bin 11 kişi", "11.011 kişi"),
            ],
        );
    }

    #[test]
    fn lists_and_neighbours_stay_apart() {
        for s in [
            "3, 5 ve 7",
            "3, 5, 7 ve 11",
            "5 bin 10 bin arası",
            "5 bin, 200 kişi",
            "2 bin 2023'te",
            "3 milyon 5 milyon",
            "100 bin 15 Temmuz'da",
            "2 bin 5,5 metrelik",
            "2 bin 15.30'da",
            "2 ve 3 bin kişi",
        ] {
            assert_eq!(turkish::digits(s), s);
        }
        for s in [
            "3, 5 and 7",
            "5 thousand 10 thousand",
            "5 thousand, 200 people",
            "2 million 5 million",
            "3.5 million 200",
            "between 3 million and 5 million",
        ] {
            assert_eq!(english::digits(s), s);
        }
    }

    #[test]
    fn english_digits_mixed_with_scales() {
        all(
            english::digits,
            &[
                ("3 million 412 thousand 655 people", "3,412,655 people"),
                ("3 million four hundred twelve thousand", "3,412,000"),
                ("2 thousand 500 votes", "2500 votes"),
                ("2 thousand and 6 votes", "2006 votes"),
                ("3 hundred and 20 votes", "320 votes"),
                ("14 thousand people", "14 thousand people"),
            ],
        );
    }

    #[test]
    fn the_check_reads_the_same_values() {
        let ok = |a: &str, la: &str, b: &str, lb: &str| {
            let there = compare(a, la, b, lb);
            let back = compare(b, lb, a, la);
            assert!(
                there.count() + back.count() == 0,
                "{a} | {b}: {there:?} {back:?}"
            );
        };
        ok("3 milyon 412 bin 655 kişi", "tr", "3,412,655 people", "en");
        ok(
            "3 milyon 412 bin 655 kişi",
            "tr",
            "3 million 412 thousand 655 people",
            "en",
        );
        ok(
            "3.412.655 kişi",
            "tr",
            "3 million 412 thousand 655 people",
            "en",
        );
        ok("sayı 14 bine çıktı", "tr", "it rose to 14,000", "en");
        ok("sayı 14 bini aştı", "tr", "it passed 14 thousand", "en");
        ok("14 binden fazla", "tr", "more than 14,000", "en");
        ok("3 milyondan fazla", "tr", "more than 3 million", "en");
        ok("2 milyon 50 bine çıktı", "tr", "it rose to 2,050,000", "en");
        ok("on bir kişi", "tr", "eleven people", "en");
        ok("on birinci sırada", "tr", "in 11th place", "en");
        ok("on birde başladı", "tr", "it began at 11", "en");
        ok("3, 5 ve 7", "tr", "3, 5 and 7", "en");
        ok("12, 15 ve 17", "tr", "12, 15 and 17", "en");
        ok("100 200 300 kişi", "tr", "100, 200, 300 people", "en");
        ok("14 binada", "tr", "in 14 buildings", "en");
        // Birleşen liste ve yanlış basamak yakalanır.
        assert!(compare("12, 15 ve 17", "tr", "12,517", "en").count() > 0);
        assert!(compare("3 milyon 412 bin 655", "tr", "3,412,000", "en").count() > 0);
        assert!(compare("14 bine çıktı", "tr", "it rose to 14", "en").count() > 0);
    }
}
