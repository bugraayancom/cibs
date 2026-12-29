//! Türkçede söylenen ondalık sayılar: "iki nokta dokuz" → "2,9", "sıfır nokta
//! sıfır bir" → "0,01", "bir virgül iki milyara" → "1,2 milyara".
//!
//! Tam kısım ve kesir sözcükle ya da rakamla yazılmış olabilir. Kesirden sonra
//! gelen ikinci bir sayı ("iki nokta beş üç") birleştirilmez: tahmin edilmez.

use std::sync::LazyLock;

use regex::Regex;

use super::numex::{loose_turkish, lower, re, turkish_unit, TurkishUnit};
use super::text::Word;

/// Metindeki sözcük ve rakam öbekleri (bayt aralıkları).
fn tokens(t: &str) -> Vec<(usize, usize)> {
    re!(r"\d+(?:\.\d{3})*|[^\W\d_]+")
        .find_iter(t)
        .map(|m| (m.start(), m.end()))
        .collect()
}

/// Sözcüğün sayı kökü, değeri ve eki: "dokuzdan" → (9, "dan").
fn number_word(w: &str) -> Option<(TurkishUnit, String)> {
    let w = lower(w, "tr").replace("dörd", "dört");
    let base = if turkish_unit(&w).is_some() {
        w.as_str()
    } else {
        // "altıyla", "ikiydi": ünlüyle biten kökten sonra "y".
        let vowel = re!(r"^(iki|altı|yedi|yirmi|elli)y(?:l[ae]|[dm][ıiuü]\w*|s[ae]|ken)$");
        loose_turkish(&w).or_else(|| Some(vowel.captures(&w)?.get(1)?.as_str()))?
    };
    let ending = w[base.len()..].to_string();
    Some((turkish_unit(base)?, ending))
}

/// 1000'den küçük, sözcükle söylenen sayının birikimi.
fn add(group: Option<u64>, v: u64) -> Option<u64> {
    match group {
        None => Some(v),
        Some(g @ 2..=9) if v == 100 => Some(g * 100),
        Some(g) if v > 0 && v < 10 && g >= 10 && g % 10 == 0 => Some(g + v),
        Some(g) if (10..100).contains(&v) && g >= 100 && g % 100 == 0 => Some(g + v),
        Some(_) => None,
    }
}

struct Spoken {
    value: u64,
    /// Baştaki sıfırlarıyla rakamlar: "sıfır beş" → "05".
    digits: String,
    ending: String,
    /// Sayıdan sonraki öbek.
    next: usize,
}

/// `i`den başlayan sayı. `whole`: tam kısım, binler de olabilir; değilse kesir.
fn number(t: &str, toks: &[(usize, usize)], i: usize, whole: bool) -> Option<Spoken> {
    let text = |k: usize| toks.get(k).map(|&(a, b)| &t[a..b]);
    let joined = |k: usize| k == i || &t[toks[k - 1].1..toks[k].0] == " ";
    let first = text(i)?;
    if first.starts_with(|c: char| c.is_ascii_digit()) {
        let digits = first.replace('.', "");
        // "9'dan": rakamdan sonraki ek.
        let rest = &t[toks[i].1..];
        let ending = re!(r"^['’]([^\W\d_]+)")
            .captures(rest)
            .map_or(String::new(), |c| c[1].to_string());
        let next = i + 1 + usize::from(!ending.is_empty());
        return Some(Spoken {
            value: digits.parse().ok()?,
            digits,
            ending,
            next,
        });
    }
    let (mut zeros, mut group, mut total, mut below) = (0, None, 0u64, u64::MAX);
    let (mut ending, mut next) = (String::new(), i);
    while let Some(w) = text(next).filter(|_| joined(next)) {
        let Some((unit, end)) = number_word(w) else {
            break;
        };
        match unit {
            TurkishUnit::Number(0.0) if group.is_none() && total == 0 => {
                if whole && zeros > 0 {
                    break;
                }
                zeros += 1;
            }
            TurkishUnit::Number(v) => {
                if whole && zeros > 0 {
                    break;
                }
                let Some(g) = add(group, v as u64) else { break };
                group = Some(g);
            }
            TurkishUnit::Scale(s) if whole && (s as u64) < below => {
                total += group.take().unwrap_or(1) * s as u64;
                below = s as u64;
            }
            TurkishUnit::Scale(_) => break,
        }
        next += 1;
        ending = end;
        if !ending.is_empty() {
            break;
        }
    }
    let value = total + group.unwrap_or(0);
    let tail = group.map_or(String::new(), |g| g.to_string());
    (next > i).then(|| Spoken {
        value,
        digits: format!("{}{tail}", "0".repeat(zeros)),
        ending,
        next,
    })
}

pub(super) fn is_separator(w: &str) -> bool {
    matches!(lower(w, "tr").as_str(), "nokta" | "virgül")
}

/// Söylenen ondalık sayıları rakamla yazar.
pub fn written(t: &str) -> String {
    let toks = tokens(t);
    let mut out = String::with_capacity(t.len());
    let (mut last, mut i) = (0, 0);
    while i < toks.len() {
        let one = |a: usize, b: usize| &t[toks[a].1..toks[b].0] == " ";
        let read = || {
            let whole = number(t, &toks, i, true).filter(|n| n.ending.is_empty())?;
            let sep = whole.next;
            let &(a, b) = toks.get(sep)?;
            if !is_separator(&t[a..b]) || !one(sep - 1, sep) {
                return None;
            }
            toks.get(sep + 1).filter(|_| one(sep, sep + 1))?;
            let fraction = number(t, &toks, sep + 1, false)?;
            // "üç nokta bir nokta iki": madde ya da sürüm numarası.
            let chained = fraction.ending.is_empty()
                && toks.get(fraction.next).is_some_and(|&(a, b)| {
                    is_separator(&t[a..b]) && one(fraction.next - 1, fraction.next)
                });
            (!chained).then_some((whole, fraction))
        };
        let glued = t[..toks[i].0].ends_with([',', '.', '-', '/']) && i > 0 && {
            t[toks[i - 1].1..toks[i].0].len() == 1
        };
        let Some((whole, fraction)) = read().filter(|_| !glued) else {
            // Sayının ortasından başlanmaz; zincirin kalanı da atlanır.
            let mut skip = number(t, &toks, i, true).map_or(i + 1, |n| n.next);
            while let Some(n) = toks
                .get(skip)
                .filter(|&&(a, b)| is_separator(&t[a..b]))
                .and_then(|_| number(t, &toks, skip + 1, false))
            {
                skip = n.next;
            }
            i = skip.max(i + 1);
            continue;
        };
        out.push_str(&t[last..toks[i].0]);
        // "Saat on nokta otuzda" ondalık değildir.
        let clock = i > 0
            && lower(&t[toks[i - 1].0..toks[i - 1].1], "tr").starts_with("saat")
            && whole.value < 24
            && fraction.digits.len() == 2
            && fraction.digits < "60".to_string();
        let sign = if clock { '.' } else { ',' };
        out.push_str(&format!("{}{sign}{}", whole.value, fraction.digits));
        if !fraction.ending.is_empty() {
            out.push('\'');
            out.push_str(&fraction.ending);
        }
        i = fraction.next;
        last = toks[i - 1].1;
    }
    out.push_str(&t[last..]);
    out
}

/// Ayracın düştüğü yerlerde iki sayı sözcüğünün başlangıçları arasındaki süre
/// (sn). Konuşmada kaybolan "nokta" 0,48-0,80 bırakıyor; bitişik okunan
/// sayılarda ("otuz üç") süre 0,32'yi pek geçmiyor.
const LOST_SEPARATOR: f64 = 0.44;
/// Birleşemeyen iki sayı ("iki üç") arasında daha azı da kuşkuludur.
const LOST_BETWEEN_SEPARATE: f64 = 0.4;

/// Sözcük tek başına bir sayı parçası mı: kökü ve eki.
fn part(w: &Word) -> Option<(TurkishUnit, String)> {
    // Güven vermeyen modelin sözcük süreleri de tahmindir.
    w.confidence?;
    let text = w.text.trim_matches(|c: char| !c.is_alphanumeric());
    if text.contains(['\'', '’']) || text.starts_with(|c: char| c.is_ascii_digit()) {
        return None;
    }
    number_word(text)
}

/// Tanıma modelinin söylenen "nokta"yı düşürmüş olabileceği yerler: ayracın
/// gireceği sözcük sıraları. "iki dokuz", "sıfır beş", "on iki [..] sekiz".
pub fn lost_separators(words: &[Word]) -> Vec<usize> {
    places(words).into_iter().map(|p| p.0).collect()
}

/// Ayraç yerleri ve iki sayının ayraçsız da okunup okunamayacağı.
fn places(words: &[Word]) -> Vec<(usize, bool)> {
    let mut out = Vec::new();
    let mut before: Option<u64> = None;
    for i in 1..words.len() {
        let (Some((a, ending)), Some((b, _))) = (part(&words[i - 1]), part(&words[i])) else {
            before = None;
            continue;
        };
        let (TurkishUnit::Number(a), TurkishUnit::Number(b)) = (a, b) else {
            before = None;
            continue;
        };
        // Ekli sayının ("ikiye üç") ya da noktalamanın ardı yeni sayıdır.
        let closed =
            !ending.is_empty() || words[i - 1].text.ends_with([',', '.', ';', ':', '?', '!']);
        let (a, b) = (a as u64, b as u64);
        let group = before.or(Some(a));
        let joined = add(group, b);
        before = if closed { None } else { joined };
        if closed {
            continue;
        }
        let gap = words[i].start - words[i - 1].start;
        let lost = match joined {
            _ if a == 0 && b > 0 => {
                // "nokta sıfır beş": ayraç zaten duyulmuş.
                i < 2 || !is_separator(words[i - 2].text.trim_matches(|c: char| !c.is_alphabetic()))
            }
            Some(_) => gap >= LOST_SEPARATOR,
            None => gap >= LOST_BETWEEN_SEPARATE,
        };
        // Ardışık yıllar: "yirmi üç yirmi dört" bir ondalık değildir.
        let years = joined.is_none() && group.is_some_and(|g| g > 20 && g < 100) && b >= 20;
        if lost && !years {
            out.push((i, joined.is_some() && a > 0));
        }
    }
    out
}

/// İkinci dinleyişin duyduğu ayraçlar canlı metne eklenir; ayracın iki
/// yanındaki sözcükler iki dinleyişte de aynı olmalıdır.
///
/// İkinci değer: kuşkulu kalan yer var mı? İki model de "otuz üç" duyduysa
/// kuşku kalmaz; "iki dokuz" duydularsa kalır.
pub fn recovered(live: &[Word], second: &[Word]) -> (Vec<Word>, bool) {
    let plain = |w: &Word| -> String {
        lower(&w.text, "tr")
            .chars()
            .filter(|c| c.is_alphanumeric())
            .collect()
    };
    let heard: Vec<String> = second.iter().map(plain).collect();
    let (mut out, mut doubt) = (live.to_vec(), false);
    for (i, readable) in places(live).into_iter().rev() {
        let (a, b) = (plain(&live[i - 1]), plain(&live[i]));
        let found = (0..heard.len()).filter(|&k| heard[k] == a).find_map(|k| {
            // "virgül"ü ikinci model kimi zaman "bir gül", "ve gül" yazar.
            let (sep, next) = match (heard.get(k + 1)?.as_str(), heard.get(k + 2)?.as_str()) {
                ("nokta", _) => ("nokta", k + 2),
                ("virgül" | "virgil" | "bilgül" | "birgül", _) => ("virgül", k + 2),
                ("bir" | "ve", "gül") => ("virgül", k + 3),
                _ => return None,
            };
            (*heard.get(next)? == b).then_some(sep)
        });
        match found {
            Some(sep) => out.insert(
                i,
                Word {
                    text: sep.to_string(),
                    ..live[i].clone()
                },
            ),
            None if readable && heard.windows(2).any(|w| w[0] == a && w[1] == b) => {}
            None => doubt = true,
        }
    }
    (out, doubt)
}

#[cfg(test)]
mod tests {
    use super::{lost_separators, recovered};
    use crate::live::text::Word;
    use crate::live::turkish::digits;

    /// "on 0.16 iki 0.6 sekiz": sayılar, sonraki sözcüğe kadar geçen süredir.
    fn timed(s: &str) -> Vec<Word> {
        let (mut t, mut out) = (0.0, Vec::<Word>::new());
        for w in s.split(' ') {
            match w.parse::<f64>() {
                Ok(gap) => t += gap - 0.2,
                Err(_) => {
                    out.push(Word {
                        confidence: Some(0.9),
                        ..Word::new(w, t, t + 0.1)
                    });
                    t += 0.2;
                }
            }
        }
        out
    }

    #[test]
    fn a_dropped_separator_leaves_a_gap() {
        for (said, places) in [
            ("yaklaşık on iki 0.6 sekiz kilometre", vec![3]),
            ("yüzde otuz 0.7 üç", vec![2]),
            ("yüzde otuz üç", vec![]),
            ("iki üç kişi geldi", vec![]),
            ("iki 0.6 üç milyar", vec![1]),
            ("oran sıfır beş puan", vec![2]),
            ("bir nokta sıfır beş", vec![]),
            ("iki bin 0.6 beş", vec![]),
            ("ikiye 0.7 üç", vec![]),
            ("on iki, 0.7 sekiz", vec![]),
            ("yirmi üç 0.5 yirmi dört sezonu", vec![]),
        ] {
            assert_eq!(lost_separators(&timed(said)), places, "{said}");
        }
    }

    #[test]
    fn the_second_listener_restores_only_what_it_heard() {
        let fixed = |live: &str, second: &str| {
            let (w, doubt) = recovered(&timed(live), &timed(second));
            let text: Vec<&str> = w.iter().map(|w| w.text.as_str()).collect();
            (digits(&text.join(" ")), doubt)
        };
        let live = "tam on iki 0.6 sekiz kilometre";
        assert_eq!(
            fixed(live, "Tam on iki nokta sekiz kilometre."),
            ("tam 12,8 kilometre".into(), false)
        );
        assert_eq!(
            fixed(live, "Tam on iki bir gül sekiz kilometre."),
            ("tam 12,8 kilometre".into(), false)
        );
        // Başka sayılar duyduysa tahmin edilmez.
        assert!(fixed(live, "Tam on iki nokta dokuz kilometre.").1);
        assert!(fixed(live, "Tam on iki sekiz kilometre.").1);
        // İkisi de bitişik duyduysa ara yalnız duraktır.
        assert!(!fixed("yüzde otuz 0.5 üç", "Yüzde otuz üç.").1);
    }

    #[test]
    fn both_words_for_the_separator() {
        for (said, want) in [
            ("yüzde iki nokta dokuz arttı", "yüzde 2,9 arttı"),
            ("Bir virgül iki milyar lira", "1,2 milyar lira"),
            ("sıfır nokta sıfır bir", "0,01"),
            ("sıfır virgül beş puan", "0,5 puan"),
            ("yüzde otuz nokta üç", "yüzde 30,3"),
            ("yüz yirmi beş nokta yetmiş beş", "125,75"),
            ("bin iki yüz elli virgül beş ton", "1250,5 ton"),
            ("on iki bin üç yüz nokta dört", "12300,4"),
            ("üç nokta yüz yirmi beş", "3,125"),
            ("2 nokta 9 milyon", "2,9 milyon"),
            ("30 virgül üç", "30,3"),
            ("üç nokta sıfır sıfır dört", "3,004"),
        ] {
            assert_eq!(digits(said), want);
        }
    }

    #[test]
    fn endings_follow_the_number_or_the_unit() {
        for (said, want) in [
            ("yüzde iki nokta dokuzdan", "yüzde 2,9'dan"),
            ("yüzde beş virgül dörde çıktı", "yüzde 5,4'e çıktı"),
            ("dört nokta altıya", "4,6'ya"),
            ("iki nokta yirmi beşlik artış", "2,25'lik artış"),
            ("bir nokta iki milyara", "1,2 milyara"),
            ("üç nokta dört milyonun", "3,4 milyonun"),
            ("2 nokta 9'dan 3 virgül 1'e", "2,9'dan 3,1'e"),
            ("on nokta beş milyarlık", "10,5 milyarlık"),
        ] {
            assert_eq!(digits(said), want);
        }
    }

    #[test]
    fn what_is_not_a_decimal_stays() {
        for s in [
            "iki nokta arasında",
            "bu noktada iki kişi",
            "nokta iki",
            "üç nokta bir nokta iki",
            "geldiği nokta beş yıl önceki",
        ] {
            assert_eq!(digits(s), s);
        }
        assert_eq!(digits("saat on nokta otuzda"), "saat 10.30'da");
        // Kesrin ardındaki ikinci sayı tahminle eklenmez.
        assert_eq!(digits("iki nokta beş üç"), "2,5 üç");
    }
}
