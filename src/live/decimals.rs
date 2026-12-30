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
        let before = i
            .checked_sub(1)
            .map(|k| lower(&t[toks[k].0..toks[k].1], "tr"));
        let percent = before.as_deref() == Some("yüzde");
        // "bir buçuk kat", "yüzde iki buçuğa": 1,5 ve 2,5. "Yedi buçukta" saattir.
        let half = || {
            let whole = number(t, &toks, i, true).filter(|n| n.ending.is_empty() && n.value > 0)?;
            let k = whole.next;
            let &(a, b) = toks.get(k).filter(|_| one(k - 1, k))?;
            let w = lower(&t[a..b], "tr");
            let ending = w
                .strip_prefix("buçu")?
                .strip_prefix(['k', 'ğ'])?
                .to_string();
            let after = toks.get(k + 1).map(|&(a, b)| lower(&t[a..b], "tr"));
            let clock = before.as_ref().is_some_and(|w| w.starts_with("saat"))
                || !percent && !ending.is_empty()
                || after.is_some_and(|w| w == "gibi" || w.starts_with("sular"));
            (!clock).then_some((whole.value, ending, k + 1))
        };
        if let Some((value, ending, next)) = half().filter(|_| !glued) {
            out.push_str(&t[last..toks[i].0]);
            out.push_str(&format!("{value},5"));
            if !ending.is_empty() {
                out.push_str(&format!("'{ending}"));
            }
            i = next;
            last = toks[i - 1].1;
            continue;
        }
        // "yüzde otuz beş kırk", "üç beş milyon": 35-40, 3-5 milyon.
        let range = || {
            let mut low = number(t, &toks, i, false).filter(|n| n.ending.is_empty())?;
            // "yüz iki yüz bin": 102 değil, 100-200.
            let word = |k: usize| toks.get(k).map(|&(a, b)| lower(&t[a..b], "tr"));
            if low.value == 102 && word(i + 1).as_deref() == Some("iki") {
                let again = word(i + 2).is_some_and(|w| w == "yüz");
                (low.value, low.next) = if again { (100, i + 1) } else { (102, low.next) };
            }
            let next = toks.get(low.next).filter(|_| one(low.next - 1, low.next))?;
            let high = number(t, &toks, low.next, false)?;
            let scaled = high.ending.is_empty()
                && toks.get(high.next).is_some_and(|&(a, b)| {
                    let w = lower(&t[a..b], "tr");
                    let scales = ["bin", "milyon", "milyar", "trilyon"];
                    scales.iter().any(|s| w.starts_with(s)) && !w.starts_with("bina")
                });
            let spoken = !t[next.0..].starts_with(|c: char| c.is_ascii_digit());
            (spoken && (percent || scaled) && roughly(low.value, high.value)).then_some((low, high))
        };
        if let Some((low, high)) = range().filter(|_| !glued) {
            out.push_str(&t[last..toks[i].0]);
            out.push_str(&format!("{}-{}", low.value, high.value));
            if !high.ending.is_empty() {
                out.push_str(&format!("'{}", high.ending));
            }
            i = high.next;
            last = toks[i - 1].1;
            continue;
        }
        let Some((whole, fraction)) = read().filter(|_| !glued) else {
            // Sayının ortasından başlanmaz; zincirin kalanı da atlanır.
            let mut skip = number(t, &toks, i, true).map_or(i + 1, |n| n.next);
            while let Some(n) = toks
                .get(skip)
                .filter(|&&(a, b)| {
                    is_separator(&t[a..b])
                        && one(skip - 1, skip)
                        && skip + 1 < toks.len()
                        && one(skip, skip + 1)
                })
                .and_then(|_| number(t, &toks, skip + 1, false))
            {
                skip = n.next;
            }
            // "yüzde beş nokta yani": ardında sayı yoksa ayraç değil, yanlış
            // duyuştur.
            let dangling = toks.get(skip).filter(|&&(a, b)| {
                percent && !glued && t[a..b].eq_ignore_ascii_case("nokta") && one(skip - 1, skip)
            });
            if let Some(&(a, b)) = dangling {
                out.push_str(t[last..a].trim_end());
                last = b;
                skip += 1;
            }
            i = skip.max(i + 1);
            continue;
        };
        // "bir trilyon altı yüz altı nokta dört milyar": kesir yalnız son
        // öbeğindir, trilyon ayrı kalır.
        let scale = |k: usize| {
            let w = lower(&t[toks.get(k)?.0..toks[k].1], "tr");
            ["milyon", "milyar", "trilyon"]
                .iter()
                .position(|s| w.starts_with(s))
        };
        if let Some(after) = scale(fraction.next) {
            let split = (i..whole.next)
                .rev()
                .find(|&k| scale(k).is_some_and(|s| s > after));
            if let Some(k) = split.filter(|&k| k + 1 < whole.next) {
                i = k + 1;
                continue;
            }
        }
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
fn lost_separators(words: &[Word]) -> Vec<usize> {
    places(words).into_iter().map(|p| p.at).collect()
}

/// "iki nokta edinin", "altı virgül okuz": ayraç duyulmuş, ardındaki sayı
/// yanlış yazılmış. Ayraçtan sonraki sözcüklerin sıraları. "Üç nokta var"
/// gibi olağan sözler sayılmaz: sözcük bir sayıya bir harf uzak olmalıdır.
fn broken_fractions(words: &[Word]) -> Vec<usize> {
    const DIGITS: [&str; 9] = [
        "sıfır", "iki", "dört", "altı", "yedi", "sekiz", "dokuz", "yirmi", "otuz",
    ];
    let bare = |w: &Word| -> String {
        lower(&w.text, "tr")
            .chars()
            .filter(|c| c.is_alphanumeric())
            .collect()
    };
    let near = |w: &str| {
        DIGITS.iter().any(|d| {
            let head = d.chars().next().map_or(0, char::len_utf8);
            // "edinin" ← "yedinin", "yeginin" ← "yedinin".
            (d.len() > 3 && w.starts_with(&d[head..]))
                || w.chars().count() >= d.chars().count()
                    && w.chars().zip(d.chars()).filter(|(a, b)| a != b).count() == 1
        })
    };
    (2..words.len())
        .filter(|&i| {
            let sep = bare(&words[i - 1]);
            part(&words[i - 2]).is_some_and(|(_, ending)| ending.is_empty())
                && is_separator(&sep)
                && words[i].confidence.is_some()
                && part(&words[i]).is_none()
                && !words[i].text.starts_with(|c: char| c.is_ascii_digit())
                && (sep == "virgül" || near(&bare(&words[i])))
        })
        .collect()
}

/// "elli altı milyar sekiz milyar": aynı çarpan art arda iki kez. Çoğunlukla
/// "elli altı virgül sekiz milyar" yanlış duyulmuştur.
fn repeated_scale(words: &[Word]) -> bool {
    let mut before: Option<f64> = None;
    let mut last_was_number = false;
    for w in words {
        match part(w) {
            Some((TurkishUnit::Scale(s), ending)) if s >= 1e6 => {
                if last_was_number && before == Some(s) {
                    return true;
                }
                let goes_on = ending.is_empty() && !w.text.ends_with([',', '.', ';', '?', '!']);
                before = Some(s).filter(|_| goes_on);
                last_was_number = false;
            }
            Some((TurkishUnit::Number(_), ending)) if ending.is_empty() => last_was_number = true,
            _ => (before, last_was_number) = (None, false),
        }
    }
    false
}

/// Cümlede eksik ya da bozuk duyulmuş bir ondalık sayı olabilir mi?
pub fn doubtful(words: &[Word]) -> bool {
    !lost_separators(words).is_empty()
        || !broken_fractions(words).is_empty()
        || repeated_scale(words)
}

/// Yazılmış satırda yan yana duramayacak iki sayı: "ortalaması bir 58"
/// (1,58), "sekiz 19,4 milyar" (819,4), "2022 dört döneminde" (2020-2024).
/// "Bir 20 dakika", "bir 19 Mayıs sabahı" gibi olağan sözler sayılmaz.
pub fn odd_neighbours(text: &str) -> bool {
    let ordinary = re!(
        r"^(?:\.? ?\d|['’]| ?%| (?:bin|yüz|milyon|milyar|trilyon|buçuk|dakika|saniye|saat|gün|hafta|ay|yıl|sene|kişi|kilo|metre|santim|ton|lira|dolar|euro|avro|puan|tane|adet|sayfa|madde|soru|yaş|derece|kat|kere|kez|Ocak|Şubat|Mart|Nisan|Mayıs|Haziran|Temmuz|Ağustos|Eylül|Ekim|Kasım|Aralık)|\. \p{Ll})"
    );
    let single = re!(r"\b(?i:(bir)|iki|üç|dört|beş|altı|yedi|sekiz|dokuz) \d\d(,\d+)?");
    let pair = single.captures_iter(text).any(|c| {
        let after = &text[c.get(0).map_or(0, |m| m.end())..];
        let decimal = c.get(2).is_some();
        decimal || !ordinary.is_match(after)
    });
    let year = re!(
        r"\b(?:19|20)\d\d (?i:iki|üç|dört|beş|altı|yedi|sekiz|dokuz) (?:yıl|dönem|sezon|eğitim|öğretim|bütçe|arası)"
    );
    pair || year.is_match(text)
}

/// Ayraçsız okunamayan yerlere ("üç yüz kırk dört bir milyar", "yüzde dört
/// dokuz") "nokta" konmuş metin; böyle yer yoksa `None`. Satır yine de
/// kuşkuludur: konan ayraç duyulmadı.
pub fn restored(words: &[Word]) -> Option<String> {
    let certain: Vec<usize> = places(words)
        .into_iter()
        .filter(|p| p.kind == Kind::Certain)
        .map(|p| p.at)
        .collect();
    if certain.is_empty() {
        return None;
    }
    let mut out = Vec::new();
    for (i, w) in words.iter().enumerate() {
        if certain.contains(&i) {
            out.push("nokta");
        }
        out.push(w.text.as_str());
    }
    Some(out.join(" "))
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// İki sayı ayraçsız da okunur: "otuz üç".
    Readable,
    /// Birleşmez ama iki ayrı sayı olabilir: "iki üç".
    Separate,
    /// Ardından "milyar" ya da önünde "yüzde" var; iki ayrı sayı olamaz.
    Certain,
}

struct Place {
    at: usize,
    kind: Kind,
}

/// "üç beş milyon", "on on beş milyar", "yüzde otuz beş kırk": yaklaşık söyleyiş.
fn roughly(a: u64, b: u64) -> bool {
    let round = |n: u64| (b > a && a > 0) && a % n == 0 && b % n == 0;
    b == a + 1
        || (a < 10 && b == a + 2)
        || (round(5) && a < 100 && b <= 2 * a)
        || (round(50) && b <= 2 * a)
}

/// `i`den başlayan ikinci sayı ve bittiği yer.
fn second_number(words: &[Word], i: usize) -> (u64, usize) {
    let (mut group, mut k) = (None, i);
    while let Some((TurkishUnit::Number(v), ending)) = words.get(k).and_then(part) {
        let Some(g) = add(group, v as u64) else { break };
        (group, k) = (Some(g), k + 1);
        if !ending.is_empty() {
            break;
        }
    }
    (group.unwrap_or(0), k)
}

fn places(words: &[Word]) -> Vec<Place> {
    let mut out = Vec::new();
    let mut before: Option<u64> = None;
    let mut start = 0;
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
        if before.is_none() {
            start = i - 1;
        }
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
        let certain = joined.is_none() && a > 0 && {
            let is = |k: Option<usize>, names: &[&str]| {
                k.and_then(|k| words.get(k)).is_some_and(|w| {
                    let w = lower(&w.text, "tr");
                    names.iter().any(|n| w.starts_with(n))
                })
            };
            let (first, (second, end)) = (group.unwrap_or(a), second_number(words, i));
            // "elli iki elli iki milyon" sözün yinelenmesidir.
            let repeated = first == second && first > 9;
            let previous = start.checked_sub(1);
            // "bir trilyon altı yüz altı dört milyar": çarpanlar küçülüyorsa olur.
            let smaller = is(previous, &["trilyon"]) && is(Some(end), &["milyar", "milyon"])
                || is(previous, &["milyar"]) && is(Some(end), &["milyon"]);
            (is(Some(end), &["milyon", "milyar", "trilyon"]) || is(previous, &["yüzde"]))
                && (smaller || !is(previous, &["bin", "milyon", "milyar", "trilyon"]))
                && !repeated
                && !roughly(first, second)
        };
        let kind = match joined {
            _ if certain => Kind::Certain,
            Some(_) if a > 0 => Kind::Readable,
            _ => Kind::Separate,
        };
        if certain || lost && !years {
            out.push(Place { at: i, kind });
        }
    }
    out
}

/// İki dinleyenin duyduklarıyla kesinleşen metin. Ayraç ancak ikisi de duyduysa
/// girer; ayraçsız okunamayan yere yine konur, ama kuşkulu kalır.
///
/// İkinci değer: kuşkulu kalan yer var mı?
pub fn settled(live: &[Word], first: &[Word], second: &[Word]) -> (Vec<Word>, bool) {
    let ((a, doubt_a), (b, doubt_b)) = (recovered(live, first), recovered(live, second));
    let text = |w: &[Word]| w.iter().map(|w| w.text.clone()).collect::<Vec<_>>();
    if text(&a) == text(&b) {
        (a, doubt_a || doubt_b)
    } else {
        (recovered(live, &[]).0, true)
    }
}

/// İkinci dinleyişin duyduğu ayraçlar canlı metne eklenir; ayracın iki
/// yanındaki sözcükler iki dinleyişte de aynı olmalıdır.
///
/// İkinci değer: kuşkulu kalan yer var mı? İki model de "otuz üç" duyduysa
/// kuşku kalmaz; "iki dokuz" duydularsa kalır.
fn recovered(live: &[Word], second: &[Word]) -> (Vec<Word>, bool) {
    let plain = |w: &Word| -> String {
        lower(&w.text, "tr")
            .chars()
            .filter(|c| c.is_alphanumeric())
            .collect()
    };
    let heard: Vec<String> = second.iter().map(plain).collect();
    let (mut out, mut doubt) = (live.to_vec(), repeated_scale(live));
    for i in broken_fractions(live) {
        let (a, sep) = (plain(&live[i - 2]), plain(&live[i - 1]));
        let number = (0..heard.len().saturating_sub(2))
            .filter(|&k| heard[k] == a && heard[k + 1] == sep)
            .map(|k| &second[k + 2])
            .find(|w| number_word(w.text.trim_matches(|c: char| !c.is_alphanumeric())).is_some());
        match number {
            Some(w) => out[i].text.clone_from(&w.text),
            None => doubt = true,
        }
    }
    for Place { at: i, kind } in places(live).into_iter().rev() {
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
        let sep = match found {
            Some(sep) => sep,
            None if kind == Kind::Readable && heard.windows(2).any(|w| w[0] == a && w[1] == b) => {
                continue;
            }
            None => {
                doubt = true;
                if kind != Kind::Certain {
                    continue;
                }
                "nokta"
            }
        };
        let text = sep.to_string();
        out.insert(
            i,
            Word {
                text,
                ..live[i].clone()
            },
        );
    }
    (out, doubt)
}

#[cfg(test)]
mod tests {
    use super::{doubtful, lost_separators, recovered, restored, settled};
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
    fn numbers_that_cannot_stand_together_are_seen() {
        for t in [
            "Ortalama bir 47.",
            "Ortalama bir 47. Sonra düştü.",
            "Oran bir 47 oldu.",
            "Gider altı 27,3 milyar lira.",
            "2021 üç döneminde arttı.",
        ] {
            assert!(super::odd_neighbours(t), "{t}");
        }
        for t in [
            "Bana bir 20 dakika verin.",
            "Bir 19 Mayıs sabahıydı.",
            "Bir 19. yüzyıl binası.",
            "Bir 15'e yakın kişi vardı.",
            "2024 bir seçim yılıydı.",
            "2023 iki ülke için zordu.",
            "Oran 1,47 oldu.",
            "İki 2024 raporu geldi.",
        ] {
            assert!(!super::odd_neighbours(t), "{t}");
        }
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
    fn a_separator_enters_only_if_both_listeners_heard_it() {
        let text = |w: Vec<Word>| w.into_iter().map(|w| w.text).collect::<Vec<_>>().join(" ");
        let live = timed("oran on iki 0.6 sekiz oldu");
        let (with, without) = (
            timed("oran on iki nokta sekiz oldu"),
            timed("oran on iki sekiz oldu"),
        );
        let both = settled(&live, &with, &with);
        assert_eq!(
            (text(both.0).as_str(), both.1),
            ("oran on iki nokta sekiz oldu", false)
        );
        let one = settled(&live, &with, &without);
        assert_eq!(
            (text(one.0).as_str(), one.1),
            ("oran on iki sekiz oldu", true)
        );
    }

    #[test]
    fn a_misheard_fraction_is_marked_or_taken_from_the_second_listener() {
        for (said, bad) in [
            ("oran iki nokta edinin altında", true),
            ("oran iki virgül diyor", true),
            ("elimizde üç nokta var", false),
            ("iki nokta arasında", false),
            ("bu iki nokta önemli", false),
            ("oran iki nokta yedinin altında", false),
            ("elli altı milyar sekiz milyar lira", true),
            ("elli milyar sekiz milyon lira", false),
            ("elli milyar, sekiz milyar", false),
            ("beş milyara sekiz milyar", false),
        ] {
            assert_eq!(doubtful(&timed(said)), bad, "{said}");
        }
        let text = |w: Vec<Word>| w.into_iter().map(|w| w.text).collect::<Vec<_>>().join(" ");
        let live = timed("oran iki nokta edinin altında");
        let (fixed, doubt) = recovered(&live, &timed("oran iki nokta yedinin altında"));
        assert_eq!(text(fixed), "oran iki nokta yedinin altında");
        assert!(!doubt);
        assert!(recovered(&live, &timed("oran iki noktadanın altında")).1);
    }

    #[test]
    fn a_separator_needs_a_number_on_both_sides() {
        for (said, want) in [
            (
                "Eklemek istediğim iki nokta.",
                "Eklemek istediğim iki nokta.",
            ),
            ("bu noktada iki kişi", "bu noktada iki kişi"),
            ("yüzde altmış iki nokta, beş ülke", "yüzde 62, beş ülke"),
            ("yüzde altı nokta.", "yüzde altı."),
            ("bir buçuk kat arttı", "1,5 kat arttı"),
            ("yüzde iki buçuğa indi", "yüzde 2,5'a indi"),
            ("üç yüz kırk buçuk ton", "340,5 ton"),
            ("saat bir buçukta", "saat bir buçukta"),
            ("yedi buçukta geldi", "yedi buçukta geldi"),
            ("yüzde kırk beş elli arttı", "yüzde 45-50 arttı"),
            ("iki üç milyon lira", "2-3 milyon lira"),
            ("on on beş bin kişi", "10-15 bin kişi"),
            ("iki üç gün", "iki üç gün"),
            ("yüz iki yüz bin ton", "100-200 bin ton"),
            ("yüz yüz elli milyon", "100-150 milyon"),
            ("bin iki yüz bin", "1200 bin"),
            (
                "iki trilyon üç yüz beş nokta dört milyar lira",
                "2 trilyon 305,4 milyar lira",
            ),
        ] {
            assert_eq!(digits(said), want, "{said}");
        }
    }

    #[test]
    fn numbers_that_cannot_stand_side_by_side_are_a_decimal() {
        let text = |s: &str| restored(&timed(s)).map(|t| digits(&t));
        for (said, want) in [
            (
                "tam iki yüz on üç altı milyar lira",
                "tam 213,6 milyar lira",
            ),
            ("yüzde yedi iki azaldı", "yüzde 7,2 azaldı"),
            ("altı otuz beş milyon ton", "6,35 milyon ton"),
            ("altmış bir altmış bir iki milyon", "61 61,2 milyon"),
            (
                "iki trilyon üç yüz beş dört milyar",
                "2 trilyon 305,4 milyar",
            ),
        ] {
            assert_eq!(text(said).as_deref(), Some(want), "{said}");
        }
        for said in [
            "üç beş milyon lira",
            "yüzde kırk beş elli",
            "yüzde on on beş arttı",
            "yüzde kırk elli",
            "yedi iki kaldı",
            "yüzde otuz üç",
            "beş altı milyar",
            "iki bin yirmi üç iki milyar",
        ] {
            assert_eq!(text(said), None, "{said}");
        }
        // İkinci dinleyiş duymadıysa yazılır ama kuşku kalır.
        let (w, doubt) = recovered(&timed("yüzde yedi iki"), &timed("yüzde yedi iki"));
        assert!(w.len() == 4 && doubt);
        assert!(!recovered(&timed("yüzde yedi iki"), &timed("yüzde yedi nokta iki")).1);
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
