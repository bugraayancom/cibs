//! Türkçe yazıyla söylenen sayıları rakama çevirir: "bin dokuz yüz yetmiş
//! dokuzda" → "1979'da". Bazı tanıma modelleri sayıları yalnız yazıyla verir;
//! rakam hem ekranda kolay okunur hem de çeviride denetlenebilir. (Küçük
//! çeviri modelleri yazıyla sayıların üçte birini bozuyor.)
//!
//! Temkinlidir: "bir", "iki üç kişi", "yüzünden", "bin arabaya" gibi küçük ya
//! da belirsiz tek sözcükler olduğu gibi bırakılır.

use std::sync::LazyLock;

use regex::{Captures, Regex};

use super::numex::{
    loose_turkish, lower, re, strip_turkish, turkish_unit, TurkishUnit, NOT_NUMBERS, TURKISH_STOP,
};
use super::text::is_unspaced;

const ORDINALS: &[&str] = &["ıncı", "inci", "uncu", "üncü", "ncı", "nci"];

/// Kalıpları, sözcüğün büyük harfle başlayanını da tanıyacak biçimde kurar.
fn any_case(words: &str) -> String {
    let one = |w: &str| {
        let mut c = w.chars();
        match c.next() {
            Some('i') => format!("[iİ]{}", c.as_str()),
            Some(f) => format!("[{f}{}]{}", f.to_uppercase(), c.as_str()),
            None => String::new(),
        }
    };
    words.split('|').map(one).collect::<Vec<_>>().join("|")
}

struct Patterns {
    glued_tens: Regex,
    glued_units: Regex,
    half: Regex,
}

static PATTERNS: LazyLock<Patterns> = LazyLock::new(|| {
    let unit = any_case("bir|iki|üç|dört|beş|altı|yedi|sekiz|dokuz");
    let ten = any_case("on|yirmi|otuz|kırk|elli|altmış|yetmiş|seksen|doksan");
    // 0-999 arası bir sayı.
    let small = format!(
        "(?:(?:(?:{unit}) )?[yY]üz(?: (?:{ten}))?(?: (?:{unit}))?|(?:{ten})(?: (?:{unit}))?|{unit})"
    );
    let re = |s: String| Regex::new(&s).expect("düzenli ifade");
    Patterns {
        glued_tens: re(format!(r"\b({ten})({unit})\b")),
        glued_units: re(format!(r"\b({unit}|[oO]n)(yüz\b|bin\b|milyon|milyar)")),
        half: re(format!(r"\b({small}) buçuk (milyon|milyar|trilyon|bin)\b")),
    }
});

/// 0-999 arası, sözcükleri ayrı yazılmış sayının değeri.
fn small_value(words: &str) -> u64 {
    lower(words, "tr")
        .split(' ')
        .fold(0, |v, w| match turkish_unit(w) {
            Some(TurkishUnit::Number(100.0)) => v.max(1) * 100,
            Some(TurkishUnit::Number(n)) => v + n as u64,
            _ => v,
        })
}

pub(super) fn grouped(v: u64) -> String {
    let s = v.to_string();
    if v < 10_000 {
        return s; // yıllar: 1979
    }
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push('.');
        }
        out.push(c);
    }
    out
}

pub(super) fn formatted(v: u64) -> String {
    for (scale, name) in [
        (1_000_000_000_000, "trilyon"),
        (1_000_000_000, "milyar"),
        (1_000_000, "milyon"),
    ] {
        // "3,2 milyon", "5 milyar"
        if v >= scale && v % (scale / 10) == 0 && v / scale < 1000 {
            let tenth = v % scale / (scale / 10);
            return match tenth {
                0 => format!("{} {name}", v / scale),
                t => format!("{},{t} {name}", v / scale),
            };
        }
    }
    // "35 bin"; ama "2000" (yıl olabilir).
    if (10_000..1_000_000).contains(&v) && v % 1_000 == 0 {
        return format!("{} bin", v / 1_000);
    }
    grouped(v)
}

/// Bazı modeller sözcük başındaki "İ" harfini koparıp "i talyanca" yazar.
/// Türkçede tek başına "i" sözcüğü olmadığından güvenle birleştirilir.
pub fn join_split_i(text: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut words = text.split_whitespace().peekable();
    while let Some(w) = words.next() {
        let next_is_word = words
            .peek()
            .is_some_and(|n| n.chars().next().is_some_and(char::is_lowercase));
        if matches!(w, "i" | "i\u{307}" | "İ") && next_is_word {
            out.push(format!("İ{}", words.next().unwrap_or_default()));
        } else {
            out.push(w.to_string());
        }
    }
    out.join(" ")
}

/// `looks_finished`in emin hali: adlarla karışan ekler sayılmaz ("kadar",
/// "kadın", "artık", "saati"; geniş zamanın yalın eki "gider").
pub fn is_predicate(word: &str) -> bool {
    let w = lower(word, "tr");
    let w = w.trim_matches(|c: char| !c.is_alphabetic());
    if matches!(w, "var" | "yok" | "değil") {
        return true;
    }
    w.chars().count() > 3
        && !matches!(w, "şimdi" | "kendi" | "yedi" | "altı")
        // Süre: "iki yıldır", "aylardır", "uzun süredir".
        && !re!(
            r"^(?:(?:yüz)?yıl|ay|gün|hafta|saat|zaman|süre|dakika|saniye)(?:l[ae]r)?[dt][ıiuü]r$"
        )
        .is_match(w)
        // Geçmiş zamanda "t" yalnız sert ünsüzden sonra gelir: "arttı", ama "saati".
        && re!(
            r"(?:(?:[^fstkçşhpt]d|[fstkçşhp]t)[ıiuü](?:l[ae]r)?|[dt][ıiuü]r(?:l[ae]r)?|yor(?:um|sun|uz|sunuz|lar)?|[ae]c[ae](?:k(?:l[ae]r|s[ıi]n(?:[ıi]z)?)?|ğ[ıi][mz])|m[ıiuü]ş(?:l[ae]r)?|m[ae]l[ıi](?:y[ıi][mz])?)$"
        )
        .is_match(w)
}

/// Yüklem olan `word`den sonra cümle bitiyor mu? Ardından bağlaç ya da soru
/// eki geliyorsa söz sürüyordur ("geldi mi", "dedi ki", "yaptı ve").
pub fn ends_sentence(word: &str, next: &str) -> bool {
    let next = lower(next, "tr");
    is_predicate(word)
        && !matches!(next.as_str(), "ve" | "ki" | "diye")
        && !re!(r"^m(?:[ıiuü](?:y[dm]?[ıiuü].*|s[ıiuü]n(?:[ıiuü]z)?)?|[ıi]d[ıi]r)$").is_match(&next)
}

/// Sözcük, cümle bitiren bir yükleme benziyor mu ("geldi", "gidecekler",
/// "önemlidir", "var")? Yanılırsa yalnız kapanış birkaç yüz ms oynar.
pub fn looks_finished(word: &str) -> bool {
    let w: String = lower(word, "tr")
        .chars()
        .filter(|c| c.is_alphabetic())
        .collect();
    if matches!(
        w.as_str(),
        "var" | "yok" | "değil" | "evet" | "hayır" | "ederim" | "teşekkürler"
    ) {
        return true;
    }
    w.chars().count() > 3
        && re!(
            r"(?:[dt][ıiuü](?:m|n|k|n[ıiuü]z|l[ae]r)?|[dt][ıiuü]r(?:l[ae]r)?|yor(?:um|sun|uz|sunuz|lar)?|[ae]c[ae][kğ](?:[ıi]m|s[ıi]n|[ıi]z|s[ıi]n[ıi]z|l[ae]r)?|m[ıiuü]ş(?:[ıiuü]m|s[ıiuü]n|[ıiuü]z|l[ae]r)?|m[ae]l[ıi](?:y[ıi]m|y[ıi]z|s[ıi]n)?|[ıiuüae]r(?:[ıiuü]m|s[ıiuü]n|[ıiuü]z|l[ae]r)?|m[ae]z(?:l[ae]r)?)$"
        )
        .is_match(&w)
}

/// Türkçe tanıma çıktısının ekrana ve çeviriye giden yazımı.
pub fn written(text: &str) -> String {
    capitals(&digits(&join_split_i(text)))
}

/// Küçük harfle yazılmış, sıradan sözcük olamayacak halk, il ve kurum adları:
/// "çerkezler" → "Çerkezler". Çeviri modelleri bu yazımda adı tanımıyor
/// ("with a quarterback", "good party").
pub fn capitals(text: &str) -> String {
    let t = re!(
        r"\b(?:arabı(?:n|yla)?|türk(?:l[ae]r\p{L}*|ün|e)?|türkiye(?:n|y|d|l)?\p{L}{0,4})\b|\b(?:kür[td]|çerkez|zaza|pomak|boşna[kğ]|yörü[kğ]|türkmen|süryani|yezidi|ezidi|caferi|bektaşi|abhaz|gürcü|çeçen|arnavu[td]|nusayri|ermeni|sünni|keldani|hemşinli|arap)(?:l[ae]r|[yns]?[ıiuüae]|[ıiuü]n|[yn]?l[ae]|[dt][ae]n?|nd[ae]n?|n[ıiuü]n|ç[ae])*\b|\b(?:alevi|laz)(?:l[ae]r\p{L}*|(?: (?:vatanda|topl|toplul|cema|kardeş|köy|dede|inan|kültür|yurttaş|derne|feder|bektaş|sünni|kürt|haklar|örgüt|asıll|köken)))"
    )
    .replace_all(text, |c: &Captures| initial(&c[0]));
    let t =
        re!(r"\b(\p{Ll}{5,})\b").replace_all(&t, |c: &Captures| {
            match super::places::province(&c[1]) {
                true => initial(&c[1]),
                false => c[1].to_string(),
            }
        });
    // Şirket olduğunu ancak bağlam gösterir; "emlak konut fiyatları" değildir.
    let company = re!(
        r"(?i)\b(?:toki|gyo|gayrimenkul yatırım|genel müdür\p{L}*|yönetim kurulu|ihale\p{L}*|hisse\p{L}*|borsa\p{L}*|bilanço\p{L}*|halka arz|şirket\p{L}*|iştirak\p{L}*|duyurdu|açıkladı|imzaladı)\b"
    )
    .is_match(&lower(&t, "tr"));
    let t = re!(r"\b[Ee]mlak [Kk]onut(['’]?(?:un|a|u|la|ta|tan)?)\b").replace_all(
        &t,
        |c: &Captures| {
            let end = c.get(0).map_or(0, |m| m.end());
            let named = company || c[1].starts_with(['\'', '’']);
            match named && !super::standin::is_housing(&t, &t[end..]) {
                true => format!("Emlak Konut{}", &c[1]),
                false => c[0].to_string(),
            }
        },
    );
    let politics = re!(
        r"\b(?:grup|grub|genel başkan|genel sekreter|milletvekil|vekil|başkanvekil|sözcü|önerge|teklif|kanun|yasa(?:yı|sı|nın|lar\p{L}*)?\b|meclis|tbmm|komisyon|seçim|seçmen|sandık|oy(?:u|la|una|lar\p{L}*)?\b|miting|muhalefet|iktidar|ittifak|koalisyon|parti olarak|parti adına|il başkan|ilçe başkan|siyas|parti lider|chp|mhp|dem parti|ak parti|akp|akşener|dervişoğlu|yüzde)"
    )
    .is_match(&lower(&t, "tr"));
    re!(r"(^|\p{L}+ )(?:iyi|İyi) ([pP])arti(['’]?(?:nin|ye|yi|de|den|yle|li|liler|lilerin)?)\b( \p{L}+)?")
        .replace_all(&t, |c: &Captures| {
            let before = lower(&c[1], "tr");
            // "daha iyi parti", "gerçekten iyi parti oldu": sıfat.
            let praise = matches!(
                before.trim(),
                "daha" | "en" | "çok" | "bir" | "her" | "hiç" | "gerçekten" | "oldukça" | "epey"
                    | "cidden" | "gayet" | "pek" | "ne" | "böyle" | "öyle" | "bayağı" | "hakikaten"
            );
            let after = c.get(4).map_or("", |m| m.as_str());
            // Küçük harfle yazılmışsa partiyi ancak siyaset bağlamı gösterir.
            match praise || &c[2] == "p" && !politics && !c[3].contains("li") {
                true => c[0].to_string(),
                false => format!("{}İYİ Parti{}{after}", &c[1], &c[3]),
            }
        })
        .into_owned()
}

fn initial(w: &str) -> String {
    let mut c = w.chars();
    match c.next() {
        Some('i') => format!("İ{}", c.as_str()),
        Some(f) => f.to_uppercase().chain(c).collect(),
        None => String::new(),
    }
}

/// `text` içindeki söylenmiş sayıları rakama çevirir.
pub fn digits(text: &str) -> String {
    if text.chars().any(is_unspaced) {
        return text.to_string();
    }
    let p = &*PATTERNS;
    let t = p.glued_tens.replace_all(text, "$1 $2");
    let t = p.glued_units.replace_all(&t, "$1 $2");
    let t = super::decimals::written(&t);
    let t = p.half.replace_all(&t, |c: &Captures| {
        format!("{},5 {}", small_value(&c[1]), &c[2])
    });
    let t = tens(&t);
    year_pairs(&super::mixed::join(&whole_numbers(&t), "tr", formatted))
}

/// "On" ile "o"nun çekimleri aynı yazılır: "yüzde ona", "saat onda" sayıdır,
/// tek başına "ona" kişidir.
fn tens(t: &str) -> String {
    let t = re!(r"\b((?:[yY]üzde|[sS]aat|[aA]yın)) on(u|a|da|dan|un|luk|unda|una|undan|udur)\b")
        .replace_all(t, "$1 10'$2");
    let t = re!(
        r"\b[oO]n(dan fazla|dan az|dan çok|a yakın|u aşkın) ((?:kişi|ülke|il|ilçe|gün|hafta|ay|yıl|kez|kere|defa|şehir|kent|bin|milyon|milyar|firma|şirket|kurum|proje|okul|araç|ev|konut|çocuk|öğrenci|işçi|milletvekili|madde|metre|kilometre|ton|lira|dolar|euro|komisyon|komite|bakan|hastane|üniversite|fabrika|köprü|baraj|rapor|toplantı|otobüs|uçak|gemi|mahkeme|dava|kitap|makale|dernek|sendika|parti|belediye|köy|mahalle|önerge|kanun|soru|kadın|erkek|asker|polis|doktor|öğretmen|sporcu|yaralı|ölü|bina|daire|dil|kat|puan)\p{L}*)"
    )
    .replace_all(&t, "10'$1 $2");
    re!(r"\b[oO]nuncu\b").replace_all(&t, "10.").into_owned()
}

/// Birlikte söylenen yıllar: "2023 24 eğitim yılı", "2023 2024" → "2023-2024".
/// Ardışık olmayan ya da yıl bağlamı bulunmayan sayılar ayrı kalır.
fn year_pairs(t: &str) -> String {
    // "iki bin beş altı eğitim yılı": 10'dan küçük yıl sözcükle kalmıştır.
    let t = &*re!(r"\b((?:19|20)\d(\d)) (bir|iki|üç|dört|beş|altı|yedi|sekiz|dokuz)( (?:eğitim|öğretim|akademik|sezon|futbol))").replace_all(
        t,
        |c: &Captures| {
            let units = "sıfır bir iki üç dört beş altı yedi sekiz dokuz";
            let v = units.split(' ').position(|u| u == &c[3]).unwrap_or(0);
            let next = c[1].as_bytes()[2] == b'0' && c[2].parse() == Ok(v.wrapping_sub(1));
            if next {
                format!("{} 0{v}{}", &c[1], &c[4])
            } else {
                c[0].to_string()
            }
        },
    );
    // "iki bin yirmi iki bin yirmi bir": 2022 ile 1021 değil, 2020 ile 2021.
    let t = &*re!(r"\b(20\d2) (10\d\d)\b").replace_all(t, |c: &Captures| {
        match (c[1].parse::<u32>(), c[2].parse::<u32>()) {
            (Ok(a), Ok(b)) if b + 1000 == a - 2 + 1 => format!("{} {}", a - 2, b + 1000),
            _ => c[0].to_string(),
        }
    });
    let pair = re!(r"\b((?:19|20)\d\d|\d\d) ((?:19|20)\d\d|\d\d)\b");
    let mut out = String::with_capacity(t.len());
    let mut last = 0;
    for c in pair.captures_iter(t) {
        let (Some(all), a, b) = (c.get(0), &c[1], &c[2]) else {
            continue;
        };
        let glued = t[..all.start()].ends_with([',', '.', '-', '/', '\''])
            || re!(r"^[.,/:%-]\d").is_match(&t[all.end()..]);
        let after = &t[all.end()..];
        let season = re!(
            r"^(?: \p{L}+)? (?:eğitim|öğretim|akademik|okul|sezon|dönem|bütçe|futbol|yayın|kış)"
        )
        .is_match(after);
        let years = season || re!(r"^ (?:yıl|arası)").is_match(after);
        let number = |s: &str| s.parse::<u32>().unwrap_or(0);
        let full = |s: &str| match (s.len(), number(s)) {
            (4, v) => v,
            (_, v) if v >= 50 => 1900 + v,
            (_, v) => 2000 + v,
        };
        let (x, y) = (full(a), full(b));
        let next = y == x + 1;
        let joined = match (a.len(), b.len()) {
            (4, 4) => next || (y > x && years),
            (4, _) => next && years,
            _ => next && season,
        };
        if glued || !joined {
            continue;
        }
        out.push_str(&t[last..all.start()]);
        out.push_str(&format!("{x}-{y}"));
        last = all.end();
    }
    out.push_str(&t[last..]);
    out
}

/// Bir sayı öbeği: kapsadığı sözcük sayısı, değeri ve son sözcüğün eki.
struct Phrase {
    words: usize,
    value: u64,
    suffix: String,
}

fn phrase(t: &str, words: &[(usize, usize)], first: usize) -> Phrase {
    let (mut total, mut scale) = (0u64, None::<u64>);
    let mut group = None::<u64>;
    let mut suffix = String::new();
    let (mut n, mut scaled) = (0, 0);
    for (k, &(a, b)) in words[first..].iter().enumerate() {
        if k > 0 && &t[words[first + k - 1].1..a] != " " {
            break;
        }
        let w = lower(&t[a..b], "tr");
        // "dörtte", "dörde": kök yumuşar.
        let w = w.replace("dörd", "dört");
        let base = if turkish_unit(&w).is_some() {
            Some(w.as_str())
        } else if NOT_NUMBERS.iter().any(|n| w.starts_with(n))
            || w.ends_with("ce")
            || w.ends_with("ca")
        {
            None // "iki yüzyıl", "beş binada", "yüzlerce"
        } else if k > 0 {
            loose_turkish(&w)
        } else if TURKISH_STOP.contains(&w.as_str()) || w == "bir" {
            None
        } else {
            strip_turkish(&w)
        };
        let Some(base) = base else { break };
        let rest = &w[base.len()..];
        if k == 0 && base == "on" && !rest.is_empty() {
            break; // "ona", "onlar"
        }
        match turkish_unit(base) {
            Some(TurkishUnit::Number(100.0)) => match group {
                None => group = Some(100),
                Some(g @ 2..=9) => group = Some(g * 100),
                Some(_) => break,
            },
            Some(TurkishUnit::Number(v)) => {
                let v = v as u64;
                match group {
                    None => group = Some(v),
                    Some(g)
                        if v > 0
                            && v < g
                            && ((g % 100 == 0 && v < 100)
                                || (g % 10 == 0 && g % 100 > 0 && v < 10)) =>
                    {
                        group = Some(g + v);
                    }
                    Some(_) => break,
                }
            }
            Some(TurkishUnit::Scale(s)) => {
                let s = s as u64;
                if scale.is_some_and(|last| s >= last) {
                    // "elli altı milyar sekiz milyar": "sekiz" ikinci sayınındır.
                    if s > 1_000 {
                        (group, n) = (None, scaled);
                    }
                    break;
                }
                scaled = k + 1;
                total += group.unwrap_or(1) * s;
                scale = Some(s);
                group = None;
            }
            None => break,
        }
        n = k + 1;
        if !rest.is_empty() {
            suffix = rest.to_string();
            break;
        }
    }
    Phrase {
        words: n,
        value: total + group.unwrap_or(0),
        suffix,
    }
}

fn is_large(w: &str) -> bool {
    ["milyon", "milyar", "trilyon"]
        .iter()
        .any(|s| w.starts_with(s))
}

fn whole_numbers(t: &str) -> String {
    let words: Vec<(usize, usize)> = re!(r"[^\W\d_]+")
        .find_iter(t)
        .map(|m| (m.start(), m.end()))
        .collect();
    let word = |i: usize| words.get(i).map(|&(a, b)| lower(&t[a..b], "tr"));
    let mut out = String::with_capacity(t.len());
    let mut last = 0;
    let mut i = 0;
    while i < words.len() {
        let p = phrase(t, &words, i);
        let before = i.checked_sub(1).and_then(word).unwrap_or_default();
        let after = word(i + p.words).unwrap_or_default();
        // "3 bin": rakamdan sonra gelen çarpan zaten yazılmıştır.
        // "5,1 iki bin yirmi dört yılında" ise yeni bir sayıdır.
        let scale = word(i).is_some_and(|w| w == "yüz" || w.starts_with("bin") || is_large(&w));
        let after_digit = scale && re!(r"\d ?$").is_match(&t[..words[i].0]);
        let lone_scale = p.words == 1 && p.value >= 1_000 && p.value % 1_000 == 0;
        let idiom = p.words == 1
            && match p.value {
                50 => matches!(before.as_str(), "sağ" | "sol"),
                100 => before == "bir",
                10 => {
                    before.starts_with("parmağ")
                        || after == "parmak"
                        || after.starts_with("parmağ")
                        || after.starts_with("numara")
                        || after.ends_with("lerce")
                        || after.ends_with("larca")
                }
                _ => false,
            };
        if p.words == 0 || p.value < 10 || after_digit || lone_scale || idiom {
            // "14 bin beş yüz": çarpandan sonrası ayrıca okunur.
            i += if after_digit { 1 } else { p.words.max(1) };
            continue;
        }
        out.push_str(&t[last..words[i].0]);
        let mut written = formatted(p.value);
        let (a, b) = words[i + p.words - 1];
        let same_scale = written
            .rsplit(' ')
            .next()
            .filter(|s| s.starts_with(char::is_alphabetic))
            .map(|s| lower(&t[a..b], "tr").starts_with(s));
        if same_scale == Some(false) && !p.suffix.is_empty() {
            written = grouped(p.value); // "üç milyon iki yüz bine": "3,2 milyon" ek almaz
        }
        out.push_str(&written);
        if same_scale == Some(true) {
            out.push_str(&p.suffix); // "14 bine"
        } else if ORDINALS.contains(&p.suffix.as_str()) {
            out.push('.');
        } else if p.suffix.starts_with("lı")
            || p.suffix.starts_with("li")
            || p.suffix.starts_with("lu")
            || p.suffix.starts_with("lü")
        {
            out.push(' ');
            out.push_str(&p.suffix);
        } else if !p.suffix.is_empty() {
            out.push('\'');
            out.push_str(&p.suffix);
        }
        last = words[i + p.words - 1].1;
        i += p.words;
    }
    out.push_str(&t[last..]);
    out
}

#[cfg(test)]
mod tests {
    use super::{capitals, digits, looks_finished, written};

    #[test]
    fn split_capital_i_is_joined() {
        assert_eq!(
            written("i talyanca ve i stanbul, bin dokuz yüz on"),
            "İtalyanca ve İstanbul, 1910"
        );
        assert_eq!(written("Bu i"), "Bu i");
    }

    #[test]
    fn finished_verbs() {
        for w in [
            "geldi.",
            "gidiyorlar",
            "önemlidir.",
            "yapacağız",
            "olmalı",
            "var.",
            "bilirler.",
        ] {
            assert!(looks_finished(w), "{w}");
        }
        for w in [
            "ve",
            "Bakanı",
            "nedeniyle",
            "gittiğinizde",
            "ülkenin",
            "için",
        ] {
            assert!(!looks_finished(w), "{w}");
        }
    }

    #[test]
    fn years_and_counts() {
        assert_eq!(
            digits("Bin dokuz yüz yetmiş dokuzda kuruldu."),
            "1979'da kuruldu."
        );
        assert_eq!(digits("iki bin on dokuz yılında"), "2019 yılında");
        assert_eq!(digits("otuz beş bin kişi"), "35 bin kişi");
        assert_eq!(digits("üç milyon iki yüz bin lira"), "3,2 milyon lira");
        assert_eq!(digits("yüzde yirmi beş arttı"), "yüzde 25 arttı");
        assert_eq!(digits("on sekiz tane madalya"), "18 tane madalya");
        assert_eq!(digits("on dokuzuncu yüzyıl"), "19. yüzyıl");
        assert_eq!(digits("beş milyon, altı yüz"), "5 milyon, 600");
        assert_eq!(digits("sayı yirmi."), "sayı 20.");
        assert_eq!(
            digits("bin yedi yüz elli beşteki bir deprem"),
            "1755'teki bir deprem"
        );
        assert_eq!(
            digits("on iki kişi, yüzde yüz doğru"),
            "12 kişi, yüzde 100 doğru"
        );
        assert_eq!(digits("bin sekiz yüz yirmi dörtte"), "1824'te");
    }

    #[test]
    fn decimals_halves_and_glued_words() {
        assert_eq!(
            digits("İki virgül sekiz milyar sterlin"),
            "2,8 milyar sterlin"
        );
        assert_eq!(digits("beş virgül altıyla"), "5,6'yla");
        assert_eq!(digits("üç virgül yirmialtı milyon"), "3,26 milyon");
        assert_eq!(digits("on iki virgül sıfır beş"), "12,05");
        assert_eq!(digits("Bir buçuk milyar"), "1,5 milyar");
        assert_eq!(
            digits("elli altı milyar sekiz milyar lira"),
            "56 milyar 8 milyar lira"
        );
        assert_eq!(
            digits("yüzde beş virgül bir iki bin yirmi dört yılında arttı"),
            "yüzde 5,1 2024 yılında arttı"
        );
        // Anlamsız söz taşmaya yol açmaz.
        digits("üç yüz trilyon milyar milyar milyon");
        digits("56000000008 milyar trilyon");
        assert_eq!(digits("onbin kişi, yirmialtı kişi"), "10 bin kişi, 26 kişi");
        assert_eq!(digits("üç milyon iki yüz bin"), "3,2 milyon");
    }

    #[test]
    fn nouns_that_begin_like_a_number_do_not_join_it() {
        for (said, want) in [
            ("yüz kırk bin birimin satışı", "140 bin birimin satışı"),
            ("iki bin onarım yapıldı", "2000 onarım yapıldı"),
            ("üç yüz bin bireyin borcu", "300 bin bireyin borcu"),
            ("yirmi birinci yılda", "21. yılda"),
            ("otuz birinin adı", "31'inin adı"),
        ] {
            assert_eq!(digits(said), want);
        }
    }

    #[test]
    fn names_that_are_not_words_get_their_capital() {
        for (said, want) in [
            (
                "dün çerkezler ve kürdüyle arabıyla",
                "dün Çerkezler ve Kürdüyle Arabıyla",
            ),
            (
                "bir alevi vatandaşımız geldi",
                "bir Alevi vatandaşımız geldi",
            ),
            ("alevilerin talebi", "Alevilerin talebi"),
            ("rüzgâr alevi büyüttü", "rüzgâr alevi büyüttü"),
            ("bu iş lazım", "bu iş lazım"),
            ("kürtaj yasası", "kürtaj yasası"),
            (
                "yarın kütahyada ve ıspartalı",
                "yarın Kütahyada ve Ispartalı",
            ),
            (
                "dün hatayı gördük, denizli bir gün",
                "dün hatayı gördük, denizli bir gün",
            ),
            ("emlak konut'un evleri", "Emlak Konut'un evleri"),
            ("biz iyi parti olarak", "biz İYİ Parti olarak"),
            ("İyi Parti'nin önergesi", "İYİ Parti'nin önergesi"),
            ("daha iyi parti yok", "daha iyi parti yok"),
            ("bu iyi parti oldu", "bu iyi parti oldu"),
            ("gerçekten iyi parti", "gerçekten iyi parti"),
            (
                "iyi parti olarak ve iyi parti",
                "İYİ Parti olarak ve İYİ Parti",
            ),
            ("emlak konut fiyatları arttı", "emlak konut fiyatları arttı"),
            ("toki ve emlak konut", "toki ve Emlak Konut"),
            ("iyi partiler", "iyi partiler"),
        ] {
            assert_eq!(capitals(said), want);
        }
    }

    #[test]
    fn ambiguous_words_stay() {
        for s in [
            "bir gün iki üç kişi geldi",
            "yüzünden okunuyordu",
            "bin arabaya",
            "üçüncü yüzyılda",
            "on parmağında on marifet",
            "onlar geldi",
            "milyonlarca insan",
            "altında kaldı",
            "iki yüzyıl önce yüzlerce kişi beş binada",
        ] {
            assert_eq!(digits(s), s);
        }
    }

    #[test]
    fn ten_is_a_number_where_only_a_number_fits() {
        for (said, want) in [
            ("yüzde ona çıktı", "yüzde 10'a çıktı"),
            ("yüzde ondan fazla", "yüzde 10'dan fazla"),
            ("saat onda başladı", "saat 10'da başladı"),
            ("ondan fazla ülke", "10'dan fazla ülke"),
            ("ona yakın kişi", "10'a yakın kişi"),
            ("onuncu yıl", "10. yıl"),
            ("on komisyon", "10 komisyon"),
            (
                "ona verdim, ondan fazla konuşma",
                "ona verdim, ondan fazla konuşma",
            ),
            ("on binlerce kişi", "on binlerce kişi"),
        ] {
            assert_eq!(digits(said), want);
        }
    }

    #[test]
    fn years_said_together() {
        for (said, want) in [
            (
                "iki bin yirmi üç yirmi dört eğitim öğretim yılı",
                "2023-2024 eğitim öğretim yılı",
            ),
            ("iki bin yirmi üç iki bin yirmi dört", "2023-2024"),
            ("iki bin beş altı eğitim yılı", "2005-2006 eğitim yılı"),
            ("iki bin yirmi iki bin yirmi bir sezonu", "2020-2021 sezonu"),
            ("iki bin on iki bin on bir", "2010-2011"),
            ("iki bin beş yedi sezon", "2005 yedi sezon"),
            ("yirmi üç yirmi dört sezonu", "2023-2024 sezonu"),
            ("doksan dokuz iki bin sezonunda", "1999-2000 sezonunda"),
            (
                "iki bin on dokuz iki bin yirmi üç yılları arasında",
                "2019-2023 yılları arasında",
            ),
            (
                "iki bin yirmi üç yirmi dört milletvekili",
                "2023 24 milletvekili",
            ),
            ("iki bin yirmi üç ve iki bin yirmi dört", "2023 ve 2024"),
            ("yirmi üç yirmi dört kişi", "23 24 kişi"),
        ] {
            assert_eq!(digits(said), want);
        }
    }

    #[test]
    fn separate_numbers_do_not_merge() {
        assert_eq!(digits("yirmi otuz kişi"), "20 30 kişi");
        assert_eq!(digits("yirmi beş, otuz iki"), "25, 32");
    }

    #[test]
    fn a_conjunction_keeps_the_sentence_open() {
        assert!(super::ends_sentence("geldi", "Bugün"));
        assert!(super::ends_sentence("geldi", "misafirler"));
        for next in ["ve", "ki", "diye", "mi", "midir", "miydi"] {
            assert!(!super::ends_sentence("geldi", next), "{next}");
        }
    }

    #[test]
    fn only_sure_predicates_close_an_unmarked_sentence() {
        for w in [
            "arttı",
            "geldi",
            "yapılıyor",
            "gidecekler",
            "önemlidir",
            "değil",
            "bitti,",
        ] {
            assert!(super::is_predicate(w), "{w}");
        }
        for w in [
            "yıldır",
            "aylardır",
            "süredir",
            "kadar",
            "kadın",
            "artık",
            "saati",
            "diğer",
            "kararlar",
            "kendi",
            "adım",
            "şirketi",
        ] {
            assert!(!super::is_predicate(w), "{w}");
        }
    }
}
