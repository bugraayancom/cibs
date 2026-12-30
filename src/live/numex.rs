//! Metindeki sayıları değer olarak okur ve kaynakla çeviriyi karşılaştırır:
//! "1.400 kişi" ile "1,400 people", "35 bin" ile "thirty-five thousand" aynı
//! sayıdır. Yazıyla sayıları tr, en, ar, ru, de için okur; öbür dillerde
//! rakamları ve çarpanları ("millions") bilir.
//!
//! Her metinden iki liste çıkar: metnin kesin söylediği değerler
//! ([`Numbers::stated`]) ve bir rakam öbeğinin olası bütün okunuşları
//! ([`Numbers::possible`]; "1.400" hem 1400 hem 1,4 olabilir). Kaynağın kesin
//! değeri, çevirinin olası değerleri arasında yoksa sayı kayıptır.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::LazyLock;

use regex::{Captures, Regex};

const TABLE: &str = include_str!("sayi_sozcukleri.txt");

/// Bir dilin sayı sözcükleri; sıra dosyadaki gibidir (ek ayıklama için).
#[derive(Default)]
struct Lexicon {
    words: HashMap<&'static str, f64>,
    scales: HashMap<&'static str, f64>,
    ordinals: HashMap<&'static str, f64>,
    order: Vec<&'static str>,
}

static LEXICONS: LazyLock<HashMap<&'static str, Lexicon>> = LazyLock::new(|| {
    let mut out: HashMap<&'static str, Lexicon> = HashMap::new();
    for line in TABLE.lines().filter(|l| !l.starts_with('#')) {
        let mut parts = line.split(' ');
        let (Some(lang), Some(kind)) = (parts.next(), parts.next()) else {
            continue;
        };
        let lex = out.entry(lang).or_default();
        for (word, value) in parts.filter_map(|p| p.split_once('=')) {
            let value: f64 = value.parse().expect("sayı tablosu");
            match kind {
                "w" => &mut lex.words,
                "s" => &mut lex.scales,
                _ => &mut lex.ordinals,
            }
            .insert(word, value);
            lex.order.push(word);
        }
    }
    out
});

/// `text` içindeki bir değer. `soft`: 10'dan küçük ve yazıyla; çeviride
/// serbestçe değişebilir ("iki" → "both", "a couple").
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Value {
    pub value: f64,
    pub soft: bool,
}

#[derive(Debug, Clone, Default)]
pub struct Numbers {
    pub stated: Vec<Value>,
    pub possible: Vec<f64>,
}

impl Numbers {
    fn may(&mut self, v: f64) {
        self.possible.push((v * 1e6).round() / 1e6);
    }

    fn holds(&self, v: f64) -> bool {
        // "45.000.004" ile "45.000.000" aynı sayı değildir.
        self.possible.iter().any(|x| same(*x, v))
    }
}

/// İki değer, kayan noktanın payı dışında eşit mi?
pub(super) fn same(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-6 + 1e-12 * a.abs()
}

/// Metinde söylenen sayılar, küçükten büyüğe.
pub(super) fn values(text: &str, lang: &str) -> Vec<f64> {
    let mut out: Vec<f64> = numbers(text, lang).stated.iter().map(|v| v.value).collect();
    out.sort_by(f64::total_cmp);
    out
}

/// Yalnız rakamla yazılan ya da 10 ve üstü sayılar, küçükten büyüğe.
pub(super) fn firm_values(text: &str, lang: &str) -> Vec<f64> {
    let stated = numbers(text, lang).stated;
    let mut out: Vec<f64> = stated.iter().filter(|v| !v.soft).map(|v| v.value).collect();
    out.sort_by(f64::total_cmp);
    out
}

/// Karşılaştırmanın sonucu: çeviride olmayan ve kaynakta bulunmayan değerler.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Mismatch {
    pub missing: Vec<f64>,
    pub invented: Vec<f64>,
}

impl Mismatch {
    pub fn count(&self) -> usize {
        self.missing.len() + self.invented.len()
    }
}

/// Her dilde sorulan büyük sayı.
const LARGE: f64 = 1000.0;

/// Sayı sözcükleri ölçülmüş diller. Öbürlerinde yanlış alarm çoktur (%7-22):
/// orada karşılaştırma yalnız yeniden denemeyi başlatır, uyarı göstermez.
pub fn can_warn(lang: &str) -> bool {
    matches!(lang, "tr" | "en" | "ar" | "ru" | "de")
}

/// Çeviri, sayıları denetlensin diye işaretlenmeli mi? Sayı sözcükleri
/// ölçülmemiş dillerde yalnız büyük sayılara bakılır.
pub fn suspicious(source: &str, sl: &str, translation: &str, tl: &str) -> bool {
    if super::usage::wrong_currencies(source, sl, translation, tl) > 0 {
        return true;
    }
    let m = compare(source, sl, translation, tl);
    let all = can_warn(sl) && can_warn(tl);
    m.missing
        .iter()
        .chain(&m.invented)
        .any(|v| all || *v >= LARGE)
}

/// Yalnız rakamla yazılan ya da 10 ve üstü değerleri karşılaştırır.
pub fn compare(source: &str, sl: &str, translation: &str, tl: &str) -> Mismatch {
    let (s, h) = (numbers(source, sl), numbers(translation, tl));
    // Yazıyla sayılarını bilmediğimiz dilde "fifteen" gibi küçük sayılar
    // yazıyla çıkmış olabilir; yalnız büyükler sorulur.
    let spelled = |l: &str| LEXICONS.get(l).is_none_or(|x| x.words.is_empty());
    let floor = |l: &str| if spelled(l) { 21.0 } else { 0.0 };
    let missing = s
        .stated
        .iter()
        .filter(|v| !v.soft && v.value >= floor(tl))
        .map(|v| v.value)
        // Arapça ikil biçim "iki"yi adın ekinde taşır.
        .filter(|&v| !h.holds(v) && !(v == 2.0 && tl == "ar"))
        // "6,5" → "sechseinhalb", "six and a half".
        .filter(|&v| !(v.fract() == 0.5 && v < 100.0 && says_half(v, translation, tl)))
        .collect();
    let invented = h
        .stated
        .iter()
        .filter(|v| !v.soft && v.value >= floor(sl).max(2.0))
        .map(|v| v.value)
        .filter(|&v| !s.holds(v))
        .collect();
    Mismatch { missing, invented }
}

/// "iki buçuk" sözcükle çevrilmiş mi? On ikiden büyük tam kısım rakamla
/// görünmelidir: "97,5" için "neuneinhalb" (9,5) yanlıştır.
fn says_half(v: f64, text: &str, lang: &str) -> bool {
    let text = lower(text, lang);
    if v > 13.0 && !text.contains(&v.trunc().to_string()) {
        return false;
    }
    let words: &[&str] = match lang {
        "tr" => &["buçuk", "yarım"],
        "en" => &["half"],
        "de" => &["einhalb", "halbe"],
        "ru" => &["половин", "полтор"],
        "ar" => &["نصف"],
        _ => &[],
    };
    words.iter().any(|w| text.contains(w))
}

/// Çarpan sözcüğünün değeri ("million", "ألف"); "5 m" gibi kısaltmalar sayılmaz.
pub(super) fn scale_word(word: &str, lang: &str) -> Option<f64> {
    let word = lower(word, lang);
    LEXICONS
        .get(lang)?
        .scales
        .get(word.as_str())
        .copied()
        .filter(|_| !matches!(word.as_str(), "m" | "k"))
}

/// Dil kurallarıyla küçük harfe çevirir.
pub(super) fn lower(text: &str, lang: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match (lang, c) {
            ("tr", 'İ') => out.push('i'),
            ("tr", 'I') => out.push('ı'),
            ("fa", 'ي') => out.push('ی'),
            ("fa", 'ك') => out.push('ک'),
            ("ru", 'ё' | 'Ё') => out.push('е'),
            ("ar", 'أ' | 'إ' | 'آ') => out.push('ا'),
            ("ar", 'ة') => out.push('ه'),
            ("ar", 'ـ' | '\u{64b}'..='\u{65f}' | '\u{670}' | '\u{6d6}'..='\u{6ed}') => {}
            _ => out.extend(c.to_lowercase()),
        }
    }
    out
}

/// Bir rakam öbeğinin bütün okunuşları ve en olası değeri. Ayraçları bilinen
/// dilde tam üç basamaklı tek öbek belirsiz değildir: "28,075" İngilizcede
/// 28075, Türkçede 28,075'tir.
fn readings(token: &str, lang: &str) -> (Vec<f64>, Option<f64>) {
    let last = token.rsplit(['.', ',']).next().map_or(0, str::len);
    if last == 3 && token.matches(['.', ',']).count() == 1 {
        if let Some(v) = super::amounts::strict(token, lang) {
            return (vec![v], Some(v));
        }
    }
    let t: String = token
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '\'')
        .map(|c| match c {
            '٫' => ',',
            '٬' => '.',
            c => c,
        })
        .collect();
    let t = t.trim_matches(['.', ',', ':']);
    let mut all = Vec::new();
    let mut add = |s: &str| -> Option<f64> {
        let v: f64 = s.parse().ok()?;
        all.push(v);
        Some(v)
    };
    let parts: Vec<&str> = t.split(['.', ',', ':']).collect();
    let seps: Vec<char> = t.chars().filter(|c| matches!(c, '.' | ',' | ':')).collect();
    let clock = seps.contains(&':');
    let uniform = seps.windows(2).all(|w| w[0] == w[1]);
    let mut best = None;
    if parts.len() == 1 {
        best = add(t);
    } else if !clock && uniform && parts[0].len() <= 3 && parts[1..].iter().all(|p| p.len() == 3) {
        best = add(&parts.concat());
        if parts.len() == 2 {
            add(&parts.join("."));
        }
    } else if !clock && !uniform {
        let (last, init) = parts.split_last().expect("en az iki parça");
        best = add(&format!("{}.{last}", init.concat()));
    } else if !clock && parts.len() == 2 {
        best = add(&parts.join("."));
        // Tarih ya da saat de olabilir: 11.30
        for p in &parts {
            add(p);
        }
    } else {
        for p in &parts {
            add(p);
        }
        if let (true, Ok(h)) = (clock, parts[0].parse::<f64>()) {
            all.push(h + 12.0);
            all.push((h - 12.0).abs());
        }
    }
    (all, best)
}

/// Metni rakam öbeklerine ve sözcüklere böler (bayt aralıkları).
pub(super) fn tokens(t: &str, lang: &str) -> Vec<(usize, usize)> {
    let c: Vec<(usize, char)> = t.char_indices().collect();
    let at = |i: usize| c.get(i).map(|x| x.1);
    let digit = |i: usize| at(i).is_some_and(|c| c.is_ascii_digit());
    let byte = |i: usize| c.get(i).map_or(t.len(), |x| x.0);
    let mut out = Vec::new();
    let mut i = 0;
    while i < c.len() {
        let start = i;
        if digit(i) {
            while digit(i) {
                i += 1;
            }
            // Binlik öbekler: ayraç + tam üç rakam.
            while matches!(
                at(i),
                Some('.' | ',' | ':' | '٫' | '٬' | '\u{a0}' | '\u{2009}' | '\u{202f}' | ' ' | '\'')
            ) && (1..=3).all(|k| digit(i + k))
                && !digit(i + 4)
                // Türkçe ve İngilizcede binlik ayracı boşluk değildir: "100 200 300".
                && (at(i) != Some(' ')
                    || !matches!(lang, "tr" | "en")
                    || (1..=3).all(|k| at(i + k) == Some('0')))
            {
                i += 4;
            }
            while matches!(at(i), Some('.' | ',' | ':' | '٫' | '٬')) && digit(i + 1) {
                i += 1;
                while digit(i) {
                    i += 1;
                }
            }
            out.push((byte(start), byte(i)));
        } else if c[i].1.is_alphabetic() {
            while at(i).is_some_and(char::is_alphabetic) {
                i += 1;
            }
            out.push((byte(start), byte(i)));
        } else {
            i += 1;
        }
    }
    out
}

macro_rules! re {
    ($s:expr) => {{
        static RE: LazyLock<Regex> = LazyLock::new(|| Regex::new($s).expect("düzenli ifade"));
        &*RE
    }};
}
pub(super) use re;

/// Sayı kökü + kesme imsiz ek: "beşi", "yirmisi", "ikisini" → kök.
pub(super) fn strip_turkish(w: &str) -> Option<&'static str> {
    let suffix = re!(
        r"^(?:s?[ıiuü]n?|n?[ıiuü]n|[dt][ae]n?|n?d[ae]n?|y?[ae]|l[ae]r.*|l[ıiuü]k?|[ae]r|ş[ae]r|y[ıiuü]|[ıiuü]nc[ıiuü].*|nc[ıiuü].*|[ıiuü]?nd[ae]n?|[ıiuü]n[ae]|l[ıiuü].*|[dt][ae]ki.*|k[ae]n)$"
    );
    LEXICONS["tr"]
        .order
        .iter()
        .find(|b| w.strip_prefix(**b).is_some_and(|s| suffix.is_match(s)))
        .copied()
}

/// Sayı öbeğinin içindeki sözcüğün kökü; her çekim kabul ("on yedisinin").
pub(super) fn loose_turkish(w: &str) -> Option<&'static str> {
    static BASES: LazyLock<Vec<&'static str>> = LazyLock::new(|| {
        let lex = &LEXICONS["tr"];
        let mut b: Vec<_> = lex
            .order
            .iter()
            .copied()
            .filter(|w| lex.words.contains_key(w) || lex.scales.contains_key(w))
            .collect();
        b.sort_by_key(|w| std::cmp::Reverse(w.chars().count()));
        b
    });
    let suffix = re!(
        r"^(?:(?:s[ıiuü]|n[ıiuü]|y[ıiuüae]|[ıiuüae]|l[aeıiuü]|d[ae]|t[ae]|ş[ae]r|[ıiuü]?nc[ıiuü]|ken|d[ıiuü]|t[ıiuü]).{0,8})?$"
    );
    BASES
        .iter()
        .find(|b| w.strip_prefix(**b).is_some_and(|s| suffix.is_match(s)))
        .copied()
}

pub(super) enum TurkishUnit {
    Number(f64),
    Scale(f64),
}

pub(super) fn turkish_unit(base: &str) -> Option<TurkishUnit> {
    let lex = &LEXICONS["tr"];
    lex.words
        .get(base)
        .map(|v| TurkishUnit::Number(*v))
        .or_else(|| lex.scales.get(base).map(|v| TurkishUnit::Scale(*v)))
}

/// Başı sayı köküne benzeyen sözcük aileleri: "bir binicinin" 1000 değildir,
/// "134 bin birimin" de 134.001 değildir.
/// İlçe adları da öyle: "Beşiktaş", "Kırklareli".
pub(super) const NOT_NUMBERS: &[&str] = &[
    "bina",
    "binici",
    "binek",
    "birim",
    "birik",
    "birey",
    "birleş",
    "birlik",
    "birliğ",
    "biraz",
    "birkaç",
    "beşik",
    "onarı",
    "onayl",
    "onayı",
    "onur",
    "yüzyıl",
    "yüzük",
    "yüzey",
    "yüzme",
    "yüzücü",
    "kırklareli",
    "kırkağa",
    "beşiktaş",
    "beşikdüzü",
    "beşiri",
    "birecik",
    "yedisu",
    "dörtdivan",
    "altıeylül",
    "onikişubat",
    "ondokuzmayıs",
];

/// Sayı kökü gibi başlayıp sayı olmayan yaygın Türkçe sözcükler.
pub(super) const TURKISH_STOP: &[&str] = &[
    "bina",
    "binalar",
    "binası",
    "binaları",
    "binanın",
    "binaya",
    "binada",
    "binayı",
    "binadan",
    "binaların",
    "binalarda",
    "binalarını",
    "yüzey",
    "yüzüm",
    "yüzler",
    "ondalık",
    "yediler",
    "altılar",
    "birliği",
    "üçgen",
    "dörtlü",
    "ikilemi",
    "altın",
    "altında",
    "altına",
    "altından",
    "altını",
    "altındaki",
    "yüzden",
    "yüzünden",
    "yüzme",
    "yüzmesi",
    "yüzü",
    "yüze",
    "yüzünü",
    "yüzüne",
    "yüzde",
    "birde",
    "biri",
    "birini",
    "birine",
    "birinin",
    "birinden",
    "bire",
    "birden",
    "birer",
    "birler",
    "onun",
    "ona",
    "onu",
    "onda",
    "ondan",
    "onlar",
    "bini",
    "binen",
    "bindi",
    "binin",
    "yedin",
    "yediği",
    "kırkı",
    "onar",
    "onları",
    "onların",
    "ikili",
    "ikilem",
    "birlik",
    "birlikte",
    "birli",
];

/// "dreiundzwanzig", "zweihundert", "neunzehnhundertachtzig"
fn german(w: &str) -> Option<f64> {
    let words = &LEXICONS["de"].words;
    if let Some(v) = words.get(w) {
        return Some(*v);
    }
    for (name, unit) in [("tausend", 1000.0), ("hundert", 100.0)] {
        if let Some((a, b)) = w.split_once(name) {
            let a = if a.is_empty() { 1.0 } else { german(a)? };
            let b = b.strip_prefix("und").unwrap_or(b);
            let b = if b.is_empty() { 0.0 } else { german(b)? };
            return Some(a * unit + b);
        }
    }
    let i = w.rfind("und")?;
    let (a, b) = (&w[..i], &w[i + 3..]);
    let tens = b.ends_with("zig") || b == "dreißig";
    Some(words.get(a)? + words.get(b).filter(|_| tens)?)
}

fn arabic_dual(w: &str) -> Option<f64> {
    Some(match w {
        "الفين" | "الفان" | "الفي" => 2e3,
        "مليونين" | "مليونان" | "مليوني" => 2e6,
        "ملياري" | "مليارين" => 2e9,
        _ => return None,
    })
}

const TURKISH_PLURALS: &[(&str, f64)] = &[
    ("binlerce", 1e3),
    ("yüzlerce", 1e2),
    ("milyonlarca", 1e6),
    ("onlarca", 10.0),
    ("yüzbinlerce", 1e5),
    ("onbinlerce", 1e4),
    ("milyarlarca", 1e9),
];

const ROMAN: &[&str] = &[
    "II", "III", "IV", "VI", "VII", "VIII", "IX", "XI", "XII", "XIII", "XIV", "XV", "XVI", "XVII",
    "XVIII", "XIX", "XX", "XXI",
];

fn roman(w: &str) -> Option<f64> {
    if !ROMAN.contains(&w) {
        return None;
    }
    let v: Vec<i32> = w
        .chars()
        .map(|c| match c {
            'I' => 1,
            'V' => 5,
            _ => 10,
        })
        .collect();
    let total: i32 = (0..v.len())
        .map(|i| {
            if v.get(i + 1).is_some_and(|n| *n > v[i]) {
                -v[i]
            } else {
                v[i]
            }
        })
        .sum();
    Some(f64::from(total))
}

#[derive(Clone, Copy, PartialEq)]
enum From {
    Digits,
    Words,
}

/// Yazıyla ya da rakamla süren sayının birikimi.
#[derive(Default)]
struct Run {
    current: Option<f64>,
    total: f64,
    from: Option<From>,
    members: Vec<f64>,
}

impl Run {
    fn open(&self) -> bool {
        self.current.is_some() || self.total != 0.0
    }

    fn flush(&mut self, out: &mut Numbers) {
        if self.open() {
            let v = self.total + self.current.unwrap_or(0.0);
            out.may(v);
            for m in &self.members {
                out.may(*m);
            }
            let digits = self.from == Some(From::Digits);
            if digits || v >= 2.0 {
                out.stated.push(Value {
                    value: v,
                    soft: !digits && v < 10.0,
                });
            }
        }
        *self = Self::default();
    }

    fn start(&mut self, v: f64, from: From) {
        self.current = Some(v);
        self.from = Some(from);
    }
}

/// Çarpandan önce yazıyla söylenen küçük sayı ("deux millions").
fn few(word: &str, lang: &str) -> Option<f64> {
    let words = match lang {
        "fr" => "deux trois quatre cinq six sept huit neuf dix",
        "es" => "dos tres cuatro cinco seis siete ocho nueve diez",
        "it" => "due tre quattro cinque sei sette otto nove dieci",
        "pt" => "dois três quatro cinco seis sete oito nove dez",
        _ => return None,
    };
    let at = words.split(' ').position(|w| w == word)?;
    Some(at as f64 + 2.0)
}

fn state(out: &mut Numbers, value: f64) {
    out.stated.push(Value { value, soft: false });
    out.may(value);
}

/// Metindeki sayılar.
pub fn numbers(text: &str, lang: &str) -> Numbers {
    static NONE: LazyLock<Lexicon> = LazyLock::new(Lexicon::default);
    let lex = LEXICONS.get(lang).unwrap_or(&NONE);
    let mut out = Numbers::default();

    // "nineteen eighty-four" 19 ile 84 değildir.
    let text = match lang {
        "en" => Cow::Owned(super::english::digits(text)),
        // "3 milyon 412 bin 655" tek sayıdır.
        "tr" => Cow::Owned(super::mixed::join(text, "tr", super::turkish::grouped)),
        _ => Cow::Borrowed(text),
    };
    let mut raw: String = text
        .chars()
        .map(|c| match c {
            '٠'..='٩' => char::from(b'0' + (c as u32 - '٠' as u32) as u8),
            '۰'..='۹' => char::from(b'0' + (c as u32 - '۰' as u32) as u8),
            '０'..='９' => char::from(b'0' + (c as u32 - '０' as u32) as u8),
            c => c,
        })
        .collect();
    raw = re!(r"(\d)،(\d)").replace_all(&raw, "$1,$2").into_owned();
    if matches!(lang, "de" | "ru" | "ar") {
        // "5 Millionen und 20 Tausend", "5 ملايين و20 ألف" de öyle.
        raw = super::mixed::join(&raw, lang, |v| v.to_string());
    }
    if lang == "zh" {
        raw = re!(r"(\d)\s?(千|万|亿)")
            .replace_all(&raw, |c: &Captures| {
                let scale = match &c[2] {
                    "千" => "thousand",
                    "万" => "wan",
                    _ => "yi",
                };
                format!("{} {scale} ", &c[1])
            })
            .into_owned();
    }
    if lang == "tr" {
        raw = re!(r"(?i)\byarım (milyon|milyar)")
            .replace_all(&raw, "0,5 $1")
            .into_owned();
        raw = re!(r"(\d) buçuk\b").replace_all(&raw, "$1,5").into_owned();
    }
    // "saat 15.30", "15.30 Uhr": ondalık sayı değil, saat.
    raw = re!(r"(?i)(\bsaat\p{L}*\s\d{1,2})\.([0-5]\d\b)")
        .replace_all(&raw, "$1:$2")
        .into_owned();
    raw = re!(r"(\b\d{1,2})\.([0-5]\d\s?Uhr\b)")
        .replace_all(&raw, "$1:$2")
        .into_owned();
    // "5 m" (metre) ile "5m" (milyon) karışmasın: para simgesi yoksa sayma.
    raw = re!(r"(^|[^$£€\d.,])(\d[\d.,]*)\s?[mk]\b")
        .replace_all(&raw, "$1$2 _")
        .into_owned();
    let mut t = lower(&raw, lang);
    if lang == "ar" {
        t = re!(r"(?:في|ب)\s?(?:المائه|المئه|الميه)")
            .replace_all(&t, " ")
            .into_owned();
        for (w, v) in [
            ("ثمانيني", 80.0),
            ("تسعيني", 90.0),
            ("سبعيني", 70.0),
            ("ستيني", 60.0),
            ("خمسيني", 50.0),
            ("اربعيني", 40.0),
            ("ثلاثيني", 30.0),
            ("عشريني", 20.0),
        ] {
            if t.contains(w) {
                out.may(v);
                out.may(1900.0 + v);
            }
        }
    }
    t = re!(r"\bon (binlerce|binler)")
        .replace_all(&t, "on$1")
        .into_owned();
    t = re!(r"\byüz (binlerce)")
        .replace_all(&t, "yüz$1")
        .into_owned();
    t = re!(r"\bon the\b").replace_all(&t, "the").into_owned();
    let clock =
        re!(r"\b(?:p\.?m|a\.?m)\b|\d:\d\d|öğleden|akşam|gece|Uhr|час|вечер|مساء|ظهر|الساعة")
            .is_match(&raw);
    // "1914-18" → 1914 1918 18
    t = re!(r"(\d{4})\s?[-–]\s?(\d\d)(\D|$)")
        .replace_all(&t, |m: &Captures| {
            if m[2].parse::<u32>().unwrap_or(0) > m[1][2..].parse::<u32>().unwrap_or(0) {
                format!("{} {}{} {}{}", &m[1], &m[1][..2], &m[2], &m[2], &m[3])
            } else {
                m[0].to_string()
            }
        })
        .into_owned();
    if lang == "tr" {
        t = re!(r"\bon ?yıllar")
            .replace_all(&t, " _yıllar")
            .into_owned();
    }
    if lang == "en" && t.contains("decade") {
        out.may(10.0);
        out.may(20.0);
    }
    for m in re!(r"\b[IVX]{2,5}\b").find_iter(&raw) {
        if let Some(v) = roman(m.as_str()) {
            out.may(v);
        }
    }

    let toks = tokens(&t, lang);
    let word = |i: usize| toks.get(i).map(|&(a, b)| &t[a..b]);
    let mut run = Run::default();
    let mut previous_end = None;
    let mut i = 0;
    let mut word_before = "";
    while i < toks.len() {
        let (a, b) = toks[i];
        let w = &t[a..b];
        let gap = previous_end.map_or("", |p: usize| &t[p..a]);
        if run.open()
            && (!gap
                .chars()
                .all(|c| c.is_whitespace() || matches!(c, '-' | '‐' | '\'' | '’' | '.'))
                || (gap.contains('.') && !lex.scales.contains_key(w)))
        {
            run.flush(&mut out);
        }
        previous_end = Some(b);
        i += 1;
        let previous = std::mem::replace(&mut word_before, w);

        if lang == "tr" {
            if let Some((_, v)) = TURKISH_PLURALS.iter().find(|(p, _)| *p == w) {
                run.flush(&mut out);
                out.may(*v);
                continue;
            }
            if w == "yüzde" {
                run.flush(&mut out);
                continue;
            }
            if w == "dört" && word(i) == Some("bir") {
                run.flush(&mut out); // "dört bir yan"
                i += 1;
                continue;
            }
        }
        if w.starts_with(|c: char| c.is_ascii_digit()) {
            run.flush(&mut out);
            let (all, best) = readings(w, lang);
            all.into_iter().for_each(|v| out.may(v));
            if let Some(best) = best {
                run.start(best, From::Digits);
                run.members = vec![best];
            } else {
                let parts = w.split(['.', ',', ':']);
                for (k, v) in parts.filter_map(|p| p.parse::<f64>().ok()).enumerate() {
                    if k == 0 || v != 0.0 {
                        out.stated.push(Value {
                            value: v,
                            soft: false,
                        });
                    }
                }
            }
            continue;
        }

        let (mut value, mut scale, mut ordinal) = (None, None, None);
        let mut suffixed = false;
        let from_digits = run.from == Some(From::Digits);
        if lang == "zh" {
            scale = match w {
                "thousand" => Some(1e3),
                "wan" => Some(1e4),
                "yi" => Some(1e8),
                _ => None,
            };
        } else if let Some(s) = lex
            .scales
            .get(w)
            .filter(|_| !matches!(w, "m" | "k") || from_digits)
        {
            scale = Some(*s);
        } else if let Some(v) = lex.words.get(w) {
            value = Some(*v);
        } else if let Some(v) = lex.ordinals.get(w) {
            ordinal = Some(*v);
        } else if lang == "tr" {
            let inside = run.open() && run.from == Some(From::Words) && gap == " ";
            // "14 bini aştı": rakamdan sonra yalnız çekimli çarpan aranır.
            let scaled = (from_digits && gap == " " && !matches!(w, "binen" | "bindi"))
                .then(|| loose_turkish(w))
                .flatten()
                .filter(|b| lex.scales.contains_key(b));
            let base = if NOT_NUMBERS.iter().any(|n| w.starts_with(n)) {
                None
            } else if inside {
                loose_turkish(w)
            } else if scaled.is_some() {
                scaled
            } else if TURKISH_STOP.contains(&w) {
                None
            } else {
                strip_turkish(w)
            };
            if let Some(base) = base {
                suffixed = true;
                scale = lex.scales.get(base).copied();
                value = lex.words.get(base).copied().filter(|_| scale.is_none());
                if scale.is_none() && value.is_none() {
                    ordinal = lex.ordinals.get(base).copied();
                }
                // "ona", "onu", "onlar" kişi adılıdır.
                let hundreds = run.current.is_some_and(|c| c >= 100.0) || run.total != 0.0;
                if base == "on" && !hundreds {
                    value = None;
                }
            }
        } else if lang == "de" {
            value = german(w);
        } else if lang == "ar" {
            value = arabic_dual(w);
            if value.is_none() {
                for p in ["و", "ال", "ب", "ل", "وال", "بال", "ف"] {
                    let Some(y) = w.strip_prefix(p) else { continue };
                    scale = lex.scales.get(y).copied();
                    value = arabic_dual(y).or_else(|| lex.words.get(y).copied());
                    if scale.is_some() {
                        value = None;
                    }
                    if scale.is_some() || value.is_some() {
                        break;
                    }
                }
            }
        }

        let european = matches!(lang, "en" | "de" | "fr" | "es" | "it" | "pt");
        if let Some(s) = scale {
            if european && !run.open() && (w.ends_with('s') || w.ends_with("en")) {
                out.may(s); // "millions of"
                            // "deux millions": yazıyla sayılarını bilmediğimiz diller.
                if let Some(n) = few(previous, lang) {
                    out.may(n * s);
                }
                continue;
            }
            // "bin" gibi tek başına çarpanın ardından yüzler gelebilir.
            let leads = matches!(lang, "tr" | "fa")
                || matches!(w, "mille" | "mil")
                || (lang == "ar" && s == 1e3 && word(i).is_some_and(|n| n.starts_with('و')));
            if !run.open() && !leads {
                out.may(s);
                run.current = Some(s);
                run.members.push(s);
            } else {
                let base = run.current.unwrap_or(1.0);
                run.members.iter_mut().for_each(|m| *m *= s);
                run.members.push(base);
                run.total += base * s;
                run.current = None;
            }
            run.from.get_or_insert(From::Words);
        } else if let Some(v) = value {
            match run.current {
                None => {
                    run.current = Some(v);
                    run.from.get_or_insert(From::Words);
                }
                Some(_) if from_digits => {
                    run.flush(&mut out);
                    run.start(v, From::Words);
                }
                Some(c) if v == 100.0 && c > 1.0 && c < 100.0 => run.current = Some(c * 100.0),
                Some(c) if v == 100.0 && c == 1.0 => run.current = Some(100.0),
                Some(c)
                    if (c >= 100.0 && v < 100.0 && c % 100.0 == 0.0)
                        || (c % 10.0 == 0.0 && c % 100.0 > 0.0 && v < 10.0)
                        || (lang == "ar"
                            && c % 100.0 > 0.0
                            && c % 100.0 < 10.0
                            && (10.0..100.0).contains(&v)
                            && v % 10.0 == 0.0) =>
                {
                    run.current = Some(c + v);
                }
                Some(_) => {
                    run.flush(&mut out);
                    run.start(v, From::Words);
                }
            }
        } else if let Some(o) = ordinal {
            let c = run.current.unwrap_or(0.0);
            let continues = run.from == Some(From::Words)
                && (1.0..10.0).contains(&o)
                && ((c != 0.0 && c % 10.0 == 0.0) || (run.current.is_none() && run.total != 0.0));
            let next = word(i).unwrap_or("");
            let arabic_ten = lang == "ar" && o > 0.0 && o < 10.0;
            if continues {
                run.current = Some(c + o);
                run.members.push(o);
                run.flush(&mut out);
            } else if arabic_ten && matches!(next, "عشر" | "عشره") {
                run.flush(&mut out);
                state(&mut out, 10.0 + o);
                i += 1;
                continue;
            } else if let Some(tens) = next
                .strip_prefix("وال")
                .filter(|_| arabic_ten)
                .and_then(|n| lex.words.get(n))
                .filter(|v| (20.0..100.0).contains(*v) && **v % 10.0 == 0.0)
            {
                run.flush(&mut out);
                state(&mut out, tens + o);
                i += 1;
                continue;
            } else {
                run.flush(&mut out);
                out.may(o);
            }
        } else if w == "و" && lang == "fa" && run.from == Some(From::Words) {
            // "bist o panj": Farsçada basamaklar "ve" ile bağlanır
        } else if w == "and"
            && lang == "en"
            && run.from == Some(From::Words)
            && run
                .current
                .map_or(run.total != 0.0, |c| c != 0.0 && c % 100.0 == 0.0)
        {
            // "three hundred and fifty"
        } else {
            run.flush(&mut out);
        }
        if suffixed {
            run.flush(&mut out);
        }
    }
    run.flush(&mut out);

    if clock {
        let hours: Vec<f64> = out
            .possible
            .iter()
            .filter(|v| v.fract() == 0.0)
            .flat_map(|&v| match v {
                v if (1.0..=12.0).contains(&v) => Some(v + 12.0),
                v if (13.0..=24.0).contains(&v) => Some(v - 12.0),
                _ => None,
            })
            .collect();
        out.possible.extend(hours);
    }
    out
}

/// Aynı sayıların başka yazımı: çevirmen "360.000"i bozduysa "360 bin" ile,
/// "1.400"ü bozduysa "1400" ile yeniden denenir. Değişen yoksa `None`.
pub fn respelled(text: &str, lang: &str) -> Option<String> {
    let thousand = match lang {
        "tr" => "bin",
        "en" => "thousand",
        "de" => "Tausend",
        "ru" => "тысяч",
        "ar" => "ألف",
        _ => return None,
    };
    let grouped = re!(r"(^|[^\d.,])(\d{1,3}(?:[.,\u00a0 ]\d{3})+)(\D|$)");
    let out = grouped.replace_all(text, |c: &Captures| {
        let digits: String = c[2].chars().filter(char::is_ascii_digit).collect();
        let short = digits
            .strip_suffix("000")
            .filter(|s| digits.len() > 4 && !s.ends_with("000"));
        match short {
            Some(s) => format!("{}{s} {thousand}{}", &c[1], &c[3]),
            None => format!("{}{digits}{}", &c[1], &c[3]),
        }
    });
    (out != text).then(|| out.into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stated(t: &str, l: &str) -> Vec<f64> {
        numbers(t, l).stated.iter().map(|v| v.value).collect()
    }

    fn ok(s: &str, sl: &str, t: &str, tl: &str) -> bool {
        compare(s, sl, t, tl) == Mismatch::default()
    }

    #[test]
    fn a_half_may_be_written_in_words() {
        let ok = |t: &str, l: &str| !suspicious("Artış 6,5 kilometre oldu.", "tr", t, l);
        assert!(ok("Der Anstieg betrug sechseinhalb Kilometer.", "de"));
        assert!(ok("The rise was six and a half kilometres.", "en"));
        assert!(!ok("The rise was six kilometres.", "en"));
    }

    #[test]
    fn reads_five_languages() {
        assert_eq!(
            stated("2010'dan önce 1.400 kişi, yüzde 8", "tr"),
            [2010.0, 1400.0, 8.0]
        );
        assert_eq!(
            stated("iki bin on dokuz yılında üç yüz elli milyon", "tr"),
            [2019.0, 350e6]
        );
        assert_eq!(
            stated("two thousand and nineteen, 1.5 billion", "en"),
            [2019.0, 1.5e9]
        );
        assert_eq!(
            stated("dreiundzwanzig, 1,5 Milliarden, zweihundertfünfzig", "de"),
            [23.0, 1.5e9, 250.0]
        );
        assert_eq!(
            stated("двадцать три человека, 1,5 млрд, 1 400", "ru"),
            [23.0, 1.5e9, 1400.0]
        );
        assert_eq!(stated("ثلاثة وعشرون شخصا و ١٫٥ مليار", "ar"), [23.0, 1.5e9]);
        assert_eq!(stated("35万人, 1.2亿", "zh"), [350e3, 1.2e8]);
    }

    #[test]
    fn reads_persian_and_arabic_years() {
        assert_eq!(stated("هزار و سیصد و نود و نه نفر", "fa"), [1399.0]);
        assert_eq!(stated("بیست و پنج درصد", "fa"), [25.0]);
        assert_eq!(stated("در سال دو هزار و نوزده", "fa"), [2019.0]);
        assert_eq!(stated("في عام ألف وتسعمئة وخمسين", "ar"), [1950.0]);
        assert!(ok("بیست و پنج نفر", "fa", "25 kişi", "tr"));
    }

    #[test]
    fn compares_across_spellings() {
        assert!(ok("1.250 kişi geldi", "tr", "1,250 people came", "en"));
        assert!(ok("35 bin kişi", "tr", "thirty-five thousand people", "en"));
        assert!(ok("yüzde 20", "tr", "٢٠ في المئة", "ar"));
        assert!(ok("saat 15.30'da", "tr", "at 3:30 pm", "en"));
        assert!(ok("3 kişi", "tr", "three people", "en"));
        assert!(ok("19. yüzyılda", "tr", "in the nineteenth century", "en"));
        assert!(ok("iki kişi", "tr", "a couple of people", "en"));
    }

    #[test]
    fn finds_lost_and_invented_numbers() {
        let m = compare("820.000 kişi", "tr", "280,000 people", "en");
        assert_eq!((m.missing, m.invented), (vec![820e3], vec![280e3]));
        assert!(!ok("2019 yılında", "tr", "in that year", "en"));
        assert!(!ok("o yıl", "tr", "in 2019", "en"));
        assert!(!ok("1755'te", "tr", "in 1750 five", "en"));
    }

    #[test]
    fn reads_english_the_way_it_is_said() {
        assert!(ok("in nineteen eighty-four", "en", "1984'te", "tr"));
        assert!(!ok("in nineteen eighty-four", "en", "1994'te", "tr"));
        assert!(ok(
            "two to three hundred people",
            "en",
            "200 ila 300 kişi",
            "tr"
        ));
        assert!(ok("zero point five percent", "en", "yüzde 0,5", "tr"));
        assert!(ok("five dollars and fifty cents", "en", "5,50 dolar", "tr"));
        assert!(ok("1980'lerde", "tr", "in the nineteen eighties", "en"));
        assert!(ok("the twenty-first century", "en", "21. yüzyıl", "tr"));
        assert!(ok("half a million", "en", "yarım milyon", "tr"));
        assert!(ok("two and a half million", "en", "2 buçuk milyon", "tr"));
    }

    #[test]
    fn large_numbers_are_checked_in_every_language() {
        let asks = suspicious;
        let en = "Last year 132,000 people left.";
        assert!(!asks(
            en,
            "en",
            "Letztes Jahr gingen 132.000 Menschen.",
            "de"
        ));
        assert!(asks(en, "en", "Letztes Jahr gingen 13.200 Menschen.", "de"));
        assert!(!asks(
            en,
            "en",
            "L'an dernier, 132\u{2009}000 personnes.",
            "fr"
        ));
        assert!(!asks(
            en,
            "en",
            "L'an dernier, 132\u{202f}000 personnes.",
            "fr"
        ));
        assert!(asks(en, "en", "L'an dernier, 32 000 personnes.", "fr"));
        assert!(asks(en, "en", "L'an dernier, des gens sont partis.", "fr"));
        let tr = "İki milyon kişi geldi.";
        assert!(!asks(
            tr,
            "tr",
            "Deux millions de personnes sont venues.",
            "fr"
        ));
        assert!(asks(
            tr,
            "tr",
            "Trois millions de personnes sont venues.",
            "fr"
        ));
        assert!(!asks("Bin yıl önce.", "tr", "Mille anni fa.", "it"));
        // Küçük sayılar bu dillerde yazıyla çıkabilir; sorulmaz.
        assert!(!asks(
            "15 kişi geldi.",
            "tr",
            "Quinze personnes sont venues.",
            "fr"
        ));
    }

    #[test]
    fn words_that_only_begin_like_a_number_are_not_numbers() {
        assert!(stated("Düşen bir binicinin atı.", "tr")
            .iter()
            .all(|v| *v < 10.0));
        assert!(stated("Eski bir binanın çatısı.", "tr")
            .iter()
            .all(|v| *v < 10.0));
        assert_eq!(stated("Yirmi binanın çatısı.", "tr"), [20.0]);
    }

    #[test]
    fn respells_grouped_numbers() {
        assert_eq!(
            respelled("360.000 kişi, 1.400 ev", "tr").unwrap(),
            "360 bin kişi, 1400 ev"
        );
        assert_eq!(respelled("2019 yılında 12 kişi", "tr"), None);
    }
}
