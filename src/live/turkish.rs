//! Türkçe yazıyla söylenen sayıları rakama çevirir: "bin dokuz yüz yetmiş
//! dokuzda" → "1979'da". Bazı tanıma modelleri sayıları yalnız yazıyla verir;
//! rakam hem ekranda kolay okunur hem de çeviride denetlenebilir.
//!
//! Bilerek temkinlidir: "bir", "iki üç kişi", "yüzünden", "bin arabaya" gibi
//! belirsiz tek sözcükler olduğu gibi bırakılır.

use super::text::is_unspaced;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Unit {
    One(u64),
    Ten(u64),
    Hundred,
    Scale(u64),
}

const WORDS: &[(&str, Unit)] = &[
    ("bir", Unit::One(1)),
    ("iki", Unit::One(2)),
    ("üç", Unit::One(3)),
    ("dört", Unit::One(4)),
    ("beş", Unit::One(5)),
    ("altı", Unit::One(6)),
    ("yedi", Unit::One(7)),
    ("sekiz", Unit::One(8)),
    ("dokuz", Unit::One(9)),
    ("on", Unit::Ten(10)),
    ("yirmi", Unit::Ten(20)),
    ("otuz", Unit::Ten(30)),
    ("kırk", Unit::Ten(40)),
    ("elli", Unit::Ten(50)),
    ("altmış", Unit::Ten(60)),
    ("yetmiş", Unit::Ten(70)),
    ("seksen", Unit::Ten(80)),
    ("doksan", Unit::Ten(90)),
    ("yüz", Unit::Hundred),
    ("bin", Unit::Scale(1_000)),
    ("milyon", Unit::Scale(1_000_000)),
    ("milyar", Unit::Scale(1_000_000_000)),
    ("trilyon", Unit::Scale(1_000_000_000_000)),
];

const SUFFIXES: &[&str] = &[
    "da", "de", "ta", "te", "dan", "den", "tan", "ten", "a", "e", "ya", "ye", "ı", "i", "u", "ü",
    "yı", "yi", "yu", "yü", "sı", "si", "ın", "in", "un", "ün", "nın", "nin", "nun", "nün", "ında",
    "inde", "unda", "ünde", "ından", "inden", "undan", "ünden", "ına", "ine", "una", "üne", "lar",
    "ler", "lara", "lere", "larda", "lerde", "ların", "lerin", "larında", "lerinde",
];

const ORDINALS: &[&str] = &["ıncı", "inci", "uncu", "üncü", "ncı", "nci"];

enum Tail {
    None,
    Suffix(String),
    Ordinal,
}

fn lower(s: &str) -> String {
    s.chars()
        .flat_map(|c| match c {
            'I' => 'ı'.to_lowercase(),
            'İ' => 'i'.to_lowercase(),
            c => c.to_lowercase(),
        })
        .collect()
}

/// Sözcüğü (noktalamasız, küçük harf) sayı + ek olarak çözer.
fn number_word(w: &str) -> Option<(Unit, Tail)> {
    if w == "yüzde" {
        return None; // yüzde yirmi
    }
    let w = &w.replace("dörd", "dört");
    // En uzun eşleşme: "altmış", "altı"dan önce.
    let (word, unit) = WORDS
        .iter()
        .filter(|(k, _)| w.starts_with(k))
        .max_by_key(|(k, _)| k.len())?;
    let rest = w[word.len()..].trim_start_matches(['\'', '’']);
    let tail = if rest.is_empty() {
        Tail::None
    } else if ORDINALS.contains(&rest) {
        Tail::Ordinal
    } else if SUFFIXES.contains(&rest) {
        Tail::Suffix(rest.to_string())
    } else {
        return None;
    };
    Some((*unit, tail))
}

/// Söylenen sayının adım adım kurulan değeri; kurala uymayan sözcüğü almaz.
#[derive(Default, Clone, Copy)]
struct Builder {
    total: u64,
    /// Binler basamağından küçük öbek ve içinde en son eklenen basamak.
    group: u64,
    filled: u64,
    /// Son çarpan; bir sonraki bundan küçük olmalı.
    scale: Option<u64>,
    words: usize,
}

impl Builder {
    fn push(&mut self, unit: Unit) -> bool {
        // `filled`: öbekte dolu olan en küçük basamağın değeri (1, 10, 100).
        let free = |place: u64, filled: u64| filled == 0 || filled > place;
        match unit {
            Unit::One(v) if free(1, self.filled) => {
                self.group += v;
                self.filled = 1;
            }
            Unit::Ten(v) if free(10, self.filled) => {
                self.group += v;
                self.filled = 10;
            }
            // "iki yüz" ya da yalın "yüz".
            Unit::Hundred if self.group < 10 && self.group != 1 => {
                self.group = self.group.max(1) * 100;
                self.filled = 100;
            }
            Unit::Scale(s) if self.scale.is_none_or(|last| s < last) => {
                if self.group == 0 && s != 1_000 {
                    return false; // yalın "milyon"
                }
                self.total += self.group.max(1) * s;
                self.group = 0;
                self.filled = 0;
                self.scale = Some(s);
            }
            _ => return false,
        }
        self.words += 1;
        true
    }

    fn value(&self) -> u64 {
        self.total + self.group
    }
}

fn grouped(v: u64) -> String {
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

fn formatted(b: &Builder) -> String {
    let v = b.value();
    let round = [
        (1_000_000_000_000, "trilyon"),
        (1_000_000_000, "milyar"),
        (1_000_000, "milyon"),
        (1_000, "bin"),
    ];
    for (scale, name) in round {
        // "35 bin", "5 milyon"; ama "2000" (yıl olabilir).
        if v >= scale && v % scale == 0 && v / scale < 1000 && !(scale == 1_000 && v < 10_000) {
            return format!("{} {name}", v / scale);
        }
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

/// Türkçe tanıma çıktısının ekrana ve çeviriye giden yazımı.
pub fn written(text: &str) -> String {
    digits(&join_split_i(text))
}

/// `text` içindeki söylenmiş sayıları rakama çevirir.
pub fn digits(text: &str) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    if text.chars().any(is_unspaced) {
        return text.to_string();
    }
    let mut out: Vec<String> = Vec::with_capacity(words.len());
    let mut i = 0;
    while i < words.len() {
        let mut b = Builder::default();
        let mut tail = Tail::None;
        let mut end_punct = "";
        let mut lead = "";
        let mut j = i;
        while j < words.len() {
            let raw = words[j];
            let core = raw.trim_start_matches(|c: char| !c.is_alphanumeric());
            let prefix = &raw[..raw.len() - core.len()];
            let core = core.trim_end_matches(|c: char| !c.is_alphanumeric());
            let suffix = &raw[prefix.len() + core.len()..];
            if j > i && !prefix.is_empty() {
                break;
            }
            let Some((unit, t)) = number_word(&lower(core)) else {
                break;
            };
            if !b.push(unit) {
                break;
            }
            if j == i {
                lead = prefix;
            }
            j += 1;
            end_punct = suffix;
            let stop = !matches!(t, Tail::None) || !suffix.is_empty();
            tail = t;
            if stop {
                break;
            }
        }
        let single_ok = b.words == 1 && (20..100).contains(&b.value());
        if b.words >= 2 || single_ok {
            let n = formatted(&b);
            out.push(match tail {
                Tail::None => format!("{lead}{n}{end_punct}"),
                Tail::Suffix(s) => format!("{lead}{n}'{s}{end_punct}"),
                Tail::Ordinal => format!("{lead}{n}.{}", end_punct.trim_start_matches('.')),
            });
            i = j;
        } else {
            out.push(words[i].to_string());
            i += 1;
        }
    }
    out.join(" ")
}

#[cfg(test)]
mod tests {
    use super::{digits, written};

    #[test]
    fn split_capital_i_is_joined() {
        assert_eq!(
            written("i talyanca ve i stanbul, bin dokuz yüz on"),
            "İtalyanca ve İstanbul, 1910"
        );
        assert_eq!(written("Bu i"), "Bu i");
    }

    #[test]
    fn years_and_counts() {
        assert_eq!(
            digits("Bin dokuz yüz yetmiş dokuzda kuruldu."),
            "1979'da kuruldu."
        );
        assert_eq!(digits("iki bin on dokuz yılında"), "2019 yılında");
        assert_eq!(digits("otuz beş bin kişi"), "35 bin kişi");
        assert_eq!(digits("üç milyon iki yüz bin lira"), "3.200.000 lira");
        assert_eq!(digits("yüzde yirmi beş arttı"), "yüzde 25 arttı");
        assert_eq!(digits("on sekiz tane madalya"), "18 tane madalya");
        assert_eq!(digits("on dokuzuncu yüzyıl"), "19. yüzyıl");
        assert_eq!(digits("beş milyon, altı yüz"), "5 milyon, 600");
        assert_eq!(digits("sayı yirmi."), "sayı 20.");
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
            "yüzde yüz doğru",
            "altında kaldı",
        ] {
            assert_eq!(digits(s), s);
        }
    }

    #[test]
    fn separate_numbers_do_not_merge() {
        assert_eq!(digits("yirmi otuz kişi"), "20 30 kişi");
        assert_eq!(digits("yirmi beş, otuz iki"), "25, 32");
    }
}
