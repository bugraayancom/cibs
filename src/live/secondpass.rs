//! Türkçe cümlenin ikinci dinleyişi: bütün cümleyi bir kez daha dinleyen
//! ikinci modelin sözcükleri, canlı modelinkilerle kurala göre birleştirilir;
//! toplantının ad listesi sese göre eşlenir. Canlı metin temeldir: ikinci
//! modelden yalnız bilinmeyen ya da ada benzeyen, sesi yakın sözcüklerle
//! canlı modelin emin olmadığı yerler alınır. Sayılar hep canlı modelindir.
//!
//! Eşikler ve kurallar, ölçümlerde kullanılan Python örneğiyle aynıdır;
//! `tests/secondpass_test.rs` ikisini karşılaştırır.

use std::collections::HashSet;

use super::text::Word;

/// Olasılığı bilinmeyen sözcüğün varsayılan güveni.
const UNKNOWN: f64 = 0.7;
/// İki yanı da bilinen sözcükse ikinci model bu kadar daha emin olmalı.
const CLEARLY_SURER: f64 = 0.1;
/// Farklı sayıda sözcük varsa birleştirilecek en uzun parça.
const LONGEST_REWRITE: usize = 3;
/// Listedeki ada bu kadar benzeyen bilinmeyen sözcük o addır.
const NAME_ALIKE: f64 = 0.9;
/// İkinci modelin duyduğu liste adı, canlı sözcüğe en az bu kadar benzemeli.
const HEARD_ALIKE: f64 = 0.4;

const VOWELS: &str = "aeıioöuü";
const VOWEL_CLASSES: [&str; 7] = ["ae", "ıi", "ei", "oöuü", "uı", "ao", "üi"];
const CONSONANT_CLASSES: [&str; 10] =
    ["bp", "dt", "gk", "cçjş", "sz", "sş", "fv", "mn", "lr", "hg"];

const ENDINGS: &str =
    " ın in un ün nın nin nun nün ı i u ü yı yi yu yü a e ya ye da de ta te dan den \
tan ten la le yla yle nda nde ndan nden lı li lu lü lar ler ları leri ların lerin daki deki taki \
teki dır dir tır tir ca ce ça çe lılar liler sı si na ne ki ";

const NUMBERS: [&str; 24] = [
    "sıfır", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz", "on", "yirmi",
    "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan", "yüz", "bin", "milyon",
    "milyar", "trilyon",
];
const NUMBER_ENDINGS: &str =
    " da de ta te dan den tan ten a e ya ye ı i u ü yı yi yu yü sı si nın \
nin nun nün ın in un ün ında inde unda ünde ndan nden lar ler lara lere larda lerde ların lerin \
larında lerinde lık lik luk lük daki deki taki teki ";
const ORDINALS: [&str; 8] = ["ıncı", "inci", "uncu", "üncü", "ncı", "nci", "ncu", "ncü"];

fn in_list(list: &str, w: &str) -> bool {
    !w.is_empty() && list.split_ascii_whitespace().any(|x| x == w)
}

pub(super) fn low(w: &str) -> String {
    w.replace('İ', "i")
        .replace('I', "ı")
        .to_lowercase()
        .replace("i\u{307}", "i")
}

fn is_apostrophe(c: char) -> bool {
    matches!(c, '\'' | '’')
}

/// Noktalamasız sözcük; içindeki kesme imi kalır.
pub(super) fn bare(w: &str) -> String {
    let kept: String = w
        .chars()
        .filter(|c| c.is_alphanumeric() || *c == '_' || is_apostrophe(*c))
        .collect();
    kept.trim_matches(is_apostrophe).to_string()
}

/// Hizalamada eşit sayılan yazım.
fn key(w: &str) -> String {
    low(&bare(w))
        .chars()
        .filter(|c| !is_apostrophe(*c))
        .map(|c| match c {
            'â' => 'a',
            'î' => 'i',
            'û' => 'u',
            c => c,
        })
        .collect()
}

pub(super) fn starts_upper(w: &str) -> bool {
    w.chars().next().is_some_and(char::is_uppercase)
}

fn len(w: &str) -> usize {
    w.chars().count()
}

pub(super) fn is_number(w: &str) -> bool {
    let w = key(w);
    if w.chars().any(|c| c.is_numeric())
        || NUMBERS.contains(&w.as_str())
        || matches!(w.as_str(), "yüzde" | "virgül" | "buçuk")
    {
        return true;
    }
    if matches!(w.as_str(), "onu" | "ona" | "onda" | "ondan") {
        return false;
    }
    let v = match w.strip_prefix("dörd") {
        Some(rest) => format!("dört{rest}"),
        None => w,
    };
    NUMBERS.iter().filter_map(|n| v.strip_prefix(n)).any(|r| {
        ORDINALS.contains(&r)
            || in_list(NUMBER_ENDINGS, r)
            || ORDINALS
                .iter()
                .filter_map(|o| r.strip_prefix(o))
                .any(|r| in_list(NUMBER_ENDINGS, r))
    })
}

/// Sözcüğün sesine yakın yazımı; `foreign`: yabancı ad gibi okunur.
pub(super) fn sound(w: &str, foreign: bool) -> Vec<char> {
    let mut w: String = low(w)
        .chars()
        .map(|c| match c {
            'â' | 'á' | 'å' => 'a',
            'î' | 'í' => 'i',
            'û' => 'u',
            'é' | 'è' | 'ä' => 'e',
            'ó' => 'o',
            'ñ' => 'n',
            'ø' => 'ö',
            c => c,
        })
        .collect();
    if foreign {
        const RULES: [(&str, &str); 21] = [
            ("ı", "i"),
            ("tsburgh", "sburg"),
            ("burgh", "burg"),
            ("sch", "ş"),
            ("tch", "ç"),
            ("sh", "ş"),
            ("ch", "ç"),
            ("ph", "f"),
            ("th", "t"),
            ("gh", "g"),
            ("ck", "k"),
            ("qu", "kv"),
            ("q", "k"),
            ("x", "ks"),
            ("w", "v"),
            ("ee", "i"),
            ("oo", "u"),
            ("ou", "u"),
            ("ai", "e"),
            ("ay", "ey"),
            ("y", "i"),
        ];
        for (a, b) in RULES {
            w = w.replace(a, b);
        }
        let c: Vec<char> = w.chars().collect();
        w = c
            .iter()
            .enumerate()
            .map(|(i, &x)| match (x, c.get(i + 1)) {
                ('c', Some('e' | 'i' | 'y')) => 's',
                ('c', _) => 'k',
                _ => x,
            })
            .collect();
    } else {
        w = w.replace('w', "v").replace(['y', 'ı'], "i");
    }
    let mut out: Vec<char> = w
        .chars()
        .filter(|c| !matches!(c, 'ğ' | '\'' | '-'))
        .collect();
    out.dedup();
    out
}

fn change_cost(a: char, b: char) -> f64 {
    if a == b {
        return 0.0;
    }
    let vowel = |c| VOWELS.contains(c);
    let together = |sets: &[&str]| sets.iter().any(|s| s.contains(a) && s.contains(b));
    match (vowel(a), vowel(b)) {
        (true, true) if together(&VOWEL_CLASSES) => 0.35,
        (true, true) => 0.6,
        (false, false) if together(&CONSONANT_CLASSES) => 0.4,
        (false, false) => 1.0,
        _ => 1.2,
    }
}

fn distance(a: &[char], b: &[char]) -> f64 {
    let gap = |c: char| {
        if VOWELS.contains(c) || c == 'h' {
            0.6
        } else {
            0.8
        }
    };
    let mut prev = vec![0.0];
    for &c in b {
        prev.push(prev[prev.len() - 1] + gap(c));
    }
    for &x in a {
        let mut row = vec![prev[0] + gap(x)];
        for (j, &y) in b.iter().enumerate() {
            let best = (prev[j] + change_cost(x, y))
                .min(prev[j + 1] + gap(x))
                .min(row[j] + gap(y));
            row.push(best);
        }
        prev = row;
    }
    prev[prev.len() - 1]
}

type Sounds = [Vec<char>; 2];

fn sounds(w: &str) -> Sounds {
    [sound(w, false), sound(w, true)]
}

pub(super) fn alike_sounds(a: &[char], b: &[char]) -> f64 {
    1.0 - distance(a, b) / a.len().max(b.len()).max(1) as f64
}

fn alike(a: &Sounds, b: &Sounds) -> f64 {
    let mut best = f64::MIN;
    for x in a {
        for y in b {
            best = best.max(alike_sounds(x, y));
        }
    }
    best
}

/// Sözcüğün olası ayrılışları: kök (en az `shortest` harf), ek, kesme imi var
/// mı? İm varsa tek ayrılış odur.
pub(super) fn splits(word: &str, shortest: usize) -> Vec<(String, String, bool)> {
    let c: Vec<char> = word.chars().collect();
    match c.iter().rposition(|c| is_apostrophe(*c)) {
        Some(i) if i > 0 && i + 1 < c.len() => {
            vec![(c[..i].iter().collect(), c[i + 1..].iter().collect(), true)]
        }
        _ => std::iter::once((word.to_string(), String::new(), false))
            .chain((1..=5).filter(|k| c.len() >= k + shortest).filter_map(|k| {
                let (a, b) = c.split_at(c.len() - k);
                let ending: String = b.iter().collect();
                in_list(ENDINGS, &low(&ending)).then(|| (a.iter().collect(), ending, false))
            }))
            .collect(),
    }
}

/// Toplantının adları, sözcük sözcük.
pub struct NameList(Vec<(String, Sounds)>);

impl NameList {
    /// Birden çok sözcüklü adlar sözcüklerine ayrılır.
    pub fn new<'a>(names: impl IntoIterator<Item = &'a str>) -> Self {
        let mut seen = HashSet::new();
        Self(
            names
                .into_iter()
                .flat_map(str::split_whitespace)
                .filter(|n| seen.insert(n.to_string()))
                .map(|n| (n.to_string(), sounds(n)))
                .collect(),
        )
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Sözcüğün en çok benzediği ad.
    fn best(&self, word: &str) -> Option<Match<'_>> {
        let mut best: Option<Match> = None;
        for (stem, ending, apostrophe) in splits(word, 3) {
            let heard = sounds(&stem);
            let penalty = if apostrophe || ending.is_empty() {
                0.0
            } else {
                0.02
            };
            for (name, sound) in &self.0 {
                if len(name).abs_diff(len(&stem)) > 4 {
                    continue;
                }
                let score = alike(&heard, sound) - penalty;
                if score > best.as_ref().map_or(0.0, |b| b.score) {
                    best = Some(Match {
                        score,
                        name,
                        stem: if apostrophe {
                            word.split(is_apostrophe).next().unwrap_or("").to_string()
                        } else {
                            stem.clone()
                        },
                        ending: ending.clone(),
                    });
                }
            }
        }
        best
    }

    /// Sözcük (ekiyle) listedeki bir ad mı?
    pub(super) fn lists(&self, word: &str) -> bool {
        let b = bare(word);
        len(&b) > 3 && self.best(&b).is_some_and(|m| low(&m.stem) == low(m.name))
    }

    /// Listedeki bir ada benzeyen bilinmeyen sözcüğü o ada çevirir, eki kalır.
    fn fix(&self, word: &str, words: &WordList) -> String {
        let b = bare(word);
        if len(&b) < 4 || is_number(word) {
            return word.to_string();
        }
        let Some(m) = self.best(&b).filter(|m| len(m.name) >= 4) else {
            return word.to_string();
        };
        let new = if m.ending.is_empty() {
            m.name.to_string()
        } else {
            format!("{}'{}", m.name, m.ending)
        };
        let keep = if low(&m.stem) == low(m.name) {
            starts_upper(&m.stem)
        } else {
            m.score < NAME_ALIKE || words.knows(&b) || words.knows(&m.stem)
        };
        if keep {
            word.to_string()
        } else {
            word.replace(&b, &new)
        }
    }
}

struct Match<'a> {
    score: f64,
    name: &'a str,
    stem: String,
    ending: String,
}

/// Bilinen Türkçe sözcükler (model klasöründeki liste, her satırda bir).
pub struct WordList(HashSet<String>);

impl WordList {
    pub fn parse(text: &str) -> Self {
        Self(text.lines().map(str::to_string).collect())
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(super) fn knows(&self, w: &str) -> bool {
        let w = bare(w);
        w.is_empty() || {
            let stem = w.split(is_apostrophe).next().unwrap_or("");
            self.0.contains(&low(stem))
        }
    }

    /// Bütün sözcükler biliniyor: ikinci dinleyiş pek bir şey değiştirmez.
    pub fn knows_all(&self, words: &[Word]) -> bool {
        words.iter().all(|w| self.knows(&w.text))
    }
}

type Heard = (String, Option<f64>);

/// Aynı kalan ve değişen parçalar: (aynı mı, a aralığı, b aralığı).
fn blocks(a: &[Heard], b: &[Heard]) -> Vec<(bool, std::ops::Range<usize>, std::ops::Range<usize>)> {
    let a: Vec<String> = a.iter().map(|w| key(&w.0)).collect();
    let b: Vec<String> = b.iter().map(|w| key(&w.0)).collect();
    let (n, m) = (a.len(), b.len());
    let mut t = vec![vec![0usize; m + 1]; n + 1];
    for i in 0..=n {
        for j in 0..=m {
            t[i][j] = if i == 0 || j == 0 {
                i + j
            } else {
                (t[i - 1][j - 1] + usize::from(a[i - 1] != b[j - 1]))
                    .min(t[i - 1][j] + 1)
                    .min(t[i][j - 1] + 1)
            };
        }
    }
    // Eşit uzaklıktaki yollardan hep aynısı: önce silme, sonra eşleme.
    let (mut i, mut j) = (n, m);
    let mut ops = Vec::new();
    while i > 0 || j > 0 {
        if i > 0 && t[i][j] == t[i - 1][j] + 1 {
            i -= 1;
            ops.push((false, i..i + 1, j..j));
        } else if i > 0 && j > 0 && t[i][j] == t[i - 1][j - 1] + usize::from(a[i - 1] != b[j - 1]) {
            i -= 1;
            j -= 1;
            ops.push((a[i] == b[j], i..i + 1, j..j + 1));
        } else {
            j -= 1;
            ops.push((false, i..i, j..j + 1));
        }
    }
    let mut out: Vec<(bool, std::ops::Range<usize>, std::ops::Range<usize>)> = Vec::new();
    for (same, x, y) in ops.into_iter().rev() {
        match out.last_mut() {
            Some(last) if last.0 == same => {
                last.1.end = x.end;
                last.2.end = y.end;
            }
            _ => out.push((same, x, y)),
        }
    }
    out
}

/// İkinci modelin okuyuşu (`s`) canlınınkinin (`k`) yerine geçsin mi?
fn prefer_second(k: &[Heard], s: &[Heard], first: bool, words: &WordList) -> bool {
    if k.len() != s.len() && k.len().max(s.len()) > LONGEST_REWRITE {
        return false;
    }
    if k.iter().chain(s).any(|w| is_number(&w.0)) {
        return false;
    }
    let joined = |w: &[Heard]| w.iter().map(|w| bare(&w.0)).collect::<String>();
    let (kk, ss) = (joined(k), joined(s));
    let apart = distance(&sound(&kk, true), &sound(&ss, true));
    if apart > len(&kk).max(len(&ss)).max(1) as f64 {
        return false;
    }
    let sure = |w: &[Heard]| {
        w.iter()
            .filter_map(|w| w.1)
            .min_by(f64::total_cmp)
            .unwrap_or(UNKNOWN)
    };
    let gain = sure(s) - sure(k);
    let known = |w: &[Heard]| w.iter().all(|w| words.knows(&w.0));
    let named = |w: &[Heard]| w.iter().any(|w| !first && starts_upper(&bare(&w.0)));
    let name_like = named(s) || named(k) || s.iter().any(|w| w.0.contains(is_apostrophe));
    match (known(k), known(s)) {
        (true, true) if !name_like => gain > CLEARLY_SURER,
        (false, true) => gain > 0.0,
        (false, false) if name_like => gain > 0.0,
        _ => false,
    }
}

/// Canlı modelin sözcüklerini ikinci dinleyişle ve ad listesiyle düzeltir.
/// `live`, ad listesi verilmiş canlı modelin; `second`, listesiz ikinci
/// modelin aynı cümleye verdiği sözcüklerdir.
pub fn correct(live: &[Word], second: &[Word], names: &NameList, words: &WordList) -> String {
    let heard = |w: &[Word]| -> Vec<Heard> {
        w.iter()
            .map(|w| {
                let text = if names.is_empty() {
                    w.text.clone()
                } else {
                    names.fix(&w.text, words)
                };
                (text, w.confidence)
            })
            .collect()
    };
    let (live, second) = (heard(live), heard(second));
    let mut out: Vec<&str> = Vec::new();
    for (same, a, b) in blocks(&live, &second) {
        let (k, s) = (&live[a.clone()], &second[b]);
        if same || s.is_empty() || k.is_empty() {
            out.extend(k.iter().map(|w| w.0.as_str()));
            continue;
        }
        // Eşit sayıda sözcük tek tek, değilse parça bütünüyle karşılaştırılır.
        let size = if k.len() == s.len() { 1 } else { k.len() };
        let step = if k.len() == s.len() { 1 } else { s.len() };
        for (i, (x, y)) in k.chunks(size).zip(s.chunks(step)).enumerate() {
            let first = a.start == 0 && i == 0;
            let listed = |w: &[Heard]| !names.is_empty() && w.iter().any(|w| names.lists(&w.0));
            let take = match (listed(x), listed(y)) {
                (true, false) => false,
                (false, true) => {
                    let joined =
                        |w: &[Heard]| sounds(&w.iter().map(|w| bare(&w.0)).collect::<String>());
                    alike(&joined(x), &joined(y)) >= HEARD_ALIKE
                }
                _ => prefer_second(x, y, first, words),
            };
            out.extend((if take { y } else { x }).iter().map(|w| w.0.as_str()));
        }
    }
    out.join(" ")
}
