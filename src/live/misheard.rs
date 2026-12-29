//! Yanlış duyulmuş Türkçe yer adları ve harf harf söylenen kısaltmalar.
//!
//! "İskenderu Limanı" → "İskenderun Limanı", "kadeve" → "KDV". Yalnız Türkçede
//! bilinmeyen sözcük değişir; bilinen sözcük ("uçak") ancak ardından "ili",
//! "Valiliği", "milletvekili" geliyorsa ve sesçe tek bir ile benziyorsa.

use std::collections::HashMap;
use std::sync::LazyLock;

use super::places;
use super::secondpass::{
    alike_sounds, bare, is_number, low, sound, splits, starts_upper, WordList,
};
use super::text::ends_sentence;

/// Ardından yer belirtisi ("ilçesi", "Valiliği") gelen sözcüğü yer adına
/// çevirmek için en az ses benzerliği.
const ALIKE: f64 = 0.82;
/// Belirti yoksa ad ancak son harfi yutulmuşsa ya da sesi aynıysa tanınır;
/// vikipedideki yabancı adların kısaları ("Kuban") ilçelere çok benziyor.
const LEAST_LETTERS_ALONE: usize = 7;
/// En iyi adın bir sonrakinden farkı.
const CLEARLY: f64 = 0.06;

struct Town {
    name: String,
    sound: Vec<char>,
    province: bool,
}

static TOWNS: LazyLock<Vec<Town>> = LazyLock::new(|| {
    places::towns()
        .map(|(name, province)| Town {
            sound: sound(&name, false),
            name,
            province,
        })
        .collect()
});

/// Harflerin söylenişi; "K" hem "ke" hem "ka" okunur.
fn letter(c: char) -> Option<&'static [&'static str]> {
    Some(match c {
        'A' => &["a"],
        'B' => &["be"],
        'C' => &["ce"],
        'Ç' => &["çe"],
        'D' => &["de"],
        'E' => &["e"],
        'F' => &["fe", "ef"],
        'G' => &["ge"],
        'H' => &["he", "ha"],
        'I' => &["ı"],
        'İ' => &["i"],
        'K' => &["ka", "ke"],
        'L' => &["le", "el"],
        'M' => &["me", "em"],
        'N' => &["ne", "en"],
        'O' => &["o"],
        'Ö' => &["ö"],
        'P' => &["pe"],
        'R' => &["re"],
        'S' => &["se", "es"],
        'Ş' => &["şe"],
        'T' => &["te"],
        'U' => &["u"],
        'Ü' => &["ü"],
        'V' => &["ve"],
        'Y' => &["ye"],
        'Z' => &["ze"],
        _ => return None,
    })
}

/// Söyleyiş → kısaltma: "kadeve", "kedeve" → "KDV".
static SPELLED: LazyLock<HashMap<String, String>> = LazyLock::new(|| {
    let mut out: HashMap<String, String> = HashMap::new();
    for name in places::abbreviations() {
        // İki harfli kısaltmanın söylenişi ("abe") başka sözcükle karışır;
        // ünlüsü ortada olan ("AFAD") sözcük gibi okunur.
        if name.chars().count() < 3 {
            continue;
        }
        let mut said = vec![String::new()];
        for c in name.chars() {
            let Some(ways) = letter(c) else {
                said.clear();
                break;
            };
            said = said
                .iter()
                .flat_map(|s| ways.iter().map(move |w| format!("{s}{w}")))
                .collect();
        }
        // "Haseke" bir kent, "akame" bir addır.
        let said = said.into_iter().filter(|s| s.chars().count() >= 5);
        for s in said.filter(|s| !matches!(s.as_str(), "haseke" | "akame")) {
            // Aynı söylenen iki kısaltma varsa ("TCK") listedeki ilki kalır.
            out.entry(s).or_insert_with(|| name.clone());
        }
    }
    out
});

fn known(word: &str, words: &WordList) -> bool {
    splits(word, 3)
        .iter()
        .any(|(stem, _, _)| words.knows(stem) || places::is_town(stem))
}

/// `i`den başlayan harf harf söyleyiş: kısaltma, eki ve kaç sözcük tuttuğu.
fn spelled(tokens: &[&str], i: usize, words: &WordList) -> Option<(String, usize)> {
    let mut joined = String::new();
    let mut best = None;
    for n in 1..=5 {
        let Some(w) = tokens.get(i + n - 1) else {
            break;
        };
        let b = low(&bare(w));
        // "te be me me": parçaların her biri bir iki hecedir.
        if b.is_empty() || (n > 1 && ends_sentence(tokens[i + n - 2], None)) {
            break;
        }
        let whole = n == 1;
        if whole && known(&b, words) && b.chars().count() > 3 {
            break;
        }
        let before = n > 1 && bare(tokens[i + n - 2]).chars().count() > 2;
        if best.is_some() || before {
            break;
        }
        joined.push_str(&b);
        for (stem, ending, _) in splits(&joined, 5) {
            if ending.chars().count() >= b.chars().count() {
                continue;
            }
            if let Some(name) = SPELLED.get(&stem) {
                let ending = if ending.is_empty() {
                    ending
                } else {
                    format!("'{ending}")
                };
                best = Some((format!("{name}{ending}"), n));
                break;
            }
        }
    }
    best
}

/// Sözcüğün açıkça benzediği tek yer adı, ekiyle.
fn nearest(word: &str, provinces: bool) -> Option<String> {
    let mut found: HashMap<&str, (f64, String)> = HashMap::new();
    for (stem, ending, apostrophe) in splits(word, 4) {
        let penalty = if apostrophe || ending.is_empty() {
            0.0
        } else {
            0.02
        };
        let heard = sound(&stem, false);
        for t in TOWNS.iter().filter(|t| t.province || !provinces) {
            if t.sound.len() < 4 || t.sound.len().abs_diff(heard.len()) > 2 {
                continue;
            }
            let score = alike_sounds(&heard, &t.sound) - penalty;
            let best = found.entry(&t.name).or_insert((f64::MIN, String::new()));
            if score > best.0 {
                *best = (score, ending.clone());
            }
        }
    }
    let mut found: Vec<_> = found.into_iter().collect();
    found.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0).then(a.0.cmp(b.0)));
    let (name, (score, ending)) = found.first()?;
    let rival = found.get(1).map_or(f64::MIN, |r| r.1 .0);
    if *score < ALIKE || score - rival < CLEARLY {
        return None;
    }
    Some(if ending.is_empty() {
        name.to_string()
    } else {
        format!("{name}'{ending}")
    })
}

/// Belirtisiz sözcük: "İskenderu" → "İskenderun", "Eskisehir" → "Eskişehir".
fn clipped(word: &str) -> Option<String> {
    let plain = |w: &[char]| -> String {
        let w: String = w.iter().collect();
        w.replace('ş', "s").replace('ç', "c")
    };
    for (stem, ending, _) in splits(word, LEAST_LETTERS_ALONE) {
        let heard = sound(&stem, false);
        let same = |t: &&Town| {
            t.name.chars().count() >= LEAST_LETTERS_ALONE
                && (plain(&t.sound) == plain(&heard) || t.sound[..t.sound.len() - 1] == heard[..])
        };
        let mut hits = TOWNS.iter().filter(same);
        if let (Some(t), None) = (hits.next(), hits.next()) {
            return Some(match ending.as_str() {
                "" => t.name.clone(),
                e => format!("{}'{e}", t.name),
            });
        }
    }
    None
}

/// Satırdaki yanlış duyulmuş yer adlarını ve kısaltmaları düzeltir.
pub fn repair(text: &str, words: &WordList) -> String {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        let w = tokens[i];
        if let Some((name, n)) = spelled(&tokens, i, words) {
            let last = tokens[i + n - 1];
            let end = last.trim_end_matches(|c: char| !c.is_alphanumeric()).len();
            out.push(format!("{name}{}", &last[end..]));
            i += n;
            continue;
        }
        let b = bare(w);
        let first = i == 0 || ends_sentence(tokens[i - 1], None);
        let before = tokens
            .get(i + 1)
            .filter(|_| !ends_sentence(w, None) && !w.ends_with(','));
        let province = before.is_some_and(|n| places::after_a_province(&bare(n)));
        let place = province || before.is_some_and(|n| places::after_a_district(&bare(n)));
        let fixed = if b.chars().count() < 4 || is_number(w) || places::is_town(&b) {
            None
        } else if !known(&b, words) {
            let near = place.then(|| nearest(&b, false)).flatten();
            near.or_else(|| (place || starts_upper(&b) && !first).then(|| clipped(&b))?)
        } else if province && !splits(&b, 4).iter().any(|s| places::is_town(&s.0)) {
            nearest(&b, true).filter(|n| !n.contains('\''))
        } else {
            None
        };
        out.push(match fixed {
            Some(name) => w.replace(&b, &name),
            None => w.to_string(),
        });
        i += 1;
    }
    out.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fix(text: &str) -> String {
        let list = "liman\nlimanı\nuçak\nkadın\nmilletvekili\nsöz\naldı\nbüyük\nyeni\nzam\ngeldi\n\
                    bir\ngün\nve\nde\nte\nbe\nme\nilinde\ngörev\nyaptı\ntoplandı\nyüzde";
        repair(text, &WordList::parse(list))
    }

    #[test]
    fn unknown_words_become_the_only_place_they_sound_like() {
        assert_eq!(fix("Bir gün Diyarbakı limanı"), "Bir gün Diyarbakır limanı");
        assert_eq!(fix("Yeni Zongulda'da görev"), "Yeni Zonguldak'da görev");
        // Bilinen sözcük, ardında yer belirtisi yoksa kalır.
        assert_eq!(fix("büyük uçak geldi"), "büyük uçak geldi");
        assert_eq!(
            fix("uçak milletvekili söz aldı"),
            "Uşak milletvekili söz aldı"
        );
        assert_eq!(
            fix("kadın milletvekili söz aldı"),
            "kadın milletvekili söz aldı"
        );
        assert_eq!(fix("Ankara milletvekili"), "Ankara milletvekili");
    }

    #[test]
    fn spelled_abbreviations() {
        assert_eq!(fix("yüzde bir kadeve geldi"), "yüzde bir KDV geldi");
        assert_eq!(fix("kedeve'ye zam geldi."), "KDV'ye zam geldi.");
        assert_eq!(fix("te be me me toplandı"), "TBMM toplandı");
        assert_eq!(fix("tebememe'de söz aldı"), "TBMM'de söz aldı");
        assert_eq!(fix("ve de bir gün"), "ve de bir gün");
    }
}
