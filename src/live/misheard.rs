//! Yanlış duyulmuş Türkçe yer adları ve harf harf söylenen kısaltmalar.
//!
//! "İskenderu Limanı" → "İskenderun Limanı", "kadeve" → "KDV". Yalnız Türkçede
//! bilinmeyen sözcük değişir; bilinen sözcük ("uçak") ancak ardından "ili",
//! "Valiliği", "milletvekili" geliyorsa ve sesçe tek bir ile benziyorsa.

use std::collections::HashMap;
use std::sync::LazyLock;

use super::places;
use super::secondpass::{
    alike_sounds, bare, is_number, key, low, sound, splits, starts_upper, WordList,
};
use super::text::{ends_sentence, Word};
use super::vote;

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

/// Listedeki ad, onu duyan tek dinleyenin sözüyle bu kadar benzeyen canlı
/// sözcüğün yerine geçer; iki dinleyen de duyduysa daha azı yeter.
const HEARD_ALIKE: f64 = 0.7;
const BOTH_HEARD_ALIKE: f64 = 0.55;
const LEAST_LETTERS_HEARD: usize = 4;

/// Yazım benzerliği, 0-1.
fn alike(a: &str, b: &str) -> f64 {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let up = row[j + 1];
            row[j + 1] = (diagonal + usize::from(x != y)).min(up + 1).min(row[j] + 1);
            diagonal = up;
        }
    }
    1.0 - row[b.len()] as f64 / a.len().max(b.len()).max(1) as f64
}

/// Dinleyenlerden biri aynı yerde bilinen bir yer, kurum ya da kısaltma
/// duyduysa ("Niğde") ve canlı modelin sözcüğü ona benzeyen, bilinmeyen bir
/// sözcükse ("Nide") ya da adın bölünmüşüyse ("Gazi Paşa") o ad yazılır.
/// Öbür dinleyen canlı sözcüğü doğruluyorsa dokunulmaz.
pub fn heard_places(live: &[Word], others: &[&[Word]], words: &WordList) -> Vec<Word> {
    let keys = |w: &[Word]| w.iter().map(|w| key(&w.text)).collect::<Vec<_>>();
    let own = keys(live);
    let heard: Vec<Vec<String>> = others.iter().map(|o| keys(o)).collect();
    let mut found: Vec<(usize, usize, String)> = Vec::new();
    for (l, other) in heard.iter().enumerate() {
        for (x, y, new) in vote::changes(&own, other) {
            let named = |w: &String| places::listed(w).is_some();
            if own[x..y].iter().any(named) {
                continue;
            }
            for word in &new {
                let Some((name, ending)) = places::listed(word) else {
                    continue;
                };
                // Büyük harf de yazan dinleyen adı küçük yazdıysa o sözcüktür.
                let cased = others[l].iter().any(|w| starts_upper(&w.text));
                let upper = |w: &&Word| key(&w.text) == *word && starts_upper(&w.text);
                if name.chars().count() < LEAST_LETTERS_HEARD
                    || cased && !others[l].iter().any(|w| upper(&w))
                {
                    continue;
                }
                let both = heard.iter().filter(|h| h.contains(word)).count() > 1;
                let least = if both { BOTH_HEARD_ALIKE } else { HEARD_ALIKE };
                let best = (x..y)
                    .flat_map(|i| (i + 1..=y.min(i + 2)).map(move |j| (i, j)))
                    .map(|(i, j)| (alike(&own[i..j].concat(), word), i, j))
                    .max_by(|a, b| a.0.total_cmp(&b.0));
                let Some((score, i, j)) = best.filter(|b| b.0 >= least) else {
                    continue;
                };
                let split = j - i > 1 && score > 0.9;
                let strange = live[i..j]
                    .iter()
                    .any(|w| !known(&low(&bare(&w.text)), words));
                let confirmed = heard
                    .iter()
                    .enumerate()
                    .any(|(k, h)| k != l && !split && own[i..j].iter().all(|w| h.contains(w)));
                let number = live[i..j].iter().any(|w| is_number(&w.text));
                let free = found.iter().all(|f| j <= f.0 || f.1 <= i);
                if !(split || strange) || confirmed || number || !free {
                    continue;
                }
                let tail = |c: char| !c.is_alphanumeric();
                let last = &live[j - 1].text;
                let mark = &last[last.trim_end_matches(tail).len()..];
                let tick = if ending.is_empty() { "" } else { "'" };
                found.push((i, j, format!("{name}{tick}{ending}{mark}")));
            }
        }
    }
    found.sort_by_key(|f| std::cmp::Reverse(f.0));
    let mut out = live.to_vec();
    for (i, j, name) in found {
        let word = Word::new(name, live[i].start, live[j - 1].end);
        out.splice(i..j, [word]);
    }
    out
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

    #[test]
    fn a_place_one_listener_heard_replaces_an_unknown_word_like_it() {
        let words = |t: &str| -> Vec<Word> {
            let w = t.split_whitespace();
            w.map(|w| Word::new(w, 0.0, 0.0)).collect()
        };
        let list = WordList::parse("bugün\ngeldi\ngazi\npaşa\nkaya\ndün\nadam");
        let heard = |live: &str, a: &str, b: &str| {
            let (a, b) = (words(a), words(b));
            let out = heard_places(&words(live), &[&a, &b], &list);
            let out: Vec<String> = out.into_iter().map(|w| w.text).collect();
            out.join(" ")
        };
        assert_eq!(
            heard(
                "Bugün Yozgal'a geldi.",
                "bugün yozgal geldi",
                "Bugün Yozgat'a geldi."
            ),
            "Bugün Yozgat'a geldi."
        );
        assert_eq!(
            heard(
                "Dün Gazi Paşa'da, bugün",
                "dün gazipaşada bugün",
                "Dün Gazi Paşa'da bugün"
            ),
            "Dün Gazipaşa'da, bugün"
        );
        // Bilinen sözcük, benzemeyen sözcük, öbür dinleyenin doğruladığı sözcük.
        for (live, a, b) in [
            ("Dün adam geldi.", "dün adam geldi", "Dün Adana geldi."),
            (
                "Dün Merkezof geldi.",
                "dün merkez geldi",
                "Dün Kayseri geldi.",
            ),
            ("Dün Yozgal geldi.", "dün yozgal geldi", "Dün Yozgat geldi."),
        ] {
            assert_eq!(heard(live, a, b), live);
        }
    }
}
