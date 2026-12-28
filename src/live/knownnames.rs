//! Türkçe konuşmada duyulduğu gibi yazılmış yabancı adları ("Kaşivazaki")
//! listesiz düzeltir: Türkçede bilinmeyen, büyük harfli sözcük, ses olarak tek
//! bir bilinen ada benziyorsa o adın yazılışını alır. İki ad yakınsa karar
//! verilmez; toplantının kendi listesi her zaman önce gelir.
//!
//! Ad listesi (`ikinci/bilinen_adlar.txt`) model klasöründedir. Satırları:
//! `ad<TAB>seyreklik` ya da dokunulmayacak bir Türkçe yazım ("mozambik").

use std::collections::{HashMap, HashSet};

use super::secondpass::{
    alike_sounds, bare, is_number, low, sound, splits, starts_upper, NameList, WordList,
};
use super::text::ends_sentence;

/// Ada çevirmek için gereken en az ses benzerliği.
const ALIKE: f64 = 0.8;
/// En iyi adın, bir sonrakinden en az bu kadar iyi olması gerekir.
const CLEARLY: f64 = 0.05;
/// Kaba elemede kabul edilen en az yazım benzerliği.
const ROUGHLY: f64 = 0.55;
/// Seyrek adın benzerlikten düşülen payı (seyreklik birimi başına).
const RARITY: f64 = 0.0004;

struct Known {
    name: String,
    sound: Vec<char>,
    letters: u64,
    rarity: f64,
}

#[derive(Default)]
pub struct KnownNames {
    names: Vec<Known>,
    /// Zaten doğru yazılmış adlar ve Türkçe yer adları.
    keep: HashSet<String>,
}

fn letters(sound: &[char]) -> u64 {
    sound.iter().fold(0, |m, c| m | 1 << (*c as u32 % 61))
}

/// Yazım uzaklığı; `limit`i aşınca vazgeçer.
fn edits(a: &[char], b: &[char], limit: usize) -> Option<usize> {
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut row = vec![i + 1];
        for (j, y) in b.iter().enumerate() {
            row.push(
                (prev[j] + usize::from(x != y))
                    .min(prev[j + 1] + 1)
                    .min(row[j] + 1),
            );
        }
        if row.iter().all(|&d| d > limit) {
            return None;
        }
        prev = row;
    }
    prev.last().copied().filter(|&d| d <= limit)
}

impl KnownNames {
    pub fn parse(text: &str) -> Self {
        let mut known = Self::default();
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
            let (name, rarity) = line.split_once('\t').unwrap_or((line, ""));
            known.keep.insert(name.to_string());
            if let Ok(rarity) = rarity.parse::<f64>() {
                let sound = sound(name, true);
                known.names.push(Known {
                    letters: letters(&sound),
                    name: name.to_string(),
                    sound,
                    rarity: rarity * RARITY,
                });
            }
        }
        known
    }

    pub fn len(&self) -> usize {
        self.names.len()
    }

    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    /// Sözcüğün açıkça benzediği tek ad, düzgün yazılışıyla.
    fn nearest(&self, word: &str) -> Option<String> {
        // Ad → (puan, benzerlik, ek).
        let mut found: HashMap<&str, (f64, f64, String)> = HashMap::new();
        for (stem, ending, apostrophe) in splits(word, 4) {
            let penalty = if apostrophe || ending.is_empty() {
                0.0
            } else {
                0.02
            };
            let mut heard = vec![sound(&stem, false), sound(&stem, true)];
            heard.dedup();
            for h in heard.iter().filter(|h| h.len() >= 3) {
                let mask = letters(h);
                for k in &self.names {
                    let longest = h.len().max(k.sound.len());
                    let limit = ((1.0 - ROUGHLY) * longest as f64) as usize;
                    let missing = (mask & !k.letters).count_ones();
                    let extra = (k.letters & !mask).count_ones();
                    if h.len().abs_diff(k.sound.len()) > limit
                        || missing.max(extra) as usize > limit
                        || edits(h, &k.sound, limit).is_none()
                    {
                        continue;
                    }
                    let alike = alike_sounds(h, &k.sound);
                    let score = alike - k.rarity - penalty;
                    let best = found
                        .entry(&k.name)
                        .or_insert((f64::MIN, 0.0, String::new()));
                    if score > best.0 {
                        *best = (score, alike, ending.clone());
                    }
                }
            }
        }
        let mut found: Vec<_> = found.into_iter().collect();
        found.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0).then(a.0.cmp(b.0)));
        let (name, (score, alike, ending)) = found.first()?;
        let rival = found.get(1).map_or(f64::MIN, |r| r.1 .0);
        if *alike < ALIKE || score - rival < CLEARLY {
            return None;
        }
        let mut c = name.chars();
        let name: String = c.next()?.to_uppercase().chain(c).collect();
        Some(match ending.as_str() {
            "" => name,
            e => format!("{name}'{e}"),
        })
    }

    /// Metindeki bilinmeyen adları düzeltir; `names` toplantının listesidir.
    pub fn restore(&self, text: &str, names: &NameList, words: &WordList) -> String {
        if self.is_empty() {
            return text.to_string();
        }
        let mut out: Vec<String> = Vec::new();
        let mut starts = true;
        for w in text.split_whitespace() {
            let b = bare(w);
            // Cümle başındaki büyük harf ad belirtisi değildir.
            let candidate = !starts
                && starts_upper(&b)
                && b.chars().count() >= 4
                && !b.chars().take(2).all(char::is_uppercase)
                && !is_number(w)
                && !names.lists(w)
                && !splits(&b, 4)
                    .iter()
                    .any(|(stem, _, _)| words.knows(stem) || self.keep.contains(&low(stem)));
            starts = ends_sentence(w, None);
            out.push(match candidate.then(|| self.nearest(&b)).flatten() {
                Some(name) => w.replace(&b, &name),
                None => w.to_string(),
            });
        }
        out.join(" ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn restore(text: &str) -> String {
        let known = KnownNames::parse(
            "mozambik\nyokohama\t500\nwakefield\t560\nhendricks\t560\nhendrix\t520\nwashington\t400\n",
        );
        let words = WordList::parse("dün\ngittik\nkonuştu\nve\nbakan\n");
        let names = NameList::new(["Vakıfel"]);
        known.restore(text, &names, &words)
    }

    #[test]
    fn a_name_written_as_heard_gets_its_own_spelling() {
        assert_eq!(
            restore("Dün Yokohoma'ya gittik."),
            "Dün Yokohama'ya gittik."
        );
        assert_eq!(restore("Dün Vakefild, konuştu"), "Dün Wakefield, konuştu");
        assert_eq!(restore("Dün Vaşington'da"), "Dün Washington'da");
    }

    #[test]
    fn what_is_known_or_unclear_stays() {
        for t in [
            // Türkçe yazım, listedeki ad, sözlükteki sözcük, cümle başı.
            "Dün Mozambik'te konuştu",
            "Dün Vakıfel'e gittik",
            "Dün Bakan konuştu",
            "Yokohoma güzel",
            "Dün gittik. Yokohoma güzel",
            // İki ad da yakın.
            "Dün Hendriks konuştu",
            // Kısaltma.
            "Dün YKHM konuştu",
            // Hiçbirine benzemiyor.
            "Dün Karabük konuştu",
        ] {
            assert_eq!(restore(t), t);
        }
    }
}
