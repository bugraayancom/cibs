//! Biten Türkçe cümlenin üçlü oylaması: canlı modelin metni, cümleyi baştan
//! dinleyen iki küçük modelin (biri tek başına hiçbir şey değiştiremez) aynı
//! yerde aynı sözcükleri duyduğu yerlerde değişir. Sayılar canlı modelindir;
//! tek ayrıcalık, iki sayı sözcüğü arasında ikisinin de duyduğu ayraçtır.
//!
//! Kurallar, ölçümlerde kullanılan Python örneğiyle aynıdır;
//! `tests/vote_test.rs` ikisini karşılaştırır.

use super::secondpass::{is_number, key, starts_upper};
use super::text::Word;

/// `s`nin `k`den ayrıldığı bir yer: `k`deki aralık ve `s`nin sözcükleri.
pub(super) type Change = (usize, usize, Vec<String>);

pub(super) fn changes(k: &[String], s: &[String]) -> Vec<Change> {
    let head = k.iter().zip(s).take_while(|(a, b)| a == b).count();
    let tail = k[head..]
        .iter()
        .rev()
        .zip(s[head..].iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    let (a, b) = (&k[head..k.len() - tail], &s[head..s.len() - tail]);
    let mut t = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    for i in 0..=a.len() {
        for j in 0..=b.len() {
            t[i][j] = if i == 0 || j == 0 {
                i + j
            } else {
                (t[i - 1][j - 1] + usize::from(a[i - 1] != b[j - 1]))
                    .min(t[i - 1][j] + 1)
                    .min(t[i][j - 1] + 1)
            };
        }
    }
    // Eşit uzaklıktaki yollardan hep aynısı seçilir: iki dinleyenin "aynı
    // yer"i ancak böyle karşılaştırılabilir.
    let (mut i, mut j) = (a.len(), b.len());
    let mut out: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut open = false;
    while i > 0 || j > 0 {
        let (i0, j0) = (i, j);
        if j == 0 || (i > 0 && t[i][j] == t[i - 1][j] + 1) {
            i -= 1;
        } else if i == 0 || (j > 1 && t[i][j - 1] + 1 == t[i - 1][j - 1]) {
            j -= 1;
        } else {
            i -= 1;
            j -= 1;
            if a[i] == b[j] {
                open = false;
                continue;
            }
        }
        match out.last_mut().filter(|_| open) {
            Some(last) => (last.0, last.2) = (i, j),
            None => out.push((i, i0, j, j0)),
        }
        open = true;
    }
    out.iter()
        .rev()
        .map(|&(x, y, c, d)| (x + head, y + head, b[c..d].to_vec()))
        .collect()
}

fn numeric(w: &str) -> bool {
    is_number(w) || is_separator(&key(w)) || key(w) == "buçuk"
}

fn is_separator(w: &str) -> bool {
    matches!(w, "nokta" | "virgül")
}

fn capitalized(w: &str) -> String {
    let mut c = w.chars();
    match c.next() {
        Some('i') => format!("İ{}", c.as_str()),
        Some(first) => first.to_uppercase().chain(c).collect(),
        None => String::new(),
    }
}

/// Canlı sözcükler, iki dinleyenin de aynı duyduğu yerlerde düzeltilmiş.
/// Değişen sözcüğün güveni yoktur.
pub fn vote(live: &[Word], a: &[Word], b: &[Word]) -> Vec<Word> {
    let keys = |w: &[Word]| w.iter().map(|w| key(&w.text)).collect::<Vec<_>>();
    let k = keys(live);
    let agreed = changes(&k, &keys(b));
    let mut out = Vec::with_capacity(live.len());
    let mut copied = 0;
    for change in changes(&k, &keys(a)) {
        // Yalnız silme yapılmaz.
        if !agreed.contains(&change) || change.2.is_empty() || change.2.iter().any(String::is_empty)
        {
            continue;
        }
        let (x, y, mut new) = change;
        let old: Vec<&str> = live[x..y].iter().map(|w| w.text.as_str()).collect();
        let separator = old.is_empty()
            && new.len() == 1
            && is_separator(&new[0])
            && x > 0
            && x < live.len()
            && is_number(&live[x - 1].text)
            && is_number(&live[x].text);
        if !separator
            && old
                .iter()
                .copied()
                .chain(new.iter().map(String::as_str))
                .any(numeric)
        {
            continue;
        }
        // Cümle içindeki büyük harf: canlı modelin tanıdığı ad.
        let ends = |w: &str| w.ends_with(['.', '?', '!']);
        if x > 0 && old.iter().any(|w| starts_upper(w)) && !ends(&live[x - 1].text) {
            continue;
        }
        // Yalnız yazım farkı: "AK-Parti", "Baş kan".
        let spelling = old.concat();
        if spelling.chars().any(|c| c == '-' || c.is_uppercase())
            && old
                .iter()
                .map(|w| key(w))
                .collect::<String>()
                .replace('-', "")
                == new.concat()
        {
            continue;
        }
        if old.first().is_some_and(|w| starts_upper(w)) {
            new[0] = capitalized(&new[0]);
        }
        if let Some(mark) = old.last().and_then(|w| w.chars().last()) {
            if matches!(mark, '.' | ',' | '?' | '!') {
                new.last_mut().expect("boş değil").push(mark);
            }
        }
        out.extend_from_slice(&live[copied..x]);
        let (start, end) = match (live.get(x), live[..y].last()) {
            (Some(first), Some(last)) if y > x => (first.start, last.end),
            (Some(next), _) => (next.start, next.start),
            (None, last) => last.map_or((0.0, 0.0), |w| (w.end, w.end)),
        };
        out.extend(new.into_iter().map(|w| Word::new(w, start, end)));
        copied = y;
    }
    out.extend_from_slice(&live[copied..]);
    out
}

/// Yazım, yazımı bilen dinleyenden (`speller`) alınır: canlı modelin büyük
/// harfsiz ve noktasız yazdığı cümlede her sözcüğe, öbürlerinde yalnız
/// oylamayla giren adlara ("israilin" → "İsrail'in").
pub fn respell(words: &mut [Word], speller: &[Word]) {
    let bare_line = !words.iter().any(|w| w.text.chars().any(char::is_uppercase));
    let keys = |w: &[Word]| w.iter().map(|w| key(&w.text)).collect::<Vec<_>>();
    let (own, other) = (keys(words), keys(speller));
    let name = |j: usize| {
        let ends = |w: &Word| w.text.ends_with(['.', '?', '!']);
        j > 0 && starts_upper(&speller[j].text) && !ends(&speller[j - 1])
    };
    let mut same = |from: usize, to: usize, mut j: usize| {
        for w in &mut words[from..to] {
            let mark = |c: char| matches!(c, '.' | ',' | '?' | '!' | ';' | ':');
            if bare_line {
                // "iki bin, üç yüz": duraklama virgülü sayıyı bölmesin.
                let inside = numeric(&w.text) && j + 1 < speller.len();
                let text = &speller[j].text;
                let kept = if inside {
                    text.trim_end_matches(mark)
                } else {
                    text
                };
                w.text = kept.to_string();
            } else if w.confidence.is_none() && !starts_upper(&w.text) && name(j) {
                let tail = w.text.trim_start_matches(|c| !mark(c)).to_string();
                w.text = format!("{}{tail}", speller[j].text.trim_end_matches(mark));
            }
            j += 1;
        }
    };
    let (mut at, mut there) = (0, 0);
    for (x, y, new) in changes(&own, &other) {
        same(at, x, there);
        there += x - at + new.len();
        at = y;
    }
    same(at, own.len(), there);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(t: &str) -> Vec<Word> {
        let words = t.split_whitespace();
        words.map(|w| Word::new(w, 0.0, 0.0)).collect()
    }

    fn text(w: &[Word]) -> String {
        w.iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn voted(live: &str, a: &str, b: &str) -> String {
        text(&vote(&words(live), &words(a), &words(b)))
    }

    #[test]
    fn both_listeners_must_hear_the_same() {
        let live = "Yeni köprünün temel yarın atılacak.";
        let right = "yeni köprünün temeli yarın atılacak";
        assert_eq!(
            voted(live, right, right),
            "Yeni köprünün temeli yarın atılacak."
        );
        assert_eq!(voted(live, right, live), live);
        // Yalnız silinen sözcük silinmez.
        assert_eq!(
            voted(
                live,
                "yeni köprünün yarın atılacak",
                "yeni köprünün yarın atılacak"
            ),
            live
        );
        assert_eq!(
            voted("masa kuruldu.", "kasa kuruldu", "Kasa kuruldu."),
            "kasa kuruldu."
        );
        assert_eq!(
            voted("Isık yandı.", "ışık yandı", "Işık yandı."),
            "Işık yandı."
        );
    }

    #[test]
    fn numbers_and_names_stay_but_a_separator_enters() {
        let both = |live: &str, heard: &str| voted(live, heard, heard);
        assert_eq!(
            both("Oran on beş oldu.", "oran on altı oldu"),
            "Oran on beş oldu."
        );
        assert_eq!(
            both("Oran üç dört oldu.", "oran üç nokta dört oldu"),
            "Oran üç nokta dört oldu."
        );
        assert_eq!(both("Oran arttı.", "oran nokta arttı"), "Oran arttı.");
        assert_eq!(
            both("Bugün Selda konuştu.", "bugün selma konuştu"),
            "Bugün Selda konuştu."
        );
    }

    #[test]
    fn a_line_without_capitals_takes_the_spelling_of_the_other_listener() {
        let speller = words("Bugün Ankara'da, yağmur bekleniyor. Yarın açık.");
        let mut line = words("bugün ankarada yağmur sürüyor yarın açık");
        respell(&mut line, &speller);
        assert_eq!(text(&line), "Bugün Ankara'da, yağmur sürüyor Yarın açık.");
        let mut sum = words("tutar iki bin üç yüz lira");
        respell(&mut sum, &words("Tutar iki bin, üç yüz lira."));
        assert_eq!(text(&sum), "Tutar iki bin üç yüz lira.");
        // Düzgün yazılmış cümlede yalnız oylamayla giren ad değişir.
        let mut own = words("Bugün ankarada, yağmur var.");
        for w in &mut own {
            w.confidence = Some(0.9);
        }
        respell(&mut own, &speller);
        assert_eq!(text(&own), "Bugün ankarada, yağmur var.");
        own[1].confidence = None;
        respell(&mut own, &speller);
        assert_eq!(text(&own), "Bugün Ankara'da, yağmur var.");
    }
}
