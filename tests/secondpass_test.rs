//! İkinci dinleyişin kuralları.

use qwen3_asr::live::secondpass::{correct, NameList, WordList};
use qwen3_asr::live::text::Word;

fn heard(words: &[(&str, f64)]) -> Vec<Word> {
    words
        .iter()
        .map(|(w, p)| Word::new(*w, 0.0, 0.0).with_confidence(Some(*p)))
        .collect()
}

fn known() -> WordList {
    WordList::parse("toplantıya\ngeldi\ngelen\nbaşkanı\nbugün\nyolda\nkişi\nve\nadım")
}

fn run(live: &[(&str, f64)], second: &[(&str, f64)], names: &[&str]) -> String {
    let names = NameList::new(names.iter().copied());
    correct(&heard(live), &heard(second), &names, &known())
}

#[test]
fn unknown_word_gives_way_to_a_surer_reading_that_sounds_alike() {
    let live = [("Bugün", 1.0), ("tormun", 0.5), ("geldi.", 1.0)];
    let second = [("Bugün", 1.0), ("Tormund", 0.9), ("geldi.", 1.0)];
    assert_eq!(run(&live, &second, &[]), "Bugün Tormund geldi.");
    // İkinci model daha emin değilse canlı metin kalır.
    let unsure = [("Bugün", 1.0), ("Tormund", 0.4), ("geldi.", 1.0)];
    assert_eq!(run(&live, &unsure, &[]), "Bugün tormun geldi.");
}

#[test]
fn known_words_and_numbers_stay() {
    let live = [("Bugün", 0.9), ("on", 0.4), ("kişi", 0.95), ("geldi.", 1.0)];
    let second = [("Bugün", 1.0), ("ön", 1.0), ("Kişi", 1.0), ("gelen", 1.0)];
    assert_eq!(run(&live, &second, &[]), "Bugün on kişi geldi.");
}

#[test]
fn words_heard_by_only_one_model_do_not_enter_or_vanish() {
    let live = [("Bugün", 0.9), ("toplantıya", 0.9), ("geldi.", 1.0)];
    let second = [("Bugün", 1.0), ("geldi", 1.0), ("ve", 1.0)];
    assert_eq!(run(&live, &second, &[]), "Bugün toplantıya geldi.");
}

#[test]
fn listed_names_are_found_by_sound_and_keep_their_ending() {
    let live = [("Zarnikin", 0.6), ("başkanı", 1.0), ("geldi.", 1.0)];
    assert_eq!(
        run(&live, &live, &["Zarnick Belkov"]),
        "Zarnick'in başkanı geldi."
    );
    // Bilinen sözcük, bir ada benzese de değişmez.
    let live = [("Bugün", 1.0), ("adım", 0.5), ("yolda", 1.0)];
    assert_eq!(run(&live, &live, &["Adım"]), "Bugün Adım yolda");
    assert_eq!(run(&live, &live, &["Adem"]), "Bugün adım yolda");
}

/// Ölçümlerde kullanılan Python örneğiyle birebir karşılaştırma. Örnekler ve
/// sözcük listesi (CC BY-SA) depoda değildir; klasörü `CIBS_IKINCI_ORNEK` verir.
#[test]
fn matches_the_reference_on_recorded_sentences() {
    let Ok(dir) = std::env::var("CIBS_IKINCI_ORNEK") else {
        return;
    };
    let read = |f: &str| std::fs::read_to_string(format!("{dir}/{f}")).unwrap();
    let words = WordList::parse(&read("words_tr.txt"));
    let list = |v: &serde_json::Value| -> Vec<Word> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|w| Word::new(w[0].as_str().unwrap(), 0.0, 0.0).with_confidence(w[1].as_f64()))
            .collect()
    };
    let mut wrong = Vec::new();
    let vectors = read("vectors.jsonl");
    for line in vectors.lines() {
        let r: serde_json::Value = serde_json::from_str(line).unwrap();
        let names = r["names"].as_array().cloned().unwrap_or_default();
        let names = NameList::new(names.iter().filter_map(|n| n.as_str()));
        let got = correct(&list(&r["live"]), &list(&r["ear2"]), &names, &words);
        let want = r["out_ear2"].as_str().unwrap();
        if got != want {
            wrong.push(format!("{}\n  {got}\n  {want}", r["id"]));
        }
    }
    println!("{} örnek, {} fark", vectors.lines().count(), wrong.len());
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
