//! Toplantının ad listesiyle düzeltme.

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
    correct(&heard(live), &[&heard(second)], &names, &known())
}

#[test]
fn only_listed_names_change() {
    let live = [("Bugün", 1.0), ("tormun", 0.5), ("geldi.", 1.0)];
    let second = [("Bugün", 1.0), ("Tormund", 0.9), ("gelen", 1.0)];
    assert_eq!(run(&live, &second, &[]), "Bugün tormun geldi.");
    assert_eq!(run(&live, &second, &["Tormund"]), "Bugün Tormund geldi.");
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
