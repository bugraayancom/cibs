//! Kesinleştirme kuralının, art arda gelen çözümlerle sınanması. Diziler,
//! modellerin gerçekte yaptığı değişiklikleri (sözcük düzeltme, erken nokta,
//! birleşen sayılar) temsil eder.

use qwen3_asr::live::policy::{
    CloseReason, CommitPolicy, Decision, HypothesisKind, Observation, PolicyConfig,
};
use qwen3_asr::live::text::Word;

/// Her sözcüğü yarım saniye süren bir çözüm; `from` anında başlar.
fn words(text: &str, from: f64) -> Vec<Word> {
    text.split_whitespace()
        .enumerate()
        .map(|(i, w)| Word::new(w, from + i as f64 * 0.5, from + i as f64 * 0.5 + 0.45))
        .collect()
}

fn window(text: &str, from: f64, audio_end: f64, silence: f64) -> Observation {
    Observation {
        kind: HypothesisKind::Window,
        words: words(text, from),
        timed: true,
        audio_end,
        silence,
        flush: false,
    }
}

fn policy() -> CommitPolicy {
    CommitPolicy::new(PolicyConfig::default())
}

fn closed(d: &Decision) -> Vec<&str> {
    d.closed.iter().map(|s| s.text.as_str()).collect()
}

#[test]
fn words_become_stable_only_after_two_agreeing_decodes() {
    let mut p = policy();
    let d = p.observe(&window("Bugün hava çok", 0.0, 2.5, 0.0));
    assert_eq!((d.stable.as_str(), d.tail.as_str()), ("", "Bugün hava çok"));
    let d = p.observe(&window("Bugün hava çöl gibi", 0.0, 3.0, 0.0));
    assert_eq!(
        (d.stable.as_str(), d.tail.as_str()),
        ("Bugün hava", "çöl gibi")
    );
    assert!(d.closed.is_empty());
}

#[test]
fn turkish_sentence_is_not_closed_before_its_verb() {
    let mut p = policy();
    // Model kesik sesin sonuna sahte nokta koyuyor; yüklem henüz gelmedi.
    let a = "Bakan toplantıya katılmak üzere Ankara'ya.";
    let b = "Bakan toplantıya katılmak üzere Ankara'ya gitmedi. Yarın";
    assert!(p.observe(&window(a, 0.0, 2.6, 0.0)).closed.is_empty());
    assert!(p.observe(&window(a, 0.0, 2.8, 0.0)).closed.is_empty());
    assert!(p.observe(&window(b, 0.0, 3.6, 0.0)).closed.is_empty());
    let d = p.observe(&window(&format!("{b} dönecek"), 0.0, 4.4, 0.0));
    assert_eq!(
        closed(&d),
        ["Bakan toplantıya katılmak üzere Ankara'ya gitmedi."]
    );
    assert_eq!(d.closed[0].reason, CloseReason::Punctuation);
}

#[test]
fn audio_is_trimmed_only_at_the_closed_sentence_and_nothing_repeats() {
    let mut p = policy();
    let text = "Toplantı bitti. Sonra herkes dağıldı";
    p.observe(&window(text, 0.0, 3.4, 0.0));
    let d = p.observe(&window(text, 0.0, 3.4, 0.0));
    assert_eq!(closed(&d), ["Toplantı bitti."]);
    let trim = d.trim_to.expect("cümle kapanınca ses kırpılır");
    assert!((0.7..0.95).contains(&trim), "{trim}");
    // Kırpılan pencerede payın içinden önceki cümlenin son sözcüğü yine duyulur.
    let mut next = window("Sonra herkes dağıldı. Kapılar", 1.0, 3.9, 0.0);
    next.words.insert(0, Word::new("bitti.", 0.76, 0.94));
    // "dağıldı" önceki çözümde de vardı: bu çözümle kesinleşip cümleyi kapatır.
    let d = p.observe(&next);
    assert_eq!(closed(&d), ["Sonra herkes dağıldı."]);
    assert_eq!(d.open_text(), "Kapılar");
    let d = p.observe(&next);
    assert!(d.closed.is_empty(), "aynı cümle ikinci kez yazılmaz");
}

#[test]
fn pause_closes_a_sentence_without_punctuation() {
    let mut p = policy();
    let d = p.observe(&window("teşekkür ederim", 0.0, 1.5, 0.5));
    assert!(d.closed.is_empty(), "yarım saniye duraklama yetmez");
    assert_eq!(d.stable, "teşekkür ederim");
    let d = p.observe(&window("teşekkür ederim", 0.0, 2.7, 1.7));
    assert_eq!(closed(&d), ["teşekkür ederim"]);
    assert_eq!(d.closed[0].reason, CloseReason::Pause);
}

#[test]
fn punctuation_followed_by_short_pause_closes_without_waiting() {
    let mut p = policy();
    let d = p.observe(&window("Kabul edildi.", 0.0, 1.4, 0.45));
    assert_eq!(closed(&d), ["Kabul edildi."]);
}

#[test]
fn rewritten_number_does_not_shift_following_words() {
    let mut p = policy();
    let a = Observation {
        timed: false,
        ..window("üç yüz kişi geldi ve", 0.0, 3.0, 0.0)
    };
    p.observe(&a);
    let d = p.observe(&a);
    assert_eq!(d.stable, "üç yüz kişi geldi");
    let d = p.observe(&Observation {
        timed: false,
        ..window("300 kişi geldi ve oturdu", 0.0, 3.5, 0.0)
    });
    // Kesinleşen metin değişmez, yeni sözcük tekrar ya da kayıp olmadan eklenir.
    assert_eq!(d.open_text(), "üç yüz kişi geldi ve oturdu");
}

#[test]
fn late_punctuation_is_picked_up_from_the_newer_decode() {
    let mut p = policy();
    p.observe(&window("Geldi Sonra gitti", 0.0, 2.5, 0.0));
    let d = p.observe(&window("Geldi Sonra gitti", 0.0, 2.6, 0.0));
    assert!(d.closed.is_empty());
    let d = p.observe(&window("Geldi. Sonra gitti eve", 0.0, 3.0, 0.0));
    assert_eq!(closed(&d), ["Geldi."]);
}

#[test]
fn streaming_text_is_stable_except_the_growing_last_word() {
    let mut p = policy();
    let obs = |text: &str, end: f64| Observation {
        kind: HypothesisKind::Append,
        ..window(text, 0.0, end, 0.0)
    };
    let d = p.observe(&obs("Dün akşam gel", 1.6));
    assert_eq!((d.stable.as_str(), d.tail.as_str()), ("Dün akşam", "gel"));
    let d = p.observe(&obs("Dün akşam geldi. Bu", 2.2));
    assert_eq!(closed(&d), ["Dün akşam geldi."]);
    assert_eq!(d.open_text(), "Bu");
    assert_eq!(d.trim_to, None, "akışlı modelde ses kırpılmaz");
    let d = p.observe(&obs("Dün akşam geldi. Bu sabah döndü", 3.2));
    assert_eq!(d.open_text(), "Bu sabah döndü");
}

#[test]
fn flush_finalizes_everything() {
    let mut p = policy();
    let d = p.observe(&Observation {
        flush: true,
        ..window("yarın görüşmek üzere", 0.0, 1.6, 0.0)
    });
    assert_eq!(closed(&d), ["yarın görüşmek üzere"]);
    assert_eq!(d.trim_to, Some(1.6));
    assert_eq!(d.open_text(), "");
}

#[test]
fn endless_sentence_is_split_at_a_comma_and_marked() {
    let mut p = policy();
    let mut text: Vec<String> = (0..50).map(|i| format!("sözcük{i}")).collect();
    text[30].push(',');
    let text = text.join(" ");
    p.observe(&window(&text, 0.0, 26.0, 0.0));
    let d = p.observe(&window(&text, 0.0, 26.0, 0.0));
    assert_eq!(d.closed.len(), 1);
    assert_eq!(d.closed[0].reason, CloseReason::TooLong);
    assert!(d.closed[0].text.ends_with("sözcük30,"));
}

#[test]
fn nothing_is_written_for_empty_decodes() {
    let mut p = policy();
    let d = p.observe(&window("", 0.0, 3.0, 3.0));
    assert_eq!(d, Decision::default());
    let d = p.observe(&Observation {
        flush: true,
        ..window("", 0.0, 4.0, 4.0)
    });
    assert!(d.closed.is_empty() && d.open_text().is_empty());
}
