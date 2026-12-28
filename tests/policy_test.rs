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
        pauses: Vec::new(),
        predicate: |_, _| false,
        unmarked: false,
        looks_finished: true,
        verb_final: true,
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
    let d = p.observe(&window("Bugün hava çok", 0.0, 1.6, 0.0));
    assert_eq!((d.stable.as_str(), d.tail.as_str()), ("", "Bugün hava çok"));
    let d = p.observe(&window("Bugün hava çöl gibi", 0.0, 1.95, 0.0));
    assert_eq!(
        (d.stable.as_str(), d.tail.as_str()),
        ("Bugün hava", "çöl gibi")
    );
    assert!(d.closed.is_empty());
}

#[test]
fn one_decode_with_enough_context_is_trusted() {
    // Yavaş bilgisayarda çözümler seyrektir: cümle ikinci çözümü beklemez.
    let mut p = policy();
    let d = p.observe(&window(
        "Kapı açıldı. Sonra herkes içeri girdi",
        0.0,
        3.0,
        0.0,
    ));
    assert_eq!(closed(&d), ["Kapı açıldı."]);
    assert_eq!(
        (d.stable.as_str(), d.tail.as_str()),
        ("Sonra", "herkes içeri girdi")
    );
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
fn rewritten_number_neither_repeats_nor_drops_words() {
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
    assert_eq!(d.open_text(), "300 kişi geldi ve oturdu");
}

#[test]
fn word_joined_by_a_later_decode_is_not_cut_in_half() {
    // Gerçek kayıt: model bir çözümde "yurt dışına", ötekinde "yurtdışına"
    // yazıyor. Eski kural "yurt"u kesinleştirip "dışına"yı düşürüyordu.
    let mut p = policy();
    p.observe(&window("İlk başta yurt dışına", 0.0, 2.0, 0.0));
    let d = p.observe(&window("İlk başta yurt dışına gittiğinizde", 0.0, 1.9, 0.0));
    assert_eq!(d.stable, "İlk başta yurt");
    let d = p.observe(&window(
        "İlk başta yurtdışına gittiğinizde insanlar",
        0.0,
        3.0,
        0.0,
    ));
    assert_eq!(d.open_text(), "İlk başta yurtdışına gittiğinizde insanlar");
    let d = p.observe(&window(
        "İlk başta yurt dışına gittiğinizde insanlar sabırlı",
        0.0,
        3.5,
        0.0,
    ));
    assert_eq!(
        d.open_text(),
        "İlk başta yurt dışına gittiğinizde insanlar sabırlı"
    );
}

#[test]
fn final_text_uses_the_decode_with_the_most_context() {
    let mut p = policy();
    p.observe(&window("ülkenin tek bir hükümdarı değil", 0.0, 3.5, 0.0));
    let d = p.observe(&window("ülkenin tek bir hükümdarı değil", 0.0, 3.5, 0.0));
    assert_eq!(d.stable, "ülkenin tek bir hükümdarı değil");
    let d = p.observe(&window(
        "ülkenin tek bir hükümdara değil halka aittir.",
        0.0,
        5.0,
        0.5,
    ));
    assert_eq!(
        closed(&d),
        ["ülkenin tek bir hükümdara değil halka aittir."]
    );
    // Bozuk bir çözüm, yerleşmiş metni silemez.
    let mut p = policy();
    p.observe(&window(
        "bugün burada toplandık çünkü karar vereceğiz",
        0.0,
        3.5,
        0.0,
    ));
    p.observe(&window(
        "bugün burada toplandık çünkü karar vereceğiz",
        0.0,
        3.5,
        0.0,
    ));
    let d = p.observe(&window("hı hı", 0.0, 4.0, 0.0));
    assert!(
        d.stable.starts_with("bugün burada toplandık"),
        "{}",
        d.stable
    );
}

#[test]
fn breath_after_a_false_full_stop_does_not_split_the_sentence() {
    // Bazı modeller her çözümün sonuna nokta koyar.
    let mut p = policy();
    let doubtful = |text: &str, end: f64, silence: f64| Observation {
        predicate: |_, _| false,
        unmarked: false,
        looks_finished: false,
        ..window(text, 0.0, end, silence)
    };
    let d = p.observe(&doubtful("My fellow Americans, ask not.", 2.9, 0.45));
    assert!(d.closed.is_empty());
    let d = p.observe(&doubtful(
        "My fellow Americans, ask not what your country",
        4.0,
        0.0,
    ));
    assert!(d.closed.is_empty());
    assert!(d
        .open_text()
        .starts_with("My fellow Americans, ask not what"));
    // Sessizlik uzarsa kapanır; araya yeni çözüm girmesi gerekmez.
    let mut p = policy();
    p.observe(&doubtful("That is all.", 1.9, 0.45));
    let d = p.observe(&doubtful("", 2.1, 0.65));
    assert_eq!(closed(&d), ["That is all."]);
}

#[test]
fn sentences_inside_running_speech_close_one_by_one() {
    // Gerçek kayıt (en_talk00): "Super G." baş harf sanılınca üç cümle tek
    // satırda birleşmiş, ilkinin çevirisi 13,7 sn gecikmişti.
    let sentence = |text: &str, from: f64| words(text, from);
    let mut all = sentence("Arly finished 15th in the men's sitting Super G.", 0.0);
    all.extend(sentence(
        "New Zealand's Adam Hall finished ninth in the standing Super G.",
        5.0,
    ));
    all.extend(sentence("Handicraft products might be antiques", 11.0));
    let mut p = policy();
    let mut got = Vec::new();
    let mut at = 1.0;
    while at < 14.0 {
        let heard = all.iter().filter(|w| w.end <= at).cloned().collect();
        let d = p.observe(&Observation {
            words: heard,
            ..window("", 0.0, at, 0.0)
        });
        got.extend(d.closed.iter().map(|s| (s.text.clone(), at - s.end)));
        at += 1.0;
    }
    let texts: Vec<&str> = got.iter().map(|g| g.0.as_str()).collect();
    assert_eq!(
        texts,
        [
            "Arly finished 15th in the men's sitting Super G.",
            "New Zealand's Adam Hall finished ninth in the standing Super G.",
        ]
    );
    assert!(got.iter().all(|g| g.1 < 3.0), "geç kapandı: {got:?}");
}

#[test]
fn first_word_of_the_next_sentence_is_kept_when_times_shift() {
    // Gerçek kayıt: "It consists of" cümlesinin ilk sözcüğü düşüyordu.
    let mut p = policy();
    let d = p.observe(&window(
        "It is very simple. It consists of yoga",
        0.0,
        4.0,
        0.0,
    ));
    assert_eq!(closed(&d), ["It is very simple."]);
    let mut next = words("consists of yoga", 2.45);
    next.insert(0, Word::new("It", 1.8, 1.9));
    next.insert(0, Word::new("ple.", 1.76, 1.8));
    let d = p.observe(&Observation {
        words: next,
        ..window("", 0.0, 4.2, 0.0)
    });
    assert_eq!(d.open_text(), "It consists of yoga");
}

#[test]
fn untimed_decodes_are_trimmed_at_a_pause_next_to_the_sentence_end() {
    // Cohere sözcük zamanı vermez; ses kırpılmazsa pencere durmadan uzar.
    let text = "The door is open. We went inside and sat down";
    let obs = |pauses: Vec<(f64, f64)>| Observation {
        timed: false,
        pauses,
        ..window(text, 0.0, 5.2, 0.0)
    };
    let d = policy().observe(&obs(vec![(2.1, 2.5)]));
    assert_eq!(closed(&d), ["The door is open."]);
    assert_eq!(d.trim_to, Some(2.3));
    // Yakında iki duraklama varsa hangisi olduğu bilinmez: kırpma.
    let d = policy().observe(&obs(vec![(1.2, 1.6), (2.1, 2.5)]));
    assert_eq!(closed(&d), ["The door is open."]);
    assert_eq!(d.trim_to, None);
}

#[test]
fn full_stop_taken_back_after_a_pause_still_ends_the_sentence() {
    // Gerçek kayıt: Arapçada büyük harf yok, model devamı gelince noktayı
    // geri alıyor; cümle 13,7 sn açık kalmıştı.
    let mut p = policy();
    let obs = |text: &str, end: f64, silence: f64| Observation {
        timed: false,
        predicate: |_, _| false,
        unmarked: false,
        looks_finished: false,
        verb_final: false,
        ..window(text, 0.0, end, silence)
    };
    let d = p.observe(&obs("تتيح التقنية الحل الافتراضية.", 2.4, 0.45));
    assert!(d.closed.is_empty());
    let d = p.observe(&obs(
        "تتيح التقنية الحل الافتراضية يمكن للطلاب مشاهدة",
        4.0,
        0.0,
    ));
    assert_eq!(closed(&d), ["تتيح التقنية الحل الافتراضية"]);
    // Küçük harfle süren cümle bölünmez.
    let mut p = policy();
    p.observe(&obs("They live in the ocean.", 2.9, 0.45));
    let d = p.observe(&obs(
        "They live in the ocean, their primary habitat",
        4.5,
        0.0,
    ));
    assert!(d.closed.is_empty());
}

#[test]
fn unpunctuated_speech_closes_at_a_clear_pause_unless_the_verb_comes_last() {
    let obs = |verb_final: bool| Observation {
        predicate: |_, _| false,
        unmarked: false,
        looks_finished: false,
        verb_final,
        ..window("we met the minister and then left", 0.0, 4.3, 0.85)
    };
    assert_eq!(policy().observe(&obs(false)).closed.len(), 1);
    assert!(policy().observe(&obs(true)).closed.is_empty());
}

#[test]
fn a_pause_in_the_audio_separates_sentences_when_word_times_do_not() {
    let mut p = policy();
    let obs = |pauses: Vec<(f64, f64)>| Observation {
        pauses,
        ..window(
            "He won the Super G. New Zealand's Adam Hall came",
            0.0,
            5.0,
            0.0,
        )
    };
    assert!(p.observe(&obs(vec![])).closed.is_empty());
    let d = p.observe(&obs(vec![(2.3, 2.7)]));
    assert_eq!(closed(&d), ["He won the Super G."]);
}

#[test]
fn overlap_does_not_repeat_the_last_word() {
    let mut p = policy();
    let d = p.observe(&window("Kapı açıldı. Sonra girdik içeri", 0.0, 2.9, 0.0));
    assert_eq!(closed(&d), ["Kapı açıldı."]);
    // Aynı sözcük, kaymış bir zamanla yeni pencerenin başında yine duyuluyor.
    let mut next = window("Sonra girdik içeri ve", 1.2, 3.4, 0.0);
    next.words.insert(0, Word::new("açıldı.", 0.9, 1.15));
    assert_eq!(p.observe(&next).open_text(), "Sonra girdik içeri ve");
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

#[test]
fn a_finished_verb_before_a_pause_does_not_wait_for_punctuation() {
    // Hiç nokta koymayan akan model: cümle yüklemde bitti, konuşma sürdü.
    let obs = |text: &str, audio_end: f64| Observation {
        kind: HypothesisKind::Append,
        predicate: |w, next| w == "bitti" && next != "ve",
        looks_finished: false,
        pauses: vec![(2.95, 3.2)],
        ..window(text, 0.0, audio_end, 0.0)
    };
    let mut p = policy();
    let d = p.observe(&obs("uzun süren çalışma nihayet bugün bitti yarın", 3.9));
    assert!(d.closed.is_empty(), "devamı duyulmadan kapanmaz");
    let d = p.observe(&obs(
        "uzun süren çalışma nihayet bugün bitti yarın yeni bir işe başlıyoruz",
        5.8,
    ));
    assert_eq!(closed(&d), ["uzun süren çalışma nihayet bugün bitti"]);
}

#[test]
fn a_conjunction_after_the_verb_keeps_the_line_open() {
    let mut p = policy();
    let d = p.observe(&Observation {
        kind: HypothesisKind::Append,
        predicate: |w, next| w == "bitti" && next != "ve",
        looks_finished: false,
        verb_final: true,
        pauses: vec![(2.95, 3.2)],
        ..window(
            "uzun süren çalışma nihayet bugün bitti ve yeni bir işe başlıyoruz",
            0.0,
            5.8,
            0.0,
        )
    });
    assert!(d.closed.is_empty());
}

#[test]
fn no_line_waits_longer_than_the_limit_after_a_pause() {
    let cfg = PolicyConfig::default();
    for (verb_final, unmarked, wait) in [
        (false, false, cfg.pause_wait),
        (false, true, cfg.unmarked_wait),
        (true, false, cfg.verb_final_wait),
    ] {
        let mut p = policy();
        let mut closed_at = None;
        for step in 8..60 {
            let end = f64::from(step) * 0.5;
            let text: Vec<String> = (0..step - 1).map(|i| format!("s{i}")).collect();
            let d = p.observe(&Observation {
                kind: HypothesisKind::Append,
                looks_finished: false,
                verb_final,
                unmarked,
                pauses: vec![(3.95, 4.35)],
                ..window(&text.join(" "), 0.0, end, 0.0)
            });
            if !d.closed.is_empty() {
                closed_at = Some(end);
                break;
            }
        }
        let waited = closed_at.expect("kapanmalı") - 4.35;
        assert!(waited <= wait + 0.5, "{verb_final}: {waited}");
    }
}

#[test]
fn a_new_decode_up_to_the_pause_replaces_the_open_words() {
    let mut p = policy();
    let long = "a b c d e f g h i j k l m n o p r s t u";
    p.observe(&window(long, 0.0, 10.4, 0.0));
    p.forget_open();
    let d = p.observe(&Observation {
        flush: true,
        ..window("a b c d e f", 0.0, 3.1, 0.2)
    });
    assert_eq!(closed(&d), ["a b c d e f"]);
    assert_eq!(d.trim_to, Some(3.1));
}
