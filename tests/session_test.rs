//! Canlı oturumun, modelsiz sahte motorlarla uçtan uca sınanması.

use std::sync::Arc;
use std::time::Duration;

use qwen3_asr::engine::scripted::{EchoTranslator, ScriptedRecognizer};
use qwen3_asr::engine::{AsrContext, Hypothesis, Recognizer};
use qwen3_asr::live::clock::Clock;
use qwen3_asr::live::ear::{Heard, Listeners, SecondEar};
use qwen3_asr::live::event::{EventKind, LiveEvent, SecondPass};
use qwen3_asr::live::lanes::{AsrLane, AsrRouter, MtLane};
use qwen3_asr::live::policy::HypothesisKind;
use qwen3_asr::live::secondpass::WordList;
use qwen3_asr::live::session::{run_file, Engines, SessionConfig};
use qwen3_asr::live::text::Word;
use qwen3_asr::live::vad::Vad;

/// Verilen aralıklarda konuşma "duyan" algılayıcı.
struct FixedVad {
    speech: Vec<(f64, f64)>,
    samples: usize,
    pending: usize,
}

impl Vad for FixedVad {
    fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        self.pending += samples.len();
        let mut out = Vec::new();
        while self.pending >= 512 {
            self.pending -= 512;
            self.samples += 512;
            let t = (self.samples - 256) as f64 / 16000.0;
            let hit = self.speech.iter().any(|(a, b)| (*a..*b).contains(&t));
            out.push(if hit { 1.0 } else { 0.0 });
        }
        out
    }
    fn frame_samples(&self) -> usize {
        512
    }
}

const SPEECH: [(f64, f64); 2] = [(1.0, 5.0), (9.0, 11.0)];

fn script() -> Vec<Word> {
    let first = "Sayın Bakan bugün Ankara'ya gitmedi. Yarın gidecek.";
    let second = "Teşekkür ederim.";
    let place = |text: &str, from: f64, to: f64| -> Vec<Word> {
        let w: Vec<&str> = text.split(' ').collect();
        let d = (to - from) / w.len() as f64;
        w.iter()
            .enumerate()
            .map(|(i, w)| Word::new(*w, from + d * i as f64, from + d * (i as f64 + 0.95)))
            .collect()
    };
    let mut all = place(first, 1.0, 5.0);
    all.extend(place(second, 9.0, 11.0));
    all
}

fn run(kind: HypothesisKind, speech: Vec<(f64, f64)>, targets: &[&str]) -> Vec<LiveEvent> {
    run_with(
        kind,
        speech,
        targets,
        script(),
        None,
        SessionConfig::default(),
    )
}

fn run_with(
    kind: HypothesisKind,
    speech: Vec<(f64, f64)>,
    targets: &[&str],
    words: Vec<Word>,
    second: Option<SecondEar>,
    cfg: SessionConfig,
) -> Vec<LiveEvent> {
    let recognizer = ScriptedRecognizer {
        words,
        kind,
        // Akış parçaları, konuşmadan 0,4 sn önce başlar (kare sınırına yuvarlı).
        stream_starts: vec![0.5, 8.5],
    };
    run_on(Box::new(recognizer), speech, targets, second, cfg)
}

fn run_on(
    recognizer: Box<dyn Recognizer>,
    speech: Vec<(f64, f64)>,
    targets: &[&str],
    second: Option<SecondEar>,
    cfg: SessionConfig,
) -> Vec<LiveEvent> {
    let engines = Engines {
        asr: AsrRouter::single(AsrLane::spawn(recognizer)),
        mt: Some(
            MtLane::spawn(|| {
                Ok(Box::new(EchoTranslator {
                    delay: Duration::from_millis(5),
                }))
            })
            .unwrap(),
        ),
        draft_mt: None,
        second,
        vad: Arc::new(move || {
            Box::new(FixedVad {
                speech: speech.clone(),
                samples: 0,
                pending: 0,
            })
        }),
        glossary: Arc::default(),
    };
    // Sahte tanıyıcı, pencerenin yerini örnek değerinden (zaman) anlar.
    let pcm: Vec<f32> = (0..16000 * 14).map(|i| i as f32 / 16000.0).collect();
    let cfg = SessionConfig {
        language: Some("tr".into()),
        targets: targets.iter().map(|s| s.to_string()).collect(),
        ..cfg
    };
    let mut events = Vec::new();
    run_file(&engines, cfg, Clock::simulated(), &pcm, |e| {
        events.push(e);
        Ok(())
    })
    .expect("oturum");
    events
}

fn finals(events: &[LiveEvent]) -> Vec<&LiveEvent> {
    events
        .iter()
        .enumerate()
        // Her dil hazır oldukça ayrı olay gelir; sonuncusu hepsini taşır.
        .filter(|(i, e)| {
            let later = |l: &LiveEvent| l.seg == e.seg && l.kind == EventKind::Final;
            e.kind == EventKind::Final && !e.tr.is_empty() && !events[i + 1..].iter().any(later)
        })
        .map(|(_, e)| e)
        .collect()
}

fn check_common(events: &[LiveEvent]) {
    let f = finals(events);
    let src: Vec<&str> = f.iter().map(|e| e.src.as_str()).collect();
    assert_eq!(
        src,
        [
            "Sayın Bakan bugün Ankara'ya gitmedi.",
            "Yarın gidecek.",
            "Teşekkür ederim."
        ]
    );
    for (i, e) in f.iter().enumerate() {
        assert_eq!(e.seg, i);
        assert_eq!(e.tr["en"], format!("[en] {}", e.src));
        assert_eq!(e.tr["ar"], format!("[ar] {}", e.src));
    }
    for e in events {
        assert!(e.t_wall >= e.t_audio, "{e:?}");
        assert!(e.stable <= e.src.chars().count());
    }
    // Kesinleşen cümle bir daha taslak olarak görünmez.
    for (i, e) in events.iter().enumerate() {
        if e.kind == EventKind::Final {
            assert!(events[i..]
                .iter()
                .all(|l| l.seg != e.seg || l.kind == EventKind::Final));
        }
    }
    // Taslak çeviri, cümle bitmeden görünür.
    assert!(events
        .iter()
        .any(|e| e.kind == EventKind::Partial && e.tr.contains_key("en")));
}

#[test]
fn window_model_end_to_end() {
    let events = run(HypothesisKind::Window, SPEECH.to_vec(), &["en", "ar"]);
    check_common(&events);
    // İlk cümle, konuşma sürerken (15 saniyelik süre dolmadan) kesinleşir.
    assert!(finals(&events)[0].t_wall < 6.0);
}

#[test]
fn streaming_model_end_to_end() {
    let events = run(HypothesisKind::Append, SPEECH.to_vec(), &["en", "ar"]);
    check_common(&events);
}

#[test]
fn silence_produces_no_events() {
    for kind in [HypothesisKind::Window, HypothesisKind::Append] {
        assert_eq!(run(kind, vec![], &["en"]), vec![]);
    }
}

#[test]
fn transcription_only_without_targets() {
    let events = run(HypothesisKind::Window, SPEECH.to_vec(), &[]);
    assert!(events.iter().all(|e| e.tr.is_empty()));
    assert_eq!(
        events.iter().filter(|e| e.kind == EventKind::Final).count(),
        3
    );
}

/// Her cümlede aynı sözcükleri duyan iki dinleyen.
struct Hears(&'static str, &'static str);

impl Listeners for Hears {
    fn hear(&mut self, _: &[f32]) -> qwen3_asr::Result<Heard> {
        let words = |t: &str| t.split(' ').map(|w| Word::new(w, 0.0, 0.0)).collect();
        Ok(Heard {
            first: words(self.0),
            second: words(self.1),
        })
    }
}

fn unsure_script(p: f64) -> Vec<Word> {
    let set = |w: Word| {
        let p = if w.text.starts_with("gitmedi") {
            p
        } else {
            0.95
        };
        w.with_confidence(Some(p))
    };
    script().into_iter().map(set).collect()
}

fn ear(hears: &'static str, free: u64) -> Option<SecondEar> {
    ears(hears, hears, free)
}

fn ears(first: &'static str, second: &'static str, free: u64) -> Option<SecondEar> {
    let known = "sayın\nbakan\nbugün\ngitmedi\nyarın\ngidecek\nteşekkür\nederim";
    Some(SecondEar::spawn(
        WordList::parse(known),
        move || Ok(Box::new(Hears(first, second))),
        move || Some(free << 30),
    ))
}

fn of_first(events: &[LiveEvent]) -> Vec<&LiveEvent> {
    let first = |e: &&LiveEvent| e.kind == EventKind::Final && e.seg == 0;
    events.iter().filter(first).collect()
}

#[test]
fn second_pass_replaces_a_shown_line_once() {
    let second = ear("Sayın Bakan bugün Ankara'ya gelmedi.", 8);
    let go = |second, targets: &[&str]| {
        run_with(
            HypothesisKind::Window,
            SPEECH.to_vec(),
            targets,
            unsure_script(0.6),
            second,
            SessionConfig::default(),
        )
    };
    let events = go(second, &["en", "ar"]);
    let first = of_first(&events);
    let (last, shown) = first.split_last().unwrap();
    assert!(shown
        .iter()
        .all(|e| !e.corrected && e.src.contains("gitmedi")));
    assert!(shown.iter().any(|e| e.tr.len() == 2));
    assert!(last.corrected);
    assert_eq!(last.src, "Sayın Bakan bugün Ankara'ya gelmedi.");
    assert_eq!(last.tr["en"], "[en] Sayın Bakan bugün Ankara'ya gelmedi.");
    assert_eq!(last.tr.len(), 2);
    assert_eq!(first.iter().filter(|e| e.corrected).count(), 1);
    // Aynı şeyi duyarsa satır değişmez.
    let events = go(ear("Sayın Bakan bugün Ankara'ya gitmedi.", 8), &["en"]);
    assert!(events.iter().all(|e| !e.corrected || e.seg > 0));
    // Yalnız biri başka duyduysa da değişmez.
    let one = ears(
        "Sayın Bakan bugün Ankara'ya gelmedi.",
        "Sayın Bakan bugün Ankara'ya gitmedi.",
        8,
    );
    assert!(go(one, &["en"]).iter().all(|e| !e.corrected || e.seg > 0));
}

/// Güveni düşük ama gerçek bir sözcük: çeviri gösterilir, satır işaretlenir.
#[test]
fn a_possibly_misheard_line_is_marked_until_it_is_confirmed() {
    let go = |p, second| {
        let events = run_with(
            HypothesisKind::Window,
            SPEECH.to_vec(),
            &["en"],
            unsure_script(p),
            second,
            SessionConfig::default(),
        );
        (*of_first(&events).last().unwrap()).clone()
    };
    let alone = go(0.5, None);
    assert_eq!(alone.doubtful, ["gitmedi"]);
    assert!(!alone.unsure && alone.tr.contains_key("en"));
    assert!(go(0.9, None).doubtful.is_empty());
    let same = go(0.5, ear("Sayın Bakan bugün Ankara'ya gitmedi.", 8));
    assert!(!same.corrected && same.doubtful.is_empty(), "{same:?}");
    let fixed = go(0.5, ear("Sayın Bakan bugün Ankara'ya gelmedi.", 8));
    assert!(fixed.corrected && fixed.doubtful.is_empty(), "{fixed:?}");
    let other = go(0.5, ear("Sayın Bakan bugün Ankara'ya.", 8));
    assert_eq!(other.doubtful, ["gitmedi"], "{other:?}");
}

#[test]
fn a_dropped_decimal_separator_is_reheard_or_marked() {
    // Sözcükler arası 0,65 sn: "iki [nokta] dokuz" gibi.
    let decimal = |said: &str| -> Vec<Word> {
        let words = said.split(' ').enumerate();
        words
            .map(|(i, w)| {
                let at = 1.0 + 0.65 * i as f64;
                Word::new(w, at, at + 0.5).with_confidence(Some(0.95))
            })
            .collect()
    };
    let go = |said: &str, second| {
        let speech = vec![(1.0, 4.9)];
        let cfg = SessionConfig::default();
        run_with(
            HypothesisKind::Window,
            speech,
            &["en"],
            decimal(said),
            second,
            cfg,
        )
    };
    let last = |events: &[LiveEvent]| (*of_first(events).last().unwrap()).clone();
    let heard = "Oran bugün artık iki nokta dokuz oldu.";
    // İkinci kulak yok: satır kalır, sayısı işaretlenir.
    let said = "oran bugün artık iki dokuz oldu.";
    let alone = last(&go(said, None));
    assert!(!alone.corrected && alone.check == ["en"], "{alone:?}");
    // Ayracı duyan ikinci kulak düzeltir, işaret kalkar.
    let fixed = last(&go(said, ear(heard, 8)));
    assert!(fixed.corrected && fixed.check.is_empty(), "{fixed:?}");
    // Canlı model büyük harf yazmadıysa yazım da dinleyenden gelir.
    assert_eq!(fixed.src, "Oran bugün artık 2,9 oldu.");
    // O da duymadıysa işaret kalır.
    let same = last(&go(said, ear("oran bugün artık iki dokuz oldu.", 8)));
    assert!(!same.corrected && same.check == ["en"], "{same:?}");
    // Dinleyenlerin ikisi de başka bir sayı duyduysa satır işaretlenir, sayı
    // değişmez.
    let other = last(&go(
        "oran bugün artık yüzde kırk oldu.",
        ear("oran bugün artık yüzde otuz oldu", 8),
    ));
    assert!(
        other.src.contains("yüzde 40") && other.check == ["en"],
        "{other:?}"
    );
    // "yüzde iki dokuz" iki sayı olamaz: ondalık yazılır, duyulana dek işaretli.
    let said = "oran bugün yüzde iki dokuz oldu.";
    let alone = last(&go(said, None));
    assert_eq!(alone.src, "oran bugün yüzde 2,9 oldu.");
    assert_eq!(alone.check, ["en"]);
    let settled = last(&go(said, ear("Oran bugün yüzde iki nokta dokuz oldu.", 8)));
    assert_eq!(settled.src, "Oran bugün yüzde 2,9 oldu.");
    assert!(settled.check.is_empty(), "{settled:?}");
}

#[test]
fn second_pass_gives_way_on_a_weak_computer_and_says_so() {
    let go = |free, cfg| {
        run_with(
            HypothesisKind::Window,
            SPEECH.to_vec(),
            &["en"],
            unsure_script(0.6),
            ear("Sayın Bakan bugün Ankara'ya gelmedi.", free),
            cfg,
        )
    };
    for (free, share, why) in [
        (1, 0.5, SecondPass::NoMemory),
        // Hiçbir yük "az" sayılmazsa canlı iş hep geride demektir.
        (8, -1.0, SecondPass::Busy),
    ] {
        let events = go(
            free,
            SessionConfig {
                busy_share: share,
                ..SessionConfig::default()
            },
        );
        assert!(events.iter().all(|e| !e.corrected));
        let last = *of_first(&events).last().unwrap();
        assert_eq!(last.second_pass, Some(why));
        assert_eq!(last.src, "Sayın Bakan bugün Ankara'ya gitmedi.");
        assert!(last.tr.contains_key("en"));
    }
}

#[test]
fn speech_that_was_not_understood_is_marked_and_not_translated() {
    let words = script()
        .into_iter()
        .map(|w| w.with_confidence(Some(0.6)))
        .collect();
    let events = run_with(
        HypothesisKind::Window,
        SPEECH.to_vec(),
        &["en"],
        words,
        None,
        SessionConfig::default(),
    );
    let first = of_first(&events);
    assert!(!first.is_empty());
    assert!(first.iter().all(|e| e.unsure && e.tr.is_empty()));
}

/// Model cümle sonuna nokta koymuyor ve konuşma sürüyor: satır, yüklemden
/// sonraki kısa duraklamada kapanır, uzunluk sınırını beklemez.
#[test]
fn an_unmarked_sentence_end_does_not_hold_the_line_back() {
    for kind in [HypothesisKind::Window, HypothesisKind::Append] {
        let place = |text: &str, from: f64, to: f64| -> Vec<Word> {
            let w: Vec<&str> = text.split(' ').collect();
            let d = (to - from) / w.len() as f64;
            w.iter()
                .enumerate()
                .map(|(i, w)| Word::new(*w, from + d * i as f64, from + d * (i as f64 + 0.95)))
                .collect()
        };
        let mut words = place(
            "karşı çıkanların sayısı geçen yıldan bu yana arttı",
            1.0,
            5.0,
        );
        words.extend(place(
            "bilim insanları bu hayvanların yerini koklayarak bulduğunu ve geceleri avlandığını düşünüyor",
            5.4,
            12.5,
        ));
        let speech = vec![(1.0, 5.0), (5.4, 12.5)];
        let events = run_with(kind, speech, &["en"], words, None, SessionConfig::default());
        let lines = finals(&events);
        let texts: Vec<&str> = lines.iter().map(|e| e.src.as_str()).collect();
        assert_eq!(texts.len(), 2, "{kind:?}: {texts:?}");
        assert!(texts[0].ends_with("arttı"), "{kind:?}: {texts:?}");
        assert!(texts[1].starts_with("bilim"), "{kind:?}: {texts:?}");
        let shown = events
            .iter()
            .find(|e| e.kind == EventKind::Final && e.seg == lines[0].seg)
            .unwrap();
        assert!(shown.t_audio < 9.0, "{kind:?}: {}", shown.t_audio);
    }
}

/// Gerçek modeller gibi, söz olmayan seste de bir şey "duyan" tanıyıcı.
struct Inventive(ScriptedRecognizer);

impl Recognizer for Inventive {
    fn name(&self) -> String {
        self.0.name()
    }

    fn transcribe(
        &mut self,
        samples: &[f32],
        language: Option<&str>,
        context: &AsrContext,
    ) -> qwen3_asr::error::Result<Hypothesis> {
        // Çözüm sürerken duraklama uzar; cümle o sırada kapanır.
        std::thread::sleep(Duration::from_millis(300));
        let mut h = self.0.transcribe(samples, language, context)?;
        if h.words.is_empty() {
            h.words = ["Thank", "you."]
                .iter()
                .enumerate()
                .map(|(i, w)| Word::new(*w, 0.1 + 0.2 * i as f64, 0.25 + 0.2 * i as f64))
                .collect();
        }
        Ok(h)
    }
}

/// Cümle kapandıktan sonraki sessizlik yeniden çözülüp satır uydurulmaz.
#[test]
fn noise_after_a_closed_sentence_is_not_decoded() {
    for step in 1..5 {
        let end = 5.0 + 0.1 * f64::from(step);
        let recognizer = Inventive(ScriptedRecognizer {
            words: script(),
            kind: HypothesisKind::Window,
            stream_starts: Vec::new(),
        });
        let events = run_on(
            Box::new(recognizer),
            vec![(1.0, end), (9.0, 11.0)],
            &["en"],
            None,
            SessionConfig::default(),
        );
        let lines: Vec<&str> = finals(&events).iter().map(|e| e.src.as_str()).collect();
        assert_eq!(
            lines,
            [
                "Sayın Bakan bugün Ankara'ya gitmedi.",
                "Yarın gidecek.",
                "Teşekkür ederim."
            ],
            "{end}"
        );
    }
}

/// Duraklama yüklemden iki sözcük önceyse cümle orada bölünmez: ses oraya
/// kadar yeniden çözülünce sonda yüklem görülmez.
#[test]
fn a_pause_inside_the_sentence_does_not_split_it() {
    let at = |text: &str, from: f64, step: f64| -> Vec<Word> {
        text.split(' ')
            .enumerate()
            .map(|(i, w)| {
                let start = from + step * i as f64;
                Word::new(w, start, start + step * 0.9)
            })
            .collect()
    };
    let mut words = at("bu dil öteki dillere nazaran", 1.0, 0.4);
    words.extend(at("daha kolaydır fakat herkes onu", 3.3, 0.15));
    words.extend(at(
        "böyle hızlı öğrenemez çünkü sözcükleri çok uzun olur",
        4.05,
        0.5,
    ));
    let speech = vec![(1.0, 3.0), (3.3, 8.0)];
    let events = run_with(
        HypothesisKind::Window,
        speech,
        &["en"],
        words,
        None,
        SessionConfig::default(),
    );
    let lines = finals(&events);
    assert!(!lines.is_empty());
    assert!(
        lines.iter().all(|e| !e.src.ends_with("nazaran")),
        "{:?}",
        lines.iter().map(|e| &e.src).collect::<Vec<_>>()
    );
}
