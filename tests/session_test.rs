//! Canlı oturumun, modelsiz sahte motorlarla uçtan uca sınanması.

use std::sync::Arc;
use std::time::Duration;

use qwen3_asr::engine::scripted::{EchoTranslator, ScriptedRecognizer};
use qwen3_asr::live::clock::Clock;
use qwen3_asr::live::event::{EventKind, LiveEvent};
use qwen3_asr::live::lanes::{AsrLane, AsrRouter, MtLane};
use qwen3_asr::live::policy::HypothesisKind;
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
    let recognizer = ScriptedRecognizer {
        words: script(),
        kind,
        // Akış parçaları, konuşmadan 0,4 sn önce başlar (kare sınırına yuvarlı).
        stream_starts: vec![0.5, 8.5],
    };
    let engines = Engines {
        asr: AsrRouter::single(AsrLane::spawn(Box::new(recognizer))),
        mt: Some(
            MtLane::spawn(|| {
                Ok(Box::new(EchoTranslator {
                    delay: Duration::from_millis(5),
                }))
            })
            .unwrap(),
        ),
        draft_mt: None,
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
        ..SessionConfig::default()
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
