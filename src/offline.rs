//! Kayıttan (canlı olmayan) yazıya dökme ve çeviri. Uzun kayıt, sessiz
//! yerlerinden pencerelere bölünür; hiçbir uzunluk sınırı metni sessizce
//! kesmez.

use std::collections::BTreeMap;

use crate::audio::SAMPLE_RATE;
use crate::engine::{AsrContext, MtContext};
use crate::error::{Error, Result};
use crate::live::numex;
use crate::live::policy::HypothesisKind;
use crate::live::session::Engines;
use crate::live::text::{ends_sentence, join_words, Word};
use crate::live::vad::quietest_point;

/// Kayıttaki bir cümle.
#[derive(Debug, Clone, PartialEq)]
pub struct Line {
    pub start: f64,
    pub end: f64,
    pub text: String,
    /// hedef dil kodu → çeviri
    pub tr: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Default)]
pub struct Recording {
    pub lines: Vec<Line>,
    pub language: Option<String>,
    pub duration: f64,
    /// Bölünerek yeniden denendiği hâlde modelin bitiremediği yer kaldıysa.
    pub truncated: bool,
}

impl Recording {
    pub fn text(&self) -> String {
        join_words(self.lines.iter().map(|l| l.text.as_str()))
    }

    pub fn translation(&self, target: &str) -> String {
        join_words(
            self.lines
                .iter()
                .filter_map(|l| l.tr.get(target).map(String::as_str)),
        )
    }
}

const MIN_WINDOW: usize = SAMPLE_RATE as usize * 4;

/// Bütün kaydı yazıya döker.
pub fn transcribe(engines: &Engines, pcm: &[f32], language: Option<&str>) -> Result<Recording> {
    let language = language.map(crate::config::language_code).transpose()?;
    let lane = engines.asr.lane(language)?;
    let max = match lane.kind() {
        HypothesisKind::Append => 120.0,
        HypothesisKind::Window => lane.max_window(),
    };
    let max = (max * SAMPLE_RATE as f64) as usize;
    let terms = language
        .map(|l| engines.glossary.spellings(l))
        .unwrap_or_default();
    let mut rec = Recording {
        duration: pcm.len() as f64 / SAMPLE_RATE as f64,
        language: language.map(str::to_string),
        ..Recording::default()
    };
    let mut words: Vec<Word> = Vec::new();
    // Yapılacak pencereler, sondan başa (yığın).
    let mut todo: Vec<(usize, usize)> = windows(pcm, max);
    todo.reverse();
    while let Some((from, to)) = todo.pop() {
        if !has_sound(&pcm[from..to]) {
            continue;
        }
        let hyp = lane.window_blocking(
            pcm[from..to].to_vec(),
            language.map(str::to_string),
            AsrContext {
                previous: String::new(),
                terms: terms.clone(),
            },
        )?;
        if hyp.truncated && to - from >= 2 * MIN_WINDOW {
            // Model bitiremedi: pencereyi ortadaki sessiz yerden bölüp yeniden dene.
            let third = (to - from) / 3;
            let cut = from + quietest_point(&pcm[from..to - third], third);
            todo.push((cut, to));
            todo.push((from, cut));
            continue;
        }
        rec.truncated |= hyp.truncated;
        if rec.language.is_none() {
            rec.language.clone_from(&hyp.language);
        }
        let base = from as f64 / SAMPLE_RATE as f64;
        words.extend(
            hyp.words
                .into_iter()
                .map(|w| Word::new(w.text, w.start + base, w.end + base)),
        );
    }
    rec.lines = lines(&words);
    let lang = rec.language.clone().unwrap_or_default();
    for line in &mut rec.lines {
        line.text = crate::live::session::written(&line.text, &lang);
        line.text = engines.glossary.correct(&line.text, &lang);
    }
    Ok(rec)
}

/// Kayıttaki her cümleyi istenen dillere çevirir.
pub fn translate(engines: &Engines, rec: &mut Recording, targets: &[String]) -> Result<()> {
    if targets.is_empty() || rec.lines.is_empty() {
        return Ok(());
    }
    let source = rec
        .language
        .as_deref()
        .ok_or_else(|| Error::Config("konuşma dili algılanamadı; `language` verin".into()))?;
    let source = crate::config::language_code(source)?;
    for target in targets {
        let mut previous = Vec::new();
        for line in &mut rec.lines {
            let text = translate_text(engines, &line.text, source, target, &previous)?;
            previous.push((line.text.clone(), text.clone()));
            if previous.len() > 2 {
                previous.remove(0);
            }
            line.tr.insert(target.clone(), text);
        }
    }
    Ok(())
}

/// Tek metni çevirir. Aynı dile çeviri istenirse metin olduğu gibi döner.
pub fn translate_text(
    engines: &Engines,
    text: &str,
    source: &str,
    target: &str,
    previous: &[(String, String)],
) -> Result<String> {
    if source == target || text.trim().is_empty() {
        return Ok(text.trim().to_string());
    }
    let mt = engines
        .mt
        .as_ref()
        .ok_or_else(|| Error::Config("çeviri modeli yüklü değil".into()))?;
    if !mt.supports(source, target) {
        return Err(Error::Config(format!(
            "yüklü çeviri modeli {source} → {target} yönünü bilmiyor"
        )));
    }
    let context = MtContext {
        previous: previous.to_vec(),
        terms: crate::live::places::terms(&engines.glossary, text, source),
        draft: false,
    };
    mt.translate_blocking(text, source, target, context)
}

/// Yazılı metnin çevirisi.
#[derive(Debug, Clone, Default)]
pub struct Translated {
    /// Çevirmene giden, sayıları rakama çevrilmiş yazım.
    pub src: String,
    pub text: String,
    /// Canlı satırdaki uyarının karşılığı: sayılar kaynağı tutmuyor.
    pub check: bool,
    /// Çeviride kaynakta geçmeyen bir kişi adı var.
    pub check_names: bool,
}

/// Uzun metni cümle cümle çevirir; çıktı sınırına takılıp kesilmez. Her cümle
/// canlı satırla aynı yazımdan ve aynı sayı denetiminden geçer.
pub fn translate_long(
    engines: &Engines,
    text: &str,
    source: &str,
    target: &str,
) -> Result<Translated> {
    let mut out = Translated::default();
    for (i, paragraph) in text.lines().enumerate() {
        let mut previous: Vec<(String, String)> = Vec::new();
        let (mut srcs, mut texts) = (Vec::new(), Vec::new());
        for sentence in sentences(paragraph) {
            let sentence = crate::live::session::written(&sentence, source);
            let sentence = engines.glossary.correct(&sentence, source);
            let t = translate_text(engines, &sentence, source, target, &previous)?;
            out.check |= source != target && numex::suspicious(&sentence, source, &t, target);
            let terms = crate::live::places::terms(&engines.glossary, &sentence, source);
            out.check_names |=
                !crate::live::persons::invented(&sentence, source, &t, target, &terms).is_empty();
            srcs.push(sentence.clone());
            texts.push(t.clone());
            previous.push((sentence, t));
            if previous.len() > 2 {
                previous.remove(0);
            }
        }
        for (whole, parts) in [(&mut out.src, srcs), (&mut out.text, texts)] {
            if i > 0 {
                whole.push('\n');
            }
            whole.push_str(&join_words(parts.iter().map(String::as_str)));
        }
    }
    Ok(out)
}

/// Metni cümlelere böler.
pub fn sentences(text: &str) -> Vec<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut out = Vec::new();
    let mut start = 0;
    for i in 0..words.len() {
        if i + 1 == words.len() || ends_sentence(words[i], words.get(i + 1).copied()) {
            out.push(words[start..=i].join(" "));
            start = i + 1;
        }
    }
    out
}

/// Kaydı en çok `max` örneklik pencerelere, sessiz yerlerinden böler.
fn windows(pcm: &[f32], max: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut from = 0;
    while from < pcm.len() {
        let to = if pcm.len() - from <= max {
            pcm.len()
        } else {
            from + quietest_point(&pcm[from..from + max], max * 6 / 10)
        };
        out.push((from, to));
        from = to;
    }
    out
}

/// Tamamen sessiz pencereler modele verilmez.
fn has_sound(pcm: &[f32]) -> bool {
    pcm.iter().any(|s| s.abs() > 1e-3)
}

fn lines(words: &[Word]) -> Vec<Line> {
    const GAP: f64 = 2.0;
    let mut out = Vec::new();
    let mut start = 0;
    for i in 0..words.len() {
        let next = words.get(i + 1);
        let end = next.is_none_or(|n| {
            n.start - words[i].end > GAP || ends_sentence(&words[i].text, Some(&n.text))
        });
        if end {
            let w = &words[start..=i];
            out.push(Line {
                start: w[0].start,
                end: words[i].end,
                text: join_words(w.iter().map(|w| w.text.as_str())),
                tr: BTreeMap::new(),
            });
            start = i + 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_cover_everything_once() {
        let pcm: Vec<f32> = (0..16000 * 70)
            .map(|i| if i % 48000 < 4000 { 0.0 } else { 0.2 })
            .collect();
        let w = windows(&pcm, 16000 * 28);
        assert_eq!(w[0].0, 0);
        assert_eq!(w.last().unwrap().1, pcm.len());
        assert!(w.windows(2).all(|p| p[0].1 == p[1].0));
        assert!(w.iter().all(|(a, b)| b > a && b - a <= 16000 * 28));
    }

    /// 10 saniyeden uzun sesi bitiremeyen, saniyede bir sözcük duyan model.
    struct ShortWinded;

    impl crate::engine::Recognizer for ShortWinded {
        fn name(&self) -> String {
            "kısa soluklu".into()
        }

        fn transcribe(
            &mut self,
            samples: &[f32],
            _language: Option<&str>,
            _context: &AsrContext,
        ) -> Result<crate::engine::Hypothesis> {
            let secs = samples.len() as f64 / SAMPLE_RATE as f64;
            let heard = secs.min(10.0).round() as usize;
            Ok(crate::engine::Hypothesis {
                words: (0..heard)
                    .map(|i| Word::new("söz", i as f64, i as f64 + 0.9))
                    .collect(),
                covered: secs,
                truncated: secs > 10.0,
                ..Default::default()
            })
        }
    }

    #[test]
    fn truncated_decodes_are_retried_in_smaller_pieces() {
        use crate::live::lanes::{AsrLane, AsrRouter};
        let engines = Engines {
            asr: AsrRouter::single(AsrLane::spawn(Box::new(ShortWinded))),
            mt: None,
            draft_mt: None,
            second: None,
            vad: std::sync::Arc::new(|| Box::<crate::live::vad::EnergyVad>::default()),
            glossary: Default::default(),
        };
        let pcm = vec![0.1; SAMPLE_RATE as usize * 60];
        let rec = transcribe(&engines, &pcm, Some("tr")).unwrap();
        assert!(!rec.truncated);
        let n = rec.text().split(' ').count();
        assert!(
            (55..=65).contains(&n),
            "{n} sözcük: metnin bir bölümü düştü"
        );
    }

    #[test]
    fn lines_split_at_sentences_and_gaps() {
        let w = [
            Word::new("Geldi.", 0.0, 0.5),
            Word::new("Sonra", 0.6, 1.0),
            Word::new("gitti", 1.1, 1.5),
            Word::new("Bugün", 5.0, 5.5),
        ];
        let l = lines(&w);
        let texts: Vec<&str> = l.iter().map(|l| l.text.as_str()).collect();
        assert_eq!(texts, ["Geldi.", "Sonra gitti", "Bugün"]);
    }
}
