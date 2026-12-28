//! Modelsiz sahte motorlar: canlı oturumun sınamaları ve arayüz denemesi için.
//! Gerçek ses işlemez; önceden yazılmış sözcükleri zamanı gelince "duyar".

use super::{AsrContext, Cancel, Hypothesis, MtContext, Recognizer, StreamIo, TextTranslator};
use crate::audio::SAMPLE_RATE;
use crate::error::{Error, Result};
use crate::live::policy::HypothesisKind;
use crate::live::text::Word;

/// `(sözcük, başlangıç, bitiş)` listesini, ses o ana ulaştıkça veren tanıyıcı.
pub struct ScriptedRecognizer {
    pub words: Vec<Word>,
    pub kind: HypothesisKind,
    /// Oturum zamanında bir sonraki akış parçasının başladığı an.
    pub stream_starts: Vec<f64>,
}

impl Recognizer for ScriptedRecognizer {
    fn name(&self) -> String {
        "sahte".into()
    }

    fn kind(&self) -> HypothesisKind {
        self.kind
    }

    fn transcribe(
        &mut self,
        samples: &[f32],
        language: Option<&str>,
        _context: &AsrContext,
    ) -> Result<Hypothesis> {
        // Pencerenin nerede başladığını bilmek için ilk örnek zaman damgasıdır.
        let start = samples.first().copied().unwrap_or(0.0) as f64;
        let len = samples.len() as f64 / SAMPLE_RATE as f64;
        Ok(Hypothesis {
            words: self
                .words
                .iter()
                .filter(|w| w.start >= start - 0.01 && w.end <= start + len)
                .map(|w| {
                    Word::new(w.text.clone(), w.start - start, w.end - start)
                        .with_confidence(w.confidence)
                })
                .collect(),
            timed: true,
            language: language.map(str::to_string),
            covered: len,
            truncated: false,
        })
    }

    fn run_stream(
        &mut self,
        language: Option<&str>,
        _context: &AsrContext,
        io: &mut dyn StreamIo,
    ) -> Result<()> {
        let start = self.stream_starts.remove(0);
        let mut len = 0.0;
        while let Some(chunk) = io.next() {
            len += chunk.len() as f64 / SAMPLE_RATE as f64;
            let words = self
                .words
                .iter()
                .filter(|w| w.start >= start && w.end <= start + len)
                .map(|w| {
                    Word::new(w.text.clone(), w.start - start, w.end - start)
                        .with_confidence(w.confidence)
                })
                .collect();
            io.emit(Hypothesis {
                words,
                timed: true,
                language: language.map(str::to_string),
                covered: len,
                truncated: false,
            });
        }
        Ok(())
    }
}

/// Metni `[en] metin` biçiminde geri veren çevirmen.
#[derive(Default)]
pub struct EchoTranslator {
    /// Her çeviride beklenen süre; iptal bu sırada denetlenir.
    pub delay: std::time::Duration,
}

impl TextTranslator for EchoTranslator {
    fn name(&self) -> String {
        "yankı".into()
    }

    fn supports(&self, _source: &str, _target: &str) -> bool {
        true
    }

    fn translate(
        &mut self,
        text: &str,
        _source: &str,
        target: &str,
        _context: &MtContext,
        cancel: &Cancel,
    ) -> Result<String> {
        let until = std::time::Instant::now() + self.delay;
        while std::time::Instant::now() < until {
            if cancel.is_cancelled() {
                return Err(Error::Cancelled);
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        Ok(format!("[{target}] {text}"))
    }
}
