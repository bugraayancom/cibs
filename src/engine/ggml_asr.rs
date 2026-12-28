//! İşlemcide konuşma tanıma: transcribe.cpp (ggml). Tek GGUF dosyası verilir;
//! Whisper, Qwen3-ASR, Nemotron, Parakeet vb. aynı kodla çalışır.

use std::path::Path;

use transcribe_cpp::{
    Backend, Capabilities, Error as TcError, Feature, Model, ModelOptions, ParakeetStreamOptions,
    RunOptions, Session, SessionOptions, StreamExtension, StreamOptions, TimestampKind, Transcript,
    VadSession,
};

use super::{estimate_word_times, AsrContext, Hypothesis, Recognizer, StreamIo};
use crate::audio::SAMPLE_RATE;
use crate::error::{Error, Result};
use crate::live::policy::HypothesisKind;
use crate::live::text::{split_words, Word};
use crate::live::vad::Vad;

fn backend(e: TcError) -> Error {
    Error::Backend(format!("transcribe.cpp: {e}"))
}

pub struct GgmlRecognizer {
    name: String,
    session: Session,
    capabilities: Capabilities,
    vocabulary: bool,
    prompt: bool,
    /// Akış kipinde ileriye bakılan kare sayısı (80 ms'lik); `None` = model öntanımlısı.
    lookahead: Option<i32>,
}

impl GgmlRecognizer {
    pub fn load(path: &Path, threads: usize, lookahead: Option<i32>) -> Result<Self> {
        // Kütüphanenin her çözümde yazdığı ayrıntılar stderr'i doldurmasın.
        transcribe_cpp::init_logging();
        let mut options = ModelOptions::default();
        options.backend = Backend::Cpu;
        let model = Model::load_with(path, &options).map_err(backend)?;
        let mut session_options = SessionOptions::default();
        session_options.n_threads = threads.max(1) as i32;
        let session = model.session_with(&session_options).map_err(backend)?;
        let capabilities = model.capabilities().map_err(backend)?;
        let name = format!("{} ({})", model.variant(), model.backend());
        tracing::info!(%name, streaming = capabilities.supports_streaming, "tanıma modeli hazır");
        Ok(Self {
            name,
            vocabulary: model.supports(Feature::Vocabulary),
            prompt: model.supports(Feature::ContextPrompt),
            capabilities,
            session,
            lookahead,
        })
    }

    /// "tr" → modelin beklediği etiket ("tr", "tr-TR" ...).
    fn language_tag(&self, language: Option<&str>) -> Result<Option<String>> {
        let tags = &self.capabilities.languages;
        let Some(language) = language else {
            return Ok(tags
                .iter()
                .find(|t| t.eq_ignore_ascii_case("auto"))
                .cloned());
        };
        let code = crate::config::language_code(language)?;
        if tags.is_empty() {
            return Ok(Some(code.to_string()));
        }
        let preferred = match code {
            "en" => "en-US",
            "es" => "es-ES",
            "fr" => "fr-FR",
            "pt" => "pt-PT",
            "zh" => "zh-CN",
            _ => "",
        };
        tags.iter()
            .find(|t| t.eq_ignore_ascii_case(code) || t.eq_ignore_ascii_case(preferred))
            .or_else(|| {
                tags.iter().find(|t| {
                    t.split(['-', '_'])
                        .next()
                        .is_some_and(|p| p.eq_ignore_ascii_case(code))
                })
            })
            .cloned()
            .map(Some)
            .ok_or_else(|| Error::Config(format!("bu tanıma modeli {code:?} dilini bilmiyor")))
    }

    fn run_options(&self, language: Option<&str>, context: &AsrContext) -> Result<RunOptions> {
        let mut o = RunOptions::default();
        o.language = self.language_tag(language)?;
        // En ince düzey: sözcük güveni parçaların olasılığından okunur ve
        // parçalar yalnız `Token` istenince gelir.
        o.timestamps = self.capabilities.max_timestamp_kind;
        if self.vocabulary {
            o.vocabulary = context.terms.clone();
        }
        if self.prompt && !context.previous.is_empty() {
            o.prompt = Some(context.previous.clone());
        }
        Ok(o)
    }
}

/// Sözcüğün en az olası parçasının olasılığı; model vermiyorsa yok.
fn confidence(t: &Transcript, first: i32, n: i32) -> Option<f64> {
    let first = usize::try_from(first).ok()?;
    let tokens = t.tokens.get(first..first + usize::try_from(n).ok()?)?;
    let least = tokens.iter().map(|t| t.p as f64).min_by(f64::total_cmp)?;
    // Binde birden ince farklar ölçüm değil.
    (0.0..=1.0)
        .contains(&least)
        .then(|| (least * 1000.0).round() / 1000.0)
}

/// Akan tanımada sözcük satırı gelmez, yalnız parçalar gelir: boşlukla başlayan
/// parça yeni sözcüktür. Sayılar tutmuyorsa güven bilinmiyor demektir.
fn with_token_confidence<'a>(
    words: Vec<Word>,
    tokens: impl Iterator<Item = (&'a str, f64)>,
) -> Vec<Word> {
    let mut least: Vec<f64> = Vec::new();
    for (text, p) in tokens {
        match least.last_mut() {
            Some(last) if !text.starts_with([' ', '\u{2581}']) => *last = last.min(p),
            _ => least.push(p),
        }
    }
    if least.len() != words.len() {
        return words;
    }
    words
        .into_iter()
        .zip(least)
        .map(|(w, p)| w.with_confidence(Some(p).filter(|p| (0.0..=1.0).contains(p))))
        .collect()
}

/// Modelin zamanlı sözcüklerini, yoksa bölüt ya da pencere içinde dağıtılmış
/// tahmini zamanları verir.
fn hypothesis(t: &Transcript, language: Option<&str>, audio_secs: f64, covered: f64) -> Hypothesis {
    let ms = |v: i64| v as f64 / 1000.0;
    let timed = !t.words.is_empty();
    let words: Vec<Word> = if timed {
        t.words
            .iter()
            // Boşluksuz yazılarda bir "sözcük" birçok harf olabilir.
            .flat_map(|w| {
                let p = confidence(t, w.first_token, w.n_tokens);
                estimate_word_times(&split_words(&w.text), ms(w.t0_ms), ms(w.t1_ms))
                    .into_iter()
                    .map(move |x| x.with_confidence(p))
            })
            .collect()
    } else if !t.segments.is_empty() && t.timestamp_kind == TimestampKind::Segment {
        t.segments
            .iter()
            .flat_map(|s| estimate_word_times(&split_words(&s.text), ms(s.t0_ms), ms(s.t1_ms)))
            .collect()
    } else {
        let words = estimate_word_times(&split_words(&t.text), 0.0, audio_secs);
        with_token_confidence(
            words,
            t.tokens.iter().map(|t| (t.text.as_str(), t.p as f64)),
        )
    };
    Hypothesis {
        words,
        timed,
        language: t
            .language
            .as_deref()
            .or(language)
            .and_then(|l| crate::config::language_code(l).ok())
            .map(str::to_string),
        covered,
        truncated: false,
    }
}

impl Recognizer for GgmlRecognizer {
    fn name(&self) -> String {
        self.name.clone()
    }

    fn languages(&self) -> Vec<String> {
        self.capabilities
            .languages
            .iter()
            .filter_map(|l| crate::config::language_code(l).ok())
            .map(str::to_string)
            .collect()
    }

    fn kind(&self) -> HypothesisKind {
        if self.capabilities.supports_streaming {
            HypothesisKind::Append
        } else {
            HypothesisKind::Window
        }
    }

    fn max_window(&self) -> f64 {
        match self.capabilities.max_audio_ms {
            ms if ms > 0 => (ms as f64 / 1000.0 - 2.0).min(28.0),
            _ => 28.0,
        }
    }

    fn transcribe(
        &mut self,
        samples: &[f32],
        language: Option<&str>,
        context: &AsrContext,
    ) -> Result<Hypothesis> {
        let options = self.run_options(language, context)?;
        let secs = samples.len() as f64 / SAMPLE_RATE as f64;
        match self.session.run(samples, &options) {
            Ok(t) => Ok(hypothesis(&t, language, secs, secs)),
            Err(e) => match e.partial() {
                // Metnin başı sağlam: kaybetme, ama yarım olduğunu söyle.
                Some(t) => Ok(Hypothesis {
                    truncated: true,
                    ..hypothesis(t, language, secs, secs)
                }),
                None => Err(backend(e)),
            },
        }
    }

    fn run_stream(
        &mut self,
        language: Option<&str>,
        context: &AsrContext,
        io: &mut dyn StreamIo,
    ) -> Result<()> {
        let run = self.run_options(language, context)?;
        let mut options = StreamOptions::default();
        if let Some(right) = self.lookahead {
            let mut p = ParakeetStreamOptions::default();
            p.att_context_right = Some(right);
            options.family = Some(StreamExtension::ParakeetStream(p));
        }
        let mut stream = self.session.stream(&run, &options).map_err(backend)?;
        let mut total = 0usize;
        let secs = |n: usize| n as f64 / SAMPLE_RATE as f64;
        while let Some(chunk) = io.next() {
            total += chunk.len();
            let update = stream.feed(&chunk).map_err(backend)?;
            let covered = secs(total) - update.buffered_ms.max(0) as f64 / 1000.0;
            let snapshot = stream.snapshot();
            io.emit(hypothesis(
                &snapshot,
                language,
                secs(total),
                covered.max(0.0),
            ));
        }
        stream.finalize().map_err(backend)?;
        let end = secs(total);
        io.emit(hypothesis(&stream.snapshot(), language, end, end));
        Ok(())
    }
}

/// Silero VAD (GGUF), ses geldikçe kare kare.
pub struct SileroVad {
    session: VadSession,
    frame_samples: usize,
}

impl SileroVad {
    pub fn load(path: &Path) -> Result<Self> {
        transcribe_cpp::init_logging();
        let mut options = ModelOptions::default();
        options.backend = Backend::Cpu;
        let model = Model::load_with(path, &options).map_err(backend)?;
        let frame_samples = model.vad_info().map_err(backend)?.frame_samples as usize;
        Ok(Self {
            session: model.vad_session().map_err(backend)?,
            frame_samples,
        })
    }
}

impl Vad for SileroVad {
    fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        match self.session.stream_feed(samples) {
            Ok(r) => r.probs,
            Err(e) => {
                // Algılayıcı düşerse konuşma var say: metin kaybetmektense
                // sessizlikte birkaç boş çözüm yapmak yeğdir.
                tracing::warn!(error = %e, "sessizlik algılayıcı hatası");
                vec![1.0; samples.len() / self.frame_samples]
            }
        }
    }

    fn frame_samples(&self) -> usize {
        self.frame_samples
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn word_confidence_comes_from_its_least_likely_piece() {
        let words = || vec![Word::new("Merhaba", 0.0, 0.5), Word::new("dünya", 0.5, 1.0)];
        let pieces = [(" Mer", 0.9), ("haba", 0.6), (" dünya", 0.8)];
        let of = |w: Vec<Word>| w.iter().map(|w| w.confidence).collect::<Vec<_>>();
        let got = with_token_confidence(words(), pieces.into_iter());
        assert_eq!(of(got), [Some(0.6), Some(0.8)]);
        // Parçalar sözcüklerle eşleşmiyorsa güven yoktur.
        let got = with_token_confidence(words(), pieces.into_iter().take(2));
        assert_eq!(of(got), [None, None]);
    }
}
