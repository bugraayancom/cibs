//! Apple Silicon yolu: özgün Rust + MLX modelleri, ortak arayüzün arkasında.
//!
//! MLX, birden çok iş parçacığından eşzamanlı GPU hesabına dayanmaz (süreç
//! çöker). Şeritler ayrı kalır ama ikisi de her hesapta aynı kilidi alır.

use std::path::Path;
use std::sync::{Arc, Mutex};

use super::{estimate_word_times, AsrContext, Cancel, Hypothesis, MtContext, Recognizer};
use crate::asr::AsrModel;
use crate::audio::SAMPLE_RATE;
use crate::error::Result;
use crate::live::text::split_words;
use crate::translate::Translator;

/// Bütün MLX modellerinin paylaştığı GPU kilidi.
pub type GpuLock = Arc<Mutex<()>>;

pub struct MlxRecognizer {
    model: AsrModel,
    gpu: GpuLock,
}

impl MlxRecognizer {
    pub fn load(dir: &Path, gpu: GpuLock) -> Result<Self> {
        let mut model = AsrModel::load(dir)?;
        // İlk istek Metal çekirdeklerinin derlenmesini beklemesin.
        let silence = vec![0.0f32; SAMPLE_RATE as usize];
        if let Err(e) = model.transcribe_samples(&silence, None, 4) {
            tracing::warn!(error = %e, "tanıma ısındırması başarısız");
        }
        Ok(Self { model, gpu })
    }
}

impl Recognizer for MlxRecognizer {
    fn name(&self) -> String {
        "Qwen3-ASR (MLX)".into()
    }

    fn transcribe(
        &mut self,
        samples: &[f32],
        language: Option<&str>,
        context: &AsrContext,
    ) -> Result<Hypothesis> {
        let _gpu = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
        // Konuşma en çok saniyede ~8 belirteç üretir; pay bırakılır.
        let secs = samples.len() as f64 / SAMPLE_RATE as f64;
        let limit = 64 + (secs * 16.0) as usize;
        let terms = context.terms.join(", ");
        let t = self
            .model
            .transcribe_with_context(samples, language, &terms, limit)?;
        Ok(Hypothesis {
            words: estimate_word_times(&split_words(&t.text), 0.0, secs),
            timed: false,
            language: t
                .language
                .as_deref()
                .and_then(|l| crate::config::language_code(l).ok())
                .map(str::to_string),
            covered: secs,
            truncated: t.num_generated_tokens >= limit,
        })
    }
}

pub struct MlxTranslator {
    model: Translator,
    gpu: GpuLock,
}

impl MlxTranslator {
    pub fn load(dir: &Path, gpu: GpuLock) -> Result<Self> {
        let mut model = Translator::load(dir)?;
        if let Err(e) = model.translate("Hello.", "Turkish") {
            tracing::warn!(error = %e, "çeviri ısındırması başarısız");
        }
        Ok(Self { model, gpu })
    }
}

impl super::TextTranslator for MlxTranslator {
    fn name(&self) -> String {
        "Qwen3 (MLX)".into()
    }

    fn supports(&self, _source: &str, _target: &str) -> bool {
        true
    }

    fn translate(
        &mut self,
        text: &str,
        source: &str,
        target: &str,
        context: &MtContext,
        cancel: &Cancel,
    ) -> Result<String> {
        let _gpu = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
        if cancel.is_cancelled() {
            return Err(crate::Error::Cancelled);
        }
        self.model
            .translate_with_context(text, source, target, context)
    }
}
