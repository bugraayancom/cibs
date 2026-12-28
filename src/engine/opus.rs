//! OPUS-MT (Helsinki üniversitesi, CC-BY-4.0) büyük modelleri, CTranslate2 ile
//! 8 bit. Cümle başına 0,1-0,3 sn; kesin cümleler için Firefox modellerinden
//! daha iyidir, taslaklar için yavaştır.
//!
//! Beklenen düzen: `<dizin>/<ad>/{model.bin, shared_vocabulary.json,
//! source.spm, target.spm}`; `<ad>` = `tr-en`, `en-tr`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use ct2rs::tokenizers::sentencepiece::Tokenizer;
use ct2rs::{ComputeType, Config, TranslationOptions, Translator};

use super::{Cancel, MtContext, TextTranslator};
use crate::error::{Error, Result};
use crate::live::names::{plain_letters, restore_letters};
use crate::live::text::join_words;

/// Yalnız Türkçe-İngilizce ayağı; öbür diller Firefox modelleriyle tamamlanır.
const PAIRS: &[(&str, &str, &str)] = &[("tr", "en", "tr-en"), ("en", "tr", "en-tr")];

pub struct OpusTranslator {
    dir: PathBuf,
    threads: usize,
    models: HashMap<&'static str, Translator<Tokenizer>>,
}

impl OpusTranslator {
    pub fn open(dir: &Path, threads: usize) -> Result<Self> {
        let me = Self {
            dir: dir.to_path_buf(),
            threads: threads.max(1),
            models: HashMap::new(),
        };
        if !PAIRS.iter().any(|p| me.has(p.2)) {
            return Err(Error::Config(format!(
                "OPUS çeviri modeli bulunamadı: {}",
                dir.display()
            )));
        }
        Ok(me)
    }

    fn has(&self, model: &str) -> bool {
        self.dir.join(model).join("model.bin").is_file()
    }

    fn model(&self, source: &str, target: &str) -> Option<&'static str> {
        PAIRS
            .iter()
            .find(|p| p.0 == source && p.1 == target && self.has(p.2))
            .map(|p| p.2)
    }

    fn step(&mut self, text: &str, source: &str, target: &str) -> Result<String> {
        let name = self.model(source, target).ok_or_else(|| {
            Error::Config(format!("OPUS modeli {source} → {target} yönünü bilmiyor"))
        })?;
        let dir = self.dir.join(name);
        let fail = |e: anyhow::Error| Error::Backend(format!("{}: {e}", dir.display()));
        if !self.models.contains_key(name) {
            let config = Config {
                compute_type: ComputeType::INT8,
                num_threads_per_replica: self.threads,
                ..Config::default()
            };
            let tokenizer = Tokenizer::new(&dir).map_err(fail)?;
            let model = Translator::with_tokenizer(&dir, tokenizer, &config).map_err(fail)?;
            self.models.insert(name, model);
        }
        let sentences = super::fx::split_sentences(text);
        let options = TranslationOptions::<String, String> {
            beam_size: 4,
            max_decoding_length: 300,
            ..TranslationOptions::default()
        };
        let results = self.models[name]
            .translate_batch(&sentences, &options, None)
            .map_err(fail)?;
        let texts: Vec<String> = results
            .into_iter()
            .map(|(t, _)| super::join_byte_pieces(t.replace('▁', " ").trim()))
            .collect();
        // Sözlüğünde olmayan harfi ("€", "ł") "⁇" yazar; öbür model yazabiliyor.
        // Yabancı aksan ("ñ") ise harfin yalın hâliyle bir kez daha denenir.
        if texts.iter().any(|t| t.contains('⁇')) {
            if let Some((plain, changed)) = plain_letters(text) {
                let out = self.step(&plain, source, target)?;
                return Ok(restore_letters(&out, &changed));
            }
            return Err(Error::Backend("sözlükte olmayan harf".into()));
        }
        Ok(join_words(texts.iter().map(String::as_str)))
    }
}

impl TextTranslator for OpusTranslator {
    fn name(&self) -> String {
        "OPUS-MT".into()
    }

    fn supports(&self, source: &str, target: &str) -> bool {
        self.model(source, target).is_some()
    }

    fn translate(
        &mut self,
        text: &str,
        source: &str,
        target: &str,
        _context: &MtContext,
        _cancel: &Cancel,
    ) -> Result<String> {
        self.step(text, source, target)
    }
}
