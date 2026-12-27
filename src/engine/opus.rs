//! OPUS-MT (Helsinki üniversitesi, CC-BY-4.0) büyük modelleri, CTranslate2 ile
//! 8 bit. Cümle başına 0,1-0,3 sn; kesin cümleler için Firefox modellerinden
//! daha iyidir, taslaklar için yavaştır.
//!
//! Beklenen düzen: `<dizin>/<ad>/{model.bin, shared_vocabulary.json,
//! source.spm, target.spm}`; `<ad>` aşağıdaki [`ROUTES`] tablosundadır.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use ct2rs::sys::ComputeType;
use ct2rs::tokenizers::sentencepiece::Tokenizer;
use ct2rs::{Config, TranslationOptions, Translator};

use super::{Cancel, MtContext, PivotCache, TextTranslator};
use crate::error::{Error, Result};
use crate::live::text::join_words;

/// kaynak, hedef, model klasörü, çok dilli modellerin istediği hedef etiketi
const ROUTES: &[(&str, &str, &str, Option<&str>)] = &[
    ("tr", "en", "tr-en", None),
    ("en", "tr", "en-tr", None),
    ("ar", "en", "ar-en", None),
    ("en", "ar", "en-ar", Some(">>ara<<")),
    ("ru", "en", "zle-en", None),
    ("en", "ru", "en-zle", Some(">>rus<<")),
    ("en", "de", "gmw-gmw", Some(">>deu<<")),
    ("de", "en", "gmw-gmw", Some(">>eng<<")),
];

const PIVOT: &str = "en";

pub struct OpusTranslator {
    dir: PathBuf,
    threads: usize,
    models: HashMap<&'static str, Translator<Tokenizer>>,
    pivots: PivotCache,
}

impl OpusTranslator {
    pub fn open(dir: &Path, threads: usize) -> Result<Self> {
        let me = Self {
            dir: dir.to_path_buf(),
            threads: threads.max(1),
            models: HashMap::new(),
            pivots: PivotCache::default(),
        };
        if !ROUTES.iter().any(|r| me.has(r.2)) {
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

    fn route(&self, source: &str, target: &str) -> Option<(&'static str, Option<&'static str>)> {
        ROUTES
            .iter()
            .find(|r| r.0 == source && r.1 == target && self.has(r.2))
            .map(|r| (r.2, r.3))
    }

    fn step(&mut self, text: &str, source: &str, target: &str) -> Result<String> {
        let (name, tag) = self.route(source, target).ok_or_else(|| {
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
        let prefix: Vec<Vec<&str>> = sentences
            .iter()
            .map(|_| tag.into_iter().collect())
            .collect();
        let results = self.models[name]
            .translate_batch_with_source_prefix(&sentences, &prefix, &options, None)
            .map_err(fail)?;
        let texts: Vec<String> = results
            .into_iter()
            .map(|(t, _)| t.replace('▁', " ").trim().to_string())
            .collect();
        Ok(join_words(texts.iter().map(String::as_str)))
    }
}

impl TextTranslator for OpusTranslator {
    fn name(&self) -> String {
        "OPUS-MT".into()
    }

    fn supports(&self, source: &str, target: &str) -> bool {
        self.route(source, target).is_some()
            || (self.route(source, PIVOT).is_some() && self.route(PIVOT, target).is_some())
    }

    fn translate(
        &mut self,
        text: &str,
        source: &str,
        target: &str,
        _context: &MtContext,
        cancel: &Cancel,
    ) -> Result<String> {
        if self.route(source, target).is_some() {
            return self.step(text, source, target);
        }
        let pivot = match self.pivots.get(text, source) {
            Some(p) => p,
            None => {
                let p = self.step(text, source, PIVOT)?;
                self.pivots.put(text, source, &p);
                p
            }
        };
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        self.step(&pivot, PIVOT, target)
    }
}
