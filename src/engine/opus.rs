//! OPUS-MT (Helsinki üniversitesi, CC-BY-4.0) büyük modelleri, CTranslate2 ile
//! 8 bit. Cümle başına 0,1-0,3 sn; kesin cümleler için Firefox modellerinden
//! daha iyidir, taslaklar için yavaştır.
//!
//! Beklenen düzen: `<dizin>/<ad>/{model.bin, shared_vocabulary.json,
//! source.spm, target.spm}`; `<ad>` = `tr-en`, `en-tr`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use ct2rs::tokenizers::sentencepiece::Tokenizer;
use ct2rs::{ComputeType, Config, TranslationOptions, Translator};
use regex::Regex;

use super::{Cancel, MtContext, TextTranslator};
use crate::error::{Error, Result};
use crate::live::names::{plain_letters, restore_letters};
use crate::live::text::join_words;

/// Yalnız Türkçe-İngilizce ayağı; öbür diller Firefox modelleriyle tamamlanır.
const PAIRS: &[(&str, &str, &str)] = &[("tr", "en", "tr-en"), ("en", "tr", "en-tr")];

/// Boş bellek bundan azken yeni model açılmaz; kesin cümleleri de hızlı model
/// çevirir. İkinci dinleyişin sınırı (4 GB) daha yüksektir: bellek daralınca
/// önce o kapanır.
const LEAST_FREE_MEMORY: u64 = 2 << 30;
/// Bellek yetmediyse ne kadar sonra yeniden bakılır?
const MEMORY_RETRY: Duration = Duration::from_secs(60);

/// Bellek yetmediğinde son bakılan an ve uyarının verilip verilmediği.
#[derive(Default)]
struct Shortage {
    since: Option<Instant>,
    told: bool,
}

pub struct OpusTranslator {
    dir: PathBuf,
    threads: usize,
    models: HashMap<&'static str, Translator<Tokenizer>>,
    free_memory: fn() -> Option<u64>,
    shortage: Mutex<Shortage>,
}

impl OpusTranslator {
    pub fn open(dir: &Path, threads: usize) -> Result<Self> {
        let me = Self {
            dir: dir.to_path_buf(),
            threads: threads.max(1),
            models: HashMap::new(),
            free_memory: crate::live::ear::free_memory,
            shortage: Mutex::default(),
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

    /// Model açık mı, değilse açmaya bellek yeter mi?
    fn room_for(&self, model: &str) -> bool {
        if self.models.contains_key(model) {
            return true;
        }
        let mut shortage = self.shortage.lock().unwrap();
        if shortage.since.is_some_and(|t| t.elapsed() < MEMORY_RETRY) {
            return false;
        }
        let short = (self.free_memory)().is_some_and(|f| f < LEAST_FREE_MEMORY);
        shortage.since = short.then(Instant::now);
        if short && !std::mem::replace(&mut shortage.told, true) {
            tracing::warn!(
                "boş bellek 2 GB'ın altında: kesin çeviri modeli kapalı, \
                 çeviriler hızlı modelle sürüyor"
            );
        }
        !short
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
                // Windows'ta (MinGW OpenMP) ikinci iş parçacığı çeviriyi yavaşlatıyor.
                num_threads_per_replica: if cfg!(windows) { 1 } else { self.threads },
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
            .map(|(t, _)| range_dash(text, &super::join_byte_pieces(t.replace('▁', " ").trim())))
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
        self.model(source, target).is_some_and(|m| self.room_for(m))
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
/// Sözlükte uzun çizgi yoktur: "2023-2024" "2023⁇2024" çıkar. İki sayı
/// arasındaki bilinmeyen işaret çizgidir.
fn range_dash(source: &str, t: &str) -> String {
    static RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(\d) ?⁇ ?(\d)").expect("düzenli ifade"));
    static RANGE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\d[-–]\d").expect("düzenli ifade"));
    if !RANGE.is_match(source) {
        return t.to_string();
    }
    RE.replace_all(t, "$1-$2").into_owned()
}

#[cfg(test)]
mod tests {
    use super::{OpusTranslator, TextTranslator};

    #[test]
    fn stays_off_while_memory_is_short() {
        let dir = std::env::temp_dir().join(format!("cibs-opus-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("tr-en")).unwrap();
        std::fs::write(dir.join("tr-en/model.bin"), "").unwrap();
        for (free, ok) in [
            ((|| Some(1 << 30)) as fn() -> Option<u64>, false),
            (|| Some(3 << 30), true),
            (|| None, true),
        ] {
            let mut opus = OpusTranslator::open(&dir, 2).unwrap();
            opus.free_memory = free;
            assert_eq!(opus.supports("tr", "en"), ok);
            // Bellek sonradan açılsa da hemen her cümlede yeniden bakılmaz.
            opus.free_memory = || Some(8 << 30);
            assert_eq!(opus.supports("tr", "en"), ok);
            assert_eq!(opus.shortage.lock().unwrap().told, !ok);
            assert!(!opus.supports("en", "tr"));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn unknown_sign_between_numbers_is_a_dash() {
        let t = "in 2023 ⁇ 2024 ⁇ x";
        assert_eq!(super::range_dash("2023-2024'te", t), "in 2023-2024 ⁇ x");
        assert_eq!(super::range_dash("2023 € 2024", t), t);
    }
}
