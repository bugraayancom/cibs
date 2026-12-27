//! Firefox çeviri modelleri (Mozilla, `fxtranslate`): dil çifti başına 17-60 MB,
//! işlemcide cümle başına onlarca milisaniye. İngilizce dışındaki iki dil
//! arasında İngilizce üzerinden geçilir.
//!
//! Beklenen düzen: `<dizin>/<kaynak>-<hedef>/{model.bin, vocab.spm, lex.bin}`;
//! kaynak ve hedef sözlüğü ayrıysa `srcvocab.spm` + `trgvocab.spm`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use fxtranslate::engine::Engine;
use fxtranslate::shortlist::Shortlist;

use super::{Cancel, MtContext, TextTranslator};
use crate::error::{Error, Result};
use crate::live::text::{ends_clause, ends_sentence, join_words};

const PIVOT: &str = "en";

pub struct FxTranslator {
    dir: PathBuf,
    engines: HashMap<(String, String), Engine>,
    /// Aynı cümle birkaç hedefe çevrilirken ara İngilizce bir kez üretilir.
    last_pivot: Option<(String, String, String)>,
}

impl FxTranslator {
    pub fn open(dir: &Path) -> Result<Self> {
        if !dir.is_dir() {
            return Err(Error::Config(format!(
                "çeviri modeli dizini yok: {}",
                dir.display()
            )));
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            engines: HashMap::new(),
            last_pivot: None,
        })
    }

    fn pair_dir(&self, source: &str, target: &str) -> PathBuf {
        self.dir.join(format!("{source}-{target}"))
    }

    fn has_pair(&self, source: &str, target: &str) -> bool {
        self.pair_dir(source, target).join("model.bin").is_file()
    }

    fn step(&mut self, text: &str, source: &str, target: &str) -> Result<String> {
        let key = (source.to_string(), target.to_string());
        if !self.engines.contains_key(&key) {
            let engine = load_pair(&self.pair_dir(source, target))?;
            self.engines.insert(key.clone(), engine);
        }
        let engine = &self.engines[&key];
        let translated: Vec<String> = split_sentences(text)
            .iter()
            .map(|s| engine.translate(s).trim().to_string())
            .collect();
        Ok(join_words(translated.iter().map(String::as_str)))
    }
}

fn load_pair(dir: &Path) -> Result<Engine> {
    let fail = |e: String| Error::Backend(format!("{}: {e}", dir.display()));
    let shared = dir.join("vocab.spm");
    let (src, trg) = if shared.is_file() {
        (shared.clone(), shared)
    } else {
        (dir.join("srcvocab.spm"), dir.join("trgvocab.spm"))
    };
    let engine = Engine::load_mmapped(dir.join("model.bin"), src, trg).map_err(fail)?;
    let lex = dir.join("lex.bin");
    if !lex.is_file() {
        return Ok(engine);
    }
    let shortlist = Shortlist::load(&lex).map_err(|e| fail(e.to_string()))?;
    Ok(engine.with_shortlist(shortlist))
}

/// Cümlelere böler; kısaltma ve sıra sayılarında bölmez. Modelin penceresi
/// ~127 belirteç olduğundan çok uzun cümleler virgülden ayrılır, böylece
/// sonu sessizce düşmez.
pub fn split_sentences(text: &str) -> Vec<String> {
    const MAX_WORDS: usize = 55;
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut out = Vec::new();
    let mut start = 0;
    for i in 0..words.len() {
        let len = i + 1 - start;
        let too_long = words.len() - start > MAX_WORDS;
        if i + 1 == words.len()
            || ends_sentence(words[i], words.get(i + 1).copied())
            || (too_long && len >= MAX_WORDS / 2 && ends_clause(words[i]))
            || len >= MAX_WORDS
        {
            out.push(words[start..=i].join(" "));
            start = i + 1;
        }
    }
    out
}

impl TextTranslator for FxTranslator {
    fn name(&self) -> String {
        "Firefox çeviri modelleri".into()
    }

    fn supports(&self, source: &str, target: &str) -> bool {
        self.has_pair(source, target)
            || (self.has_pair(source, PIVOT) && self.has_pair(PIVOT, target))
    }

    fn translate(
        &mut self,
        text: &str,
        source: &str,
        target: &str,
        _context: &MtContext,
        cancel: &Cancel,
    ) -> Result<String> {
        if self.has_pair(source, target) {
            return self.step(text, source, target);
        }
        if !self.supports(source, target) {
            return Err(Error::Config(format!(
                "{source} → {target} için çeviri modeli yok ({})",
                self.dir.display()
            )));
        }
        let pivot = match &self.last_pivot {
            Some((t, s, p)) if t == text && s == source => p.clone(),
            _ => {
                let p = self.step(text, source, PIVOT)?;
                self.last_pivot = Some((text.to_string(), source.to_string(), p.clone()));
                p
            }
        };
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        self.step(&pivot, PIVOT, target)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_sentences_but_not_ordinals() {
        assert_eq!(
            split_sentences("Dr. Ayşe 29. yüzyılda geldi. Sonra gitti."),
            vec!["Dr. Ayşe 29. yüzyılda geldi.", "Sonra gitti."]
        );
    }

    #[test]
    fn long_sentence_is_split_without_loss() {
        let words: Vec<String> = (0..140).map(|i| format!("w{i}")).collect();
        let text = words.join(" ");
        let parts = split_sentences(&text);
        assert!(parts.iter().all(|p| p.split(' ').count() <= 55));
        assert_eq!(parts.join(" "), text);
    }
}
