//! Tanıma ve çeviri modellerinin ortak yüzü. Canlı oturum yalnız bu iki
//! arayüzü bilir; hangi modelin, hangi donanımda çalıştığını bilmez.
//!
//! * `cpu` özelliği: transcribe.cpp (GGUF) ve Firefox çeviri modelleri.
//!   Windows/Linux ofis bilgisayarı için.
//! * `mlx` özelliği: Apple Silicon'daki özgün Rust + MLX yolu.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::error::Result;
use crate::glossary::Term;
use crate::live::policy::HypothesisKind;
use crate::live::text::Word;

pub mod checked;
#[cfg(feature = "cpu")]
pub mod fx;
#[cfg(feature = "cpu")]
pub mod ggml_asr;
pub mod load;
#[cfg(feature = "mlx")]
pub mod mlx;
#[cfg(feature = "opus")]
pub mod opus;
pub mod scripted;

/// Sözlükte olmayan harfleri çeviri modelleri bayt bayt yazar
/// ("<0xE2><0x82><0xAC>" = "€"); baytları yeniden harfe çevirir. Yarım kalmış
/// harfler atılır.
pub fn join_byte_pieces(text: &str) -> String {
    if !text.contains("<0x") {
        return text.to_string();
    }
    static PIECES: std::sync::LazyLock<regex::Regex> =
        std::sync::LazyLock::new(|| regex::Regex::new(r"(?:<0x[0-9A-Fa-f]{2}>)+").expect("desen"));
    PIECES
        .replace_all(text, |c: &regex::Captures| {
            let bytes: Vec<u8> = c[0]
                .split('>')
                .filter_map(|p| u8::from_str_radix(p.strip_prefix("<0x")?, 16).ok())
                .collect();
            String::from_utf8_lossy(&bytes).replace('\u{fffd}', "")
        })
        .into_owned()
}

/// Süren bir işi başka iş parçacığından durdurma bayrağı.
#[derive(Debug, Clone, Default)]
pub struct Cancel(Arc<AtomicBool>);

impl Cancel {
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Relaxed);
    }
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

/// Tanımaya yardımcı bağlam: önceki cümleler ve beklenen özel adlar.
/// Desteklemeyen model yok sayar.
#[derive(Debug, Clone, Default)]
pub struct AsrContext {
    pub previous: String,
    pub terms: Vec<String>,
}

/// Bir çözüm: zamanlar, verilen sesin başından itibaren saniye.
#[derive(Debug, Clone, Default)]
pub struct Hypothesis {
    pub words: Vec<Word>,
    /// Zamanlar modelden mi (true), yoksa eşit dağıtılmış tahmin mi?
    pub timed: bool,
    /// Modelin algıladığı ya da zorlanan dil kodu.
    pub language: Option<String>,
    /// Metnin eksiksiz kapsadığı sesin sonu (sn).
    pub covered: f64,
    /// Model bitiremeden durdu (belirteç sınırı, tekrar döngüsü).
    pub truncated: bool,
}

/// Akışlı modele ses verip sonuç alan karşı taraf.
pub trait StreamIo {
    /// Sıradaki ses; `None` = konuşma parçası bitti.
    fn next(&mut self) -> Option<Vec<f32>>;
    fn emit(&mut self, hypothesis: Hypothesis);
}

/// Yüklenmiş bir konuşma tanıma modeli.
pub trait Recognizer: Send {
    fn name(&self) -> String;

    /// Bildiği dillerin kodları; boşsa bilinmiyor (hepsi denenir).
    fn languages(&self) -> Vec<String> {
        Vec::new()
    }

    /// `Append` ise canlı oturum [`Recognizer::run_stream`] kullanır.
    fn kind(&self) -> HypothesisKind {
        HypothesisKind::Window
    }

    /// Modelin tek seferde alabildiği en uzun ses (sn).
    fn max_window(&self) -> f64 {
        28.0
    }

    /// 16 kHz tek kanallı bir ses penceresini yazıya döker.
    fn transcribe(
        &mut self,
        samples: &[f32],
        language: Option<&str>,
        context: &AsrContext,
    ) -> Result<Hypothesis>;

    /// Bir konuşma parçasını akış hâlinde işler; `io` bitince döner.
    fn run_stream(
        &mut self,
        _language: Option<&str>,
        _context: &AsrContext,
        _io: &mut dyn StreamIo,
    ) -> Result<()> {
        Err(crate::Error::Backend("bu model akışlı değil".into()))
    }
}

/// Çeviriye yardımcı bağlam.
#[derive(Debug, Clone, Default)]
pub struct MtContext {
    /// Önceki kaynak cümleler ve (aynı hedef dildeki) çevirileri, eskiden yeniye.
    pub previous: Vec<(String, String)>,
    /// Bu metinde geçen sözlük girdileri.
    pub terms: Vec<Term>,
    /// Metin henüz bitmemiş bir cümlenin taslağı.
    pub draft: bool,
}

/// Yüklenmiş bir çeviri modeli. `Send` değildir: kullanılacağı iş parçacığında
/// kurulur ve orada kalır.
pub trait TextTranslator {
    fn name(&self) -> String;

    /// Bu yön destekleniyor mu (gerekirse ara dille)?
    fn supports(&self, source: &str, target: &str) -> bool;

    /// `text` metnini `source` dilinden `target` diline çevirir (dil kodları).
    /// `cancel` işaretlenirse [`crate::Error::Cancelled`] döner.
    fn translate(
        &mut self,
        text: &str,
        source: &str,
        target: &str,
        context: &MtContext,
        cancel: &Cancel,
    ) -> Result<String>;
}

/// Aynı cümle birkaç hedefe çevrilirken ara dildeki metin bir kez üretilir.
#[derive(Debug, Default)]
pub struct PivotCache(std::collections::VecDeque<(String, String, String)>);

impl PivotCache {
    pub fn get(&self, text: &str, source: &str) -> Option<String> {
        self.0
            .iter()
            .find(|(t, s, _)| t == text && s == source)
            .map(|(_, _, p)| p.clone())
    }

    pub fn put(&mut self, text: &str, source: &str, pivot: &str) {
        if self.0.len() >= 8 {
            self.0.pop_front();
        }
        self.0
            .push_back((text.to_string(), source.to_string(), pivot.to_string()));
    }
}

/// Zamansız çıktı veren modeller için sözcük zamanlarını harf sayısına göre
/// `[from, to]` aralığına dağıtır.
pub fn estimate_word_times(words: &[String], from: f64, to: f64) -> Vec<Word> {
    let total: usize = words.iter().map(|w| w.chars().count() + 1).sum();
    if total == 0 {
        return Vec::new();
    }
    let per_char = (to - from).max(0.0) / total as f64;
    let mut t = from;
    words
        .iter()
        .map(|w| {
            let start = t;
            t += per_char * (w.chars().count() + 1) as f64;
            Word::new(w.clone(), start, t)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_pieces_become_letters() {
        assert_eq!(
            join_byte_pieces("EUR <0xE2><0x82><0xAC> 400 Millionen, C<0xC3><0xB4>te d'Ivoire"),
            "EUR € 400 Millionen, Côte d'Ivoire"
        );
        assert_eq!(
            join_byte_pieces("Przewodnicz<0xC4><0x85>ca"),
            "Przewodnicząca"
        );
        assert_eq!(join_byte_pieces("a<0xE2><0x82> b"), "a b");
        assert_eq!(join_byte_pieces("düz metin"), "düz metin");
    }

    #[test]
    fn estimated_times_cover_range_in_order() {
        let w = estimate_word_times(&["bir".into(), "ikinci".into()], 1.0, 4.0);
        assert_eq!(w[0].start, 1.0);
        assert!((w[1].end - 4.0).abs() < 1e-9);
        assert!(w[0].end <= w[1].start + 1e-9);
        assert!(estimate_word_times(&[], 0.0, 1.0).is_empty());
    }
}
