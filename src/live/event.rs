//! Canlı oturumun dışarı verdiği olaylar. Biçim, sınav arayüzüyle
//! (`stream` kipi) ve tarayıcı ekranıyla ortaktır.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EventKind {
    /// Taslak: sonradan değişebilir.
    Partial,
    /// Kesin: bir daha değişmez.
    Final,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveEvent {
    /// Hesap yapılırken alınmış ses (sn).
    pub t_audio: f64,
    /// Olayın görünür olduğu an (sn, ilk ses örneğinden itibaren).
    pub t_wall: f64,
    #[serde(rename = "type")]
    pub kind: EventKind,
    /// Cümle numarası.
    pub seg: usize,
    pub src: String,
    /// `src` metninin kesinleşmiş baş bölümünün uzunluğu (Unicode karakter).
    #[serde(default)]
    pub stable: usize,
    pub lang: String,
    /// hedef dil kodu → çeviri
    pub tr: BTreeMap<String, String>,
    /// Kesin satırda: bu bölümün son sesli anı (sn), sessizlik algılayıcısına
    /// göre. Gecikme buradan ölçülür; kaydın sonundaki oda sesi sayılmaz.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_voice: Option<f64>,
    /// Sayıları kaynakla tutmayan (eksik ya da fazla) hedef diller.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub check: Vec<String>,
}
