//! Canlı oturumun dışarı verdiği olaylar. Biçim, sınav arayüzüyle
//! (`stream` kipi) ve tarayıcı ekranıyla ortaktır.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EventKind {
    /// Taslak: sonradan değişebilir.
    Partial,
    /// Kesin: bir daha değişmez. Tek istisna, cümlenin en çok bir kez gelen
    /// `corrected` olayıdır.
    Final,
}

/// Biten cümlenin ikinci dinleyişi ne oldu?
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SecondPass {
    /// Sırada; metin değişirse `corrected` olayı gelir.
    Waiting,
    /// Dinleyen modeller kurulu değil.
    Off,
    /// Bilgisayar canlı işe ancak yetişiyor.
    Busy,
    /// Boş bellek az.
    NoMemory,
    Failed,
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
    /// Çevirisinde kaynakta geçmeyen bir kişi adı bulunan hedef diller.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub check_names: Vec<String>,
    /// Metin seçilen dilde anlaşılamadı (başka dil, gürültü): çevrilmez.
    #[serde(default, skip_serializing_if = "is_false")]
    pub unsure: bool,
    /// Yanlış duyulmuş olabilecek sözcükler. Boş değilse satır kuşkuludur:
    /// çevirisi gösterilir, kaynak metinden denetlenmelidir.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub doubtful: Vec<String>,
    /// Daha önce kesin gösterilen satır, ikinci dinleyişle düzeltildi.
    #[serde(default, skip_serializing_if = "is_false")]
    pub corrected: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub second_pass: Option<SecondPass>,
}

fn is_false(b: &bool) -> bool {
    !b
}
