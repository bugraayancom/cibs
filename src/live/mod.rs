//! Canlı çeviri çekirdeği: ses gelir, cümleler kesinleşir, çeviriler çıkar.
//!
//! * [`text`]    — sözcük birleştirme, karşılaştırma, cümle sonu bulma
//! * [`policy`]  — hangi sözcüğün ne zaman kesinleştiği (saf, modelsiz sınanır)
//! * [`vad`]     — konuşma / sessizlik ayrımı
//! * [`lanes`]   — tanıma ve çeviri iş parçacıkları
//! * [`numex`]   — metindeki sayıları okuma, kaynakla çeviriyi karşılaştırma
//! * [`amounts`] — çevirideki rakamların hedef dilin yazımına ve kaynağa uyması
//! * [`english`] — İngilizce yazıyla sayılar, yıllar, fiyatlar
//! * [`decimals`] — Türkçede söylenen ondalık sayılar
//! * [`turkish`] — yazıyla sayılar ve Türkçe tanıma çıktısının onarımı
//! * [`names`]   — toplantının ad ve terimlerini çeviride koruma
//! * [`places`]  — hazır yer, kurum ve kısaltma listesi
//! * [`secondpass`] — biten Türkçe cümlenin ikinci dinleyişle düzeltilmesi
//! * [`vote`]    — canlı metnin, cümleyi yeniden dinleyen iki modelle oylanması
//! * [`ear`]     — ikinci dinleyişin iş parçacığı, bellek ve yük sınırı
//! * [`understood`] — metin seçilen dilde mi, yoksa uydurma mı
//! * [`draft`]   — taslak çevirinin ne zaman yenileneceği
//! * [`persons`] — çevirinin uydurduğu kişi adları
//! * [`event`]   — ekrana, dosyaya ve sınava giden olaylar
//! * [`clock`]   — gerçek saat ve boş beklemeyi atlayan benzetim saati
//! * [`session`] — hepsini birleştiren canlı oturum

pub mod amounts;
pub mod clock;
pub mod decimals;
pub mod draft;
pub mod ear;
pub mod english;
pub mod event;
pub mod knownnames;
pub mod lanes;
pub mod misheard;
pub mod mixed;
pub mod names;
pub mod numex;
pub mod persian;
pub mod persons;
pub mod places;
pub mod policy;
pub mod secondpass;
pub mod session;
pub mod standin;
pub mod text;
pub mod turkish;
pub mod understood;
pub mod usage;
pub mod vad;
pub mod vote;
