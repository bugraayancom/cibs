//! Canlı çeviri çekirdeği: ses gelir, cümleler kesinleşir, çeviriler çıkar.
//!
//! * [`text`]    — sözcük birleştirme, karşılaştırma, cümle sonu bulma
//! * [`policy`]  — hangi sözcüğün ne zaman kesinleştiği (saf, modelsiz sınanır)
//! * [`vad`]     — konuşma / sessizlik ayrımı
//! * [`lanes`]   — tanıma ve çeviri iş parçacıkları
//! * [`numex`]   — metindeki sayıları okuma, kaynakla çeviriyi karşılaştırma
//! * [`turkish`] — yazıyla sayılar ve Türkçe tanıma çıktısının onarımı
//! * [`names`]   — toplantının ad ve terimlerini çeviride koruma
//! * [`draft`]   — taslak çevirinin ne zaman yenileneceği
//! * [`event`]   — ekrana, dosyaya ve sınava giden olaylar
//! * [`clock`]   — gerçek saat ve boş beklemeyi atlayan benzetim saati
//! * [`session`] — hepsini birleştiren canlı oturum

pub mod clock;
pub mod draft;
pub mod event;
pub mod lanes;
pub mod names;
pub mod numex;
pub mod policy;
pub mod session;
pub mod text;
pub mod turkish;
pub mod vad;
