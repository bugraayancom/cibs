//! Canlı çeviri çekirdeği: ses gelir, cümleler kesinleşir, çeviriler çıkar.
//!
//! * [`text`]    — sözcük birleştirme, karşılaştırma, cümle sonu bulma
//! * [`policy`]  — hangi sözcüğün ne zaman kesinleştiği (saf, modelsiz sınanır)
//! * [`vad`]     — konuşma / sessizlik ayrımı
//! * [`lanes`]   — tanıma ve çeviri iş parçacıkları
//! * [`numbers`] — sayı denetimi
//! * [`event`]   — ekrana, dosyaya ve sınava giden olaylar
//! * [`clock`]   — gerçek saat ve boş beklemeyi atlayan benzetim saati
//! * [`session`] — hepsini birleştiren canlı oturum

pub mod clock;
pub mod event;
pub mod lanes;
pub mod numbers;
pub mod policy;
pub mod session;
pub mod text;
pub mod turkish;
pub mod vad;
