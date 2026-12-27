//! Sessizlik algılama: konuşma yoksa tanıma modeline ses verilmez, böylece
//! sessizlikte ya da gürültüde uydurma yazı çıkmaz.

use std::collections::VecDeque;

use crate::audio::SAMPLE_RATE;

/// Kare başına konuşma olasılığı veren algılayıcı.
pub trait Vad: Send {
    /// Yeni örnekleri işler, tamamlanan karelerin olasılıklarını döndürür.
    fn push(&mut self, samples: &[f32]) -> Vec<f32>;
    /// Bir karenin örnek sayısı.
    fn frame_samples(&self) -> usize;
}

const ENERGY_FRAME: usize = 512;

/// Model gerektirmeyen yedek: ses düzeyini, kendi uyarladığı gürültü tabanıyla
/// karşılaştırır. Sessizlikte güvenilirdir; gürültüyü konuşmadan ayırmada
/// Silero kadar iyi değildir.
pub struct EnergyVad {
    pending: Vec<f32>,
    floor_db: f32,
}

impl Default for EnergyVad {
    fn default() -> Self {
        Self {
            pending: Vec::new(),
            floor_db: -55.0,
        }
    }
}

impl Vad for EnergyVad {
    fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        self.pending.extend_from_slice(samples);
        let used = self.pending.len() / ENERGY_FRAME * ENERGY_FRAME;
        let mut out = Vec::with_capacity(used / ENERGY_FRAME);
        for frame in self.pending[..used].chunks_exact(ENERGY_FRAME) {
            let power = frame.iter().map(|s| s * s).sum::<f32>() / ENERGY_FRAME as f32;
            let db = 10.0 * (power + 1e-10).log10();
            // Taban hızla iner, yavaşça çıkar (saniyede ~1,5 dB).
            self.floor_db = if db < self.floor_db {
                0.7 * self.floor_db + 0.3 * db
            } else {
                (self.floor_db + 0.05).min(db)
            }
            .max(-70.0);
            let snr = db - self.floor_db;
            out.push(if db < -50.0 {
                0.0
            } else {
                1.0 / (1.0 + (-(snr - 10.0) / 2.0).exp())
            });
        }
        self.pending.drain(..used);
        out
    }

    fn frame_samples(&self) -> usize {
        ENERGY_FRAME
    }
}

#[derive(Debug, Clone)]
pub struct SpeechConfig {
    pub on: f32,
    pub off: f32,
    /// Konuşma sayılması için gereken en kısa süre (sn); tık ve öksürük elenir.
    pub min_speech: f64,
    /// Bundan kısa boşluklar aynı konuşmanın içinde sayılır (sn).
    pub min_gap: f64,
}

impl Default for SpeechConfig {
    fn default() -> Self {
        Self {
            on: 0.5,
            off: 0.35,
            min_speech: 0.25,
            min_gap: 0.1,
        }
    }
}

const EPS: f64 = 1e-6;

/// Kare olasılıklarından konuşma aralıkları çıkarır (saf).
#[derive(Debug)]
pub struct SpeechTracker {
    cfg: SpeechConfig,
    frame_secs: f64,
    frames: u64,
    /// Doğrulanmış aralıklar (başlangıç, bitiş); sonuncusu sürüyor olabilir.
    segments: VecDeque<(f64, f64)>,
    candidate: Option<(f64, f64)>,
    active: bool,
}

impl SpeechTracker {
    pub fn new(cfg: SpeechConfig, frame_samples: usize) -> Self {
        Self {
            cfg,
            frame_secs: frame_samples as f64 / SAMPLE_RATE as f64,
            frames: 0,
            segments: VecDeque::new(),
            candidate: None,
            active: false,
        }
    }

    pub fn push(&mut self, probabilities: &[f32]) {
        for &p in probabilities {
            let start = self.time();
            self.frames += 1;
            let end = self.time();
            self.active = p
                >= if self.active {
                    self.cfg.off
                } else {
                    self.cfg.on
                };
            if !self.active {
                if let Some((_, c_end)) = self.candidate {
                    if end - c_end > self.cfg.min_gap + EPS {
                        self.candidate = None;
                    }
                }
                continue;
            }
            if let Some(last) = self.segments.back_mut() {
                if start - last.1 <= self.cfg.min_gap + EPS {
                    last.1 = end;
                    continue;
                }
            }
            let c = self.candidate.get_or_insert((start, start));
            c.1 = end;
            if c.1 - c.0 >= self.cfg.min_speech - EPS {
                self.segments.push_back(*c);
                self.candidate = None;
                if self.segments.len() > 256 {
                    self.segments.pop_front();
                }
            }
        }
    }

    /// Şimdiye kadar değerlendirilen sesin sonu.
    pub fn time(&self) -> f64 {
        self.frames as f64 * self.frame_secs
    }

    /// `after` anından sonra süren ilk konuşmanın başlangıcı.
    pub fn speech_start_after(&self, after: f64) -> Option<f64> {
        self.segments
            .iter()
            .find(|(_, end)| *end > after + EPS)
            .map(|(start, _)| start.max(after))
    }

    /// `t` anında ne kadardır konuşma yok (konuşma sürüyorsa 0).
    pub fn silence_at(&self, t: f64) -> f64 {
        // Doğrulanmamış aday da konuşma olabilir: sessizliği erken ilan etme.
        if self.candidate.is_some_and(|(start, _)| start < t - EPS) {
            return 0.0;
        }
        match self.segments.iter().rev().find(|(s, _)| *s < t - EPS) {
            Some((_, end)) => (t.min(self.time()) - end).max(0.0),
            None => t,
        }
    }
}

impl SpeechTracker {
    /// `from`-`to` arasında, konuşmalar arasındaki en az `shortest` süren boşluklar.
    pub fn pauses(&self, from: f64, to: f64, shortest: f64) -> Vec<(f64, f64)> {
        let ends = self.segments.iter().map(|s| s.1);
        let starts = self.segments.iter().skip(1).map(|s| s.0);
        ends.zip(starts)
            .filter(|(a, b)| b - a >= shortest && *a > from && *b < to)
            .collect()
    }

    /// `t` anındaki sessizliğin, bugüne dek bilinen bütün uzunluğu (konuşma
    /// sürüyorsa 0). Çözüm bitene kadar geçen süre de sayılır.
    pub fn silence_around(&self, t: f64) -> f64 {
        let before = self.silence_at(t);
        if before <= 0.0 {
            return 0.0;
        }
        let later = self.segments.iter().map(|s| s.0).find(|s| *s >= t - EPS);
        let until = later
            .or(self.candidate.map(|c| c.0))
            .unwrap_or(self.time())
            .max(t);
        before + until - t
    }

    /// `from`-`to` arasında konuşulan bölümler.
    pub fn voiced(&self, from: f64, to: f64) -> Vec<(f64, f64)> {
        self.segments
            .iter()
            .map(|(a, b)| (a.max(from), b.min(to)))
            .filter(|(a, b)| b > a)
            .collect()
    }

    /// Son sözcüğü `word_end` anında bittiği sanılan bölümün son sesli anı.
    /// Tanıma modelinin sözcük zamanları birkaç yüz ms şaşabildiğinden, o
    /// civarda konuşma kesiliyorsa kesildiği an, kesilmiyorsa sözcük sonu.
    pub fn voice_end(&self, word_end: f64) -> f64 {
        const SLACK: f64 = 0.6;
        self.segments
            .iter()
            .map(|(_, end)| *end)
            .filter(|end| (end - word_end).abs() <= SLACK)
            .min_by(|a, b| (a - word_end).abs().total_cmp(&(b - word_end).abs()))
            .unwrap_or(word_end)
    }
}

/// `samples` içinde `from` örneğinden sonraki en sessiz 100 ms'nin ortası.
/// Duraklamasız uzun konuşma, en az zararla buradan kesilir.
pub fn quietest_point(samples: &[f32], from: usize) -> usize {
    let win = SAMPLE_RATE as usize / 10;
    if samples.len() < from + win {
        return samples.len();
    }
    let energy = |i: usize| samples[i..i + win].iter().map(|s| s * s).sum::<f32>();
    (from..=samples.len() - win)
        .step_by(win / 4)
        .min_by(|&a, &b| energy(a).total_cmp(&energy(b)))
        .map_or(samples.len(), |i| i + win / 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tracker() -> SpeechTracker {
        SpeechTracker::new(SpeechConfig::default(), 1600) // 0,1 sn'lik kare
    }

    #[test]
    fn click_is_not_speech() {
        let mut t = tracker();
        t.push(&[0.0, 0.0, 0.9, 0.0, 0.0, 0.0]);
        assert_eq!(t.speech_start_after(0.0), None);
    }

    #[test]
    fn speech_and_pause_are_tracked() {
        let mut t = tracker();
        t.push(&[0.0; 5]);
        t.push(&[0.9; 10]);
        assert!((t.speech_start_after(0.0).unwrap() - 0.5).abs() < 1e-6);
        assert!(t.silence_at(1.5) < 1e-6);
        t.push(&[0.0; 6]);
        assert!((t.silence_at(2.1) - 0.6).abs() < 1e-6);
        // Geçmiş bir an için de doğru yanıt verir.
        assert!((t.silence_at(1.8) - 0.3).abs() < 1e-6);
        assert!(t.silence_at(1.0) < 1e-6);
        // Çözüm sürerken uzayan sessizlik de sayılır, yeni konuşma sayılmaz.
        assert!((t.silence_around(1.8) - 0.6).abs() < 1e-6);
        t.push(&[0.9; 5]);
        assert!((t.silence_around(1.8) - 0.6).abs() < 1e-6);
        assert!(t.silence_around(2.3) < 1e-6);
        assert_eq!(t.voiced(1.0, 2.2).len(), 2);
    }

    #[test]
    fn voice_end_ignores_room_tone_and_running_speech() {
        let mut t = tracker();
        t.push(&[0.9; 10]);
        t.push(&[0.0; 20]);
        t.push(&[0.9; 30]);
        assert!((t.voice_end(1.3) - 1.0).abs() < 1e-6);
        assert_eq!(t.pauses(0.0, 6.0, 0.4).len(), 1);
        assert!(t.pauses(0.0, 6.0, 2.5).is_empty());
        // Konuşma kesilmeden süren yerde sözcüğün kendi sonu.
        assert!((t.voice_end(4.0) - 4.0).abs() < 1e-6);
    }

    #[test]
    fn unconfirmed_speech_blocks_silence() {
        let mut t = tracker();
        t.push(&[0.9; 5]);
        t.push(&[0.0; 6]);
        t.push(&[0.9]);
        assert_eq!(t.silence_at(1.2), 0.0);
    }

    #[test]
    fn energy_vad_ignores_silence_and_steady_noise() {
        let mut v = EnergyVad::default();
        assert!(v.push(&vec![0.0; 16000]).iter().all(|&p| p < 0.1));
        let noise: Vec<f32> = (0..16000 * 12)
            .map(|i| (((i * 7919) % 1000) as f32 / 1000.0 - 0.5) * 0.02)
            .collect();
        let p = v.push(&noise);
        assert!(p[p.len() - 30..].iter().all(|&p| p < 0.5));
        let speech: Vec<f32> = (0..16000).map(|i| (i as f32 * 0.1).sin() * 0.3).collect();
        assert!(v.push(&speech).iter().filter(|&&p| p > 0.5).count() > 20);
    }

    #[test]
    fn quietest_point_finds_gap() {
        let mut s = vec![0.3f32; 16000 * 3];
        s[30000..34000].fill(0.0);
        assert!((30000..34000).contains(&quietest_point(&s, 16000)));
    }
}
