//! Oturum saati. Dosyadan canlı deneme iki türlü yapılır:
//!
//! * **gerçek**: ses gerçekten konuşma hızında beklenir;
//! * **benzetim**: hiçbir iş yapılmayan bekleme süreleri atlanır, hesap
//!   süreleri aynen sayılır. Tanıma ve çeviri yine aynı anda, ayrı iş
//!   parçacıklarında çalıştığı için birbirini yavaşlatmaları da ölçülür.

use std::time::{Duration, Instant};

#[derive(Debug)]
pub struct Clock {
    origin: Instant,
    skipped: f64,
    simulated: bool,
}

impl Clock {
    pub fn real() -> Self {
        Self {
            origin: Instant::now(),
            skipped: 0.0,
            simulated: false,
        }
    }

    pub fn simulated() -> Self {
        Self {
            simulated: true,
            ..Self::real()
        }
    }

    /// Oturum başından beri geçen süre (sn).
    pub fn now(&self) -> f64 {
        self.origin.elapsed().as_secs_f64() + self.skipped
    }

    /// `t` anına kadar beklenecek gerçek süre. Benzetimde, hiçbir iş
    /// sürmüyorsa saat ileri alınır ve sıfır döner.
    pub fn wait_until(&mut self, t: f64, busy: bool) -> Duration {
        let left = t - self.now();
        if left <= 0.0 {
            return Duration::ZERO;
        }
        if self.simulated && !busy {
            self.skipped += left;
            return Duration::ZERO;
        }
        Duration::from_secs_f64(left)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simulated_clock_skips_only_idle_time() {
        let mut c = Clock::simulated();
        assert_eq!(c.wait_until(100.0, false), Duration::ZERO);
        assert!(c.now() >= 100.0 && c.now() < 101.0);
        assert!(c.wait_until(105.0, true) > Duration::from_secs(3));
    }

    #[test]
    fn real_clock_never_skips() {
        let mut c = Clock::real();
        assert!(c.wait_until(5.0, false) > Duration::from_secs(4));
    }
}
