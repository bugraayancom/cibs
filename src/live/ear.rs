//! İkinci dinleyiş: biten Türkçe cümleyi bir kez daha dinleyen iki modelin iş
//! parçacığı. Canlı işin önüne geçmez: belleğin az olduğu bilgisayarda
//! modeller yüklenmez, yavaş kalıyorsa cümle atlanır.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::audio::SAMPLE_RATE;
use crate::error::Result;
use crate::live::event::SecondPass;
use crate::live::knownnames::KnownNames;
use crate::live::secondpass::WordList;
use crate::live::text::Word;

/// Boş bellek (modellerin kendi payı dâhil) bundan azsa ikinci dinleyiş
/// kapalıdır.
pub const LEAST_FREE_MEMORY: u64 = 2 << 30;
/// Yüklü modellerin belleği.
const OWN_MEMORY: u64 = 600 << 20;
/// Bellek yetmeyince bu kadar sonra yeniden bakılır.
const MEMORY_RETRY: Duration = Duration::from_secs(60);
/// Bir cümle bundan uzun sürecekse başlanmaz (sn).
const LONGEST_RUN: f64 = 6.0;

/// Aynı cümleyi baştan dinleyen iki modelin yazdıkları.
#[derive(Debug, Clone, Default)]
pub struct Heard {
    pub first: Vec<Word>,
    /// Büyük harfleri ve noktalamayı da yazan model.
    pub second: Vec<Word>,
}

/// Cümleyi yeniden dinleyen model çifti. Başka modeller de takılabilir.
pub trait Listeners: Send {
    fn hear(&mut self, samples: &[f32]) -> Result<Heard>;
}

type Reply = Box<dyn FnOnce(std::result::Result<Heard, SecondPass>) + Send>;

enum Job {
    WarmUp,
    Listen(Vec<f32>, Reply),
}

#[derive(Default)]
struct Shared {
    /// Sırada ve süren cümleler.
    waiting: AtomicUsize,
    /// Bir saniyelik sesin aldığı süre; ölçülmediyse 0.
    rate: Mutex<f64>,
    memory_short: Mutex<Option<Instant>>,
}

/// Oturumlar arasında ortaktır.
#[derive(Clone)]
pub struct SecondEar {
    /// Yoksa dinleyen modeller kurulu değildir; yalnız sözcük listeleri kullanılır.
    jobs: Option<Sender<Job>>,
    shared: Arc<Shared>,
    pub words: Arc<WordList>,
    /// Listesiz düzeltilecek yabancı adlar; dosyası yoksa boş.
    pub known: Arc<KnownNames>,
}

impl SecondEar {
    pub fn with_known(mut self, known: KnownNames) -> Self {
        self.known = Arc::new(known);
        self
    }

    /// Dinleyen modeller olmadan: sözcük ve ad listeleri yine işe yarar.
    pub fn lists_only(words: WordList) -> Self {
        Self::new(None, Arc::default(), words)
    }

    fn new(jobs: Option<Sender<Job>>, shared: Arc<Shared>, words: WordList) -> Self {
        Self {
            jobs,
            shared,
            words: Arc::new(words),
            known: Arc::default(),
        }
    }

    /// `free_memory`: bilgisayarın boş belleği (bayt), bilinmiyorsa `None`.
    pub fn spawn(
        words: WordList,
        load: impl Fn() -> Result<Box<dyn Listeners>> + Send + 'static,
        free_memory: impl Fn() -> Option<u64> + Send + 'static,
    ) -> Self {
        let (jobs, rx) = mpsc::channel::<Job>();
        let shared = Arc::<Shared>::default();
        let worker = shared.clone();
        std::thread::Builder::new()
            .name("cibs-ikinci".into())
            .spawn(move || {
                let mut model: Option<Box<dyn Listeners>> = None;
                // Açılamayan model her cümlede yeniden denenmez: her deneme saniyeler alır.
                let mut broken = false;
                for job in rx {
                    let own = if model.is_some() { OWN_MEMORY } else { 0 };
                    let short = free_memory().is_some_and(|f| f + own < LEAST_FREE_MEMORY);
                    let before = std::mem::replace(
                        &mut *worker.memory_short.lock().unwrap(),
                        short.then(Instant::now),
                    );
                    if short {
                        if before.is_none() {
                            tracing::warn!("boş bellek 2 GB'ın altında: ikinci dinleyiş kapalı");
                        }
                        model = None;
                    } else if model.is_none() && !broken {
                        match load() {
                            Ok(m) => model = Some(m),
                            Err(e) => {
                                broken = true;
                                tracing::error!(error = %e, "ikinci dinleyiş modelleri açılamadı")
                            }
                        }
                    }
                    let Job::Listen(samples, reply) = job else {
                        continue;
                    };
                    let answer = match &mut model {
                        None if short => Err(SecondPass::NoMemory),
                        None => Err(SecondPass::Failed),
                        Some(m) => {
                            let started = Instant::now();
                            let heard = m.hear(&samples);
                            let secs = samples.len() as f64 / SAMPLE_RATE as f64;
                            let rate = started.elapsed().as_secs_f64() / secs.max(1.0);
                            let mut known = worker.rate.lock().unwrap();
                            *known = if *known > 0.0 {
                                (*known + rate) / 2.0
                            } else {
                                rate
                            };
                            heard.map_err(|e| {
                                tracing::warn!(error = %e, "ikinci dinleyiş yapılamadı");
                                SecondPass::Failed
                            })
                        }
                    };
                    worker.waiting.fetch_sub(1, Ordering::SeqCst);
                    reply(answer);
                }
            })
            .expect("iş parçacığı başlatılamadı");
        Self::new(Some(jobs), shared, words)
    }

    /// Modelleri, ilk cümleyi beklemeden yükletir.
    pub fn warm_up(&self) {
        if let Some(jobs) = &self.jobs {
            let _ = jobs.send(Job::WarmUp);
        }
    }

    /// `secs` süren cümle dinlenmeli mi; dinlenmeyecekse neden?
    pub fn judge(&self, secs: f64) -> SecondPass {
        if self.jobs.is_none() {
            return SecondPass::Off;
        }
        let short = *self.shared.memory_short.lock().unwrap();
        if short.is_some_and(|t| t.elapsed() < MEMORY_RETRY) {
            return SecondPass::NoMemory;
        }
        let ahead = self.shared.waiting.load(Ordering::SeqCst);
        let mut rate = self.shared.rate.lock().unwrap();
        if ahead > 1 || *rate * secs * (ahead + 1) as f64 > LONGEST_RUN {
            // Tahmin eskir: geçici bir yavaşlık ikinci kulağı hep kapatmasın.
            *rate *= 0.9;
            return SecondPass::Busy;
        }
        SecondPass::Waiting
    }

    pub fn listen(
        &self,
        samples: Vec<f32>,
        reply: impl FnOnce(std::result::Result<Heard, SecondPass>) + Send + 'static,
    ) {
        let Some(jobs) = &self.jobs else {
            return reply(Err(SecondPass::Off));
        };
        self.shared.waiting.fetch_add(1, Ordering::SeqCst);
        let _ = jobs.send(Job::Listen(samples, Box::new(reply)));
    }
}

/// Bilgisayarın şu an kullanılabilir belleği (bayt).
#[cfg(feature = "cpu")]
pub fn free_memory() -> Option<u64> {
    let mut system = sysinfo::System::new().ok()?;
    system.refresh_memory();
    Some(system.available_memory()).filter(|m| *m > 0)
}
