//! Modellerin çalıştığı iş parçacıkları. Tanıma ve çeviri ayrı şeritlerdedir:
//! biri diğerini bekletmez. (Eski sürümde ikisi tek kilitte sıra bekliyordu.)

use std::collections::{HashSet, VecDeque};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::engine::{
    AsrContext, Cancel, Hypothesis, MtContext, Recognizer, StreamIo, TextTranslator,
};
use crate::error::{Error, Result};
use crate::live::policy::HypothesisKind;

type Reply<T> = Box<dyn FnMut(T) + Send>;

/// Akışlı tanımanın ara sonucu.
pub enum StreamUpdate {
    /// Yeni çözüm ve o ana kadar işlenen örnek sayısı.
    Hypothesis(Hypothesis, usize),
    /// Konuşma parçası bitti (hata varsa içinde).
    End(Result<()>),
}

enum AsrJob {
    Window {
        samples: Vec<f32>,
        language: Option<String>,
        context: AsrContext,
        reply: Reply<Result<Hypothesis>>,
    },
    Stream {
        audio: Receiver<Vec<f32>>,
        language: Option<String>,
        context: AsrContext,
        reply: Reply<StreamUpdate>,
    },
}

/// Tanıma şeridi: modelin tek sahibi olan iş parçacığı.
#[derive(Clone)]
pub struct AsrLane {
    jobs: Sender<AsrJob>,
    kind: HypothesisKind,
    max_window: f64,
    name: Arc<str>,
    languages: Arc<[String]>,
}

type Load = dyn Fn() -> Result<AsrLane> + Send + Sync;

/// Bir tanıma modeli: ilk kullanıldığında yüklenir, sonra bellekte kalır.
struct Route {
    languages: Vec<String>,
    name: String,
    lane: OnceLock<std::result::Result<AsrLane, String>>,
    load: Box<Load>,
}

impl Route {
    fn lane(&self) -> Result<&AsrLane> {
        self.lane
            .get_or_init(|| (self.load)().map_err(|e| e.to_string()))
            .as_ref()
            .map_err(|e| Error::Backend(e.clone()))
    }
}

/// Konuşma diline göre tanıma modeli seçer. Tek model de olabilir, her dile
/// ayrı küçük model de. Dile özel modeller, o dil seçilince yüklenir: ofis
/// bilgisayarının belleğinde yalnız kullanılanlar durur.
#[derive(Clone, Default)]
pub struct AsrRouter {
    routes: Vec<Arc<Route>>,
}

impl AsrRouter {
    pub fn single(lane: AsrLane) -> Self {
        let mut r = Self::default();
        r.add(lane);
        r
    }

    /// Yüklü, dillerini kendisi bildiren genel model.
    pub fn add(&mut self, lane: AsrLane) {
        self.routes.push(Arc::new(Route {
            languages: Vec::new(),
            name: lane.name().to_string(),
            lane: OnceLock::from(Ok(lane)),
            load: Box::new(|| Err(Error::Backend("model yüklenemedi".into()))),
        }));
    }

    /// Yalnız `languages` dilleri için, istenince yüklenecek model.
    pub fn add_lazy(
        &mut self,
        languages: Vec<String>,
        name: String,
        load: impl Fn() -> Result<AsrLane> + Send + Sync + 'static,
    ) {
        self.routes.push(Arc::new(Route {
            languages,
            name,
            lane: OnceLock::new(),
            load: Box::new(load),
        }));
    }

    fn route(&self, language: Option<&str>) -> Option<&Route> {
        let own = language.and_then(|l| {
            self.routes
                .iter()
                .find(|r| r.languages.iter().any(|x| x == l))
        });
        own.or_else(|| {
            self.routes.iter().find(|r| {
                r.languages.is_empty()
                    && r.lane().is_ok_and(|lane| {
                        language.is_none_or(|l| {
                            lane.languages.is_empty() || lane.languages.iter().any(|x| x == l)
                        })
                    })
            })
        })
        .map(Arc::as_ref)
    }

    /// Bu dil için model var mı? Modeli yüklemez.
    pub fn supports(&self, language: Option<&str>) -> bool {
        self.route(language).is_some()
    }

    /// Dile özel model varsa onu, yoksa genel modeli verir. `None` = dil
    /// algılansın; bunu yalnız genel model yapabilir.
    pub fn lane(&self, language: Option<&str>) -> Result<&AsrLane> {
        self.route(language)
            .ok_or_else(|| {
                Error::Config(match language {
                    Some(l) => format!("{l:?} dili için tanıma modeli yok"),
                    None => {
                        "konuşma dili seçilmeli: yüklü modeller dili kendisi algılamıyor".into()
                    }
                })
            })?
            .lane()
    }

    pub fn is_empty(&self) -> bool {
        self.routes.is_empty()
    }

    pub fn names(&self) -> String {
        let names: Vec<&str> = self.routes.iter().map(|r| r.name.as_str()).collect();
        names.join(", ")
    }
}

struct LaneIo<'a> {
    audio: Receiver<Vec<f32>>,
    fed: usize,
    reply: &'a mut Reply<StreamUpdate>,
}

impl StreamIo for LaneIo<'_> {
    fn next(&mut self) -> Option<Vec<f32>> {
        let mut chunk = self.audio.recv().ok()?;
        // Geride kalındıysa bekleyen her şeyi tek seferde al.
        while let Ok(more) = self.audio.try_recv() {
            chunk.extend_from_slice(&more);
        }
        self.fed += chunk.len();
        Some(chunk)
    }

    fn emit(&mut self, hypothesis: Hypothesis) {
        (self.reply)(StreamUpdate::Hypothesis(hypothesis, self.fed));
    }
}

impl AsrLane {
    pub fn spawn(mut model: Box<dyn Recognizer>) -> Self {
        let (jobs, rx) = mpsc::channel::<AsrJob>();
        let kind = model.kind();
        let max_window = model.max_window();
        let name = model.name().into();
        let languages = model.languages().into();
        std::thread::Builder::new()
            .name("cibs-tanima".into())
            .spawn(move || {
                for job in rx {
                    match job {
                        AsrJob::Window {
                            samples,
                            language,
                            context,
                            mut reply,
                        } => reply(model.transcribe(&samples, language.as_deref(), &context)),
                        AsrJob::Stream {
                            audio,
                            language,
                            context,
                            mut reply,
                        } => {
                            let mut io = LaneIo {
                                audio,
                                fed: 0,
                                reply: &mut reply,
                            };
                            let r = model.run_stream(language.as_deref(), &context, &mut io);
                            reply(StreamUpdate::End(r));
                        }
                    }
                }
            })
            .expect("iş parçacığı başlatılamadı");
        Self {
            jobs,
            kind,
            max_window,
            name,
            languages,
        }
    }

    pub fn kind(&self) -> HypothesisKind {
        self.kind
    }

    pub fn max_window(&self) -> f64 {
        self.max_window
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn window(
        &self,
        samples: Vec<f32>,
        language: Option<String>,
        context: AsrContext,
        reply: impl FnMut(Result<Hypothesis>) + Send + 'static,
    ) {
        let _ = self.jobs.send(AsrJob::Window {
            samples,
            language,
            context,
            reply: Box::new(reply),
        });
    }

    /// Sonucu bekleyen, eşzamanlı çağrı (dosya yazıya dökme).
    pub fn window_blocking(
        &self,
        samples: Vec<f32>,
        language: Option<String>,
        context: AsrContext,
    ) -> Result<Hypothesis> {
        let (tx, rx) = mpsc::channel();
        self.window(samples, language, context, move |r| {
            let _ = tx.send(r);
        });
        rx.recv()
            .unwrap_or_else(|_| Err(Error::Backend("tanıma şeridi kapandı".into())))
    }

    /// Yeni bir konuşma parçası açar; dönen kanala ses verilir, kanal
    /// kapanınca parça biter.
    pub fn stream(
        &self,
        language: Option<String>,
        context: AsrContext,
        reply: impl FnMut(StreamUpdate) + Send + 'static,
    ) -> Sender<Vec<f32>> {
        let (tx, audio) = mpsc::channel();
        let _ = self.jobs.send(AsrJob::Stream {
            audio,
            language,
            context,
            reply: Box::new(reply),
        });
        tx
    }
}

/// Bir çeviri işi.
pub struct MtJob {
    pub text: String,
    pub source: String,
    pub target: String,
    pub context: MtContext,
    /// Düzeltme çevirisi: şerit boş kalınca yapılır.
    pub late: bool,
    /// Aynı anahtarlı bekleyen taslak, yenisi gelince düşer.
    pub owner: u64,
    pub reply: Box<dyn FnOnce(Result<String>) + Send>,
}

#[derive(Default)]
struct MtQueue {
    finals: VecDeque<MtJob>,
    drafts: VecDeque<MtJob>,
    late: VecDeque<MtJob>,
    running_draft: Option<Cancel>,
    closed: bool,
}

#[derive(Default)]
struct MtShared {
    queue: Mutex<MtQueue>,
    wake: Condvar,
}

/// Desteklenen yönler sabittir; model şeritteyken de sorulabilsin. Boş kaynak
/// "bilinmiyor" demektir (dil modeli kendisi anlar).
fn supported_pairs(model: &dyn TextTranslator) -> HashSet<(String, String)> {
    let codes = || {
        crate::config::LANGUAGE_CODE_TO_NAME
            .iter()
            .map(|(code, _)| *code)
    };
    std::iter::once("")
        .chain(codes())
        .flat_map(|s| codes().map(move |t| (s, t)))
        .filter(|(s, t)| s != t && model.supports(s, t))
        .map(|(s, t)| (s.to_string(), t.to_string()))
        .collect()
}

/// Çeviri şeridi. Kesin cümleler her zaman taslaklardan önce gelir; süren
/// taslak, kesin cümle gelince yarıda bırakılır.
#[derive(Clone)]
pub struct MtLane {
    shared: Arc<MtShared>,
    pairs: Arc<HashSet<(String, String)>>,
    name: Arc<str>,
    _guard: Arc<CloseOnDrop>,
}

struct CloseOnDrop(Arc<MtShared>);

impl Drop for CloseOnDrop {
    fn drop(&mut self) {
        if let Ok(mut q) = self.0.queue.lock() {
            q.closed = true;
        }
        self.0.wake.notify_all();
    }
}

impl MtLane {
    /// Modeli `load` ile yeni iş parçacığında kurar.
    pub fn spawn<F>(load: F) -> Result<Self>
    where
        F: FnOnce() -> Result<Box<dyn TextTranslator>> + Send + 'static,
    {
        let shared = Arc::new(MtShared::default());
        let worker = shared.clone();
        let (ready, loaded) = mpsc::channel();
        std::thread::Builder::new()
            .name("cibs-ceviri".into())
            .spawn(move || {
                let mut model = match load() {
                    Ok(model) => {
                        let info = (model.name(), supported_pairs(model.as_ref()));
                        let _ = ready.send(Ok(info));
                        model
                    }
                    Err(e) => {
                        let _ = ready.send(Err(e));
                        return;
                    }
                };
                loop {
                    let (job, cancel) = {
                        let mut q = worker.queue.lock().unwrap();
                        loop {
                            q.running_draft = None;
                            if let Some(job) = q.finals.pop_front() {
                                break (job, Cancel::default());
                            }
                            if let Some(job) = q.drafts.pop_front() {
                                let cancel = Cancel::default();
                                q.running_draft = Some(cancel.clone());
                                break (job, cancel);
                            }
                            if let Some(job) = q.late.pop_front() {
                                break (job, Cancel::default());
                            }
                            if q.closed {
                                return;
                            }
                            q = worker.wake.wait(q).unwrap();
                        }
                    };
                    let r =
                        model.translate(&job.text, &job.source, &job.target, &job.context, &cancel);
                    (job.reply)(r);
                }
            })
            .expect("iş parçacığı başlatılamadı");
        let (name, pairs) = loaded
            .recv()
            .unwrap_or_else(|_| Err(Error::Backend("çeviri modeli yüklenemedi".into())))?;
        Ok(Self {
            _guard: Arc::new(CloseOnDrop(shared.clone())),
            shared,
            pairs: Arc::new(pairs),
            name: name.into(),
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn supports(&self, source: &str, target: &str) -> bool {
        self.pairs
            .contains(&(source.to_string(), target.to_string()))
    }

    pub fn submit(&self, job: MtJob) {
        let mut dropped = Vec::new();
        {
            let mut q = self.shared.queue.lock().unwrap();
            if job.context.draft {
                let mut keep = VecDeque::new();
                for old in q.drafts.drain(..) {
                    if old.owner == job.owner && old.target == job.target {
                        dropped.push(old);
                    } else {
                        keep.push_back(old);
                    }
                }
                keep.push_back(job);
                q.drafts = keep;
            } else if job.late {
                q.late.push_back(job);
            } else {
                if let Some(c) = &q.running_draft {
                    c.cancel();
                }
                q.finals.push_back(job);
            }
        }
        self.shared.wake.notify_one();
        for job in dropped {
            (job.reply)(Err(Error::Cancelled));
        }
    }

    pub fn translate_blocking(
        &self,
        text: &str,
        source: &str,
        target: &str,
        context: MtContext,
    ) -> Result<String> {
        let (tx, rx) = mpsc::channel();
        self.submit(MtJob {
            text: text.to_string(),
            source: source.to_string(),
            target: target.to_string(),
            context,
            late: false,
            owner: 0,
            reply: Box::new(move |r| {
                let _ = tx.send(r);
            }),
        });
        rx.recv()
            .unwrap_or_else(|_| Err(Error::Backend("çeviri şeridi kapandı".into())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::scripted::EchoTranslator;
    use std::time::Duration;

    fn job(text: &str, draft: bool, tx: &Sender<String>) -> MtJob {
        let tx = tx.clone();
        let label = text.to_string();
        MtJob {
            text: text.into(),
            source: "tr".into(),
            target: "en".into(),
            context: MtContext {
                draft,
                ..Default::default()
            },
            late: false,
            owner: 1,
            reply: Box::new(move |r| {
                let _ = tx.send(match r {
                    Ok(t) => t,
                    Err(_) => format!("iptal {label}"),
                });
            }),
        }
    }

    #[test]
    fn final_preempts_drafts_and_newer_draft_replaces_older() {
        let lane = MtLane::spawn(|| {
            Ok(Box::new(EchoTranslator {
                delay: Duration::from_millis(60),
            }))
        })
        .unwrap();
        let (tx, rx) = mpsc::channel();
        lane.submit(job("taslak1", true, &tx));
        std::thread::sleep(Duration::from_millis(15));
        lane.submit(job("taslak2", true, &tx));
        lane.submit(job("taslak3", true, &tx));
        lane.submit(job("kesin", false, &tx));
        let got: Vec<String> = (0..4)
            .map(|_| rx.recv_timeout(Duration::from_secs(5)).unwrap())
            .collect();
        assert_eq!(got[0], "iptal taslak2");
        assert_eq!(got[1], "iptal taslak1");
        assert_eq!(got[2], "[en] kesin");
        assert_eq!(got[3], "[en] taslak3");
    }
}
