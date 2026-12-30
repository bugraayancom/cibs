//! Canlı oturum: gelen sesi dinler, tanıma ve çeviri şeritlerine iş verir,
//! dönen sonuçlardan olay üretir. Kendisi model çalıştırmaz.

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::clock::Clock;
use super::decimals;
use super::draft::{DraftConfig, DraftGate};
use super::ear::{Heard, SecondEar};
use super::event::{EventKind, LiveEvent, SecondPass};
use super::lanes::{AsrLane, AsrRouter, MtJob, MtLane, StreamUpdate};
use super::misheard;
use super::numex;
use super::persons;
use super::policy::{CommitPolicy, HypothesisKind, Observation, PolicyConfig, Sentence};
use super::secondpass::{self, NameList};
use super::text::{join_words, Word};
use super::understood::{doubtful, understood, Understanding};
use super::vad::{quietest_point, SpeechConfig, SpeechTracker, Vad};
use super::vote;
use crate::audio::SAMPLE_RATE;
use crate::engine::{AsrContext, Hypothesis, MtContext};
use crate::error::{Error, Result};
use crate::glossary::Glossary;

/// Bir oturumun kullandığı motorlar. Şeritler oturumlar arasında ortaktır.
#[derive(Clone)]
pub struct Engines {
    pub asr: AsrRouter,
    /// Kesin çeviri.
    pub mt: Option<MtLane>,
    /// Taslaklar için ayrı, hızlı çevirmen; yoksa `mt` ikisini de yapar.
    pub draft_mt: Option<MtLane>,
    /// Biten Türkçe cümleleri yeniden dinleyen model.
    pub second: Option<SecondEar>,
    pub vad: Arc<dyn Fn() -> Box<dyn Vad> + Send + Sync>,
    pub glossary: Arc<Glossary>,
}

impl Engines {
    /// Bu diller için gereken modelleri belleğe alır; yoksa ilk cümle modelin
    /// yüklenmesini bekler.
    pub fn warm_up(&self, language: Option<&str>, targets: &[String]) {
        if self.asr.supports(language) {
            let _ = self.asr.lane(language);
        }
        if let (Some("tr"), Some(ear)) = (language, &self.second) {
            ear.warm_up();
        }
        let Some(source) = language else { return };
        for target in targets.iter().filter(|t| *t != source) {
            for lane in self.draft_mt.iter().chain(&self.mt) {
                if lane.supports(source, target) {
                    let _ = lane.translate_blocking("1.", source, target, MtContext::default());
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct SessionConfig {
    /// Konuşma dili kodu; `None` = model algılasın (destekliyorsa).
    pub language: Option<String>,
    pub targets: Vec<String>,
    /// Cümle bitmeden taslak çeviri göster.
    pub drafts: bool,
    pub draft: DraftConfig,
    /// Toplantının adları ve terimleri; biçim: [`Glossary::with_names`].
    pub names: String,
    pub policy: PolicyConfig,
    pub speech: SpeechConfig,
    /// Pencereli modellerde iki çözüm arasındaki en az yeni ses (sn).
    pub step: f64,
    /// Pencereli modelin ara çözümlere ayırabileceği işlemci payı: çözüm
    /// uzadıkça (uzun cümle, yavaş ya da meşgul bilgisayar) ara çözümler
    /// seyrekleşir. Duraklamadaki çözüm beklemez.
    pub decode_share: f64,
    /// Ara çözümler ne kadar pahalı olursa olsun en geç bu kadar sesten sonra
    /// yenilenir (sn).
    pub longest_step: f64,
    /// Canlı tanıma, geçen sürenin bundan çoğunu alıyorsa ikinci dinleyişe
    /// yer yoktur.
    pub busy_share: f64,
    /// İkinci dinleyiş, cümle bittikten bu kadar sonra hâlâ başlayamadıysa
    /// atlanır (sn).
    pub second_wait: f64,
    /// Konuşma başlangıcından önce alınan pay (sn).
    pub preroll: f64,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            language: None,
            targets: Vec::new(),
            drafts: true,
            draft: DraftConfig::default(),
            names: String::new(),
            policy: PolicyConfig::default(),
            speech: SpeechConfig::default(),
            step: 0.6,
            decode_share: 0.45,
            longest_step: 4.0,
            busy_share: 0.5,
            second_wait: 5.0,
            preroll: 0.4,
        }
    }
}

/// Çeviri isteğinin türü.
#[derive(Clone, Copy, PartialEq)]
enum MtKind {
    Draft,
    Final,
    /// İkinci dinleyişle değişen satır.
    Correction,
}

/// Oturuma gelen her şey tek kanaldan geçer.
pub enum Msg {
    /// 16 kHz tek kanallı ses.
    Audio(Vec<f32>),
    /// Hedef diller değişti (yeni dinleyici geldi ya da ayrıldı).
    Targets(Vec<String>),
    /// Konuşma dili değişti; sonraki konuşma parçasından itibaren geçerli.
    Language(Option<String>),
    /// Toplantının ad ve terim listesi değişti.
    Names(String),
    /// Ses bitti: kalanı işle ve kapan.
    Stop,
    #[doc(hidden)]
    Window {
        utterance: u64,
        start: f64,
        flush: bool,
        result: Result<Hypothesis>,
    },
    #[doc(hidden)]
    Stream {
        utterance: u64,
        update: StreamUpdate,
    },
    #[doc(hidden)]
    Translated {
        seg: usize,
        target: String,
        draft: bool,
        result: Result<String>,
    },
    #[doc(hidden)]
    Reheard {
        seg: usize,
        result: std::result::Result<Heard, SecondPass>,
    },
    #[doc(hidden)]
    Retranslated {
        seg: usize,
        target: String,
        result: Result<String>,
    },
}

/// Bundan kısa ses (sn) söz sayılmaz.
const LEAST_VOICE: f64 = 0.1;

/// Süren konuşma parçası (iki uzun sessizlik arası).
struct Utterance {
    id: u64,
    lane: AsrLane,
    /// Parçanın (pencereli modelde pencerenin) başladığı örnek.
    start: usize,
    /// Akışlı model: ses kanalı, verilen ve işlenmiş örnek sayıları.
    stream: Option<Sender<Vec<f32>>>,
    fed: usize,
    processed: usize,
    /// Pencereli model: süren çözüm var mı, son çözümün kapsadığı örnek.
    decoding: bool,
    decoded_to: usize,
    /// Son çözümün getirdiği yeni ses (sn).
    fresh: f64,
    /// Son çözümden sonra kurala bildirilen sessizlik (sn).
    pause_told: f64,
    /// Süren çözümün başladığı an; son çözümün süresi ve penceresi (sn).
    started: Instant,
    took: f64,
    window: f64,
    /// Açık cümlenin ardından duraklandı; konuşma yeniden başladıysa o an.
    paused: bool,
    resumed: Option<f64>,
    /// Süren çözüm, bitmeyen satırı duraklamada kapatmak için.
    /// (yüklemden sonra diye seçildiyse `true`).
    cut: Option<bool>,
    /// Yeniden çözülünce yüklemle bitmediği görülen duraklamalar (sn).
    refused: Vec<f64>,
    /// Parça bitti, son sonuç bekleniyor.
    ending: bool,
    last: Hypothesis,
}

/// Kapanmış ama çevirisi bekleyen cümle.
struct Pending {
    src: String,
    lang: String,
    t_voice: f64,
    waiting: usize,
    tr: BTreeMap<String, String>,
    second_pass: Option<SecondPass>,
    doubt: bool,
    doubtful: Vec<String>,
}

/// İkinci kez dinlenecek (ya da dinlenen) cümle ve ekrandaki hâli.
struct Rehearing {
    seg: usize,
    src: String,
    lang: String,
    t_voice: f64,
    tr: BTreeMap<String, String>,
    /// Söylenen ondalık ayraç kaybolmuş olabilir mi?
    doubt: bool,
    /// Yanlış duyulmuş olabilecek sözcükler.
    doubtful: Vec<String>,
    live: Vec<Word>,
    samples: Vec<f32>,
    closed_at: f64,
    /// Düzeltilmiş metin ve gelen çevirileri; beklenen çeviri sayısı.
    fixed: String,
    fixed_tr: BTreeMap<String, String>,
    waiting: usize,
}

pub struct LiveSession {
    engines: Engines,
    cfg: SessionConfig,
    pub clock: Clock,
    tx: Sender<Msg>,
    rx: Receiver<Msg>,
    events: VecDeque<LiveEvent>,

    vad: Box<dyn Vad>,
    tracker: SpeechTracker,
    policy: CommitPolicy,

    /// Son sesler; `audio[0]` oturumun `audio_base` numaralı örneğidir.
    audio: Vec<f32>,
    audio_base: usize,
    /// Bundan önceki konuşma işlendi.
    done_until: f64,
    utterance: Option<Utterance>,
    /// Kanalı kapatılmış ama son sonucu gelmemiş akış parçaları.
    draining: Vec<(u64, usize, Hypothesis)>,
    next_utterance: u64,

    owner: u64,
    next_seg: usize,
    open_src: String,
    open_stable: usize,
    open_tr: BTreeMap<String, String>,
    gate: DraftGate,
    /// Açık cümlenin en son çevrilmeye değer bulunan bölümü.
    draft_text: String,
    /// Süren taslak çeviriler: hedef → kaynak metin.
    draft_running: BTreeMap<String, String>,
    /// Hedef → en son istenen kaynak metin.
    draft_asked: BTreeMap<String, String>,
    glossary: Arc<Glossary>,
    pending: BTreeMap<usize, Pending>,
    /// İkinci dinleyiş sırası ve şu an dinlenen ya da çevrilen cümle.
    rehearings: VecDeque<Rehearing>,
    rehearing: Option<Rehearing>,
    /// Canlı tanımanın aldığı süre payı (yumuşatılmış).
    live_share: f64,
    understanding: Understanding,
    history: VecDeque<(String, BTreeMap<String, String>)>,
    detected: Option<String>,
    stopping: bool,
    pub error: Option<Error>,
}

fn secs(samples: usize) -> f64 {
    samples as f64 / SAMPLE_RATE as f64
}

fn samples(secs: f64) -> usize {
    (secs.max(0.0) * SAMPLE_RATE as f64) as usize
}

impl LiveSession {
    pub fn new(engines: Engines, cfg: SessionConfig, clock: Clock) -> Self {
        static OWNER: AtomicU64 = AtomicU64::new(1);
        let (tx, rx) = mpsc::channel();
        let vad = (engines.vad)();
        Self {
            glossary: Arc::new(engines.glossary.with_names(&cfg.names)),
            tracker: SpeechTracker::new(cfg.speech.clone(), vad.frame_samples()),
            policy: CommitPolicy::new(cfg.policy.clone()),
            vad,
            engines,
            cfg,
            clock,
            tx,
            rx,
            events: VecDeque::new(),
            audio: Vec::new(),
            audio_base: 0,
            done_until: 0.0,
            utterance: None,
            draining: Vec::new(),
            next_utterance: 0,
            owner: OWNER.fetch_add(1, Ordering::Relaxed),
            next_seg: 0,
            open_src: String::new(),
            open_stable: 0,
            open_tr: BTreeMap::new(),
            gate: DraftGate::default(),
            draft_text: String::new(),
            draft_running: BTreeMap::new(),
            draft_asked: BTreeMap::new(),
            pending: BTreeMap::new(),
            rehearings: VecDeque::new(),
            rehearing: None,
            live_share: 0.0,
            understanding: Understanding::default(),
            history: VecDeque::new(),
            detected: None,
            stopping: false,
            error: None,
        }
    }

    /// Oturuma ileti göndermek için (başka iş parçacıklarından).
    pub fn sender(&self) -> Sender<Msg> {
        self.tx.clone()
    }

    /// Seçilen dillerin modellerini, oturumu bekletmeden yükletir.
    fn warm_up(&self) {
        let engines = self.engines.clone();
        let (language, targets) = (self.cfg.language.clone(), self.cfg.targets.clone());
        std::thread::spawn(move || engines.warm_up(language.as_deref(), &targets));
    }

    /// Şimdiye kadar alınan ses (sn).
    pub fn received(&self) -> f64 {
        secs(self.received_samples())
    }

    fn received_samples(&self) -> usize {
        self.audio_base + self.audio.len()
    }

    /// Şeritlerde süren ya da bekleyen iş var mı?
    pub fn busy(&self) -> bool {
        !self.pending.is_empty()
            || !self.draft_running.is_empty()
            || !self.draining.is_empty()
            || !self.rehearings.is_empty()
            || self.rehearing.is_some()
            || self
                .utterance
                .as_ref()
                .is_some_and(|u| u.decoding || u.processed < u.fed)
    }

    /// Durdurma istendi ve yapılacak iş kalmadı.
    pub fn finished(&self) -> bool {
        self.stopping && self.utterance.is_none() && !self.busy()
    }

    /// En çok `wait` kadar bekleyip gelen iletiyi işler.
    pub fn pump(&mut self, wait: Duration) {
        match self.rx.recv_timeout(wait) {
            Ok(msg) => self.handle(msg),
            Err(RecvTimeoutError::Timeout | RecvTimeoutError::Disconnected) => {}
        }
        while let Ok(msg) = self.rx.try_recv() {
            self.handle(msg);
        }
    }

    pub fn take_events(&mut self) -> impl Iterator<Item = LiveEvent> + '_ {
        self.events.drain(..)
    }

    pub fn handle(&mut self, msg: Msg) {
        match msg {
            Msg::Audio(samples) => self.push_audio(&samples),
            Msg::Targets(targets) => {
                self.open_tr.retain(|t, _| targets.contains(t));
                self.draft_asked.retain(|t, _| targets.contains(t));
                self.cfg.targets = targets;
                self.warm_up();
                self.request_drafts();
            }
            Msg::Language(language) => {
                self.cfg.language = language;
                self.warm_up();
            }
            Msg::Names(names) => {
                self.glossary = Arc::new(self.engines.glossary.with_names(&names));
            }
            Msg::Stop => self.stopping = true,
            Msg::Window {
                utterance,
                start,
                flush,
                result,
            } => self.on_window(utterance, start, flush, result),
            Msg::Stream { utterance, update } => self.on_stream(utterance, update),
            Msg::Translated {
                seg,
                target,
                draft,
                result,
            } => self.on_translated(seg, target, draft, result),
            Msg::Reheard { seg, result } => self.on_reheard(seg, result),
            Msg::Retranslated {
                seg,
                target,
                result,
            } => self.on_retranslated(seg, target, result),
        }
        self.drive();
    }

    fn push_audio(&mut self, new: &[f32]) {
        if self.stopping {
            return;
        }
        self.audio.extend_from_slice(new);
        let probabilities = self.vad.push(new);
        self.tracker.push(&probabilities);
    }

    fn slice(&self, from: usize, to: usize) -> Vec<f32> {
        let a = from.saturating_sub(self.audio_base).min(self.audio.len());
        let b = to
            .saturating_sub(self.audio_base)
            .clamp(a, self.audio.len());
        self.audio[a..b].to_vec()
    }

    /// Duruma bakıp gereken işleri başlatır.
    fn drive(&mut self) {
        if self.utterance.is_none() {
            if let Some(start) = self.tracker.speech_start_after(self.done_until) {
                let from = (start - self.cfg.preroll).max(self.done_until);
                self.begin(samples(from));
            }
        }
        if let Some(mut u) = self.utterance.take() {
            let keep = match u.lane.kind() {
                HypothesisKind::Append => self.drive_stream(&mut u),
                HypothesisKind::Window => self.drive_window(&mut u),
            };
            if keep {
                self.utterance = Some(u);
            }
        }
        self.drop_old_audio();
        self.rehear();
    }

    fn drop_old_audio(&mut self) {
        let needed = match &self.utterance {
            Some(u) if u.stream.is_some() => u.start + u.fed,
            Some(u) => u.start,
            None => samples(self.done_until),
        };
        // Konuşma beklerken yalnız ön pay kadar ses tutulur.
        let recent = self
            .received_samples()
            .saturating_sub(samples(self.cfg.preroll + 1.0));
        let from = if self.utterance.is_some() {
            needed
        } else {
            needed.max(recent)
        };
        let n = from.saturating_sub(self.audio_base).min(self.audio.len());
        if n > SAMPLE_RATE as usize {
            self.audio.drain(..n);
            self.audio_base += n;
        }
    }

    fn asr_context(&self) -> AsrContext {
        let mut previous = String::new();
        for (src, _) in self.history.iter().rev().take(2).rev() {
            if !previous.is_empty() {
                previous.push(' ');
            }
            previous.push_str(src);
        }
        AsrContext {
            previous,
            terms: self
                .cfg
                .language
                .as_deref()
                .map(|l| self.glossary.spellings(l))
                .unwrap_or_default(),
        }
    }

    fn begin(&mut self, start: usize) {
        let lane = match self.engines.asr.lane(self.cfg.language.as_deref()) {
            Ok(lane) => lane.clone(),
            Err(e) => {
                self.fail(e);
                self.done_until = self.received();
                return;
            }
        };
        let id = self.next_utterance;
        self.next_utterance += 1;
        let stream = (lane.kind() == HypothesisKind::Append).then(|| {
            let tx = self.tx.clone();
            lane.stream(
                self.cfg.language.clone(),
                self.asr_context(),
                move |update| {
                    let _ = tx.send(Msg::Stream {
                        utterance: id,
                        update,
                    });
                },
            )
        });
        self.utterance = Some(Utterance {
            id,
            lane,
            start,
            stream,
            fed: 0,
            processed: 0,
            decoding: false,
            decoded_to: start,
            fresh: 0.0,
            pause_told: 0.0,
            started: Instant::now(),
            took: 0.0,
            window: 1.0,
            paused: false,
            resumed: None,
            cut: None,
            refused: Vec::new(),
            ending: false,
            last: Hypothesis::default(),
        });
    }

    /// Konuşma bitti mi: uzun sessizlik ya da ses akışının sonu.
    fn over(&self) -> bool {
        self.stopping
            || self.tracker.silence_at(self.tracker.time()) >= self.cfg.policy.force_silence
    }

    fn drive_stream(&mut self, u: &mut Utterance) -> bool {
        let from = u.start + u.fed;
        let to = self.received_samples();
        if to > from {
            let chunk = self.slice(from, to);
            u.fed += chunk.len();
            if let Some(stream) = &u.stream {
                let _ = stream.send(chunk);
            }
        }
        if !self.over() {
            return true;
        }
        // Kanal kapanınca model son sözcükleri verir (Msg::Stream End).
        u.stream = None;
        self.done_until = secs(u.start + u.fed);
        self.draining
            .push((u.id, u.start, std::mem::take(&mut u.last)));
        false
    }

    fn drive_window(&mut self, u: &mut Utterance) -> bool {
        if u.decoding || u.ending {
            return true;
        }
        let end = self.received_samples();
        let now = secs(end);
        let silence = self.tracker.silence_at(self.tracker.time());
        let speech_end = samples((now - silence).max(0.0));
        let settled_at = speech_end + samples(self.cfg.policy.hold_tail + 0.05);

        // Cümle kapandı, ardından ses gelmedi: kalan gürültüyü çözmek "Thank
        // you very much." gibi hiç söylenmemiş satırlar üretir.
        let new_voice = self.tracker.voiced(secs(u.decoded_to), now);
        let new_voice: f64 = new_voice.iter().map(|(a, b)| b - a).sum();
        if silence > 0.0
            && u.decoded_to > u.start
            && !self.policy.is_open()
            && new_voice < LEAST_VOICE
        {
            u.decoded_to = end;
        }

        if self.over() {
            let covered = u.decoded_to >= settled_at.min(end) || end < u.start + samples(0.1);
            if covered && !self.policy.has_unsettled_tail() {
                // Son çözüm bütün konuşmayı kapsıyordu; sessizliği bir daha
                // çözmek uydurma metin riski taşır.
                let rest = Hypothesis {
                    covered: now - secs(u.start),
                    ..Hypothesis::default()
                };
                self.observe(&rest, secs(u.start), HypothesisKind::Window, true);
                self.done_until = now;
                return false;
            }
            u.ending = true;
            self.decode(u, end.min(speech_end + samples(0.6)), true);
            return true;
        }
        let max = samples(u.lane.max_window());
        if end - u.start >= max {
            // Duraksız uzun konuşma: penceredeki en sessiz yerden kes.
            let audio = self.slice(u.start, end);
            let cut = u.start + quietest_point(&audio, audio.len() * 6 / 10);
            self.decode(u, cut, true);
            return true;
        }
        if let Some((cut, verb)) = self.overdue(secs(u.start), now, &u.refused) {
            let cut = samples(cut);
            // Model duraklamada cümleyi bitirmedi, konuşma sürdü: sesi oraya
            // kadar yeniden çöz ve satırı kapat.
            if cut > u.start + samples(1.0) && cut < u.decoded_to {
                u.cut = Some(verb);
                self.decode(u, cut, true);
                return true;
            }
        }
        let fresh = end.saturating_sub(u.decoded_to);
        let quiet = silence > self.cfg.policy.hold_tail;
        if !quiet && std::mem::take(&mut u.paused) {
            u.resumed = Some(now);
        }
        // Duraklamadan sonraki ilk sözcükler, önceki cümlenin bitip bitmediğini
        // gösterir: o çözüm sırasını beklemez.
        let context = self.cfg.policy.context;
        let verdict = u.resumed.is_some_and(|t| now >= t + context);
        // Cümle kapanınca pencere kısalır, çözüm de ucuzlar.
        let expected = u.took * (secs(end - u.start) / u.window).min(1.0);
        let interval = self
            .cfg
            .step
            .max(expected / self.cfg.decode_share)
            .min(self.cfg.longest_step);
        let due = if quiet {
            // Duraklama: sessizliği kapsayan bir çözüm yeter, tekrarı gereksiz.
            u.decoded_to < settled_at && end >= settled_at
        } else {
            verdict || (fresh >= samples(interval) && end - u.start >= samples(1.0))
        };
        if due {
            self.decode(u, end, false);
        } else if quiet
            && u.decoded_to >= settled_at
            && [
                self.cfg.policy.doubtful_silence,
                self.cfg.policy.plain_silence,
            ]
            .iter()
            .any(|&step| silence >= step && u.pause_told < step)
        {
            // Yeni ses yok, yalnız sessizlik uzadı: çözmeden kurala bildir.
            u.pause_told = silence;
            let start = secs(u.start);
            let rest = Hypothesis {
                covered: now - start,
                timed: true,
                ..Hypothesis::default()
            };
            if let Some(t) = self.observe(&rest, start, HypothesisKind::Window, false) {
                u.start = samples(t).clamp(u.start, u.decoded_to);
            }
        }
        true
    }

    fn decode(&mut self, u: &mut Utterance, to: usize, flush: bool) {
        let audio = self.slice(u.start, to);
        let (tx, utterance, start) = (self.tx.clone(), u.id, secs(u.start));
        u.decoding = true;
        u.started = Instant::now();
        u.pause_told = 0.0;
        u.resumed = None;
        u.fresh = secs(to.saturating_sub(u.decoded_to));
        u.decoded_to = to;
        u.lane.window(
            audio,
            self.cfg.language.clone(),
            self.asr_context(),
            move |result| {
                let _ = tx.send(Msg::Window {
                    utterance,
                    start,
                    flush,
                    result,
                });
            },
        );
    }

    fn fail(&mut self, e: Error) {
        tracing::error!(error = %e, "tanıma hatası");
        self.error.get_or_insert(e);
    }

    fn on_window(&mut self, id: u64, start: f64, flush: bool, result: Result<Hypothesis>) {
        let Some(mut u) = self.utterance.take().filter(|u| u.id == id) else {
            return;
        };
        u.decoding = false;
        tracing::debug!(
            start,
            to = secs(u.decoded_to),
            now = self.received(),
            took = u.started.elapsed().as_secs_f64(),
            flush,
            "pencere çözüldü"
        );
        u.took = u.started.elapsed().as_secs_f64();
        u.window = (secs(u.decoded_to) - start).max(1.0);
        let share = u.took / u.fresh.max(self.cfg.step);
        self.live_share += 0.3 * (share - self.live_share);
        let hyp = match result {
            Ok(h) => h,
            Err(e) => {
                self.fail(e);
                Hypothesis {
                    covered: secs(u.decoded_to) - start,
                    ..Hypothesis::default()
                }
            }
        };
        if let Some(verb) = u.cut.take().filter(|_| !hyp.words.is_empty()) {
            // Sözcük zamanları tahmindir: ses oraya kadar çözülünce sonda
            // yüklem yoksa duraklama cümlenin içindedir.
            let last = hyp.words.last().map_or("", |w| w.text.as_str());
            if verb && !(self.predicate())(last, "") {
                u.refused.push(secs(u.decoded_to));
                self.utterance = Some(u);
                return;
            }
            self.policy.forget_open();
        }
        let trim = self.observe(&hyp, start, HypothesisKind::Window, flush);
        if let Some(t) = trim {
            u.start = samples(t).clamp(u.start, u.decoded_to);
        }
        if flush {
            u.start = u.decoded_to;
            self.done_until = secs(u.decoded_to);
        }
        let quiet = self.tracker.silence_at(secs(u.decoded_to)) > self.cfg.policy.hold_tail;
        u.paused = quiet && self.policy.is_open();
        if !u.ending {
            self.utterance = Some(u);
        }
    }

    fn on_stream(&mut self, id: u64, update: StreamUpdate) {
        match update {
            StreamUpdate::Hypothesis(hyp, fed) => {
                let start = if let Some(u) = self.utterance.as_mut().filter(|u| u.id == id) {
                    u.processed = fed;
                    u.last = hyp.clone();
                    u.start
                } else if let Some(d) = self.draining.iter_mut().find(|d| d.0 == id) {
                    d.2 = hyp.clone();
                    d.1
                } else {
                    return;
                };
                self.observe(&hyp, secs(start), HypothesisKind::Append, false);
            }
            StreamUpdate::End(result) => {
                if let Err(e) = result {
                    self.fail(e);
                }
                if let Some(i) = self.draining.iter().position(|d| d.0 == id) {
                    let (_, start, last) = self.draining.remove(i);
                    self.observe(&last, secs(start), HypothesisKind::Append, true);
                } else if let Some(u) = self.utterance.take_if(|u| u.id == id) {
                    // Akış erken koptu: eldekini kesinleştir, sonraki sesle
                    // yeni bir parça başlasın.
                    self.done_until = secs(u.start + u.fed);
                    self.observe(&u.last, secs(u.start), HypothesisKind::Append, true);
                }
            }
        }
    }

    /// Çözümü kurala verir, çıkan kararı olaylara ve çeviri işlerine çevirir.
    fn observe(
        &mut self,
        hyp: &Hypothesis,
        start: f64,
        kind: HypothesisKind,
        flush: bool,
    ) -> Option<f64> {
        if hyp.truncated {
            tracing::warn!("tanıma modeli metni bitiremedi; kalan ses yeniden çözülecek");
        }
        if hyp.language.is_some() {
            self.detected.clone_from(&hyp.language);
        }
        let audio_end = start + hyp.covered;
        let mut words: Vec<Word> = hyp
            .words
            .iter()
            .map(|w| Word {
                start: w.start + start,
                end: w.end + start,
                ..w.clone()
            })
            .collect();
        if !hyp.timed {
            spread_over_speech(&mut words, &self.tracker.voiced(start, audio_end));
        }
        let obs = Observation {
            kind,
            words,
            timed: hyp.timed,
            audio_end,
            silence: self.tracker.silence_around(audio_end),
            looks_finished: self.looks_finished(hyp),
            verb_final: self.verb_final(),
            unmarked: self.language().as_deref() == Some("ar"),
            pauses: self
                .tracker
                .pauses(start, audio_end, self.cfg.policy.predicate_gap),
            predicate: self.predicate(),
            flush,
        };
        let decision = self.policy.observe(&obs);
        tracing::debug!(
            audio_end,
            silence = self.tracker.silence_at(audio_end),
            pauses = ?self.tracker.pauses(start, audio_end, 0.2),
            closed = ?decision.closed.iter().map(|s| (&s.text, s.end, s.reason)).collect::<Vec<_>>(),
            open = %decision.open_text(),
            "karar"
        );
        for s in &decision.closed {
            self.close_sentence(s);
        }
        let open = self.written(&decision.open_text());
        let stable = self
            .written(&decision.stable)
            .chars()
            .zip(open.chars())
            .take_while(|(a, b)| a == b)
            .count();
        if !decision.closed.is_empty() {
            self.open_src.clear();
            self.open_tr.clear();
            self.gate.reset();
            self.draft_text.clear();
            self.draft_asked.clear();
        }
        if open != self.open_src || (stable != self.open_stable && !open.is_empty()) {
            self.open_src = open;
            self.open_stable = stable;
            if !self.open_src.is_empty() {
                self.emit_open();
            }
        }
        self.update_draft(self.tracker.silence_at(audio_end) >= self.cfg.policy.hold_tail);
        decision.trim_to
    }

    fn verb_final(&self) -> bool {
        matches!(self.language().as_deref(), Some("tr" | "fa"))
    }

    fn predicate(&self) -> fn(&str, &str) -> bool {
        match self.language().as_deref() {
            Some("tr") => super::turkish::ends_sentence,
            Some("fa") => super::persian::ends_sentence,
            _ => |_, _| false,
        }
    }

    /// Açık satırın, bitirilmesi gecikmiş duraklaması (sn). Sıradaki çözüm
    /// beklenmez: yavaş bilgisayarda çözümler seyrektir.
    fn overdue(&self, start: f64, now: f64, refused: &[f64]) -> Option<(f64, bool)> {
        let shortest = self.cfg.policy.predicate_gap;
        let mut pauses = self.tracker.pauses(start, now, shortest);
        pauses.retain(|p| !refused.iter().any(|t| (p.0..=p.1).contains(t)));
        let obs = Observation {
            kind: HypothesisKind::Window,
            words: Vec::new(),
            timed: false,
            audio_end: now,
            silence: self.tracker.silence_at(now),
            pauses,
            looks_finished: false,
            predicate: self.predicate(),
            verb_final: self.verb_final(),
            unmarked: self.language().as_deref() == Some("ar"),
            flush: false,
        };
        let end = self.policy.overdue(&obs)?;
        Some(((end.pause.0 + end.pause.1) / 2.0, end.verb))
    }

    /// Türkçede yüklem sonda olduğundan cümlenin bittiği son sözcükten
    /// anlaşılır; öbür dillerde yalnız sessizliğe güvenilir.
    fn looks_finished(&self, hyp: &Hypothesis) -> bool {
        let last = hyp.words.last().map(|w| w.text.as_str());
        self.language().as_deref() == Some("tr")
            && last
                .or(self.policy.last_open_word())
                .is_some_and(super::turkish::looks_finished)
    }

    /// Tanıma çıktısının ekrana ve çeviriye giden yazımı.
    fn written(&self, text: &str) -> String {
        let lang = self.language().unwrap_or_default();
        self.glossary.correct(&written(text, &lang), &lang)
    }

    fn language(&self) -> Option<String> {
        self.cfg.language.clone().or_else(|| self.detected.clone())
    }

    fn event(&self, kind: EventKind, seg: usize, src: &str, lang: &str) -> LiveEvent {
        LiveEvent {
            t_audio: self.received(),
            t_wall: self.clock.now().max(self.received()),
            kind,
            seg,
            src: src.to_string(),
            stable: src.chars().count(),
            lang: lang.to_string(),
            tr: BTreeMap::new(),
            t_voice: None,
            check: Vec::new(),
            check_names: Vec::new(),
            unsure: false,
            doubtful: Vec::new(),
            corrected: false,
            second_pass: None,
        }
    }

    /// Kesin satır olayı; sayıları tutmayan diller işaretlenir. `doubt`:
    /// kaynaktaki sayının kendisi kuşkulu, her dil işaretlenir.
    fn final_event(
        &self,
        seg: usize,
        src: &str,
        lang: &str,
        t_voice: f64,
        tr: &BTreeMap<String, String>,
        doubt: bool,
    ) -> LiveEvent {
        let mut e = self.event(EventKind::Final, seg, src, lang);
        e.t_voice = Some(t_voice);
        e.check = tr
            .iter()
            .filter(|(l, t)| doubt || numex::suspicious(src, lang, t, l))
            .map(|(l, _)| l.clone())
            .collect();
        let terms = super::places::terms(&self.glossary, src, lang);
        e.check_names = persons::marked(src, lang, tr, &terms);
        e.tr.clone_from(tr);
        e
    }

    fn emit_open(&mut self) {
        let lang = self.language().unwrap_or_default();
        let mut e = self.event(EventKind::Partial, self.next_seg, &self.open_src, &lang);
        e.stable = self.open_stable;
        if understood(&self.policy.open_words(), &lang) {
            e.tr = self.open_tr.clone();
        }
        self.events.push_back(e);
    }

    fn close_sentence(&mut self, s: &Sentence) {
        let t_voice = self.tracker.voice_end(s.end);
        let lang = self.language().unwrap_or_default();
        let restored = (lang == "tr").then(|| decimals::restored(&s.words));
        let said = restored.flatten().unwrap_or_else(|| s.text.clone());
        let src = self.with_known_names(self.written(&said));
        let seg = self.next_seg;
        self.next_seg += 1;
        let unsure = !self.understanding.judge(&s.words, &lang);
        let doubt =
            lang == "tr" && (decimals::doubtful(&s.words) || decimals::odd_neighbours(&src));
        let doubtful = match unsure {
            true => Vec::new(),
            false => doubtful(&s.words, &lang, &[]),
        };
        let second_pass = match &self.engines.second {
            Some(ear) if lang == "tr" && !unsure => Some(self.judge_second(ear, s)),
            _ => None,
        };
        let mut e = self.final_event(seg, &src, &lang, t_voice, &BTreeMap::new(), doubt);
        e.unsure = unsure;
        e.doubtful.clone_from(&doubtful);
        e.second_pass = second_pass;
        self.events.push_back(e);
        if unsure {
            return;
        }
        if second_pass == Some(SecondPass::Waiting) {
            self.rehearings.push_back(Rehearing {
                seg,
                src: src.clone(),
                lang: lang.clone(),
                t_voice,
                tr: BTreeMap::new(),
                doubt,
                doubtful: doubtful.clone(),
                live: s.words.clone(),
                samples: self.sentence_audio(s),
                closed_at: self.received(),
                fixed: String::new(),
                fixed_tr: BTreeMap::new(),
                waiting: 0,
            });
        }

        let targets: Vec<String> = match &self.engines.mt {
            Some(mt) => self
                .cfg
                .targets
                .iter()
                .filter(|t| mt.supports(&lang, t))
                .cloned()
                .collect(),
            None => Vec::new(),
        };
        self.history.push_back((src.clone(), BTreeMap::new()));
        if self.history.len() > 8 {
            self.history.pop_front();
        }
        if targets.is_empty() {
            return;
        }
        self.pending.insert(
            seg,
            Pending {
                src: src.clone(),
                lang: lang.clone(),
                t_voice,
                waiting: targets.len(),
                tr: BTreeMap::new(),
                second_pass,
                doubt,
                doubtful,
            },
        );
        for target in targets {
            self.submit(seg, &src, &lang, &target, MtKind::Final);
        }
    }

    /// Duyulduğu gibi yazılmış bilinen adlar, listede olmasalar da düzelir.
    fn with_known_names(&self, line: String) -> String {
        match &self.engines.second {
            Some(ear) if self.language().as_deref() == Some("tr") => {
                let spellings = self.glossary.spellings("tr");
                let names = NameList::new(spellings.iter().map(String::as_str));
                let line = misheard::repair(&line, &ear.words);
                ear.known.restore(&line, &names, &ear.words)
            }
            _ => line,
        }
    }

    /// Cümlenin sesi, iki yanında az bir payla.
    fn sentence_audio(&self, s: &Sentence) -> Vec<f32> {
        const MARGIN: f64 = 0.3;
        self.slice(samples(s.start - MARGIN), samples(s.end + MARGIN))
    }

    fn judge_second(&self, ear: &SecondEar, s: &Sentence) -> SecondPass {
        match ear.judge(s.end - s.start) {
            SecondPass::Waiting if self.behind() => SecondPass::Busy,
            verdict => verdict,
        }
    }

    /// Canlı iş ikinci dinleyişe yer bırakmıyor mu?
    fn behind(&self) -> bool {
        self.live_share > self.cfg.busy_share
    }

    /// Canlı iş izin verince sıradaki cümleyi ikinci kez dinletir.
    fn rehear(&mut self) {
        if self.rehearing.is_some() || !self.pending.is_empty() {
            return;
        }
        let Some(ear) = &self.engines.second else {
            return;
        };
        let Some(next) = self.rehearings.front() else {
            return;
        };
        // Ses bittiyse canlı iş de bitmiştir.
        if self.behind() && !self.stopping {
            if self.received() - next.closed_at > self.cfg.second_wait {
                let r = self.rehearings.pop_front().expect("yukarıda görüldü");
                self.report_skipped(&r, SecondPass::Busy);
            }
            return;
        }
        let mut next = self.rehearings.pop_front().expect("yukarıda görüldü");
        let (tx, seg) = (self.tx.clone(), next.seg);
        ear.listen(std::mem::take(&mut next.samples), move |result| {
            let _ = tx.send(Msg::Reheard { seg, result });
        });
        self.rehearing = Some(next);
    }

    /// Beklenen ikinci dinleyiş yapılmadı: satır aynen kalır, nedeni yazılır.
    fn report_skipped(&mut self, r: &Rehearing, why: SecondPass) {
        let mut e = self.final_event(r.seg, &r.src, &r.lang, r.t_voice, &r.tr, r.doubt);
        e.second_pass = Some(why);
        e.doubtful.clone_from(&r.doubtful);
        self.events.push_back(e);
    }

    fn on_reheard(&mut self, seg: usize, result: std::result::Result<Heard, SecondPass>) {
        let Some(mut r) = self.rehearing.take_if(|r| r.seg == seg) else {
            return;
        };
        let heard = match result {
            Ok(heard) => heard,
            Err(why) => return self.report_skipped(&r, why),
        };
        let Some(ear) = &self.engines.second else {
            return;
        };
        let spellings = self.glossary.spellings(&r.lang);
        let names = NameList::new(spellings.iter().map(String::as_str));
        let mut voted = vote::vote(&r.live, &heard.first, &heard.second);
        vote::respell(&mut voted, &heard.second);
        let (line, mut doubt) = decimals::settled(&voted, &heard.first, &heard.second);
        let others = [heard.first.as_slice(), heard.second.as_slice()];
        let line = misheard::heard_places(&line, &others, &ear.words);
        let fixed = secondpass::correct(&line, &others, &names, &ear.words);
        r.fixed = self.with_known_names(self.written(&fixed));
        // İkisi aynı, ama ekrandakinden başka bir sayı duydu; ya da büyük
        // sayıda ikisi de ekrandakinden ayrılıyor.
        let said = others.map(|w| self.written(&join_words(w.iter().map(|w| w.text.as_str()))));
        let small = said.each_ref().map(|t| numex::values(t, &r.lang));
        let firm = said.map(|t| numex::firm_values(&t, &r.lang));
        let shown = numex::firm_values(&r.fixed, &r.lang);
        doubt |= small[0] == small[1] && small[0] != numex::values(&r.fixed, &r.lang)
            || firm.iter().all(|v| *v != shown)
            || decimals::odd_neighbours(&r.fixed);
        // Düzeltilen sözcük artık kuşkulu değildir.
        let still: HashSet<&str> = fixed.split_whitespace().collect();
        let live: Vec<Word> = line
            .into_iter()
            .filter(|w| still.contains(w.text.as_str()))
            .collect();
        let misheard = doubtful(&live, &r.lang, &others);
        let marks_changed = r.doubt != doubt || r.doubtful != misheard;
        (r.doubt, r.doubtful) = (doubt, misheard);
        if r.fixed == r.src {
            if marks_changed {
                // Metin aynı; işaret kalktı ya da kondu.
                let mut e = self.final_event(r.seg, &r.src, &r.lang, r.t_voice, &r.tr, r.doubt);
                e.doubtful = r.doubtful;
                self.events.push_back(e);
            }
            return;
        }
        r.waiting = r.tr.len();
        for target in r.tr.keys() {
            self.submit(seg, &r.fixed, &r.lang, target, MtKind::Correction);
        }
        if r.waiting == 0 {
            self.replace(r);
        } else {
            self.rehearing = Some(r);
        }
    }

    fn on_retranslated(&mut self, seg: usize, target: String, result: Result<String>) {
        let Some(mut r) = self.rehearing.take_if(|r| r.seg == seg) else {
            return;
        };
        r.waiting -= 1;
        if let Ok(text) = result {
            r.fixed_tr.insert(target, text);
        }
        if r.waiting > 0 {
            self.rehearing = Some(r);
        } else if r.fixed_tr.len() == r.tr.len() && r.fixed_tr != r.tr {
            self.replace(r);
        }
    }

    /// Kesin satırı bir kereye mahsus düzeltilmişiyle değiştirir.
    fn replace(&mut self, r: Rehearing) {
        let mut e = self.final_event(r.seg, &r.fixed, &r.lang, r.t_voice, &r.fixed_tr, r.doubt);
        e.corrected = true;
        e.doubtful = r.doubtful;
        self.events.push_back(e);
        if let Some(h) = self.history.iter_mut().rev().find(|h| h.0 == r.src) {
            *h = (r.fixed, r.fixed_tr);
        }
    }

    fn submit(&self, seg: usize, text: &str, source: &str, target: &str, kind: MtKind) {
        let draft = kind == MtKind::Draft;
        let lane = match (draft, &self.engines.draft_mt, &self.engines.mt) {
            (true, Some(d), _) if d.supports(source, target) => d,
            (_, _, Some(m)) => m,
            _ => return,
        };
        let previous = self
            .history
            .iter()
            .rev()
            .filter_map(|(s, tr)| tr.get(target).map(|t| (s.clone(), t.clone())))
            .take(2)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let (tx, t) = (self.tx.clone(), target.to_string());
        lane.submit(MtJob {
            text: text.to_string(),
            source: source.to_string(),
            target: target.to_string(),
            context: MtContext {
                previous,
                terms: super::places::terms(&self.glossary, text, source),
                draft,
            },
            late: kind == MtKind::Correction,
            owner: self.owner,
            reply: Box::new(move |result| {
                let _ = tx.send(match kind {
                    MtKind::Correction => Msg::Retranslated {
                        seg,
                        target: t,
                        result,
                    },
                    _ => Msg::Translated {
                        seg,
                        target: t,
                        draft,
                        result,
                    },
                });
            }),
        });
    }

    /// Açık cümlenin taslak çevirisi yenilenecek kadar değiştiyse ister.
    fn update_draft(&mut self, paused: bool) {
        let Some(lang) = self.language() else { return };
        if !self.cfg.drafts || self.open_src.is_empty() {
            return;
        }
        if !understood(&self.policy.open_words(), &lang) {
            return;
        }
        let settled: String = self.open_src.chars().take(self.open_stable).collect();
        let stable = super::text::split_words(&settled).len();
        if let Some(text) = self
            .gate
            .next(&self.cfg.draft, &self.open_src, stable, paused, &lang)
        {
            self.draft_text = text;
            self.request_drafts();
        }
    }

    /// Taslak metni, süreni olmayan her hedefe çevirtir.
    fn request_drafts(&mut self) {
        let Some(lang) = self.language() else { return };
        if !self.cfg.drafts || self.draft_text.is_empty() {
            return;
        }
        let lane = self.engines.draft_mt.as_ref().or(self.engines.mt.as_ref());
        let Some(lane) = lane else { return };
        let targets: Vec<String> = self
            .cfg
            .targets
            .iter()
            .filter(|t| {
                !self.draft_running.contains_key(*t)
                    && self.draft_asked.get(*t) != Some(&self.draft_text)
                    && lane.supports(&lang, t)
            })
            .cloned()
            .collect();
        for target in targets {
            self.draft_running
                .insert(target.clone(), self.draft_text.clone());
            self.draft_asked
                .insert(target.clone(), self.draft_text.clone());
            self.submit(
                self.next_seg,
                &self.draft_text,
                &lang,
                &target,
                MtKind::Draft,
            );
        }
    }

    fn on_translated(&mut self, seg: usize, target: String, draft: bool, result: Result<String>) {
        if draft {
            self.draft_running.remove(&target);
            if let (Ok(text), true) = (result, seg == self.next_seg) {
                if self.open_tr.get(&target) != Some(&text) && !self.open_src.is_empty() {
                    self.open_tr.insert(target, text);
                    self.emit_open();
                }
            }
            self.request_drafts();
            return;
        }
        let Some(p) = self.pending.get_mut(&seg) else {
            return;
        };
        p.waiting -= 1;
        let done = p.waiting == 0;
        let arrived = match result {
            Ok(text) => {
                p.tr.insert(target, text);
                true
            }
            Err(e) => {
                tracing::error!(error = %e, %target, "çeviri hatası");
                if done && p.tr.is_empty() {
                    self.error
                        .get_or_insert(Error::Backend("cümle çevrilemedi".into()));
                }
                false
            }
        };
        // Her dil hazır oldukça gider: yavaş yön öbür dinleyicileri bekletmez.
        if arrived {
            let p = &self.pending[&seg];
            let mut e = self.final_event(seg, &p.src, &p.lang, p.t_voice, &p.tr, p.doubt);
            e.second_pass = p.second_pass;
            e.doubtful.clone_from(&p.doubtful);
            self.events.push_back(e);
        }
        if done {
            let p = self.pending.remove(&seg).expect("yukarıda bulundu");
            if let Some(r) = self.rehearings.iter_mut().find(|r| r.seg == seg) {
                r.tr.clone_from(&p.tr);
            }
            if let Some(h) = self.history.iter_mut().rev().find(|h| h.0 == p.src) {
                h.1 = p.tr;
            }
        }
    }
}

/// Tanıma çıktısını, konuşma dilinin kurallarıyla okunur ve çevrilir hâle getirir.
pub fn written(text: &str, lang: &str) -> String {
    match lang {
        "tr" => super::turkish::written(text),
        "en" => super::english::digits(text),
        _ => text.to_string(),
    }
}

/// Zaman vermeyen modelin sözcüklerini, uzunluklarına göre yalnız konuşulan
/// bölümlere yayar; sessizlikler sözcükler arasında kalır.
fn spread_over_speech(words: &mut [Word], voiced: &[(f64, f64)]) {
    let total: f64 = voiced.iter().map(|(a, b)| b - a).sum();
    let chars: usize = words.iter().map(|w| w.text.chars().count() + 1).sum();
    if total <= 0.0 || chars == 0 {
        return;
    }
    let at = |mut voice: f64, end: bool| -> f64 {
        for (a, b) in voiced {
            let len = b - a;
            if voice < len || (end && voice <= len + 1e-9) {
                return a + voice;
            }
            voice -= len;
        }
        voiced[voiced.len() - 1].1
    };
    let mut done = 0;
    for w in words {
        let n = w.text.chars().count() + 1;
        w.start = at(total * done as f64 / chars as f64, false);
        done += n;
        w.end = at(total * done as f64 / chars as f64, true).max(w.start);
    }
}

/// Bir ses kaydını konuşma hızında (ya da benzetim saatiyle) oturuma verir ve
/// olayları `sink`'e iletir.
pub fn run_file(
    engines: &Engines,
    cfg: SessionConfig,
    clock: Clock,
    pcm: &[f32],
    mut sink: impl FnMut(LiveEvent) -> Result<()>,
) -> Result<()> {
    const CHUNK: usize = SAMPLE_RATE as usize / 10;
    let mut session = LiveSession::new(engines.clone(), cfg, clock);
    let mut chunks = pcm.chunks(CHUNK);
    let mut next = chunks.next();
    let mut arrived = 0;
    while !session.finished() {
        let wait = match next {
            Some(chunk) => {
                let busy = session.busy();
                let due = secs(arrived + chunk.len());
                let wait = session.clock.wait_until(due, busy);
                if wait.is_zero() {
                    arrived += chunk.len();
                    session.handle(Msg::Audio(chunk.to_vec()));
                    next = chunks.next();
                    if next.is_none() {
                        session.handle(Msg::Stop);
                    }
                }
                wait
            }
            None if arrived == 0 => {
                session.handle(Msg::Stop);
                Duration::ZERO
            }
            None => Duration::from_millis(200),
        };
        session.pump(wait);
        for event in session.take_events() {
            sink(event)?;
        }
    }
    match session.error.take() {
        Some(e) => Err(e),
        None => Ok(()),
    }
}
