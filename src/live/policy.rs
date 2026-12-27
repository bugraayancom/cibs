//! Kesinleştirme kuralı: hangi sözcük artık değişmez, hangi cümle bitti, sesin
//! neresi atılabilir.
//!
//! Eski sürüm konuşmayı 15 saniyede bir, cümleye bakmadan kesiyordu; Türkçede
//! yüklem sonda olduğu için bu, cümleyi yükleminden ayırabiliyordu. Buradaki
//! kural saftır (saat, model, iş parçacığı bilmez) ve kaydedilmiş çözüm
//! dizileriyle sınanır:
//!
//! 1. Bir sözcük, art arda iki çözüm aynı şeyi söylediğinde ya da ardından
//!    yeterli sessizlik geldiğinde **kesinleşir** (yerel uzlaşma).
//! 2. Bir cümle, kesinleşmiş bir cümle sonu işaretiyle ya da uzun bir duraklama
//!    ile **kapanır**. Ancak kapanan cümle kalıcı olarak çevrilir.
//! 3. Ses yalnız kapanan cümlenin sonunda, küçük bir payla **kırpılır**.
//! 4. Hiç nokta koymayan bir konuşmacı için üst sınır vardır; o durumda en
//!    yakın virgülden ya da en uzun duraklamadan bölünür ve bu işaretlenir.

use super::text::{align_prefix, common_prefix, ends_clause, ends_sentence, join_words, Word};

#[derive(Debug, Clone)]
pub struct PolicyConfig {
    /// Cümle sonu işaretinden sonra, yeni sözcük beklemeden kapatmak için
    /// gereken sessizlik (sn).
    pub sentence_silence: f64,
    /// İşaret olmasa da cümleyi kapatan sessizlik (sn).
    pub force_silence: f64,
    /// Sesin sonuna bundan yakın sözcük (sessizlik yoksa) kesinleşmez (sn).
    pub hold_tail: f64,
    /// Açık cümle bundan uzun sürerse uygun bir yerden bölünür (sn, sözcük).
    pub max_sentence_secs: f64,
    pub max_sentence_words: usize,
    /// Kırpılan sesten geride bırakılan pay (sn).
    pub overlap: f64,
}

impl Default for PolicyConfig {
    fn default() -> Self {
        Self {
            sentence_silence: 0.4,
            force_silence: 1.6,
            hold_tail: 0.4,
            max_sentence_secs: 22.0,
            max_sentence_words: 45,
            overlap: 0.2,
        }
    }
}

/// Tanıma modelinin çıktısını nasıl verdiği.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HypothesisKind {
    /// Biriken ses penceresi her adımda baştan çözülür (Whisper, Qwen3-ASR):
    /// önceki sözcükler değişebilir, uzlaşma aranır.
    Window,
    /// Akışlı model: metin yalnız uzar (Nemotron). Son sözcük hariç kesindir.
    Append,
}

/// Bir çözüm adımının sonucu. Zamanlar oturum başından itibaren saniye.
#[derive(Debug, Clone)]
pub struct Observation {
    pub kind: HypothesisKind,
    /// Pencerenin (Append için konuşma parçasının) bütün sözcükleri.
    pub words: Vec<Word>,
    /// Sözcük zamanları modelden mi geliyor, yoksa tahmin mi?
    pub timed: bool,
    /// Metnin kapsadığı sesin sonu.
    pub audio_end: f64,
    /// `audio_end` anında ne kadardır konuşma yok.
    pub silence: f64,
    /// Konuşma parçası bitti: kalan her şey kesinleşsin.
    pub flush: bool,
}

/// Cümlenin neden kapandığı.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloseReason {
    Punctuation,
    Pause,
    TooLong,
}

/// Kapanmış, bir daha değişmeyecek cümle.
#[derive(Debug, Clone, PartialEq)]
pub struct Sentence {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub reason: CloseReason,
}

/// Bir gözlemin sonucu.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Decision {
    pub closed: Vec<Sentence>,
    /// Açık cümlenin artık değişmeyecek bölümü.
    pub stable: String,
    /// Açık cümlenin hâlâ değişebilecek kuyruğu.
    pub tail: String,
    /// Bu andan önceki ses atılabilir.
    pub trim_to: Option<f64>,
}

impl Decision {
    /// Açık cümlenin tamamı (kesin + taslak).
    pub fn open_text(&self) -> String {
        join_words([self.stable.as_str(), self.tail.as_str()])
    }
}

#[derive(Debug)]
pub struct CommitPolicy {
    cfg: PolicyConfig,
    /// Açık cümlenin kesinleşmiş sözcükleri.
    open: Vec<Word>,
    /// Bu pencerede hâlâ yer alan ama kapanmış cümlelere ait sözcükler.
    closed_in_window: Vec<Word>,
    /// Önceki çözümün kesinleşmemiş kuyruğu.
    previous_tail: Vec<Word>,
    /// Kırpma yapıldıysa bundan önceki sözcükler yeniden sayılmaz.
    floor: f64,
}

impl CommitPolicy {
    pub fn new(cfg: PolicyConfig) -> Self {
        Self {
            cfg,
            open: Vec::new(),
            closed_in_window: Vec::new(),
            previous_tail: Vec::new(),
            floor: 0.0,
        }
    }

    /// Henüz kesinleşmemiş sözcük var mı?
    pub fn has_unsettled_tail(&self) -> bool {
        !self.previous_tail.is_empty()
    }

    pub fn observe(&mut self, obs: &Observation) -> Decision {
        let fresh = self.fresh_words(obs);
        let settled = obs.flush || obs.silence >= self.cfg.hold_tail;

        let stable_n = if settled {
            fresh.len()
        } else {
            let agreed = match obs.kind {
                HypothesisKind::Append => fresh.len().saturating_sub(1),
                HypothesisKind::Window => {
                    let n = common_prefix(&self.previous_tail, &fresh);
                    if obs.timed {
                        let limit = obs.audio_end - self.cfg.hold_tail;
                        n.min(fresh.iter().take_while(|w| w.end <= limit).count())
                    } else {
                        n.min(fresh.len().saturating_sub(1))
                    }
                }
            };
            agreed
        };
        self.open.extend_from_slice(&fresh[..stable_n]);
        self.previous_tail = fresh[stable_n..].to_vec();

        let mut decision = Decision::default();
        self.close_sentences(obs, &mut decision);

        if obs.flush {
            decision.trim_to = Some(obs.audio_end);
            self.closed_in_window.clear();
            self.floor = obs.audio_end;
        } else if let (HypothesisKind::Window, true, Some(last)) =
            (obs.kind, obs.timed, decision.closed.last())
        {
            let cut = last.end;
            decision.trim_to = Some((cut - self.cfg.overlap).max(0.0));
            self.floor = cut;
            self.closed_in_window.clear();
        }
        decision.stable = join_words(self.open.iter().map(|w| w.text.as_str()));
        decision.tail = join_words(self.previous_tail.iter().map(|w| w.text.as_str()));
        decision
    }

    /// Çözümün, daha önce kesinleşenlerden sonraki bölümü.
    fn fresh_words(&mut self, obs: &Observation) -> Vec<Word> {
        let words: Vec<Word> = obs
            .words
            .iter()
            .filter(|w| !w.text.trim().is_empty())
            .cloned()
            .collect();
        match obs.kind {
            HypothesisKind::Append => {
                let done = self.closed_in_window.len() + self.open.len();
                // Son sözcük yeni bir ekle uzamış olabilir ("gel" → "geldi"),
                // noktalama da sonradan gelebilir: kesin sözcükleri tazele.
                let offset = self.closed_in_window.len();
                for (i, w) in self.open.iter_mut().enumerate() {
                    if let Some(new) = words.get(offset + i) {
                        *w = new.clone();
                    }
                }
                words.into_iter().skip(done).collect()
            }
            HypothesisKind::Window => {
                let words: Vec<Word> = if obs.timed {
                    let floor = self.floor;
                    words
                        .into_iter()
                        .skip_while(|w| w.mid() <= floor || w.end <= floor + 0.02)
                        .collect()
                } else {
                    let n = align_prefix(&self.closed_in_window, &words);
                    words.into_iter().skip(n).collect()
                };
                let n = align_prefix(&self.open, &words);
                // Aynı sözcüğün daha yeni yazımı (noktalama, büyük harf) geçerli.
                let same = common_prefix(&self.open, &words);
                for (w, new) in self.open.iter_mut().zip(&words).take(same) {
                    w.text.clone_from(&new.text);
                }
                words.into_iter().skip(n).collect()
            }
        }
    }

    fn close_sentences(&mut self, obs: &Observation, decision: &mut Decision) {
        loop {
            let next_tail = self.previous_tail.first().map(|w| w.text.as_str());
            let pause = obs.flush || obs.silence >= self.cfg.sentence_silence;
            let end = (0..self.open.len()).find(|&i| {
                let next = self.open.get(i + 1).map(|w| w.text.as_str()).or(next_tail);
                ends_sentence(&self.open[i].text, next) && (next.is_some() || pause)
            });
            if let Some(i) = end {
                decision
                    .closed
                    .push(self.take(i + 1, CloseReason::Punctuation));
                continue;
            }
            let everything_stable = self.previous_tail.is_empty();
            if !self.open.is_empty()
                && everything_stable
                && (obs.flush || obs.silence >= self.cfg.force_silence)
            {
                let n = self.open.len();
                decision.closed.push(self.take(n, CloseReason::Pause));
                continue;
            }
            if let Some(n) = self.overlong_cut() {
                decision.closed.push(self.take(n, CloseReason::TooLong));
                continue;
            }
            break;
        }
    }

    /// Açık cümle çok uzadıysa bölünecek sözcük sayısı.
    fn overlong_cut(&self) -> Option<usize> {
        let first = self.open.first()?;
        let last = self.open.last()?;
        if last.end - first.start <= self.cfg.max_sentence_secs
            && self.open.len() <= self.cfg.max_sentence_words
        {
            return None;
        }
        // Çok kısa parça bırakmamak için baştan ve sondan birkaç sözcük korunur.
        let lo = 6.min(self.open.len() - 1);
        let hi = self.open.len().saturating_sub(2).max(lo + 1);
        if let Some(i) = (lo..hi).rev().find(|&i| ends_clause(&self.open[i].text)) {
            return Some(i + 1);
        }
        (lo..hi)
            .filter(|&i| i + 1 < self.open.len())
            .max_by(|&a, &b| {
                let gap = |i: usize| self.open[i + 1].start - self.open[i].end;
                gap(a).total_cmp(&gap(b)).then(a.cmp(&b))
            })
            .map(|i| i + 1)
            .or(Some(self.open.len()))
    }

    fn take(&mut self, n: usize, reason: CloseReason) -> Sentence {
        let words: Vec<Word> = self.open.drain(..n).collect();
        let sentence = Sentence {
            text: join_words(words.iter().map(|w| w.text.as_str())),
            start: words[0].start,
            end: words[words.len() - 1].end,
            reason,
        };
        self.closed_in_window.extend(words);
        sentence
    }
}
