//! Kesinleştirme kuralı: hangi sözcük artık değişmez, hangi cümle bitti, sesin
//! neresi atılabilir.
//!
//! Eski sürüm konuşmayı 15 saniyede bir, cümleye bakmadan kesiyordu; Türkçede
//! yüklem sonda olduğu için bu, cümleyi yükleminden ayırabiliyordu. Buradaki
//! kural saftır (saat, model, iş parçacığı bilmez) ve kaydedilmiş çözüm
//! dizileriyle sınanır:
//!
//! 1. Bir sözcük, art arda iki çözüm aynı şeyi söylediğinde, ardından
//!    yeterli sessizlik ya da yeterince konuşma geldiğinde **yerleşir** (yerel uzlaşma). Yerleşen
//!    sözcük ekranda sabit görünür; cümle kapanana kadar, daha çok bağlamla
//!    yapılan yeni çözüm onu yine de düzeltebilir ("yurt" → "yurtdışına").
//! 2. Bir cümle, kesinleşmiş bir cümle sonu işaretiyle ya da uzun bir duraklama
//!    ile **kapanır**. Ancak kapanan cümle kalıcı olarak çevrilir.
//! 3. Ses yalnız kapanan cümlenin sonunda, küçük bir payla **kırpılır**.
//! 4. Model, duraklanan yerde cümleyi bitirmeden yazmayı sürdürürse satır
//!    sonsuza dek beklemez: duraklamadan sonra belli bir süre konuşulmuşsa
//!    cümle orada kapanır (`overdue`).
//! 5. Hiç nokta koymayan bir konuşmacı için üst sınır vardır; o durumda en
//!    yakın virgülden ya da en uzun duraklamadan bölünür ve bu işaretlenir.

use super::text::{
    align_prefix, align_prefix_distance, common_prefix, ends_clause, ends_sentence, join_words,
    may_end_sentence, normalize, starts_lower, Word,
};

#[derive(Debug, Clone)]
pub struct PolicyConfig {
    /// Cümle sonu işaretinden sonra, yeni sözcük beklemeden kapatmak için
    /// gereken sessizlik (sn).
    pub sentence_silence: f64,
    /// Aynısı, cümlenin bittiği kuşkuluysa (sn). Bazı modeller her çözümün
    /// sonuna nokta koyar; nefes arasında cümle ortadan bölünmesin.
    pub doubtful_silence: f64,
    /// Noktası kuşkulu bir sözcükten ("Super G.") sonra cümleyi bitiren en az
    /// ara (sn); konuşma sürerken de geçerlidir.
    pub doubtful_gap: f64,
    /// İşaret olmasa da cümleyi kapatan sessizlik (sn).
    pub force_silence: f64,
    /// Sesin sonuna bundan yakın sözcük (sessizlik yoksa) kesinleşmez (sn).
    pub hold_tail: f64,
    /// Ardından bu kadar ses duyulmuş sözcük tek çözümle yerleşir (sn). Çözüm
    /// seyrekleştiğinde (yavaş bilgisayar) cümleler uzlaşma beklemesin.
    pub context: f64,
    /// Yüklemi sonda olmayan dillerde, en az `pause_words` sözcükten sonra
    /// işaretsiz de olsa cümleyi kapatan sessizlik (sn).
    pub plain_silence: f64,
    pub pause_words: usize,
    /// Açık cümle bundan uzun sürerse uygun bir yerden bölünür (sn, sözcük).
    /// Yüklemi sonda olan dillerde (Türkçe, Farsça) süre daha uzundur: yüklem
    /// gelmeden bölünen cümle yanlış çevrilir.
    pub max_sentence_secs: f64,
    pub max_verb_final_secs: f64,
    pub max_sentence_words: usize,
    /// Cümle sonu sayılabilecek en kısa duraklama; yalnız yüklemden sonra (sn).
    pub predicate_gap: f64,
    /// Bir duraklamadan sonra, model cümleyi bitirmese de en çok bu kadar
    /// konuşma beklenir (sn): duraklamadan önceki sözcük yüklemse...
    pub predicate_wait: f64,
    /// ...değilse...
    pub pause_wait: f64,
    /// ...modelin cümle sonunu sık sık işaretlemediği dilde (Arapça)...
    pub unmarked_wait: f64,
    /// ...ve değilse, yüklemi sonda olan dillerde.
    pub verb_final_wait: f64,
    /// Kırpılan sesten geride bırakılan pay (sn).
    pub overlap: f64,
}

impl Default for PolicyConfig {
    fn default() -> Self {
        Self {
            sentence_silence: 0.4,
            doubtful_silence: 0.6,
            doubtful_gap: 0.35,
            force_silence: 1.6,
            hold_tail: 0.4,
            context: 1.5,
            plain_silence: 0.8,
            pause_words: 6,
            max_sentence_secs: 14.0,
            max_verb_final_secs: 22.0,
            max_sentence_words: 45,
            predicate_gap: 0.2,
            predicate_wait: 2.5,
            pause_wait: 6.0,
            unmarked_wait: 4.0,
            verb_final_wait: 14.0,
            overlap: 0.2,
        }
    }
}

/// Harf sayısından tahmin edilen sözcük zamanlarının yanılma payı (sn).
const TIME_SLACK: f64 = 0.6;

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
    /// Sesteki duraklamalar (başlangıç, bitiş).
    pub pauses: Vec<(f64, f64)>,
    /// Son sözcük cümle bitiren bir yükleme benziyor mu? Yalnız kısa
    /// sessizlikte, ardından söz gelmeden kapatırken sorulur.
    pub looks_finished: bool,
    /// Sözcük, ardından gelen sözcükle birlikte bakınca, cümle bitiren bir
    /// yüklem mi? Emin olunmayana "hayır" der.
    pub predicate: fn(&str, &str) -> bool,
    /// Dilin yüklemi cümle sonunda mı?
    pub verb_final: bool,
    /// Model bu dilde cümle sonlarını sık sık noktasız mı bırakıyor?
    pub unmarked: bool,
    /// Konuşma parçası bitti: kalan her şey kesinleşsin.
    pub flush: bool,
}

/// Kapanması gecikmiş satırın sonu.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Overdue {
    /// Ondan önceki sözcük sayısı.
    pub words: usize,
    pub pause: (f64, f64),
    /// Yüklemden sonra diye mi seçildi (yoksa çok beklendiğinden mi)?
    pub verb: bool,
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
    pub words: Vec<Word>,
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

/// Bir duraklamaya denk gelen çözümün son sözcüğü.
#[derive(Debug)]
struct Break {
    /// Açık cümlenin o andaki sözcük sayısı ve son sözcüğü.
    count: usize,
    word: String,
    /// Model o çözümde cümleyi bitirmiş miydi?
    ended: bool,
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
    /// Son kapanan cümlenin son sözcüğü (payda yeniden duyulabilir).
    last_closed: Option<Word>,
    /// Son kapanan cümleden sonraki ilk sözcük, biliniyorsa.
    next_word: Option<String>,
    /// Açık cümlede, ardından duraklanmış sözcükler.
    breaks: Vec<Break>,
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
            last_closed: None,
            next_word: None,
            breaks: Vec::new(),
            floor: 0.0,
        }
    }

    /// Açık cümlenin yerleşmiş son sözcüğü.
    pub fn last_open_word(&self) -> Option<&str> {
        self.open.last().map(|w| w.text.as_str())
    }

    /// Açık cümlenin bütün sözcükleri.
    pub fn open_words(&self) -> Vec<Word> {
        [self.open.as_slice(), &self.previous_tail].concat()
    }

    /// Kapanmayı bekleyen sözcük var mı?
    pub fn is_open(&self) -> bool {
        !self.open.is_empty() || self.has_unsettled_tail()
    }

    /// Henüz kesinleşmemiş sözcük var mı?
    pub fn has_unsettled_tail(&self) -> bool {
        !self.previous_tail.is_empty()
    }

    /// Açık cümleyi bırakır; aynı sesin yeni çözümü onun yerine geçecek.
    pub fn forget_open(&mut self) {
        self.open.clear();
        self.previous_tail.clear();
        self.breaks.clear();
    }

    /// Üzerinden yeterince konuşma geçtiği halde modelin bitirmediği cümlenin
    /// sonu: ondan önceki sözcük sayısı ve duraklama. Önce yüklemden sonraki
    /// ilk duraklama, çok beklenmişse ardından bağlaç gelen yüklemden sonraki,
    /// o da yoksa en uzunu.
    pub fn overdue(&self, obs: &Observation) -> Option<Overdue> {
        if obs.flush {
            return None;
        }
        let words = self.open_words();
        let first = words.first()?.start;
        let wait = if obs.verb_final {
            self.cfg.verb_final_wait
        } else if obs.unmarked {
            self.cfg.unmarked_wait
        } else {
            self.cfg.pause_wait
        };
        let candidates = || {
            obs.pauses.iter().filter(|p| p.0 > first).map(|p| {
                let n = words.iter().take_while(|w| w.mid() < p.0).count();
                (n, *p, obs.audio_end - p.1)
            })
        };
        let after_predicate = |wait: f64, joined: bool| {
            candidates()
                .filter(|(_, p, waited)| p.1 - p.0 >= self.cfg.predicate_gap && *waited >= wait)
                .find_map(|(n, p, _)| {
                    // Sözcük zamanı duraklamanın bir iki sözcük gerisinde
                    // kalabilir (akan model geç yazar).
                    (n..=n + 2)
                        .rev()
                        .filter(|&k| k >= 3 && k < words.len())
                        .find(|&k| {
                            let w = &words[k - 1];
                            let next = if joined { "" } else { &words[k].text };
                            (k <= n || w.start < p.1 + self.cfg.hold_tail)
                                && (obs.predicate)(&w.text, next)
                        })
                        .map(|words| Overdue {
                            words,
                            pause: p,
                            verb: true,
                        })
                })
        };
        let sure = after_predicate(self.cfg.predicate_wait, false);
        sure.or_else(|| after_predicate(wait, true)).or_else(|| {
            candidates()
                .filter(|(n, p, waited)| {
                    p.1 - p.0 >= self.cfg.doubtful_gap
                        && *waited >= wait
                        && *n >= self.cfg.pause_words
                        && *n < words.len()
                })
                .max_by(|a, b| (a.1 .1 - a.1 .0).total_cmp(&(b.1 .1 - b.1 .0)))
                .map(|(words, pause, _)| Overdue {
                    words,
                    pause,
                    verb: false,
                })
        })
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
                        let until = |t: f64| fresh.iter().take_while(|w| w.end <= t).count();
                        n.min(until(obs.audio_end - self.cfg.hold_tail))
                            .max(until(obs.audio_end - self.cfg.context))
                    } else {
                        // Zamanlar tahmin: daha geniş pay.
                        let limit = obs.audio_end - self.cfg.context - TIME_SLACK;
                        n.min(fresh.len().saturating_sub(1))
                            .max(fresh.iter().take_while(|w| w.end <= limit).count())
                    }
                }
            };
            agreed
        };
        self.open.extend_from_slice(&fresh[..stable_n]);
        self.previous_tail = fresh[stable_n..].to_vec();

        if let Some(last) = self
            .open
            .last()
            .filter(|_| obs.silence >= self.cfg.hold_tail && self.previous_tail.is_empty())
        {
            let word = normalize(&last.text);
            let count = self.open.len();
            let ended = ends_sentence(&last.text, None);
            match self.breaks.iter_mut().find(|b| b.count == count) {
                Some(b) => (b.word, b.ended) = (word, ended || b.ended),
                None => self.breaks.push(Break { count, word, ended }),
            }
        }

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
        } else if let (HypothesisKind::Window, Some(last)) = (obs.kind, decision.closed.last()) {
            decision.trim_to = self.pause_after(last.end, obs);
            if let Some(cut) = decision.trim_to {
                self.floor = cut;
                self.closed_in_window.clear();
            }
        }
        decision.stable = join_words(self.open.iter().map(|w| w.text.as_str()));
        decision.tail = join_words(self.previous_tail.iter().map(|w| w.text.as_str()));
        decision
    }

    /// Sözcük zamanı bilinmiyorken kırpılabilecek yer: kapanan cümlenin
    /// tahmini sonuna yakın tek duraklama ya da süren sessizlik.
    fn pause_after(&self, end: f64, obs: &Observation) -> Option<f64> {
        if self.open.is_empty() && self.previous_tail.is_empty() {
            return (obs.silence >= self.cfg.doubtful_gap).then_some(obs.audio_end);
        }
        let mut near = obs
            .pauses
            .iter()
            .filter(|p| p.1 - p.0 >= self.cfg.doubtful_gap)
            .filter(|p| p.0 - end <= 2.0 * TIME_SLACK && end - p.1 <= 2.0 * TIME_SLACK);
        let pause = near.next()?;
        let close = pause.0 - end <= TIME_SLACK && end - pause.1 <= TIME_SLACK;
        (close && near.next().is_none()).then_some((pause.0 + pause.1) / 2.0)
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
                let words: Vec<Word> =
                    if obs.timed {
                        let floor = self.floor;
                        let by_time = words
                            .iter()
                            .take_while(|w| w.mid() <= floor || w.end <= floor + 0.02)
                            .count();
                        // Zamanlar kaymış olabilir: yeni cümlenin bilinen ilk
                        // sözcüğü ("It consists") paya düştü diye atılmasın.
                        let by_text = self.next_word.as_ref().and_then(|next| {
                            words
                                .iter()
                                .take(by_time)
                                .position(|w| normalize(&w.text) == *next)
                        });
                        let mut words = words;
                        words.drain(..by_text.unwrap_or(by_time));
                        // Zamanı kayan son sözcük ikinci kez yazılmasın.
                        let again = words.first().zip(self.last_closed.as_ref()).is_some_and(
                            |(w, last)| {
                                w.start < floor + 0.02
                                    && normalize(&w.text) == normalize(&last.text)
                            },
                        );
                        if again {
                            words.remove(0);
                        }
                        words
                    } else {
                        let mut n = align_prefix(&self.closed_in_window, &words);
                        // Kırpma yeri yanlış sözcüğe düştüyse tekrar yazma.
                        let again = self.closed_in_window.is_empty()
                            && words.first().zip(self.last_closed.as_ref()).is_some_and(
                                |(w, last)| {
                                    w.start < self.floor + TIME_SLACK
                                        && normalize(&w.text) == normalize(&last.text)
                                },
                            );
                        if again {
                            n = 1;
                        }
                        words.into_iter().skip(n).collect()
                    };
                self.refresh_open(words)
            }
        }
    }

    /// Açık cümleyi en yeni çözümle tazeler, ondan sonra gelenleri döndürür.
    fn refresh_open(&mut self, mut words: Vec<Word>) -> Vec<Word> {
        if self.open.is_empty() || words.is_empty() {
            return words;
        }
        let (mut n, distance) = align_prefix_distance(&self.open, &words);
        // Yerleşik son sözcük bu çözümde bir sonrakiyle birleşikse ya da
        // birleşiği ayrılmışsa sınırı kaydır: "yurt | dışına" ↔ "yurtdışına".
        let compact = |w: &[Word]| w.iter().map(|w| normalize(&w.text)).collect::<String>();
        let old = compact(&self.open);
        while n < words.len() && old.starts_with(&compact(&words[..=n])) {
            n += 1;
        }
        // Bambaşka bir çözüm (gürültü, yarım kalan metin) eskisini silmesin.
        if distance <= 2.max(self.open.len() * 2 / 5) && n > 0 {
            let rest = words.split_off(n);
            self.open = words;
            return rest;
        }
        words.split_off(n)
    }

    fn close_sentences(&mut self, obs: &Observation, decision: &mut Decision) {
        loop {
            let next_tail = self.previous_tail.first();
            let enough = if obs.looks_finished {
                self.cfg.sentence_silence
            } else {
                self.cfg.doubtful_silence
            };
            let pause = obs.flush || obs.silence >= enough;
            let end = (0..self.open.len()).find(|&i| {
                let word = &self.open[i];
                let next = self.open.get(i + 1).or(next_tail);
                let sure = ends_sentence(&word.text, next.map(|n| n.text.as_str()));
                match next {
                    // Model duraklamada cümleyi bitirmişti, devamı gelince
                    // noktayı geri aldı; yeni sözcük küçük harfli değilse
                    // (Arapçada harf ayrımı yok) ilk karar geçerli.
                    Some(n)
                        if !sure
                            && !starts_lower(&n.text)
                            && self.break_at(i).is_some_and(|b| b.ended) =>
                    {
                        true
                    }
                    Some(n) if !sure => {
                        // Modelin sözcük zamanları boşluğu yutabilir; asıl
                        // ölçü sesteki duraklamadır.
                        let paused = n.start - word.end >= self.cfg.doubtful_gap
                            || obs
                                .pauses
                                .iter()
                                .filter(|p| p.1 - p.0 >= self.cfg.doubtful_gap)
                                .any(|p| p.0 > word.start && p.1 < n.end + 0.2);
                        obs.timed && paused && may_end_sentence(&word.text, &n.text)
                    }
                    Some(_) => true,
                    // "Super G." ardından uzun sessizlik de bitirir.
                    None => {
                        (sure && pause)
                            || (obs.silence >= self.cfg.doubtful_silence
                                && may_end_sentence(&word.text, "X"))
                    }
                }
            });
            if let Some(i) = end {
                decision
                    .closed
                    .push(self.take(i + 1, CloseReason::Punctuation));
                continue;
            }
            let everything_stable = self.previous_tail.is_empty();
            let plain = !obs.verb_final
                && self.open.len() >= self.cfg.pause_words
                && obs.silence >= self.cfg.plain_silence;
            if !self.open.is_empty()
                && everything_stable
                && (obs.flush || plain || obs.silence >= self.cfg.force_silence)
            {
                let n = self.open.len();
                decision.closed.push(self.take(n, CloseReason::Pause));
                continue;
            }
            // Pencereli modelde kesim yerini oturum, sesi duraklamaya kadar
            // yeniden çözerek bulur; akan modelin metni geri alınamaz.
            if obs.kind == HypothesisKind::Append {
                if let Some(n) = self
                    .overdue(obs)
                    .map(|o| o.words)
                    .filter(|n| *n <= self.open.len())
                {
                    decision.closed.push(self.take(n, CloseReason::Pause));
                    continue;
                }
            }
            if let Some(n) = self.overlong_cut(obs.verb_final) {
                decision.closed.push(self.take(n, CloseReason::TooLong));
                continue;
            }
            break;
        }
    }

    /// `i` sırasındaki sözcükten sonra duraklanmış mıydı? Sonraki çözümler
    /// sözcük sayısını bir iki oynatabilir.
    fn break_at(&self, i: usize) -> Option<&Break> {
        self.breaks
            .iter()
            .find(|b| b.count.abs_diff(i + 1) <= 2 && b.word == normalize(&self.open[i].text))
    }

    /// Açık cümle çok uzadıysa bölünecek sözcük sayısı.
    fn overlong_cut(&self, verb_final: bool) -> Option<usize> {
        let longest = if verb_final {
            self.cfg.max_verb_final_secs
        } else {
            self.cfg.max_sentence_secs
        };
        let first = self.open.first()?;
        let last = self.open.last()?;
        if last.end - first.start <= longest && self.open.len() <= self.cfg.max_sentence_words {
            return None;
        }
        // Çok kısa parça bırakmamak için baştan ve sondan birkaç sözcük korunur.
        let lo = 6.min(self.open.len() - 1);
        let hi = self.open.len().saturating_sub(2).max(lo + 1);
        if let Some(i) = (lo..hi).rev().find(|&i| self.break_at(i).is_some()) {
            return Some(i + 1);
        }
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
            words: words.clone(),
            reason,
        };
        for b in &mut self.breaks {
            b.count = b.count.saturating_sub(n);
        }
        self.breaks.retain(|b| b.count > 0);
        self.last_closed = words.last().cloned();
        self.next_word = self
            .open
            .first()
            .or(self.previous_tail.first())
            .map(|w| normalize(&w.text));
        self.closed_in_window.extend(words);
        sentence
    }
}
