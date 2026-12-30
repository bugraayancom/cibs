//! Denetimli çeviri: cümleyi o yön için daha iyi olan modele çevirtir, sayıları
//! ve adları kaynakla karşılaştırır, tutmuyorsa ya da çeviride uydurma bir kişi
//! varsa başka yazımla ya da öbür modelle yeniden dener, en az hatalıyı verir.

use super::{Cancel, MtContext, PivotCache, TextTranslator};
use crate::error::Result;
use crate::live::{amounts, names, numex, persons, standin, usage};

/// Güçlü modelin Türkçe-İngilizce ayağı COMET puanını 20 yönün 17'sinde %95
/// aralığın dışında yükseltti (yön başına 201-213 cümle, FLEURS + NTREX);
/// kanıtlanmış kazanç olmayan bu yönlerde hızlı model kesin cümleyi de çevirir.
const NO_GAIN: &[(&str, &str)] = &[("en", "tr"), ("fr", "tr"), ("zh", "tr")];

const PIVOT: &str = "en";

/// Cümlenin izleyeceği yol.
#[derive(Clone, Copy, PartialEq)]
enum Route {
    Base,
    /// Doğrudan güçlü model.
    Strong,
    /// Türkçe → İngilizce güçlü modelle, İngilizce → hedef hızlı modelle.
    StrongThenBase,
    /// Kaynak → İngilizce hızlı modelle, İngilizce → Türkçe güçlü modelle.
    BaseThenStrong,
}

pub struct CheckedTranslator {
    /// Her yönü bilen, hızlı model.
    base: Box<dyn TextTranslator>,
    /// Kesin cümlelerde Türkçe-İngilizce ayağının modeli; yoksa hep `base`.
    strong: Option<Box<dyn TextTranslator>>,
    /// Aynı cümle birkaç dile çevrilirken İngilizcesi bir kez üretilir.
    pivots: PivotCache,
}

/// Çevirinin kusurları, en ağırı önce.
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Faults {
    /// Kaynakta olmayan kişi adı.
    invented: usize,
    /// Tutmayan sayı.
    numbers: usize,
    /// Kayıp ad.
    lost: usize,
}

struct Candidate {
    text: String,
    faults: Faults,
}

/// Modelin yazdığı ve İngilizce ara metinde uydurduğu kişi adı sayısı: ad
/// Arapçada ya da Almancada tanınmasa da burada tanınır.
struct Raw {
    text: String,
    invented: usize,
}

impl CheckedTranslator {
    pub fn new(base: Box<dyn TextTranslator>, strong: Option<Box<dyn TextTranslator>>) -> Self {
        Self {
            base,
            strong,
            pivots: PivotCache::default(),
        }
    }

    /// Güçlü modeli kullanan yol, varsa.
    fn strong_route(&self, source: &str, target: &str) -> Option<Route> {
        let strong = self.strong.as_ref()?;
        if strong.supports(source, target) {
            Some(Route::Strong)
        } else if strong.supports(source, PIVOT) && self.base.supports(PIVOT, target) {
            Some(Route::StrongThenBase)
        } else if self.base.supports(source, PIVOT) && strong.supports(PIVOT, target) {
            Some(Route::BaseThenStrong)
        } else {
            None
        }
    }

    fn run(
        &mut self,
        route: Route,
        text: &str,
        source: &str,
        target: &str,
        context: &MtContext,
        cancel: &Cancel,
    ) -> Result<Raw> {
        let strangers =
            |t: &str, lang: &str| persons::invented(text, source, t, lang, &context.terms).len();
        let Some(strong) = self.strong.as_mut().filter(|_| route != Route::Base) else {
            // İngilizce ayağı ancak gerekince ayrı atılır; yoksa modelin yolu.
            // Mac'in dil modeli her yöne doğrudan çevirir, ona dokunulmaz.
            let apart = cfg!(not(feature = "mlx"))
                && source == "tr"
                && standin::needed(text)
                && self.base.supports(source, PIVOT)
                && (target == PIVOT || self.base.supports(PIVOT, target));
            let out = if apart {
                const DRAFT: &str = "tr, hızlı model";
                let pivot = match self.pivots.get(text, DRAFT) {
                    Some(p) => p,
                    None => {
                        let p = english(&mut *self.base, text, context, cancel)?;
                        self.pivots.put(text, DRAFT, &p);
                        p
                    }
                };
                match target == PIVOT {
                    true => pivot,
                    false => {
                        let given = standin::for_fast_model(&pivot, target);
                        let out = self
                            .base
                            .translate(&given, PIVOT, target, context, cancel)?;
                        standin::party_names(out, target, &pivot)
                    }
                }
            } else {
                self.base.translate(text, source, target, context, cancel)?
            };
            let out = usage::tidy(&out, target, text, source);
            let known = context.draft || source != "tr" || target == PIVOT;
            let invented = match known || !self.base.supports(source, PIVOT) {
                true => 0,
                false => {
                    let pivot = english(&mut *self.base, text, context, cancel)?;
                    strangers(&pivot, PIVOT)
                }
            };
            return Ok(Raw {
                text: usage::whole_lira(out, target),
                invented,
            });
        };
        let (first, second) = match route {
            Route::BaseThenStrong => (&mut self.base, strong),
            _ => (strong, &mut self.base),
        };
        // İngilizce ara metin; hedef İngilizceyse sonucun kendisi.
        let whole = route == Route::Strong;
        let middle = if whole { target } else { PIVOT };
        let pivot = match self.pivots.get(text, source).filter(|_| middle == PIVOT) {
            Some(p) => p,
            None => {
                let p = match (source, middle) {
                    ("tr", PIVOT) => english(&mut **first, text, context, cancel)?,
                    _ => first.translate(text, source, middle, context, cancel)?,
                };
                let p = usage::tidy(&p, middle, text, source);
                let p = if middle == PIVOT && source == "tr" {
                    usage::pivot_currency(p)
                } else {
                    p
                };
                let p = amounts::repaired(text, source, &p, middle);
                if middle == PIVOT {
                    self.pivots.put(text, source, &p);
                }
                p
            }
        };
        if whole {
            return Ok(Raw {
                text: pivot,
                invented: 0,
            });
        }
        let invented = match middle == PIVOT {
            true => strangers(&pivot, PIVOT),
            false => 0,
        };
        if cancel.is_cancelled() {
            return Err(crate::Error::Cancelled);
        }
        let given = standin::for_fast_model(&pivot, target);
        let out = second.translate(&given, PIVOT, target, context, cancel)?;
        let out = standin::party_names(out, target, &pivot);
        Ok(Raw {
            text: usage::whole_lira(out, target),
            invented,
        })
    }
}

/// Türkçe cümlenin İngilizcesi: modelin bilmediği parti, makam ve soyadların
/// yerine tanıdığı sözlerle ([`standin`]).
fn english(
    model: &mut dyn TextTranslator,
    text: &str,
    context: &MtContext,
    cancel: &Cancel,
) -> Result<String> {
    let mut say = |t: &str| model.translate(t, "tr", PIVOT, context, cancel);
    let mut sent = standin::prepare(text);
    let mut out = match sent.restore(&say(&sent.text)?, text) {
        Some(out) => out,
        // Yerine konan söz de kaybolmuş: cümle olduğu gibi çevrilir.
        None => {
            sent = standin::StandIn::plain(text);
            say(text)?
        }
    };
    if let Some(coded) = standin::without_lost_surnames(&sent, &out) {
        if let Some(whole) = coded.restore(&say(&coded.text)?, text) {
            out = whole;
        }
    }
    Ok(out)
}

/// Kod sözcükleri ya da kısa sayılar yerine asılları konmuş çeviri.
fn restored(raw: Raw, restore: impl Fn(&str) -> Option<String>) -> Option<Raw> {
    let text = restore(&raw.text)?;
    Some(Raw { text, ..raw })
}

impl TextTranslator for CheckedTranslator {
    fn name(&self) -> String {
        match &self.strong {
            Some(s) => format!("{} + {}", self.base.name(), s.name()),
            None => self.base.name(),
        }
    }

    fn supports(&self, source: &str, target: &str) -> bool {
        self.base.supports(source, target) || self.strong_route(source, target).is_some()
    }

    fn translate(
        &mut self,
        text: &str,
        source: &str,
        target: &str,
        context: &MtContext,
        cancel: &Cancel,
    ) -> Result<String> {
        let text = &*usage::for_translator(text, source);
        let strong_route = self.strong_route(source, target);
        let strong_ok = strong_route.is_some();
        let base_ok = self.base.supports(source, target);
        let strong_first =
            strong_ok && !context.draft && (!base_ok || !NO_GAIN.contains(&(source, target)));
        let mut run = |strong: bool, text: &str| -> Result<Raw> {
            let route = strong_route.filter(|_| strong).unwrap_or(Route::Base);
            self.run(route, text, source, target, context, cancel)
        };
        // Güçlü model açılamazsa ya da düşerse cümle çevirisiz kalmaz.
        let mut first_is_strong = strong_first;
        let first = match run(strong_first, text) {
            Err(crate::Error::Cancelled) => return Err(crate::Error::Cancelled),
            Err(e) if strong_first && base_ok => {
                tracing::warn!(error = %e, "kesin çeviri modeli çeviremedi, öbürü kullanılıyor");
                first_is_strong = false;
                run(false, text)?
            }
            r => r?,
        };
        let judge = |raw: Raw| {
            let t = usage::own_currency(raw.text, target, text, source);
            let t = amounts::repaired(text, source, &t, target);
            let invented = persons::invented(text, source, &t, target, &context.terms).len();
            Candidate {
                faults: Faults {
                    invented: raw.invented.max(invented),
                    numbers: numex::compare(text, source, &t, target).count()
                        + usage::wrong_currencies(text, source, &t, target),
                    lost: names::lost(&context.terms, &t, target).len(),
                },
                text: usage::official_country(t, target, text, source),
            }
        };
        let mut best = judge(first);
        if best.faults == Faults::default() || context.draft && best.faults.invented == 0 {
            return Ok(best.text);
        }

        // Yeniden denemelerin hatası, eldeki çeviriyi düşürmez.
        let mut spelling = text.to_string();
        let mut model = first_is_strong;
        let other_ok = if first_is_strong { base_ok } else { strong_ok };
        if best.faults.invented > 0 {
            let plain = persons::without_honorific(text);
            let other_ok = other_ok && !context.draft;
            let tries = [
                plain.as_deref().map(|t| (first_is_strong, t)),
                other_ok.then_some((!first_is_strong, text)),
                plain
                    .as_deref()
                    .filter(|_| other_ok)
                    .map(|t| (!first_is_strong, t)),
            ];
            for (m, t) in tries.into_iter().flatten() {
                let Ok(out) = run(m, t) else { continue };
                let c = judge(out);
                if c.faults < best.faults {
                    best = c;
                    (model, spelling) = (m, t.to_string());
                }
                if best.faults.invented == 0 {
                    break;
                }
            }
        }
        if context.draft {
            // Taslakta uydurma ad hiç gösterilmez: kesin çeviri birazdan gelir.
            return match best.faults.invented {
                0 => Ok(best.text),
                _ => Err(crate::Error::Cancelled),
            };
        }
        if best.faults.numbers > 0 {
            let respelled = numex::respelled(text, source);
            let tries = [
                respelled.as_deref().map(|t| (first_is_strong, t)),
                other_ok.then_some((!first_is_strong, text)),
                respelled
                    .as_deref()
                    .filter(|_| other_ok)
                    .map(|t| (!first_is_strong, t)),
            ];
            for (m, t) in tries.into_iter().flatten() {
                if best.faults.numbers == 0 {
                    break;
                }
                let Ok(out) = run(m, t) else { continue };
                let c = judge(out);
                if c.faults < best.faults {
                    best = c;
                    (model, spelling) = (m, t.to_string());
                }
            }
        }
        // Sayıyı hiçbir yazımıyla taşıyamadıysa cümle kısa sayılarla çevrilir,
        // asılları çeviride yerine konur.
        if let Some(short) = amounts::stand_ins(text, source).filter(|_| best.faults.numbers > 0) {
            for m in [Some(model), other_ok.then_some(!model)]
                .into_iter()
                .flatten()
            {
                let whole = run(m, &short.text)
                    .ok()
                    .and_then(|r| restored(r, |t| short.restore(t, target)));
                if let Some(c) = whole.map(&judge).filter(|c| c.faults < best.faults) {
                    best = c;
                    if best.faults.numbers == 0 {
                        break;
                    }
                }
            }
        }
        if best.faults.lost > 0 {
            let lost = names::lost(&context.terms, &best.text, target);
            // Kısa cümlede kod sözcüğü de bozulabilir ("Zarnik" → "Zernik");
            // o zaman bir kez de başka kodla denenir.
            'tries: for attempt in 0..2 {
                let Some(coded) = names::encode(&spelling, &lost, source, target, attempt) else {
                    break;
                };
                for m in [Some(model), other_ok.then_some(!model)]
                    .into_iter()
                    .flatten()
                {
                    let whole = run(m, &coded.text)
                        .ok()
                        .and_then(|r| restored(r, |t| coded.restore(t, target)));
                    if let Some(c) = whole.map(&judge).filter(|c| c.faults < best.faults) {
                        best = c;
                        break 'tries;
                    }
                }
            }
        }
        Ok(best.text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;
    use crate::glossary::Glossary;

    /// Verilen değişiklikleri yapan sahte çevirmen; `None` = her yönü bilir.
    struct Swap {
        pairs: Option<Vec<(&'static str, &'static str)>>,
        swaps: Vec<(&'static str, &'static str)>,
    }

    impl TextTranslator for Swap {
        fn name(&self) -> String {
            "sahte".into()
        }
        fn supports(&self, source: &str, target: &str) -> bool {
            self.pairs
                .as_ref()
                .is_none_or(|p| p.contains(&(source, target)))
        }
        fn translate(
            &mut self,
            text: &str,
            _: &str,
            _: &str,
            _: &MtContext,
            _: &Cancel,
        ) -> Result<String> {
            if self.swaps.is_empty() {
                return Err(Error::Backend("bozuk".into()));
            }
            Ok(self
                .swaps
                .iter()
                .fold(text.to_string(), |t, (a, b)| t.replace(a, b)))
        }
    }

    fn go(c: &mut CheckedTranslator, text: &str, target: &str, terms: &str) -> String {
        let context = MtContext {
            terms: Glossary::default().with_names(terms).matches(text, "tr"),
            ..MtContext::default()
        };
        c.translate(text, "tr", target, &context, &Cancel::default())
            .unwrap()
    }

    fn base(swaps: &[(&'static str, &'static str)]) -> Box<Swap> {
        Box::new(Swap {
            pairs: None,
            swaps: swaps.to_vec(),
        })
    }

    /// Yalnız Türkçe-İngilizce bilen güçlü model.
    fn strong(swaps: &[(&'static str, &'static str)]) -> Option<Box<dyn TextTranslator>> {
        Some(Box::new(Swap {
            pairs: Some(vec![("tr", "en"), ("en", "tr")]),
            swaps: swaps.to_vec(),
        }))
    }

    #[test]
    fn strong_model_takes_the_turkish_english_leg_of_finals() {
        let mut c = CheckedTranslator::new(
            base(&[("kapı", "door-f"), ("door-o", "Tür"), ("Tor", "gate")]),
            strong(&[("kapı", "door-o"), ("gate", "kapı-o")]),
        );
        assert_eq!(go(&mut c, "kapı", "en", ""), "door-o");
        assert_eq!(go(&mut c, "kapı", "de", ""), "Tür");
        let mut say = |text: &str, from: &str, draft: bool, to: &str| {
            let context = MtContext {
                draft,
                ..MtContext::default()
            };
            c.translate(text, from, to, &context, &Cancel::default())
                .unwrap()
        };
        assert_eq!(say("Tor", "de", false, "tr"), "kapı-o");
        assert_eq!(say("kapı", "tr", true, "en"), "door-f");
        // Kazanç kanıtlanmayan yön.
        assert_eq!(say("gate", "en", false, "tr"), "gate");
    }

    #[test]
    fn broken_stronger_model_falls_back() {
        let mut c = CheckedTranslator::new(base(&[("kapı", "door-f")]), strong(&[]));
        assert_eq!(go(&mut c, "kapı", "en", ""), "door-f");
    }

    #[test]
    fn wrong_number_is_retried() {
        // Aynı model, sayının öbür yazımıyla doğru çevirir.
        let mut c = CheckedTranslator::new(
            base(&[("820.000", "280,000"), ("820 bin", "820 thousand")]),
            None,
        );
        assert_eq!(go(&mut c, "820.000 kişi", "en", ""), "820 thousand kişi");
        // Öbür model doğru çevirir.
        let mut c = CheckedTranslator::new(base(&[("2019", "2019")]), strong(&[("2019", "2091")]));
        assert_eq!(go(&mut c, "2019 yılı", "en", ""), "2019 yılı");
    }

    #[test]
    fn lost_name_is_carried_by_a_code_word() {
        let mut c = CheckedTranslator::new(base(&[("Ateş", "Fire")]), None);
        assert_eq!(
            go(&mut c, "Kıvanç Ateş konuştu", "en", "Kıvanç Ateş"),
            "Kıvanç Ateş konuştu"
        );
        assert_eq!(
            go(&mut c, "Kıvanç Ateş konuştu", "en", ""),
            "Kıvanç Fire konuştu"
        );
    }

    #[test]
    fn an_invented_minister_is_translated_again() {
        const NAMED: (&str, &str) = ("Sayın Bakanımız", "Minister Çavuşoğlu");
        let line = "Sayın Bakanımız geldi";
        // Aynı model, "Sayın"sız yazımla.
        let mut c = CheckedTranslator::new(base(&[NAMED, ("Bakanımız", "Our minister")]), None);
        assert_eq!(go(&mut c, line, "en", ""), "Our minister geldi");
        // Öbür model.
        const AGAIN: (&str, &str) = ("Bakanımız", "Minister Yıldırım");
        let mut c = CheckedTranslator::new(
            base(&[("Sayın Bakanımız", "The minister")]),
            strong(&[NAMED, AGAIN]),
        );
        assert_eq!(go(&mut c, line, "en", ""), "The minister geldi");
        // Ad yalnız İngilizce ara metinde tanınıyor.
        let mut c = CheckedTranslator::new(
            base(&[("Çavuşoğlu", "X"), ("Sayın Bakanımız", "Y")]),
            strong(&[NAMED, ("Bakanımız", "Our minister")]),
        );
        assert_eq!(go(&mut c, line, "de", ""), "Our minister geldi");
        // İkisi de uyduruyor: kesin satır kalır, taslak gösterilmez.
        let mut c = CheckedTranslator::new(base(&[NAMED, AGAIN]), strong(&[NAMED, AGAIN]));
        assert_eq!(go(&mut c, line, "en", ""), "Minister Çavuşoğlu geldi");
        let draft = MtContext {
            draft: true,
            ..MtContext::default()
        };
        let out = c.translate(line, "tr", "en", &draft, &Cancel::default());
        assert!(matches!(out, Err(Error::Cancelled)));
    }
}
