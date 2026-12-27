//! Denetimli çeviri: cümleyi o yön için daha iyi olan modele çevirtir, sayıları
//! ve adları kaynakla karşılaştırır, tutmuyorsa başka yazımla ya da öbür
//! modelle yeniden dener ve en az hatalı olanı verir.

use super::{Cancel, MtContext, TextTranslator};
use crate::error::Result;
use crate::live::{names, numex};

/// Kesin cümlede OPUS'un COMET puanı Firefox modellerinden, %95 aralığın
/// dışında yüksek olduğu yönler (yön başına 208-213 cümle, FLEURS + NTREX).
/// en-tr ve ar-tr'de fark aralık içindedir; öbür diller ölçülmedi.
const STRONGER: &[(&str, &str)] = &[
    ("tr", "en"),
    ("tr", "ar"),
    ("tr", "ru"),
    ("tr", "de"),
    ("ru", "tr"),
    ("de", "tr"),
];

pub struct CheckedTranslator {
    /// Her yönü bilen, hızlı model.
    base: Box<dyn TextTranslator>,
    /// [`STRONGER`] yönlerinde kullanılan model; yoksa hep `base`.
    strong: Option<Box<dyn TextTranslator>>,
}

/// Bir çeviri adayı ve kusurları: (tutmayan sayı, kayıp ad).
struct Candidate {
    text: String,
    faults: (usize, usize),
}

impl CheckedTranslator {
    pub fn new(base: Box<dyn TextTranslator>, strong: Option<Box<dyn TextTranslator>>) -> Self {
        Self { base, strong }
    }

    fn strong_supports(&self, source: &str, target: &str) -> bool {
        self.strong
            .as_ref()
            .is_some_and(|s| s.supports(source, target))
    }
}

impl TextTranslator for CheckedTranslator {
    fn name(&self) -> String {
        match &self.strong {
            Some(s) => format!("{} + {}", self.base.name(), s.name()),
            None => self.base.name(),
        }
    }

    fn supports(&self, source: &str, target: &str) -> bool {
        self.base.supports(source, target) || self.strong_supports(source, target)
    }

    fn translate(
        &mut self,
        text: &str,
        source: &str,
        target: &str,
        context: &MtContext,
        cancel: &Cancel,
    ) -> Result<String> {
        let strong_ok = self.strong_supports(source, target);
        let base_ok = self.base.supports(source, target);
        let strong_first =
            strong_ok && !context.draft && (!base_ok || STRONGER.contains(&(source, target)));
        let mut run = |strong: bool, text: &str| -> Result<String> {
            let model = match &mut self.strong {
                Some(s) if strong => s,
                _ => &mut self.base,
            };
            model.translate(text, source, target, context, cancel)
        };
        // Güçlü model açılamazsa ya da düşerse cümle çevirisiz kalmaz.
        let mut first_is_strong = strong_first;
        let first = match run(strong_first, text) {
            Err(crate::Error::Cancelled) => return Err(crate::Error::Cancelled),
            Err(e) if strong_first && base_ok => {
                tracing::error!(error = %e, "kesin çeviri modeli hata verdi, yedek kullanılıyor");
                first_is_strong = false;
                run(false, text)?
            }
            r => r?,
        };
        let judge = |t: String| Candidate {
            faults: (
                numex::compare(text, source, &t, target).count(),
                names::lost(&context.terms, &t, target).len(),
            ),
            text: t,
        };
        let mut best = judge(first);
        if context.draft || best.faults == (0, 0) {
            return Ok(best.text);
        }

        // Yeniden denemelerin hatası, eldeki çeviriyi düşürmez.
        let mut spelling = text.to_string();
        let mut model = first_is_strong;
        let other_ok = if first_is_strong { base_ok } else { strong_ok };
        if best.faults.0 > 0 {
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
                if best.faults.0 == 0 {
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
        if best.faults.1 > 0 {
            let lost = names::lost(&context.terms, &best.text, target);
            if let Some(coded) = names::encode(&spelling, &lost, source, target) {
                for m in [Some(model), other_ok.then_some(!model)]
                    .into_iter()
                    .flatten()
                {
                    let restored = run(m, &coded.text)
                        .ok()
                        .and_then(|t| coded.restore(&t, target));
                    if let Some(c) = restored.map(&judge) {
                        if c.faults < best.faults {
                            best = c;
                            break;
                        }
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

    /// Verilen değişiklikleri yapan, tek yön bilen sahte çevirmen.
    struct Swap(&'static str, Vec<(&'static str, &'static str)>);

    impl TextTranslator for Swap {
        fn name(&self) -> String {
            self.0.into()
        }
        fn supports(&self, _: &str, _: &str) -> bool {
            true
        }
        fn translate(
            &mut self,
            text: &str,
            _: &str,
            _: &str,
            _: &MtContext,
            _: &Cancel,
        ) -> Result<String> {
            if self.1.is_empty() {
                return Err(Error::Backend("bozuk".into()));
            }
            Ok(self
                .1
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

    fn engine(name: &'static str, swaps: &[(&'static str, &'static str)]) -> Box<Swap> {
        Box::new(Swap(name, swaps.to_vec()))
    }

    #[test]
    fn stronger_model_only_where_measured() {
        let mut c = CheckedTranslator::new(
            engine("f", &[("kapı", "door-f")]),
            Some(engine("o", &[("kapı", "door-o")])),
        );
        assert_eq!(go(&mut c, "kapı", "en", ""), "door-o");
        assert_eq!(go(&mut c, "kapı", "fr", ""), "door-f");
        let draft = MtContext {
            draft: true,
            ..MtContext::default()
        };
        let d = c.translate("kapı", "tr", "en", &draft, &Cancel::default());
        assert_eq!(d.unwrap(), "door-f");
    }

    #[test]
    fn broken_stronger_model_falls_back() {
        let mut c =
            CheckedTranslator::new(engine("f", &[("kapı", "door-f")]), Some(engine("o", &[])));
        assert_eq!(go(&mut c, "kapı", "en", ""), "door-f");
    }

    #[test]
    fn wrong_number_is_retried() {
        // Aynı model, sayının öbür yazımıyla doğru çevirir.
        let mut c = CheckedTranslator::new(
            engine("f", &[("820.000", "280,000"), ("820 bin", "820 thousand")]),
            None,
        );
        assert_eq!(go(&mut c, "820.000 kişi", "en", ""), "820 thousand kişi");
        // Öbür model doğru çevirir.
        let mut c = CheckedTranslator::new(
            engine("f", &[("2019", "2019")]),
            Some(engine("o", &[("2019", "2091")])),
        );
        assert_eq!(go(&mut c, "2019 yılı", "en", ""), "2019 yılı");
    }

    #[test]
    fn lost_name_is_carried_by_a_code_word() {
        let mut c = CheckedTranslator::new(engine("f", &[("Ateş", "Fire")]), None);
        assert_eq!(
            go(&mut c, "Kıvanç Ateş konuştu", "en", "Kıvanç Ateş"),
            "Kıvanç Ateş konuştu"
        );
        assert_eq!(
            go(&mut c, "Kıvanç Ateş konuştu", "en", ""),
            "Kıvanç Fire konuştu"
        );
    }
}
