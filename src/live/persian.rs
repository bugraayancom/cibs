//! Farsça cümle sonu: tanıma modeli hiç noktalama koymadığından cümlenin
//! bittiği, duraklamadan önceki sözcüğün çekimli bir fiil olmasından anlaşılır.

/// Sık yardımcı ve bağ fiillerin geçmiş ve şimdiki gövdeleri. Kişi ekleriyle
/// birlikte aranır: "شد", "شدند", "کرده" değil (ortaç cümle bitirmez).
const PAST: &[&str] = &[
    "بود",
    "شد",
    "کرد",
    "داد",
    "داشت",
    "گفت",
    "رفت",
    "آمد",
    "گرفت",
    "یافت",
    "رسید",
    "ماند",
    "زد",
    "دید",
    "افتاد",
    "گذاشت",
    "نوشت",
    "ساخت",
    "آورد",
    "برد",
    "خورد",
    "گشت",
];
const PRESENT: &[&str] = &[
    "باش", "شو", "کن", "ده", "دار", "گوی", "آی", "گیر", "یاب", "رس", "زن", "بر",
];
const PAST_ENDINGS: &[&str] = &["", "م", "ی", "یم", "ید", "ند"];
const PRESENT_ENDINGS: &[&str] = &["د", "ند"];

/// Sözcük çekimli bir fiil mi? Emin olunmayanlara "hayır" denir.
pub fn is_predicate(word: &str) -> bool {
    let w: String = word
        .chars()
        .filter(|c| c.is_alphabetic())
        .map(|c| match c {
            'ي' => 'ی',
            'ك' => 'ک',
            c => c,
        })
        .collect();
    if matches!(
        w.as_str(),
        "است" | "نیست" | "هست" | "هستند" | "نیستند" | "هستیم" | "هستم"
    ) {
        return true;
    }
    // "-ebilir", "istemek": asıl fiil arkadan gelir. "مانند" (gibi) ile "رود"
    // (ırmak) fiil çekimine benzer, listede bu yüzden yok.
    if ["توان", "خواه", "خواست"].iter().any(|s| w.contains(s)) {
        return false;
    }
    // Yarım boşluk harf olmadığından yukarıda düştü: "می‌شود" → "میشود".
    let progressive = ["نمی", "می"].iter().find_map(|p| w.strip_prefix(p));
    if progressive.is_some_and(|r| r.chars().count() >= 3 && (r.ends_with('د') || r.ends_with('م')))
    {
        return true;
    }
    let bare = |w: &str| {
        let ends = |stems: &[&str], endings: &[&str]| {
            stems.iter().any(|s| {
                w.strip_prefix(s)
                    .is_some_and(|rest| endings.contains(&rest))
            })
        };
        ends(PAST, PAST_ENDINGS) || ends(PRESENT, PRESENT_ENDINGS)
    };
    bare(&w) || w.strip_prefix('ن').is_some_and(bare)
}

/// Yüklem olan `word`den sonra cümle bitiyor mu? "که", "و", "تا"... ile
/// başlayan söz önceki cümlenin sürmesidir.
pub fn ends_sentence(word: &str, next: &str) -> bool {
    is_predicate(word) && !matches!(next, "که" | "و" | "تا" | "یا" | "زیرا" | "چون")
}

#[cfg(test)]
mod tests {
    use super::{ends_sentence, is_predicate};

    #[test]
    fn a_conjunction_keeps_the_sentence_open() {
        assert!(ends_sentence("است", "این"));
        assert!(!ends_sentence("است", "که"));
        assert!(!ends_sentence("شد", "و"));
    }

    #[test]
    fn finite_verbs_end_sentences() {
        for w in [
            "است",
            "شد",
            "نشد",
            "کردند",
            "می‌شود",
            "نمی‌رود",
            "گیرد",
            "دارند",
            "بودیم",
        ] {
            assert!(is_predicate(w), "{w}");
        }
        // Ortaç, ad, bağlaç, edat.
        for w in [
            "شده",
            "کرده",
            "کتاب",
            "که",
            "از",
            "مردم",
            "میدان",
            "برای",
            "مانند",
            "می‌توانید",
            "نمی‌خواهند",
            "نام",
            "کند و",
        ] {
            assert!(!is_predicate(w), "{w}");
        }
    }
}
