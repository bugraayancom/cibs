//! Kaynaktaki rakamların çeviride durup durmadığını denetler. Dinleyici,
//! uyuşmayan sayıyı işaretli görür; sayı hatası sessiz kalmaz.

/// Metindeki rakam öbekleri, binlik ayraçsız: "1.250,5 kişi" → ["12505"].
pub fn digit_groups(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if let Some(d) = digit(c) {
            cur.push(d);
        } else if !cur.is_empty()
            && matches!(c, '.' | ',' | '٫' | '٬' | '\u{a0}' | '\u{202f}')
            && chars.peek().copied().and_then(digit).is_some()
        {
            // ayraç
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Latin, Arap ve Fars rakamlarını tek biçime indirir.
fn digit(c: char) -> Option<char> {
    let v = match c {
        '0'..='9' => c as u32 - '0' as u32,
        '٠'..='٩' => c as u32 - '٠' as u32,
        '۰'..='۹' => c as u32 - '۰' as u32,
        _ => return None,
    };
    char::from_digit(v, 10)
}

/// Kaynaktaki bir sayı çeviride yok mu? 12'ye kadar olan sayılar çeviride
/// yazıyla yazılabildiği için sorulmaz.
pub fn number_missing(source: &str, translation: &str) -> bool {
    let mut target = digit_groups(translation);
    digit_groups(source)
        .iter()
        .filter(|n| n.parse::<u64>().map_or(true, |v| v > 12))
        .any(|n| match target.iter().position(|t| t == n) {
            Some(i) => {
                target.remove(i);
                false
            }
            // "3 bin 500" → "3,500" gibi birleşmeler ayrı ayrı bulunmaz;
            // çevirideki bir sayı bununla başlıyor ya da bitiyorsa say.
            None => !target
                .iter()
                .any(|t| t.starts_with(n.as_str()) || t.ends_with(n.as_str())),
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_separators_and_arabic_digits() {
        assert_eq!(digit_groups("1.250,5 kişi, 2019."), vec!["12505", "2019"]);
        assert_eq!(digit_groups("عام ٢٠١٩"), vec!["2019"]);
    }

    #[test]
    fn flags_wrong_and_missing_numbers() {
        assert!(!number_missing("1.250 kişi geldi", "1,250 people came"));
        assert!(number_missing("1.250 kişi geldi", "1,520 people came"));
        assert!(number_missing("2019 yılında", "in that year"));
        assert!(!number_missing("3 kişi", "three people"));
        assert!(!number_missing("35 bin kişi", "35,000 people"));
        assert!(!number_missing("yüzde 20", "٢٠ في المئة"));
    }
}
