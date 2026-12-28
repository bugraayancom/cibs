//! Sözcük düzeyinde küçük metin araçları (dilden bağımsız, saf işlevler).

/// Tanıma çıktısındaki bir sözcük. Zamanlar oturum başından itibaren saniye.
#[derive(Debug, Clone, PartialEq)]
pub struct Word {
    pub text: String,
    pub start: f64,
    pub end: f64,
    /// Modelin güveni: sözcüğün en düşük olasılıklı parçası (0-1).
    pub confidence: Option<f64>,
}

impl Word {
    pub fn new(text: impl Into<String>, start: f64, end: f64) -> Self {
        Self {
            text: text.into(),
            start,
            end,
            confidence: None,
        }
    }

    pub fn with_confidence(mut self, p: Option<f64>) -> Self {
        self.confidence = p;
        self
    }

    pub fn mid(&self) -> f64 {
        (self.start + self.end) / 2.0
    }
}

/// Çince/Japonca gibi sözcük arası boşluk kullanmayan yazılar.
pub fn is_unspaced(c: char) -> bool {
    matches!(c as u32,
        0x3000..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0xFF00..=0xFFEF)
}

/// Sözcükleri okunur metne çevirir; Çince harfler arasına boşluk koymaz.
pub fn join_words<'a>(words: impl IntoIterator<Item = &'a str>) -> String {
    let mut out = String::new();
    for w in words {
        let w = w.trim();
        let Some(first) = w.chars().next() else {
            continue;
        };
        if let Some(last) = out.chars().last() {
            if !(is_unspaced(last) || is_unspaced(first)) {
                out.push(' ');
            }
        }
        out.push_str(w);
    }
    out
}

/// Bir metni sözcüklere böler; Çince/Japonca bölümler harf harf ayrılır
/// (noktalama önceki harfe yapışık kalır).
pub fn split_words(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for chunk in text.split_whitespace() {
        let mut cur = String::new();
        for c in chunk.chars() {
            let punct = !c.is_alphanumeric();
            if is_unspaced(c) && !punct {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
                cur.push(c);
            } else if !punct && cur.chars().any(|p| is_unspaced(p) && p.is_alphanumeric()) {
                out.push(std::mem::take(&mut cur));
                cur.push(c);
            } else {
                cur.push(c);
            }
        }
        if !cur.is_empty() {
            out.push(cur);
        }
    }
    out
}

/// Karşılaştırma biçimi: küçük harf, noktalamasız. Türkçe I/İ tek biçime iner.
pub fn normalize(word: &str) -> String {
    word.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(|c| match c {
            'I' | 'İ' | 'ı' => 'i'.to_lowercase(),
            c => c.to_lowercase(),
        })
        .filter(|c| *c != '\u{307}')
        .collect()
}

const TERMINATORS: &[char] = &['.', '?', '!', '…', '。', '？', '！', '؟', '۔', '।'];
const CLOSERS: &[char] = &['"', '\'', '”', '’', '»', ')', ']', '」', '』'];

/// Noktayla biten ama cümle bitirmeyen yaygın kısaltmalar (normalize edilmiş).
const ABBREVIATIONS: &[&str] = &[
    // Türkçe (gerçek sözcük de olabilen "no", "av", "sok" bilerek yok)
    "dr", "prof", "doç", "sn", "alb", "bkz", "vb", "vs", "örn", "yrd", "müh", "hz",
    // Diğer diller
    "mr", "mrs", "ms", "jr", "sr", "eg", "ie", "inc", "ltd", "bzw", "mme", "mlle", "sra", "dott",
    "тыс", "млн", "млрд",
];

/// `word` cümle sonu noktalaması taşıyor mu?
pub fn has_terminator(word: &str) -> bool {
    word.trim_end_matches(CLOSERS).ends_with(TERMINATORS)
}

/// `word` gerçekten cümle bitiriyor mu? Sıra sayısı ("29."), kısaltma ("Dr."),
/// baş harf ("M.") ve ardından küçük harfle süren sözcükler cümle sonu değildir.
/// `next` biliniyorsa sonraki sözcüktür.
pub fn ends_sentence(word: &str, next: Option<&str>) -> bool {
    if !has_terminator(word) {
        return false;
    }
    let core = word.trim_end_matches(CLOSERS);
    if core.ends_with("...") || !core.ends_with('.') {
        // "?", "!", "。" kesin; "…" ve "..." ise ancak yeni cümle başlıyorsa.
        let soft = core.ends_with("...") || core.ends_with('…');
        return !soft || next.is_none_or(starts_upper);
    }
    let stem = core.trim_end_matches('.');
    let norm = normalize(stem);
    if norm.is_empty() {
        return true;
    }
    let numeric = norm.chars().all(|c| c.is_ascii_digit());
    let initial = norm.chars().count() == 1 && !numeric && stem.chars().any(|c| c.is_uppercase());
    let dotted = stem.contains('.') && !numeric && stem.split('.').all(|p| p.chars().count() <= 2);
    if norm == "no" && next.is_some_and(|n| n.starts_with(|c: char| c.is_ascii_digit())) {
        return false; // "No. 5"
    }
    if initial || dotted || ABBREVIATIONS.contains(&norm.as_str()) {
        return false;
    }
    if numeric {
        // "29. yüzyıl", "3. Selim": sonraki sözcük bilinmeden karar verilmez;
        // yalnız dört haneli yıllar ("... 2019. Bugün") cümle sonu sayılır.
        return norm.len() == 4 && next.is_some_and(starts_upper);
    }
    next.is_none_or(|n| !starts_lower(n))
}

/// Noktası baş harf ya da sıra sayısı da olabilen sözcük ("Super G. New ...",
/// "saat 15. Sonra"): ardından büyük harfli bir sözcük geliyorsa cümle sonu
/// olabilir, kararı aradaki duraklama verir.
pub fn may_end_sentence(word: &str, next: &str) -> bool {
    let core = word.trim_end_matches(CLOSERS);
    has_terminator(word)
        && !ABBREVIATIONS.contains(&normalize(core).as_str())
        && next
            .chars()
            .find(|c| c.is_alphanumeric())
            .is_some_and(char::is_uppercase)
}

fn starts_upper(w: &str) -> bool {
    !starts_lower(w)
}

pub fn starts_lower(w: &str) -> bool {
    w.chars()
        .find(|c| c.is_alphanumeric())
        .is_some_and(|c| c.is_lowercase())
}

/// Cümle içi doğal kesme yeri mi (virgül, noktalı virgül, iki nokta)?
pub fn ends_clause(word: &str) -> bool {
    word.ends_with([',', ';', ':', '،', '؛', '，', '；', '：', '、'])
}

/// İki sözcük dizisinin ortak baş uzunluğu (normalize edilmiş karşılaştırma).
pub fn common_prefix(a: &[Word], b: &[Word]) -> usize {
    a.iter()
        .zip(b)
        .take_while(|(x, y)| normalize(&x.text) == normalize(&y.text))
        .count()
}

/// `anchor` dizisinin `hyp` içindeki karşılığının kaç sözcük sürdüğünü bulur:
/// `hyp[..p]` ile `anchor` arasındaki düzenleme uzaklığını en aza indiren `p`.
/// Model daha önce kesinleşmiş bir sözcüğü sonradan bölse ya da birleştirse
/// bile ("üç yüz" → "300") sonraki sözcükler kaymaz.
pub fn align_prefix(anchor: &[Word], hyp: &[Word]) -> usize {
    align_prefix_distance(anchor, hyp).0
}

/// [`align_prefix`] ile birlikte düzenleme uzaklığı (sözcük).
pub fn align_prefix_distance(anchor: &[Word], hyp: &[Word]) -> (usize, usize) {
    if anchor.is_empty() {
        return (0, 0);
    }
    let a: Vec<String> = anchor.iter().map(|w| normalize(&w.text)).collect();
    let h: Vec<String> = hyp.iter().map(|w| normalize(&w.text)).collect();
    // row[p] = uzaklık(anchor[..i], hyp[..p])
    let mut row: Vec<usize> = (0..=h.len()).collect();
    for (i, aw) in a.iter().enumerate() {
        let mut diag = row[0];
        row[0] = i + 1;
        for (p, hw) in h.iter().enumerate() {
            let sub = diag + usize::from(aw != hw);
            diag = row[p + 1];
            row[p + 1] = sub.min(row[p + 1] + 1).min(row[p] + 1);
        }
    }
    let best = *row.iter().min().unwrap_or(&0);
    let want = a.len();
    let n = (0..row.len())
        .filter(|&p| row[p] == best)
        .min_by_key(|&p| p.abs_diff(want))
        .unwrap_or(0);
    (n, best)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ws(s: &str) -> Vec<Word> {
        s.split(' ')
            .enumerate()
            .map(|(i, w)| Word::new(w, i as f64, i as f64 + 0.9))
            .collect()
    }

    #[test]
    fn turkish_sentence_ends() {
        assert!(ends_sentence("geldi.", None));
        assert!(ends_sentence("geldi.", Some("Sonra")));
        assert!(!ends_sentence("geldi.", Some("ve")));
        assert!(ends_sentence("mi?", Some("evet")));
        assert!(!ends_sentence("29.", Some("Yüzyıl")));
        assert!(!ends_sentence("29.", None));
        assert!(!ends_sentence("Dr.", Some("Ayşe")));
        assert!(!ends_sentence("M.", Some("Kemal")));
        assert!(!ends_sentence("M.Ö.", Some("Üçüncü")));
        assert!(ends_sentence("2019.", Some("Bugün")));
        assert!(!ends_sentence("yani…", Some("belki")));
        assert!(!ends_sentence("geldi", None));
        assert!(ends_sentence("了。", None));
        assert!(ends_sentence("dedi.\"", Some("Ardından")));
    }

    #[test]
    fn initials_may_end_a_sentence() {
        assert!(may_end_sentence("G.", "New"));
        assert!(may_end_sentence("15.", "Sonra"));
        assert!(!may_end_sentence("Dr.", "Moll"));
        assert!(!may_end_sentence("29.", "yüzyıl"));
        assert!(!may_end_sentence("Super", "New"));
    }

    #[test]
    fn normalizes_turkish_i() {
        assert_eq!(normalize("İstanbul,"), normalize("istanbul"));
        assert_eq!(normalize("ISPARTA"), normalize("Isparta"));
        assert_eq!(normalize("“Evet!”"), "evet");
    }

    #[test]
    fn joins_with_and_without_spaces() {
        assert_eq!(join_words(["Bugün", "hava", "güzel."]), "Bugün hava güzel.");
        assert_eq!(join_words(["今", "天", "2019", "年"]), "今天2019年");
    }

    #[test]
    fn splits_chinese_per_character() {
        assert_eq!(split_words("今天。好"), vec!["今", "天。", "好"]);
        assert_eq!(split_words("iyi günler."), vec!["iyi", "günler."]);
    }

    #[test]
    fn aligns_through_rewrites() {
        assert_eq!(
            align_prefix(&ws("üç yüz kişi"), &ws("300 kişi geldi ve")),
            2
        );
        assert_eq!(align_prefix(&ws("bir iki"), &ws("bir iki üç")), 2);
        assert_eq!(align_prefix(&ws("bir iki üç"), &ws("bir iki")), 2);
        assert_eq!(align_prefix(&[], &ws("bir")), 0);
    }
}
