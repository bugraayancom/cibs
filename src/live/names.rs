//! Toplantının adları ve terimleri çeviride kaybolmasın.
//!
//! Önce cümle olduğu gibi çevrilir. Bir ad çeviride yoksa kaynakta yerine,
//! modellerin değiştirmeden geçirdiği uydurma bir ad konur, yeniden çevrilir
//! ve çeviride o kod yerine asıl karşılık yazılır. Rusça ve Arapça çıktı kod
//! sözcüğünü kendi harfleriyle yazdığından ünsüz iskeletiyle bulunur.

use std::collections::HashSet;
use std::sync::LazyLock;

use regex::Regex;

use super::numex::re;
use super::text::normalize;
use crate::glossary::Term;

const CODES: &[&str] = &["Zarnik", "Belkov", "Tormund", "Kesrin", "Valdor", "Mirzan"];

/// Türkçede yazılışı başka olan yer adları: "Cenevre" yerine "Geneva" doğru
/// çeviridir, ad kaybı değildir. (normalize edilmiş biçim.)
const EXONYMS: &str = "almanya avusturya belçika bulgaristan çekya çin danimarka estonya fas \
filistin finlandiya fransa güney kuzey kore gürcistan hindistan hirvatistan hollanda ingiltere irak \
iskoçya ispanya israil isveç isviçre italya izlanda japonya karadağ katar kazakistan kibris \
kirgizistan kosova kuveyt letonya libya litvanya lübnan lüksemburg macaristan makedonya \
meksika misir moğolistan moldova norveç özbekistan polonya portekiz romanya rusya sirbistan \
slovakya slovenya suriye suudi arabistan tacikistan tunus türkiye türkmenistan ukrayna ürdün \
yemen yunanistan amerika avrupa asya afrika atina bağdat belgrad berlin bern beyrut brüksel \
budapeşte bükreş cenevre halep kahire kiev kopenhag kudüs lahey lefkoşa lizbon londra moskova \
münih napoli pekin prag roma selanik sofya strazburg şam tahran tiflis trablus üsküp varşova \
venedik viyana erivan bakü bişkek taşkent aşkabat duşanbe riyad cezayir birleşmiş milletler \
birliği devletleri akdeniz karadeniz ege kafkasya balkanlar ortadoğu";

fn joined(name: &str) -> String {
    let words: Vec<String> = name.split_whitespace().map(normalize).collect();
    words.join(" ")
}

/// Kurum adı gibi, çevrilmesi gereken bir ad mı?
pub fn is_institution(name: &str) -> bool {
    const WORDS: &[&str] = &[
        "bakanli",
        "başkanli",
        "müdürlü",
        "kurum",
        "kurul",
        "üniversite",
        "meclis",
        "komisyon",
        "konsey",
        "örgüt",
        "birliği",
        "parti",
        "banka",
        "mahkeme",
        "komite",
        "büyükelçili",
        "valili",
        "belediye",
        "dernek",
        "derneği",
        "vakfi",
        "ajans",
        "genel",
        "ministry",
        "council",
        "committee",
        "commission",
        "university",
        "agency",
        "party",
        "bank",
        "court",
        "office",
        "union",
        "association",
        "authority",
        "ministerium",
        "министерств",
        "комитет",
        "وزاره",
        "مجلس",
        "لجنه",
    ];
    name.split_whitespace()
        .any(|w| WORDS.iter().any(|x| normalize(w).starts_with(x)))
}

/// Her dilde başka yazılan bir yer ya da halk adı mı ("Japonya", "Japon",
/// "ABD")? Bunlar listede olsalar da çevrilir.
pub fn is_exonym(name: &str) -> bool {
    static SET: LazyLock<Vec<String>> =
        LazyLock::new(|| EXONYMS.split_whitespace().map(normalize).collect());
    static WHOLE: LazyLock<HashSet<String>> = LazyLock::new(|| {
        include_str!("yer_adlari.txt")
            .lines()
            .filter(|l| !l.starts_with('#'))
            .flat_map(|l| l.split('|'))
            .map(joined)
            .collect()
    });
    let whole = joined(name);
    // "Japonlar", "Avustralyalı".
    let root = re!(r"^(.{3,}?)l(?:[aei]r|i|u|ü)$").replace(&whole, "$1");
    if WHOLE.contains(&whole) || WHOLE.contains(&*root) {
        return true;
    }
    name.split_whitespace()
        .all(|w| SET.iter().any(|x| *x == normalize(w)))
}

/// Yazıdan ve ünlülerden bağımsız ünsüz iskeleti: "Lavrov" = "Лавров" = "لافروف".
pub fn skeleton(word: &str) -> String {
    let mut s = String::new();
    for c in word.chars().flat_map(|c| match c {
        'İ' | 'I' | 'ı' => 'i'.to_lowercase(),
        c => c.to_lowercase(),
    }) {
        let latin = match c {
            'а' | 'أ' | 'ا' | 'آ' | 'ع' | 'ى' | 'á' | 'à' | 'â' | 'ä' | 'ã' | 'å' => {
                "a"
            }
            'б' | 'ب' => "b",
            'в' | 'ڤ' => "v",
            'г' | 'غ' | 'گ' | 'ğ' => "g",
            'д' | 'د' | 'ض' => "d",
            'е' | 'ё' | 'э' | 'é' | 'è' | 'ê' | 'ë' => "e",
            'ж' | 'ج' => "j",
            'з' | 'ز' | 'ذ' | 'ظ' | 'ž' | 'ż' | 'ź' => "z",
            'и' | 'й' | 'ы' | 'ي' | 'ی' | 'إ' | 'í' | 'î' | 'ï' | 'ì' => "i",
            'к' | 'ق' | 'ك' | 'ک' => "k",
            'л' | 'ل' | 'ł' => "l",
            'м' | 'م' => "m",
            'н' | 'ن' | 'ñ' | 'ń' | 'ň' => "n",
            'о' | 'و' | 'ó' | 'ö' | 'ô' | 'ò' | 'õ' => "o",
            'п' | 'پ' => "p",
            'р' | 'ر' | 'ř' => "r",
            'с' | 'س' | 'ص' | 'ث' => "s",
            'т' | 'ت' | 'ط' => "t",
            'у' | 'ú' | 'ü' | 'û' | 'ù' => "u",
            'ф' | 'ف' => "f",
            'х' | 'ه' | 'ح' | 'خ' => "h",
            'ц' => "ts",
            'ч' | 'چ' | 'ç' | 'ć' | 'č' => "ch",
            'ш' | 'щ' | 'ش' | 'ş' | 'š' | 'ś' => "sh",
            'ю' => "yu",
            'я' => "ya",
            'ß' => "ss",
            'ý' => "y",
            c if c.is_ascii_alphabetic() => {
                s.push(c);
                continue;
            }
            _ => continue,
        };
        s.push_str(latin);
    }
    for (a, b) in [
        ("sch", "sh"),
        ("tch", "ch"),
        ("ph", "f"),
        ("ck", "k"),
        ("kh", "h"),
        ("gh", "g"),
        ("th", "t"),
        ("x", "ks"),
        ("q", "k"),
        ("w", "v"),
        ("ts", "z"),
        ("ch", "S"),
        ("sh", "S"),
        ("dj", "j"),
        ("ce", "se"),
        ("ci", "si"),
        ("cy", "sy"),
        ("c", "k"),
    ] {
        s = s.replace(a, b);
    }
    let mut out = String::new();
    for c in s.chars().filter(|c| !"aeiouyh".contains(*c)) {
        let c = match c {
            'p' => 'b',
            'v' => 'f',
            'd' => 't',
            'g' => 'k',
            'j' => 'S',
            'z' => 's',
            c => c,
        };
        if !out.ends_with(c) {
            out.push(c);
        }
    }
    out
}

/// `(başlangıç, bitiş)` bayt aralıklarıyla sözcükler.
fn words(text: &str) -> impl Iterator<Item = (usize, &str)> {
    re!(r"[^\W\d_]+")
        .find_iter(text)
        .map(|m| (m.start(), m.as_str()))
}

fn latin(lang: &str) -> bool {
    !matches!(lang, "ar" | "fa" | "ru" | "zh" | "ja" | "ko")
}

/// Adın, ekiyle birlikte bir sözcüğün başında geçip geçmediği. Türkçede ek
/// zinciri, öbür dillerde en çok üç harf.
fn inflected(word: &str, name: &str, lang: &str) -> bool {
    let Some(rest) = normalize(word)
        .strip_prefix(&normalize(name))
        .map(str::to_string)
    else {
        return false;
    };
    if lang != "tr" {
        return rest.chars().count() <= 3;
    }
    is_suffix(&rest)
}

/// Türkçe ek zinciri mi (normalize edilmiş)?
pub(super) fn is_suffix(rest: &str) -> bool {
    re!(
        r"^(?:l[ae]r|[yns]?[iuüae]|[iuü]n|[yn]?l[ae]|[iuü]?[nm][iuü]z|[iuü]m|[dt][ae]n?|ki|n?c[ae]|l[iuü]k?|s[iuü]z|n|[dt][iuü]r|nd[ae]n?|n[iuü]n)*$"
    )
    .is_match(rest)
}

/// Söyleyişi aynı, yazılışı başka mı ("Velaskes" ↔ "Velasquez")? Ünsüzleri
/// aynıysa harflerin en az `alike` kadarı, değilse beşte dördü tutmalıdır.
fn sounds_like(word: &str, name: &str, alike: f64) -> bool {
    let (a, b) = (normalize(word), normalize(name));
    let (n, m) = (a.chars().count(), b.chars().count());
    if n < 3 || m < 3 {
        return false;
    }
    let similar = 1.0 - edit_distance(&a, &b) as f64 / n.max(m) as f64;
    let (x, y) = (skeleton(word), skeleton(name));
    (x == y && similar >= alike) || (n.min(m) >= 5 && similar >= alike.max(0.8))
}

/// Aynı kökün başka eki mi ("Filipinli" ↔ "Filipinler", "Japon" ↔ "Japonya")?
fn same_root(word: &str, name: &str) -> bool {
    let (a, b) = (normalize(word), normalize(name));
    let shared = a.chars().zip(b.chars()).take_while(|(x, y)| x == y).count();
    let rest = |t: &str, n: usize| t.chars().skip(n).collect::<String>();
    (4..=shared).any(|n| is_suffix(&rest(&a, n)) && is_suffix(&rest(&b, n)))
}

fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.chars().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let up = row[j + 1];
            row[j + 1] = (diagonal + usize::from(x != *y))
                .min(up + 1)
                .min(row[j] + 1);
            diagonal = up;
        }
    }
    row[b.len()]
}

/// Tanıma modelinin duyduğu gibi yazdığı adları listedeki yazılışa çevirir:
/// "Arli Velaskes'in" → "Arly Velasquez'in".
///
/// Sıradan bir sözcüğü ada çevirmek, adı yanlış yazmaktan kötüdür: tek
/// sözcüklü adda ölçü sıkıdır, çok sözcüklüde bütün sözcükler benzemelidir.
pub fn correct(text: &str, names: &[&str], lang: &str) -> String {
    let mut out = text.to_string();
    for name in names {
        let parts: Vec<&str> = words(name).map(|w| w.1).collect();
        if parts.is_empty() || find(&out, name, lang).is_some() {
            continue;
        }
        let all: Vec<(usize, &str)> = words(&out).collect();
        let hit = all.windows(parts.len()).find_map(|w| {
            if parts.len() == 1 {
                heard_word(&out, w[0], parts[0], lang)
            } else {
                heard_words(w, &parts, lang)
            }
        });
        if let Some((a, b, glued)) = hit {
            let tick = if glued { "'" } else { "" };
            out.replace_range(a..b, &format!("{name}{tick}"));
        }
    }
    out
}

/// Tek sözcüklü ad: değişecek bayt aralığı ve ekin kesmesiz yazılıp yazılmadığı.
fn heard_word(
    text: &str,
    (at, word): (usize, &str),
    name: &str,
    lang: &str,
) -> Option<(usize, usize, bool)> {
    let n = name.chars().count();
    let capital = word.starts_with(char::is_uppercase);
    if n < 5 || !(capital || n >= 8) || same_root(word, name) {
        return None;
    }
    // Cümle başındaki büyük harf ad olduğunu göstermez.
    let first = text[..at]
        .trim_end()
        .chars()
        .next_back()
        .is_none_or(|c| matches!(c, '.' | '!' | '?' | '…' | ':'));
    if sounds_like(word, name, if first || !capital { 0.8 } else { 0.65 }) {
        return Some((at, at + word.len(), false));
    }
    let cut = glued_suffix(word, name, lang, 0.85)?;
    Some((at, at + cut, true))
}

/// Çok sözcüklü ad: sözcüklerden en az biri büyük harfle başlamalı.
fn heard_words(w: &[(usize, &str)], parts: &[&str], lang: &str) -> Option<(usize, usize, bool)> {
    let (tail, head) = w.split_last()?;
    let (last, init) = parts.split_last()?;
    let same = |a: &str, b: &str| normalize(a) == normalize(b) || sounds_like(a, b, 0.5);
    if !w.iter().any(|x| x.1.starts_with(char::is_uppercase))
        || !head.iter().zip(init).all(|(a, b)| same(a.1, b))
    {
        return None;
    }
    if same(tail.1, last) {
        return Some((w[0].0, tail.0 + tail.1.len(), false));
    }
    let cut = glued_suffix(tail.1, last, lang, 0.7)?;
    Some((w[0].0, tail.0 + cut, true))
}

/// Kesmesiz yazılmış ekin başladığı yer ("Guteresle" → "Guteres|le").
fn glued_suffix(word: &str, name: &str, lang: &str, alike: f64) -> Option<usize> {
    if lang != "tr" {
        return None;
    }
    let shortest = name.chars().count().saturating_sub(2).max(3);
    let cuts: Vec<usize> = word.char_indices().map(|c| c.0).skip(shortest).collect();
    cuts.into_iter().rev().find(|&cut| {
        let (stem, rest) = word.split_at(cut);
        is_suffix(&normalize(rest))
            && (normalize(stem) == normalize(name) || sounds_like(stem, name, alike))
    })
}

/// `text` içinde adın geçtiği bayt aralığı (son sözcüğün eki dışarıda).
pub fn find(text: &str, name: &str, lang: &str) -> Option<(usize, usize)> {
    let name: Vec<&str> = words(name).map(|w| w.1).collect();
    let (last, init) = name.split_last()?;
    let all: Vec<(usize, &str)> = words(text).collect();
    // Latin harfli ad, Rusça ya da Arapça konuşmada söyleyişinden bulunur.
    let foreign = last.is_ascii() && all.first().is_some_and(|w| !w.1.is_ascii()) && !latin(lang);
    if foreign {
        let same = |a: &str, b: &str| {
            let (a, b) = (skeleton(a), skeleton(b));
            b.len() >= 3 && a.starts_with(&b) && a.len() - b.len() <= 1
        };
        return all.windows(name.len()).find_map(|w| {
            let tail = w.last()?;
            w.iter()
                .zip(&name)
                .all(|(a, b)| same(a.1, b))
                .then(|| (w[0].0, tail.0 + tail.1.len()))
        });
    }
    all.windows(name.len()).find_map(|w| {
        let (tail, head) = w.split_last()?;
        let ok = head
            .iter()
            .zip(init)
            .all(|(a, b)| normalize(a.1) == normalize(b))
            && inflected(tail.1, last, lang);
        if !ok {
            return None;
        }
        // Kısa adlar ("Ali") küçük harfli bir sözcüğün içinde aranmaz.
        if last.chars().count() < 5 && !tail.1.starts_with(char::is_uppercase) {
            return None;
        }
        let end: usize = tail
            .1
            .chars()
            .take(last.chars().count())
            .map(char::len_utf8)
            .sum();
        Some((w[0].0, tail.0 + end))
    })
}

/// Ad (ya da sözlükte verilen karşılığı) çeviride duruyor mu?
pub fn kept(term: &Term, translation: &str, target: &str) -> bool {
    let Some(form) = term.get(target) else {
        return true;
    };
    written(term, form, translation, target)
        || term
            .also(target)
            .any(|form| written(term, form, translation, target))
}

/// Arapça sözcüğün önüne bitişen "ve", "ile", "için" ve belirlilik takısı.
fn without_prefix(w: &str) -> impl Iterator<Item = &str> {
    [
        "", "ال", "و", "ف", "ب", "ك", "ل", "وال", "بال", "لل", "ول", "وب",
    ]
    .into_iter()
    .filter_map(move |p| w.strip_prefix(p))
}

/// Karşılaştırma için: "İzmir" = "Izmir", "Çorum" = "Corum".
pub(super) fn folded(w: &str) -> String {
    normalize(w)
        .chars()
        .map(|c| match c {
            'ç' => 'c',
            'ğ' => 'g',
            'ö' => 'o',
            'ş' => 's',
            'ü' => 'u',
            'â' => 'a',
            'î' => 'i',
            'û' => 'u',
            c => c,
        })
        .collect()
}

fn written(term: &Term, form: &str, translation: &str, target: &str) -> bool {
    if latin(target) || term.is_translation(target) {
        let hay: Vec<String> = words(translation).map(|w| folded(w.1)).collect();
        let has = |w: &str| {
            let sound = (!latin(target)).then(|| skeleton(w));
            let w = folded(w);
            // Rusça ve Almanca çekimde son bir iki harf değişebilir.
            let n = w.chars().count();
            let stem: String = if term.is_translation(target) && n > 4 {
                w.chars().take(n - 2).collect()
            } else {
                w
            };
            hay.iter().any(|h| {
                without_prefix(h).any(|h| h.starts_with(&stem))
                    || sound
                        .as_ref()
                        .is_some_and(|s| s.len() >= 2 && skeleton(h) == *s)
            })
        };
        let parts: Vec<&str> = words(form).map(|w| w.1).collect();
        // Hazır listedeki uzun kurum adının başka bir doğru çevirisi olabilir
        // ("Defence Ministry"): sözcüklerinin beşte üçü yeter.
        let long: Vec<&str> = parts
            .iter()
            .copied()
            .filter(|w| w.chars().count() > 3)
            .collect();
        if term.is_listed() && long.len() >= 2 {
            return long.iter().filter(|w| has(w)).count() * 5 >= long.len() * 3;
        }
        return parts.iter().all(|w| has(w));
    }
    let hay: Vec<String> = words(translation).map(|w| skeleton(w.1)).collect();
    words(form).all(|(_, w)| {
        let k = skeleton(w);
        let n = k.chars().count();
        n < 2
            || hay
                .iter()
                .any(|h| *h == k || (n >= 3 && (h.starts_with(&k) || h.ends_with(&k))))
    })
}

/// Bu cümlede korunması gereken ve çeviride bulunmayan terimler.
pub fn lost<'a>(terms: &'a [Term], translation: &str, target: &str) -> Vec<&'a Term> {
    terms
        .iter()
        .filter(|t| t.is_translation(target) || t.person().is_some())
        .filter(|t| !kept(t, translation, target))
        .collect()
}

/// Kod sözcükleriyle yazılmış kaynak ve kodların asıl karşılıkları.
#[derive(Debug, Default)]
pub struct Coded {
    pub text: String,
    codes: Vec<(&'static str, String)>,
}

/// Terimleri kod sözcükleriyle değiştirir; hiçbiri bulunamazsa `None`.
///
/// Kod da çeviride bozulduysa `attempt` artırılıp başka kodlarla denenir.
pub fn encode(
    text: &str,
    terms: &[&Term],
    source: &str,
    target: &str,
    attempt: usize,
) -> Option<Coded> {
    let mut out = Coded {
        text: text.to_string(),
        codes: Vec::new(),
    };
    let shifted = CODES.iter().cycle().skip(attempt * 2).take(CODES.len());
    let mut free = shifted.filter(|c| !text.contains(**c));
    for term in terms {
        let (Some(name), Some(form)) = (term.get(source), term.get(target)) else {
            continue;
        };
        let Some((a, b)) = find(&out.text, name, source) else {
            continue;
        };
        let Some(code) = free.next() else { break };
        out.text.replace_range(a..b, code);
        out.codes.push((code, form.to_string()));
    }
    (!out.codes.is_empty()).then_some(out)
}

impl Coded {
    /// Çevirideki kodların yerine karşılıkları yazar. Kodlardan biri çeviride
    /// yoksa `None`: o çeviri kullanılmaz.
    pub fn restore(&self, translation: &str, target: &str) -> Option<String> {
        let mut out = translation.to_string();
        for (code, form) in &self.codes {
            if let Some(i) = out.find(code) {
                out.replace_range(i..i + code.len(), form);
                continue;
            }
            let key = skeleton(code);
            let prefixes: &[&str] = match target {
                "ar" => &["", "وال", "ول", "وب", "ال", "و", "ل", "ب", "ف", "ك"],
                _ => &[""],
            };
            let (a, b, prefix) = words(&out).find_map(|(at, w)| {
                prefixes.iter().find_map(|p| {
                    let k = skeleton(w.strip_prefix(p)?);
                    let same = k == key
                        || (target == "ru" && k.starts_with(&key) && k.len() - key.len() <= 2);
                    same.then(|| (at, at + w.len(), p.replace("ال", "")))
                })
            })?;
            out.replace_range(a..b, &format!("{prefix}{form}"));
        }
        Some(out)
    }
}

/// Türkçede olmayan aksanlı Latin harfinin yalın hâli.
fn unaccented(c: char) -> Option<&'static str> {
    Some(match c {
        'à' | 'á' | 'ã' | 'ä' | 'å' | 'ā' | 'ă' | 'ą' => "a",
        'À' | 'Á' | 'Ã' | 'Ä' | 'Å' | 'Ā' | 'Ă' | 'Ą' => "A",
        'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ė' | 'ę' | 'ě' => "e",
        'È' | 'É' | 'Ê' | 'Ë' | 'Ē' | 'Ė' | 'Ę' | 'Ě' => "E",
        'ì' | 'í' | 'ï' | 'ī' => "i",
        'Ì' | 'Í' | 'Ï' | 'Ī' => "I",
        'ò' | 'ó' | 'ô' | 'õ' | 'ø' | 'ō' | 'ő' => "o",
        'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ø' | 'Ō' | 'Ő' => "O",
        'ù' | 'ú' | 'ū' | 'ů' | 'ű' => "u",
        'Ù' | 'Ú' | 'Ū' | 'Ů' | 'Ű' => "U",
        'ñ' | 'ń' | 'ň' => "n",
        'Ñ' | 'Ń' | 'Ň' => "N",
        'ć' | 'č' => "c",
        'Ć' | 'Č' => "C",
        'ś' | 'š' => "s",
        'Ś' | 'Š' => "S",
        'ź' | 'ż' | 'ž' => "z",
        'Ź' | 'Ż' | 'Ž' => "Z",
        'ł' => "l",
        'Ł' => "L",
        'ř' => "r",
        'Ř' => "R",
        'ý' | 'ÿ' => "y",
        'Ý' => "Y",
        'ť' | 'ţ' | 'ț' => "t",
        'ď' | 'đ' => "d",
        'Đ' => "D",
        'æ' => "ae",
        'Æ' => "Ae",
        'œ' => "oe",
        'ß' => "ss",
        _ => return None,
    })
}

/// Aksanları atılmış metin ve değişen adlar (yalın → asıl); aksan yoksa `None`.
pub fn plain_letters(text: &str) -> Option<(String, Vec<(String, String)>)> {
    let plain = |w: &str| -> String {
        w.chars().fold(String::new(), |mut out, c| {
            match unaccented(c) {
                Some(p) => out.push_str(p),
                None => out.push(c),
            }
            out
        })
    };
    let changed: Vec<(String, String)> = words(text)
        .map(|(_, w)| w.split(['\'', '’']).next().unwrap_or(w))
        .map(|w| (plain(w), w.to_string()))
        .filter(|(p, w)| p != w)
        .collect();
    (!changed.is_empty()).then(|| (plain(text), changed))
}

/// Çeviride olduğu gibi kalmış yalın adlara aksanlarını geri verir.
pub fn restore_letters(translation: &str, changed: &[(String, String)]) -> String {
    let mut out = translation.to_string();
    for (plain, original) in changed {
        let at = words(&out)
            .find(|(_, w)| w.split(['\'', '’']).next() == Some(plain.as_str()))
            .map(|(i, _)| i);
        if let Some(i) = at {
            out.replace_range(i..i + plain.len(), original);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glossary::Glossary;

    #[test]
    fn skeleton_ignores_script() {
        assert_eq!(skeleton("Zarnik"), skeleton("Зарник"));
        assert_eq!(skeleton("Lavrov"), skeleton("Лавров"));
        assert_eq!(skeleton("Lavrov"), skeleton("لافروف"));
        assert_ne!(skeleton("Lavrov"), skeleton("Kallas"));
    }

    #[test]
    fn countries_and_peoples_are_translated_even_if_listed() {
        for n in [
            "Japon",
            "Japonya",
            "Japonlar",
            "Nijerya",
            "Avustralya",
            "Avustralyalı",
            "Arjantin",
            "Antarktika",
            "ABD",
            "BM",
            "Güney Kore",
            "Suudi Arabistan",
            "Filipin",
            "Germany",
            "İngiliz",
        ] {
            assert!(is_exonym(n), "{n}");
        }
        for n in [
            "Hakan Fidan",
            "George Cook",
            "Velasquez",
            "Honshu",
            "TBMM",
            "Sayıştay",
            "Ali Alman",
            "Kemal",
            "Rusen",
            "Martin",
            "Çelik",
        ] {
            assert!(!is_exonym(n), "{n}");
        }
        let terms = Glossary::default()
            .with_names("Japon, Honshu")
            .matches("Japonya'nın en büyük adası Honshu'dur.", "tr");
        assert!(lost(&terms, "Honshu is the largest island of Japan.", "en").is_empty());
        assert_eq!(
            lost(&terms, "It is the largest island of Japan.", "en").len(),
            1
        );
    }

    #[test]
    fn finds_inflected_names_only() {
        let f = |t: &str, n: &str| find(t, n, "tr").map(|(a, b)| t[a..b].to_string());
        assert_eq!(
            f("Bugün Arly Velasquez'in yarışı", "Arly Velasquez").unwrap(),
            "Arly Velasquez"
        );
        assert_eq!(f("dün Guterresle görüştü", "Guterres").unwrap(), "Guterres");
        assert_eq!(f("Ali'nin evi", "Ali").unwrap(), "Ali");
        assert_eq!(f("aliminyum kapı", "Ali"), None);
        assert_eq!(f("Bushman çölü", "Bush"), None);
    }

    #[test]
    fn heard_spelling_is_corrected_from_the_list() {
        let c = |t: &str, n: &[&str]| correct(t, n, "tr");
        let names = ["Arly Velasquez", "Adam Hall", "Honshu", "Guterres"];
        assert_eq!(
            c("Meksika'dan Arli Velaskes'in, Adim Hall ise", &names),
            "Meksika'dan Arly Velasquez'in, Adam Hall ise"
        );
        assert_eq!(c("en büyüğü Honsho olan", &names), "en büyüğü Honshu olan");
        assert_eq!(
            c("Bugün Guteresle görüştü", &names),
            "Bugün Guterres'le görüştü"
        );
        // Listedeki ada uzaktan benzeyen sıradan sözcükler (gerçek hatalar).
        let near = [
            "Koreli",
            "Branca",
            "Bişkek",
            "Krezel",
            "Miller",
            "Amman",
            "Japonya",
            "Filipinler",
            "Ortadoğu",
            "Super",
        ];
        for t in [
            "Kral on altıncı Louis",
            "Birinci Dünya Savaşı'nda",
            "ABD Başkanı açıklamayı",
            "Yeni Krallık'taki, Göreceli olarak",
            "İngiliz Milletler Topluluğu",
            "Paris Mont arasındaki, başkenti Manila'da",
            "küçük Japon minibüsleri, Filipinli polis",
            "birisini aradığınız zaman",
        ] {
            assert_eq!(c(t, &near), t);
        }
        // Benzemeyen ya da sıradan sözcüklere dokunmaz.
        for t in [
            "Yeni hal binası",
            "adam halde beklerken",
            "gümüş hanlar ve gütürler",
        ] {
            assert_eq!(c(t, &names), t);
        }
    }

    #[test]
    fn latin_name_is_found_in_other_scripts() {
        assert!(find("Сегодня Лавров заявил", "Lavrov", "ru").is_some());
        assert!(find("Сегодня министр заявил", "Lavrov", "ru").is_none());
        assert!(find("صرح لافروف اليوم", "Lavrov", "ar").is_some());
    }

    #[test]
    fn code_words_carry_the_name_through() {
        let g = Glossary::default().with_names("Kıvanç Ateş");
        let terms = g.matches("Kıvanç Ateş'in konuşması", "tr");
        let lost = lost(&terms, "Kivanc Fire's speech", "en");
        assert_eq!(lost.len(), 1);
        let c = encode("Kıvanç Ateş'in konuşması", &lost, "tr", "en", 0).unwrap();
        assert_eq!(c.text, "Zarnik'in konuşması");
        assert_eq!(
            c.restore("Zarnik's speech", "en").unwrap(),
            "Kıvanç Ateş's speech"
        );
        assert_eq!(c.restore("речь Зарника", "ru").unwrap(), "речь Kıvanç Ateş");
        assert_eq!(
            c.restore("خطاب لزارنيك", "ar").unwrap(),
            "خطاب لKıvanç Ateş"
        );
        assert_eq!(c.restore("the speech", "en"), None);
    }

    #[test]
    fn places_and_given_translations() {
        let g = Glossary::default().with_names("Cenevre\nSayıştay = Court of Accounts");
        let t = g.matches("Cenevre'de Sayıştay'ın raporu", "tr");
        assert_eq!(t.len(), 2);
        // Cenevre → Geneva doğru çeviridir; Sayıştay'ın karşılığı ise verildi.
        let l = lost(&t, "The report of the Turkish audit office in Geneva", "en");
        assert_eq!(l.len(), 1);
        assert!(super::lost(&t, "The Court of Accounts report in Geneva", "en").is_empty());
    }

    #[test]
    fn foreign_accents_survive_a_model_that_cannot_spell_them() {
        let (plain, changed) = plain_letters("Dün Peñarol ile Łódź'da çalıştık").unwrap();
        assert_eq!(plain, "Dün Penarol ile Lodz'da çalıştık");
        assert_eq!(
            restore_letters("Yesterday we worked with Penarol in Lodz.", &changed),
            "Yesterday we worked with Peñarol in Łódź."
        );
        assert!(plain_letters("Çağrı ılık süt içti").is_none());
    }
}
