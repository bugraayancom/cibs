//! Çevirinin uydurduğu kişi adları. Modeller "Sayın Bakanımız"ı haber
//! dilinden ezberledikleri bir adla çevirebiliyor ("Minister Çavuşoğlu").
//! Kaynakta karşılığı olmayan kişi adı burada bulunur; çevirmen o zaman başka
//! bir çeviri ister, hiçbiri temiz değilse satır işaretlenir.
//!
//! Ad üç yerden tanınır: yalnız Türkçede bulunan harfler, unvandan sonra
//! gelen büyük harfli sözcük, çok yazılan siyasetçilerin listesi.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use regex::Regex;

use super::names::skeleton;
use super::numex::re;
use super::text::normalize;
use crate::glossary::Term;

/// Haber metinlerinde en çok geçen siyasetçiler: Latin, Kiril, Arap yazısı.
/// Sıradan bir sözcükle aynı yazılanlar ("Gül", "Ban", "Rice") yoktur; onları
/// ancak unvan ele verir.
const FIGURES: &[(&str, &str, &str)] = &[
    ("Erdoğan", "Эрдоган", "أردوغان"),
    ("Çavuşoğlu", "Чавушоглу", "أوغلو"),
    ("Davutoğlu", "Давутоглу", "أوغلو"),
    ("Kılıçdaroğlu", "Кылычдароглу", "أوغلو"),
    ("İmamoğlu", "Имамоглу", "أوغلو"),
    ("Yıldırım", "Йылдырым", "يلدريم"),
    ("Babacan", "Бабаджан", "باباجان"),
    ("Bahçeli", "Бахчели", "بهجلي"),
    ("Akşener", "Акшенер", "أكشنار"),
    ("Baykal", "Байкала", "بايكال"),
    ("Demirel", "Демирель", "ديميريل"),
    ("Ecevit", "Эджевит", "أجاويد"),
    ("Erbakan", "Эрбакан", "أربكان"),
    ("Özal", "Озал", "أوزال"),
    ("Soylu", "Сойлу", "صويلو"),
    ("Şimşek", "Шимшек", "شيمشك"),
    ("Bozdağ", "Боздаг", "بوزداغ"),
    ("Merkel", "Меркель", "ميركل"),
    ("Schröder", "Шредер", "شرودر"),
    ("Steinmeier", "Штайнмайер", "شتاينماير"),
    ("Putin", "Путин", "بوتين"),
    ("Medvedev", "Медведев", "ميدفيديف"),
    ("Lavrov", "Лавров", "لافروف"),
    ("Obama", "Обама", "أوباما"),
    ("Trump", "Трамп", "ترامب"),
    ("Biden", "Байден", "بايدن"),
    ("Clinton", "Клинтон", "كلينتون"),
    ("Kerry", "Керри", "كيري"),
    ("Pompeo", "Помпео", "بومبيو"),
    ("Blinken", "Блинкен", "بلينكن"),
    ("Macron", "Макрон", "ماكرون"),
    ("Sarkozy", "Саркози", "ساركوزي"),
    ("Hollande", "Олланд", "هولاند"),
    ("Berlusconi", "Берлускони", "برلسكوني"),
    ("Annan", "Аннан", "أنان"),
    ("Guterres", "Гутерриш", "غوتيريش"),
    ("Solana", "Солана", "سولانا"),
    ("Barroso", "Баррозу", "باروسو"),
    ("Stoltenberg", "Столтенберг", "ستولتنبرغ"),
    ("Papandreou", "Папандреу", "باباندريو"),
    ("Karamanlis", "Караманлис", "كارامانليس"),
    ("Tsipras", "Ципрас", "تسيبراس"),
    ("Mitsotakis", "Мицотакис", "ميتسوتاكيس"),
    ("Anastasiades", "Анастасиадис", "أناستاسياديس"),
    ("Denktaş", "Денкташ", "دنكتاش"),
    ("Netanyahu", "Нетаньяху", "نتنياهو"),
    ("Ahmadinejad", "Ахмадинежад", "نجاد"),
    ("Rouhani", "Роухани", "روحاني"),
    ("Poroshenko", "Порошенко", "بوروشينكو"),
    ("Zelensky", "Зеленск", "زيلينسكي"),
    ("Aliyev", "Алиев", "علييف"),
    ("Karzai", "Карзай", "كرزاي"),
    ("Mubarak", "Мубарак", "مبارك"),
    ("Berisha", "Бериша", "بيريشا"),
    ("Thaci", "Тачи", "تاتشي"),
    ("Tadic", "Тадич", "تاديتش"),
    ("Vucic", "Вучич", "فوتشيتش"),
    ("Milosevic", "Милошевич", "ميلوسيفيتش"),
];

/// Unvanı izleyen, ad olmayan büyük harfli sözcükler (küçük harfle).
const OFFICES: &str = "president minister prime vice deputy former chairman chairwoman chair \
speaker governor ambassador secretary undersecretary general mayor congressman congresswoman \
congress senator chancellor premier leader director manager member mp mps dr prof professor consul \
rector prosecutor chief attorney judge group party assembly parliament grand national house senate \
council court bank commission committee board office state republic affairs foreign interior \
defence defense health finance treasury justice education energy transport transportation trade \
labour labor agriculture environment culture tourism youth sports family industry technology \
security staff armed forces economy development urban urbanization internal external exterior \
home first second third acting interim current new honorary senior executive lord majesty excellency \
religious forest forestry water works public commerce customs social services information \
communications communication infrastructure planning science research women human rights police \
municipality municipal city central federal regional university faculty school hospital chamber \
presidency ministry department directorate board independent democratic people republican movement \
turks today yesterday tomorrow now here there if when then what who how where why european union united nations turkey türkiye turkish monday tuesday \
wednesday thursday friday saturday sunday january february march april may june july august \
september october november december the our we i he she it they you this that a an and mr mrs ms \
miss madam sir honourable honorable honorary dear teacher hodja district provincial \
der die das den dem des herr herrn frau ich wir sie er es und haben hat ist war wird";

fn offices(w: &str) -> bool {
    static SET: LazyLock<std::collections::HashSet<String>> =
        LazyLock::new(|| OFFICES.split_whitespace().map(normalize).collect());
    SET.contains(&normalize(w))
}

/// Ardından ad gelen İngilizce unvan mı? Öbür dillere İngilizceden geçildiği
/// için unvan ölçüsü orada aranmaz; Almancada her ad zaten büyük yazılır.
fn is_title(w: &str) -> bool {
    re!(
        r"^(?i:prime|minister|president|chair(?:man|woman)?|speaker|governor|ambassador|mr|mrs|ms|madam|secretary|undersecretary|mayor|congress(?:wo)?man|senator|chancellor|premier|leader|director|manager|mp|dr|prof|professor|consul|rector|prosecutor|general)$"
    )
    .is_match(w)
}

/// Sözcükler, bayt aralıklarıyla; kesme imi böler.
fn words(text: &str) -> Vec<(usize, usize, &str)> {
    re!(r"\p{L}[\p{L}\p{M}]*")
        .find_iter(text)
        .map(|m| (m.start(), m.end(), m.as_str()))
        .collect()
}

fn capital(w: &str) -> bool {
    w.starts_with(char::is_uppercase)
}

fn folded(w: &str) -> Vec<char> {
    normalize(w)
        .chars()
        .map(|c| match c {
            'ç' | 'ć' | 'č' => 'c',
            'ğ' => 'g',
            'ö' => 'o',
            'ş' | 'š' => 's',
            'ü' => 'u',
            'â' => 'a',
            c => c,
        })
        .collect()
}

fn distance<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let up = row[j + 1];
            row[j + 1] = (diagonal + usize::from(x != y)).min(up + 1).min(row[j] + 1);
            diagonal = up;
        }
    }
    row[b.len()]
}

/// `name` kaynaktaki `heard` sözcüğünün karşılığı olabilir mi? Ek, çekim ve
/// harf çevirisi (Güleç → Гюлек, Miçotakis → Mitsotakis) hoş görülür.
fn matches(name: &str, heard: &str) -> bool {
    let (a, b) = (folded(name), folded(heard));
    let n = a.len().min(b.len());
    if name.is_ascii() || heard.chars().next().is_some_and(|c| c < '\u{250}') {
        // Kaynak sözcüğün eki uzun olabilir; adın boyu kadarına bakılır.
        let near = (n.saturating_sub(1)..=n + 1)
            .filter_map(|k| b.get(..k))
            .map(|head| distance(&a, head))
            .min();
        if n >= 2 && near.is_some_and(|d| d * 5 <= a.len() * 2) {
            return true;
        }
    }
    let (x, y): (Vec<char>, Vec<char>) = (
        skeleton(name).chars().collect(),
        skeleton(heard).chars().collect(),
    );
    let near = (0..=y.len())
        .rev()
        .take(4)
        .map(|k| distance(&x, &y[..k]))
        .min()
        .unwrap_or(usize::MAX);
    !x.is_empty() && x[0] == *y.first().unwrap_or(&' ') && near * 3 <= x.len()
}

/// `translation` içinde olup `text`te karşılığı bulunmayan kişi adları.
pub fn invented(
    text: &str,
    source: &str,
    translation: &str,
    target: &str,
    terms: &[Term],
) -> Vec<String> {
    if source != "tr" || source == target {
        return Vec::new();
    }
    let said = words(text);
    let known = |w: &str| {
        said.iter().any(|s| matches(w, s.2))
            || terms.iter().any(|t| {
                let forms = t.get(target).into_iter().chain(t.also(target));
                forms.flat_map(|f| words(f)).any(|f| matches(w, f.2))
            })
    };
    let out = words(translation);
    let mut found: Vec<String> = Vec::new();
    // Son görülen unvandan beri yalnız ad olabilecek sözcükler mi geçti?
    let mut titled = false;
    for (i, &(start, _, w)) in out.iter().enumerate() {
        let gap = i
            .checked_sub(1)
            .map_or("", |k| &translation[out[k].1..start]);
        let joined = matches!(gap, " " | ". " | "-" | "'" | "’");
        // Listedeki adın Latin yazımı kaynaktaysa ad gerçektir: "Штайнмайер"
        // Steinmeier'dir, harfleri tutmasa da.
        let name = figures(w, target).next().is_some()
            && !known(w)
            && !figures(w, target).any(|f| said.iter().any(|s| matches(f, s.2)))
            || turkish_letters(w, target) && !known(w)
            || titled
                && joined
                && capital(w)
                && w.chars().count() > 2
                && !offices(w)
                && !known(w)
                // Adın bir bölümü kaynaktaysa öbürü uydurma değil, tamamlamadır.
                && !whole_name(&out, translation, i).any(known);
        if name {
            found.push(w.to_string());
        }
        titled = target == "en" && is_title(w)
            || titled && joined && capital(w) && w.chars().count() > 1;
    }
    found.dedup();
    found
}

/// Kişi adı denetlensin diye işaretlenecek diller. Öbür dillere İngilizceden
/// geçilir: İngilizcesinde uydurma ad varsa hepsi işaretlenir.
pub fn marked(
    text: &str,
    source: &str,
    tr: &BTreeMap<String, String>,
    terms: &[Term],
) -> Vec<String> {
    let strange = |lang: &str, t: &str| !invented(text, source, t, lang, terms).is_empty();
    let all = tr.get("en").is_some_and(|t| strange("en", t));
    let marked = tr.iter().filter(|(l, t)| all || strange(l, t));
    marked.map(|(l, _)| l.clone()).collect()
}

/// `i`deki sözcükle aynı ada giren, büyük harfli bitişik sözcükler.
fn whole_name<'a>(
    out: &'a [(usize, usize, &'a str)],
    text: &'a str,
    i: usize,
) -> impl Iterator<Item = &'a str> {
    let part = |k: usize| capital(out[k].2) && !offices(out[k].2);
    let next = |a: usize, b: usize| &text[out[a].1..out[b].0] == " ";
    let mut from = i;
    while from > 0 && part(from - 1) && next(from - 1, from) {
        from -= 1;
    }
    let mut to = i;
    while to + 1 < out.len() && part(to + 1) && next(to, to + 1) {
        to += 1;
    }
    out[from..=to].iter().map(|w| w.2)
}

/// Yeniden denemede çevirmene verilecek yazım: "Sayın Bakanımız" →
/// "Bakanımız". Uydurma adı çağıran bu kalıptır.
pub fn without_honorific(text: &str) -> Option<String> {
    let plain = re!(r"\b[Ss]ayın (\p{Lu}\p{L}*(?:[Bb]akan|[Bb]aşkan|[Vv]ali|[Bb]üyükelçi|[Mm]illetvekili)\p{L}*|(?:\p{Lu}\p{L}* ){0,3}(?:Bakan|Başkan|Vali|Büyükelçi|Milletvekil|Müdür|Rektör|Lider)\p{L}*)")
        .replace_all(text, "$1");
    (plain != text).then(|| plain.into_owned())
}

/// Yabancı dildeki metinde ancak Türkçe bir adda bulunan harfler.
fn turkish_letters(w: &str, target: &str) -> bool {
    let own: &[char] = match target {
        "en" => &['ğ', 'ı', 'ş', 'İ', 'ç', 'Ç', 'Ş', 'ö', 'ü', 'Ö', 'Ü'],
        "ru" | "ar" | "fa" | "de" => &['ğ', 'ı', 'ş', 'İ', 'ç', 'Ç', 'Ş'],
        _ => &['ğ', 'ı', 'ş', 'İ', 'Ş'],
    };
    capital(w)
        && w.chars().count() > 2
        && w.chars().any(|c| own.contains(&c))
        // Kısaltma ("TÜİK") kişi değildir; "Türkiye" ile "Atatürk" de sayılmaz.
        && !w.chars().all(char::is_uppercase)
        && !re!(r"^(?i:türk|atatürk)").is_match(w)
}

/// Çevirideki sözcüğün karşılık geldiği siyasetçiler, Latin yazımıyla.
fn figures<'a>(w: &'a str, target: &'a str) -> impl Iterator<Item = &'static str> + 'a {
    let is = move |f: &&(&str, &str, &str)| match target {
        "ru" => capital(w) && begins(w, f.1, 3),
        "ar" | "fa" => ["", "و", "ل", "ب", "ول", "وب"]
            .iter()
            .filter_map(|p| w.strip_prefix(p))
            .any(|w| w == f.2),
        _ => capital(w) && begins(w, f.0, 2),
    };
    FIGURES.iter().filter(is).map(|f| f.0)
}

/// Adın kendisi ya da en çok `ending` harflik çekimi.
fn begins(w: &str, name: &str, ending: usize) -> bool {
    let (w, name) = (folded(w), folded(name));
    w.len() <= name.len() + ending && w.starts_with(&name)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found(text: &str, translation: &str, target: &str) -> String {
        invented(text, "tr", translation, target, &[]).join(" ")
    }

    #[test]
    fn a_person_nobody_mentioned_is_found_in_every_language() {
        let said = "Sayın Bakanımız yarın köprüyü açacak.";
        for (target, translation, want) in [
            (
                "en",
                "Minister Çavuşoğlu will open the bridge.",
                "Çavuşoğlu",
            ),
            ("en", "Mr. Minister Kerry's bridge", "Kerry"),
            ("en", "Our Minister will open the bridge tomorrow.", ""),
            ("en", "Prime Minister Halvorsen opens it", "Halvorsen"),
            ("en", "Mr. President, Minister of Foreign Affairs", ""),
            ("en", "Mr. Home Secretary told me", ""),
            ("de", "Minister Çavuşoğlu eröffnet die Brücke.", "Çavuşoğlu"),
            ("de", "Der Minister Morgen die Brücke", ""),
            ("ru", "Министр Чавушоглу откроет мост.", "Чавушоглу"),
            ("ru", "Наш Министр откроет мост в Анкаре.", ""),
            ("ar", "سيفتتح الوزير تشاووش أوغلو الجسر", "أوغلو"),
            ("ar", "سيفتتح وزيرنا الجسر", ""),
        ] {
            assert_eq!(found(said, translation, target), want, "{translation}");
        }
    }

    #[test]
    fn names_that_were_said_survive_inflection_and_other_letters() {
        for (text, target, translation, want) in [
            (
                "Sayın Bakan Ruhsar Güneşli'yi dinledik.",
                "en",
                "Minister Ruhsar Güneşli's words",
                "",
            ),
            (
                "Sayın Bakan Güneşli'nin sözü",
                "en",
                "Minister Gunesli said",
                "",
            ),
            (
                "Bakan Çavuşoğlu'na sorduk.",
                "ru",
                "Мы спросили министра Чавушоглу.",
                "",
            ),
            ("Başkan Erdoğan'la", "ar", "مع الرئيس أردوغان", ""),
            ("Bakan Steinmeier'e", "ru", "министру Штайнмайеру", ""),
            ("Bakan Vuçiç'in sözü", "ar", "كلمة الوزير فوتشيتش", ""),
            (
                "Cumhurbaşkanı Erdoğan geldi.",
                "en",
                "President Recep Tayyip Erdoğan came.",
                "",
            ),
            (
                "Bakan Miçotakis konuştu.",
                "en",
                "Minister Mitsotakis spoke.",
                "",
            ),
            (
                "Başbakan Zelenski'ye",
                "en",
                "to Prime Minister Zelenskyy",
                "",
            ),
            (
                "Sayın Bakan Gazze'yi anlattı.",
                "en",
                "Mr. Minister Gaza",
                "",
            ),
            // Yanına yabancı ad eklenmiş gerçek ad.
            (
                "Sayın Bakanımız Ruhsar Güneşli",
                "en",
                "Minister Çavuşoğlu Ruhsar Güneşli",
                "Çavuşoğlu",
            ),
        ] {
            assert_eq!(found(text, translation, target), want, "{translation}");
        }
    }

    #[test]
    fn the_honorific_is_dropped_only_before_a_title() {
        let plain = |t: &str| without_honorific(t).unwrap_or_default();
        assert_eq!(plain("Dün Sayın Bakanımızın sözü"), "Dün Bakanımızın sözü");
        assert_eq!(
            plain("Sayın Dışişleri Bakanımız geldi"),
            "Dışişleri Bakanımız geldi"
        );
        assert_eq!(plain("Sayın Ruhsar Güneşli geldi"), "");
    }
}
