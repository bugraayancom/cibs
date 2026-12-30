//! Türkçe cümle İngilizceye çevrilirken modellerin bilmediği parti adı, makam
//! ve soyadların yerine, aynı türden olup iyi bildikleri bir söz konur;
//! İngilizcesinde asılları yazılır. Öbür diller İngilizceden çevrildiği için
//! düzeltme onlara da geçer.
//!
//! "İYİ Parti grup başkanvekili kürsüye geldi": "başkanvekili" sözcüğünü iki
//! model de tanımaz, adı kod sözcüğüyle taşımak ise kimin ne yaptığını bozar.
//! "CHP grup başkan yardımcısı kürsüye geldi" doğru çevrilir.

use std::borrow::Cow;
use std::sync::{LazyLock, OnceLock};

use regex::{Captures, Regex};

use super::names::folded;
use super::numex::{lower, re};
use super::places::{is_town, province};

/// İYİ Parti'nin yerine konan partiler: ekleri aynıdır ("CHP'nin", "Parti'nin").
const PARTIES: &[&str] = &["CHP", "SHP", "MHP"];

/// Soyadların yerine konanlar; iki model de değiştirmeden geçirir.
const PEOPLE: &[&str] = &["Erkmen", "Kesrin", "Mirzan", "Akman", "Zarnik"];

/// Sıradan bir sözcükle aynı yazılan soyadlar.
const SURNAMES: &str = "Zengin Çakmak Şimşek Kaya Yılmaz Güneş Demir Yıldız Taş Bulut Toprak Uzun \
Koç Aslan Arslan Bal Işık Ocak Sarı Deniz Yıldırım Çiçek Ateş Balcı Keskin Tunç Altın Polat Kılıç \
Yavuz Duman Kartal Kurt Tok Özgür Sever Şen Genç Pınar Elma Bilgin Kara Ak Boz Gök Dağ Tepe Irmak \
Nehir Göl Dere Çay Çelik Bakır Gümüş Elmas İnci Mercan Yaprak Çınar Çam Gül Lale Orman Bahçe Bağ \
Tarla Ekin Buğday Arpa Ekmek Şeker Tuz Biber Kiraz Üzüm Şahin Doğan Atmaca Serçe Turna Kuzu Koyun \
Keçi Tilki Tavşan Ayı Boğa Öz Savaş Barış Çoban Avcı Demirci Terzi Kasap Berber Marangoz \
Değirmenci Çiftçi Kalkan Mızrak Ok Yay Hançer Bıçak Balta Çekiç Kaplan Pars Temiz Güzel \
Doğru Sağlam Sert Yumuşak Kısa Küçük Büyük İnce Kalın Derin Yüksek Ağır Güçlü Cesur Yiğit Akıllı \
Bilge Uslu Durmuş Dursun Yaşar Güler Gülen Sevinç Mutlu Umut Dilek Yeşil Mavi Turuncu Siyah Beyaz \
Kahraman Aydın Güven Kaynak Bayram Bahar Kış Yaz Güz Ay Ayaz Kar Yağmur Rüzgar Fırtına \
Poyraz Boran Tufan Tekin Sönmez Korkmaz Durmaz Yıkılmaz Bozkurt Taşçı Kayıkçı Arıcı Topçu Dindar \
Köse Uçar Coşar Koşar Aksu Saygılı Kavak Söğüt Meşe Kum Çakıl Köprü Kale Hisar Saray Oğuz Tosun \
Koca Baş Arı Armağan Baskın Bilir Canlı Çatal Çapar Çukur Davulcu Göçer Hoş İşler Kanat \
Kırmızı Kızıl Kocaman Kural Kuş Okumuş Sağ Soğancı Süslü Süt Temel Tutkun Uçan Uçak \
Varlık Yalın Yanık Yarar Yenilmez Yeter Yılan Yolcu Yüce Bıyık Ceviz Düzgün Fındık \
Gemici Hazır Horoz Kabadayı Kalem Kayık Kılınç Kürkçü Oduncu Ördek Parlak Satıcı Şaşmaz \
Şirin Terim Vatansever Yağız Yurttaş";

/// Yer adı ya da görev de olabilenler: ancak önadın ardında soyad sayılır
/// ("Bakan Karadağ'a gitti", "Sayın Elçi").
const SURNAMES_AFTER_A_NAME: &str = "Karadağ Akdeniz Kemer Uygur Yazar Elçi Yardımcı Birinci";

/// Sık geçen adlar; "Deniz", "Güneş" gibi sözcük olanlar yoktur.
const FIRST_NAMES: &str = "Abdullah Abdurrahman Adem Adnan Ahmet Ali Alper Arif Arzu Asuman Aslı \
Atilla Aydan Ayfer Ayhan Aykut Ayla Aylin Aynur Ayşe Ayşegül Aytaç Aziz Bahadır Banu Bayram Bedri \
Begüm Bekir Berat Berk Berna Betül Bilal Binali Birol Buket Burak Burcu Burhan Bülent Büşra Cafer \
Canan Celal Cem Cemal Cemil Cengiz Cevdet Ceyda Ceylan Cihan Cüneyt Çağatay Çağlar Çiğdem Davut Derya \
Dilara Doğukan Ebru Ece Ekrem Elif Emel Emin Emine Emre Ender Engin Enver Erdal Erdem Erhan Erkan Erol \
Ersin Ertuğrul Esin Esra Eyüp Faruk Fatih Fatma Ferhat Ferit Feyza Figen Filiz Fuat Funda Furkan \
Gamze Gökçe Gökhan Gönül Gülay Gülden Gülsüm Gülşen Güray Gürkan Hakan Hakkı Halil Halit Halide Haluk \
Hamdi Hamza Handan Hande Harun Hasan Hatice Hayati Hayri Hilal Hikmet Hülya Hüseyin İbrahim İhsan \
İlhan İlker İlknur İsmail İsmet İzzet Kadir Kazım Kemal Kenan Kerem Koray Kübra Leyla Levent Mahmut \
Mehmet Mehtap Melek Melih Melike Meltem Meral Merve Mesut Metin Mete Mithat Muammer Muhammet Muharrem \
Murat Musa Mustafa Muzaffer Müge Müslüm Naci Nazan Nazım Necati Necdet Necmi Nedim Nermin Neslihan \
Nesrin Nevin Nihat Nilgün Nilüfer Nuray Nurcan Nurettin Nuri Okan Oktay Onur Orhan Osman Oya Ömer Önder \
Özgül Özlem Pelin Rabia Ramazan Recep Refik Remzi Reyhan Rıdvan Rıza Sadık Salih Sami Seda Sedat Selahattin \
Selçuk Selda Selim Selin Selma Semih Semra Serap Serdar Serhat Serkan Serpil Sevda Sevgi Sevil Sevim \
Seyfi Sezgin Sibel Sinan Songül Suat Süheyla Süleyman Şaban Şadi Şebnem Şenol Şerif Şeyma Şule Şükrü \
Tahir Tahsin Taner Tarık Tayfun Tayyip Timur Tolga Tuba Tuğba Tuncay Tülay Tülin Ufuk Uğur Ümit Vedat \
Veli Volkan Yakup Yasemin Yasin Yavuz Yusuf Zafer Zehra Zeki Zekeriya Zeliha Zeynep Ziya Zübeyde Zühal \
Abdulkadir Abdülhamit Abdülkadir Akif Alparslan Arda Asım Asiye Atakan Aygül Aysel Aysun \
Azmi Bahattin Behçet Behzat Belgin Beyhan Beytullah Bilgehan Burçin Bünyamin Celalettin \
Cenk Cevat Cihat Cumali Edip Emrah Ercan Ercüment Erdinç Ergün Erman Ersan Ertan Fadime \
Fahrettin Fahri Fahriye Fazıl Fehmi Ferda Ferdi Feridun Fethi Fevzi Fikret Fikri Galip \
Gülcan Gülhan Gülizar Gülsen Gülseren Gürsel Habip Hacer Halime Haydar Hayrettin Hayriye \
Hıdır Hidayet Hulusi Hurşit Hüsamettin Hüsnü İdris İlyas İrfan İskender İsa Kaan Kamil \
Kamuran Kürşat Lütfi Lütfü Macit Mahir Makbule Mazhar Meryem Mevlüt Mine Muhammed \
Muhittin Muhsin Mücahit Münevver Münir Mürsel Nafiz Naim Nail Namık Nazlı Nazmi Nebahat \
Necip Necla Nejat Neriman Nevzat Nezahat Nezih Numan Nurhan Nurullah Nursel Nurten \
Oğuzhan Özcan Özge Özkan Perihan Raşit Recai Resul Rukiye Rüstem Rüştü Sabahattin Sabri \
Saffet Saim Sait Saliha Sefa Sema Sena Sezai Sıddık Sırrı Şemsettin Şerafettin Şevket \
Şinasi Taha Talat Talip Tamer Tanju Tevfik Turgay Turgut Turhan Tuğrul Türkan Ulaş Vahit \
Vehbi Veysel Vildan Yahya Yeliz Yeşim Yunus Yüksel Zekai Zerrin Zeynel Züleyha Zülfü";

/// Adın hemen önünde duran unvan ("Sayın", "Adalet Bakanı", "Başkanvekili").
const TITLES: &str = r"[Ss]ayın|(?:[Mm]illet|[Bb]aşkan|[Bb]aşsavcı)?[Vv]ekil(?:i|imiz)|[Vv]ali(?:si|miz)?|[Bb]akan(?:ı|ımız)?|[Bb]aşkan(?:ı|ımız)?|[Bb]aşbakan(?:ı|ımız)?|[Mm]üdür(?:ü|ümüz)?|[Mm]üsteşar(?:ı|ımız)?|[Kk]aymakam(?:ı|ımız)?|(?:[Kk]|[Bb]aşk)onsolos(?:u|umuz)?|[Mm]üftü(?:sü|müz)?|[Yy]ardımcı(?:sı|mız)|[Ss]özcü(?:sü|müz)|[Ss]avcı(?:sı)?|[Bb]aşsavcı(?:sı)?|[Hh][âa]kim|[Aa]vukat|[Dd]oktor|[Pp]rofesör|[Dd]oçent|[Rr]ektör(?:ü|ümüz)?|[Bb]üyükelçi(?:si|miz)?|[Kk]omutan(?:ı|ımız)?|(?:[Oo]r|[Kk]or|[Tt]üm|[Tt]uğ)general|[Oo]ramiral|[Aa]lbay|[Yy]arbay|[Bb]inbaşı|[Yy]üzbaşı|[Tt]eğmen|[Üü]yesi|[Mm]uhtar(?:ı|ımız)?|Dr\.|Prof\.|Av\.|Doç\.";

/// Çevirmene verilecek cümle ve İngilizcede geri konacak sözler.
#[derive(Debug, Default)]
pub struct StandIn {
    pub text: String,
    /// Yerine konan söz ve aslı.
    codes: Vec<(&'static str, String)>,
}

fn known(list: &'static str, w: &str) -> bool {
    list.split_whitespace().any(|x| x == w)
}

/// Kalın ünlülü eke ince ("in" → "ın") ya da tersi; "yardımcısı", "müdürü"
/// yerine geçen sözün ekidir.
fn harmony(ending: &str, back: bool) -> String {
    let pairs = [('e', 'a'), ('i', 'ı'), ('ü', 'u'), ('ö', 'o')];
    ending
        .chars()
        .map(|c| {
            let hit = pairs.iter().find(|(f, b)| c == *f || c == *b);
            hit.map_or(c, |(f, b)| if back { *b } else { *f })
        })
        .collect()
}

/// Unvanlar: "grup başkanvekilinin" → "grup başkan yardımcısının".
fn offices(text: &str) -> Cow<'_, str> {
    let head = |c: &str, upper: &'static str, plain: &'static str| {
        if c.starts_with(char::is_uppercase) {
            upper
        } else {
            plain
        }
    };
    // "başkanvekil" + "i/leri/lerimiz/imiz" → "başkan yardımcı" + "sı/ları/larımız/mız"
    let deputy = |first: &str, second: &str, rest: &str| {
        let rest = harmony(rest, true);
        let rest = match rest.strip_prefix('ı') {
            Some(r) if r.starts_with('m') => r.to_string(),
            Some(r) => format!("sı{r}"),
            None => rest,
        };
        format!("{first} {second}{rest}")
    };
    let t = re!(r"\b([Bb]aşkan)vekil((?:i|ler)\p{L}*)").replace_all(text, |c: &Captures| {
        deputy(&c[1], head(&c[1], "Yardımcı", "yardımcı"), &c[2])
    });
    // Ayrı yazılınca ancak önünde kurul varken unvandır; "başkan, vekilini
    // seçti" ile "belediye başkan vekili" değildir.
    let t =
        re!(r"\b((?:[Gg]rup|[Mm]eclis|TBMM|[Gg]enel|[Kk]omisyonu?|[Mm]ahkemesi)) ([Bb]aşkan) [Vv]ekil((?:i|ler)\p{L}*)")
            .replace_all(&t, |c: &Captures| {
                format!(
                    "{} {}",
                    &c[1],
                    deputy(&c[2], head(&c[2], "Yardımcı", "yardımcı"), &c[3])
                )
            });
    let t = re!(r"\b([Bb]aşsavcı) ?[Vv]ekil((?:i|ler)\p{L}*)").replace_all(&t, |c: &Captures| {
        deputy(&c[1], head(&c[1], "Yardımcı", "yardımcı"), &c[2])
    });
    let t =
        re!(r"\b([Öö]zel) [Kk]alem [Mm]üdür((?:ü|ler)\p{L}*)?").replace_all(&t, |c: &Captures| {
            let rest = c.get(2).map_or("", |m| m.as_str());
            let rest = rest.replace('ü', "i");
            format!("{} {}{rest}", &c[1], head(&c[1], "Büro Şef", "büro şef"))
        });
    let t = re!(r"\b(?:Meclis|TBMM) [İi]dare [Aa]mir(i|ler)")
        .replace_all(&t, |c: &Captures| format!("Parlamento idari amir{}", &c[1]));
    let t =
        re!(r"\b(?:Meclis|TBMM) [Kk][âa]tip [Üü]ye(?:si|ler)").replace_all(&t, |c: &Captures| {
            match c[0].ends_with("ler") {
                true => "Parlamento kâtipler",
                false => "Parlamento kâtibi",
            }
        });
    let t = re!(r"\b([Dd])efterdar(ı\p{L}*|a|lar\p{L}*|dan|la|da)?\b").replace_all(
        &t,
        |c: &Captures| {
            let rest = c.get(2).map_or("", |m| m.as_str());
            let rest = match rest.starts_with("lar") {
                true => harmony(rest, false),
                false => rest.replace('a', "e").replace('ı', "ü"),
            };
            format!("{}{rest}", head(&c[1], "Maliye Müdür", "maliye müdür"))
        },
    );
    let t = re!(r"\b[Kk]amu [Bb]aşdenetçisi(?:n(in|e|i|den|de)|(yle))?\b").replace_all(
        &t,
        |c: &Captures| {
            let rest = c.get(1).or(c.get(2)).map_or("", |m| m.as_str());
            let rest = harmony(rest.trim_start_matches('y'), true);
            format!("Baş Ombudsman{rest}")
        },
    );
    let t = re!(r"\bMİT ([Bb]aşkan|[Mm]üsteşar)").replace_all(&t, |c: &Captures| {
        format!("Millî İstihbarat Teşkilatı {}", &c[1])
    });
    let t = re!(r"\b([Gg]enelkurmay) ([Ss])özcü").replace_all(&t, "$1 Başkanlığı ${2}özcü");
    let t = district_governors(&t);
    if t == text {
        Cow::Borrowed(text)
    } else {
        Cow::Owned(t.into_owned())
    }
}

/// "Kaymakamımız" → "İlçe valimiz": iki model de kaymakamı kayınpeder,
/// teğmen ya da kaykay sanıyor.
fn district_governors(text: &str) -> Cow<'_, str> {
    let word = re!(
        r"(?:(\p{L}+(?:['’]\p{L}+)?) )??(?P<ilce>[İi]lçe )?\b(?P<k>[Kk])aymakam(lık|lığ)?(lar)?(\p{Ll}*)(?:['’](\p{Ll}+))?( \p{Lu})?"
    );
    word.replace_all(text, |c: &Captures| {
        let before = c.get(1).map_or("", |m| m.as_str());
        let part = |i: usize| c.get(i).map_or("", |m| m.as_str());
        // "Bodrum Kaymakamı", "ilçenin kaymakamı" iyelik; "kaymakamı aradı" belirtme.
        let town = before.split(['\'', '’']).next().unwrap_or("");
        let owned = &c["k"] == "K" && !before.is_empty()
            || c.name("ilce").is_some()
            || town.starts_with(char::is_uppercase) && (province(town) || is_town(town))
            || re!(r"^(?:ilçe(?:nin|mizin|sinin)|bölgenin|kentin|köyün)$")
                .is_match(&lower(before, "tr"));
        let stem = match (c.get(4).is_some(), c.get(5).is_some()) {
            (false, false) => ("si", ""),
            (false, true) => ("leri", "leri"),
            (true, false) => ("liği", "liği"),
            (true, true) => ("likleri", "likleri"),
        };
        let ending = format!("{}{}", part(6), part(7));
        let case = match ending.as_str() {
            "" => "",
            "ı" if owned => "",
            "ı" | "ını" => "ni",
            "a" | "ına" => "ne",
            "da" | "ta" | "ında" => "nde",
            "dan" | "tan" | "ından" => "nden",
            "ın" | "ının" => "nin",
            "la" | "ıyla" => "yle",
            "dı" | "tı" | "ydı" | "ıydı" => "ydi",
            "dır" | "tır" | "ıdır" => "dir",
            // "kaymakamımızın" → "ilçe valimizin"
            _ => {
                let ours = ending
                    .strip_prefix('ı')
                    .filter(|r| r.starts_with('m') || r.starts_with("nız"));
                return match ours {
                    Some(r) => rebuilt(&c, stem.1, &harmony(r, false)),
                    None => c[0].to_string(),
                };
            }
        };
        rebuilt(&c, stem.0, case)
    })
}

/// [`district_governors`] eşleşmesinin yeni yazımı.
fn rebuilt(c: &Captures, stem: &str, ending: &str) -> String {
    let before = c
        .get(1)
        .map_or(String::new(), |m| format!("{} ", m.as_str()));
    let next = c.get(8).map_or("", |m| m.as_str());
    let governor = match (&c["k"] == "K", before.is_empty() && next.is_empty()) {
        (true, true) => "İlçe vali",
        (true, false) => "İlçe Vali",
        _ => "ilçe vali",
    };
    format!("{before}{governor}{stem}{ending}{next}")
}

/// "Emlak Konut fiyatları": şirket değil, sıradan söz.
pub fn is_housing(text: &str, after: &str) -> bool {
    let company = re!(
        r"(?i)\b(?:toki|gyo|gayrimenkul yatırım|şirket\p{L}*|hisse\p{L}*|borsa\p{L}*|iştirak\p{L}*)\b"
    );
    let ordinary = re!(
        r"^ (?:fiyat|vergi|kredi|satış|satım|alım|sektör|piyasa|pazar|kira|yatırım|değer|arz|talep|stok|ruhsat|sahib|sahip|ilan|proje|faiz|aidat|sigorta|üret|ihtiya|al[ıa]c|al(?:an|mak)|sat(?:an|mak))"
    );
    ordinary.is_match(&lower(after, "tr")) && !company.is_match(&lower(text, "tr"))
}

/// Türkçe cümlenin çevirmene verilecek yazımı.
pub fn prepare(text: &str) -> StandIn {
    let mut out = StandIn {
        text: offices(text).into_owned(),
        codes: Vec::new(),
    };
    let party = re!(r"\b(?:İYİ|İyi) Parti(?:(li\p{L}*)|(['’]\p{L}+|nin|ye|yi|yle|de|den))?\b");
    if party.is_match(&out.text) {
        if let Some(code) = PARTIES.iter().find(|p| !out.text.contains(**p)) {
            out.text = party
                .replace_all(&out.text, |c: &Captures| match (c.get(1), c.get(2)) {
                    // "SHP'liler" cümle içinde yüklemini yitiriyor.
                    (Some(s), _) => match s.as_str().strip_prefix("liler") {
                        Some("") => format!("{code} üyeleri"),
                        Some(end @ ("i" | "e" | "in" | "le" | "de" | "den")) => {
                            let n = if end == "le" { "y" } else { "n" };
                            format!("{code} üyeleri{n}{end}")
                        }
                        _ => format!("{code}'{}", s.as_str()),
                    },
                    (_, Some(s)) => {
                        format!("{code}'{}", s.as_str().trim_start_matches(['\'', '’']))
                    }
                    _ => (*code).to_string(),
                })
                .into_owned();
            out.codes.push((code, "İYİ Party".into()));
        }
    }
    let housing = re!(r"\bEmlak Konut\b");
    if let Some(m) = housing.find(&out.text) {
        if is_housing(&out.text, &out.text[m.end()..]) {
            let word = if m.start() == 0 {
                "Emlak konut"
            } else {
                "emlak konut"
            };
            out.text.replace_range(m.range(), word);
        }
    }
    out
}

/// Cümlede yerine başka söz konabilecek bir ad ya da unvan var mı?
pub fn needed(text: &str) -> bool {
    prepare(text).text != text
        || !surnames(text).is_empty()
        || re!(
            r"(?i)başsavcı|genelkurmay|(?:kadın|gençlik) kolları|yeniden refah|maslahatgüzar|sözcü|yargıtay|milletvekil|konsolos|müftü|muhtar|\bil müdür|\bchp\b"
        )
        .is_match(text)
}

/// Cümlede kişi adı olarak geçen, sıradan sözcükle aynı yazılan soyadlar:
/// yeri, adın kendisi.
fn surnames(text: &str) -> Vec<(usize, &str)> {
    let named = format!(r"(?:\b(?:{TITLES})|\b(\p{{Lu}}\p{{Ll}}+)) (\p{{Lu}}\p{{Ll}}+)");
    static NAMED: OnceLock<Regex> = OnceLock::new();
    let named = NAMED.get_or_init(|| Regex::new(&named).expect("düzenli ifade"));
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(c) = named.captures_at(text, at) {
        let Some(name) = c.get(2) else { break };
        // Bir sonraki eşleşme bu sözcükten başlayabilir ("Bakan Ayşe Kaya").
        at = name.start();
        let after = &text[name.end()..];
        // "Bakan Güneş Enerjisi Santrali'ni açtı": kişi değil.
        let alone = !after.starts_with(char::is_alphanumeric) && !re!(r"^ \p{Lu}").is_match(after);
        let person = c.get(1).is_none_or(|f| known(FIRST_NAMES, f.as_str()));
        let surname = known(SURNAMES, name.as_str())
            || c.get(1).is_some() && known(SURNAMES_AFTER_A_NAME, name.as_str());
        if alone && person && surname {
            out.push((name.start(), name.as_str()));
        }
    }
    out
}

/// Çeviride kaybolmuş soyadların yerine tanınan bir soyad konmuş cümle;
/// kayıp yoksa `None`.
pub fn without_lost_surnames(sent: &StandIn, english: &str) -> Option<StandIn> {
    let out: Vec<String> = re!(r"\p{L}+")
        .find_iter(english)
        .map(|m| folded(m.as_str()))
        .collect();
    let survives = |name: &str| {
        let name = folded(name);
        out.iter()
            .any(|w| w.strip_prefix(name.as_str()).is_some_and(|r| r.len() <= 1))
    };
    let mut free = PEOPLE.iter().filter(|p| !sent.text.contains(**p));
    let mut codes: Vec<(&'static str, String)> = Vec::new();
    let mut text = sent.text.clone();
    for (at, name) in surnames(&sent.text).into_iter().rev() {
        if survives(name) {
            continue;
        }
        let code = match codes.iter().find(|(_, n)| n == name) {
            Some((code, _)) => *code,
            None => {
                let code = *free.next()?;
                codes.push((code, name.to_string()));
                code
            }
        };
        // Ünlüyle biten soyadın eki: "Sarı'ya" → "Erkmen'e".
        let end = at + name.len();
        let ending = re!(r"^['’]([yn])\p{L}").captures(&text[end..]);
        if let Some(buffer) = ending.and_then(|c| c.get(1)) {
            if name.ends_with(['a', 'e', 'ı', 'i', 'u', 'ü', 'o', 'ö']) {
                text.replace_range(end + buffer.start()..end + buffer.end(), "");
            }
        }
        text.replace_range(at..end, code);
    }
    if codes.is_empty() {
        return None;
    }
    codes.extend(sent.codes.iter().cloned());
    Some(StandIn { text, codes })
}

impl StandIn {
    /// Hiçbir sözü değiştirilmemiş cümle.
    pub fn plain(text: &str) -> Self {
        Self {
            text: text.to_string(),
            codes: Vec::new(),
        }
    }

    /// İngilizcede sözlerin asılları; biri kaybolmuşsa `None`. `source` özgün
    /// cümledir.
    pub fn restore(&self, english: &str, source: &str) -> Option<String> {
        let mut out = english.to_string();
        for (code, real) in &self.codes {
            if !out.contains(code) {
                return None;
            }
            out = match PARTIES.contains(code) {
                true => with_article(&out, code, real),
                false => out.replace(code, real),
            };
        }
        Some(titles(out, source))
    }
}

/// "CHP opposes", "for CHP" → "The İYİ Party opposes", "for the İYİ Party":
/// tanımlıksız adı Rusça ve Arapça çeviri "Party" diye bırakıyor.
fn with_article(english: &str, code: &str, real: &str) -> String {
    let t = english
        .replace(&format!("a {code}"), &format!("an {code}"))
        .replace(&format!("A {code}"), &format!("An {code}"));
    let t = Regex::new(&format!(r"\b{code}(?:['’]?ers|s)\b"))
        .expect("düzenli ifade")
        .replace_all(&t, format!("{code} members"))
        .into_owned();
    let mut out = String::with_capacity(t.len() + 16);
    let mut last = 0;
    for (at, _) in t.match_indices(code) {
        out.push_str(&t[last..at]);
        let before = t[..at].trim_end();
        if before.is_empty() || before.ends_with(['.', '!', '?', ':', '"', '“']) {
            out.push_str("The ");
        } else if re!(r"(?i)\b(?:for|by|with|from|to|as|and|of|against|between|that|in|or|but|if|when|because|at|on|than|like|via|toward|towards)$")
            .is_match(before)
        {
            out.push_str("the ");
        }
        out.push_str(real);
        last = at + code.len();
    }
    out.push_str(&t[last..]);
    party_offices(&out, real)
}

/// "The İYİ Party secretary general" Almancada "Parteisekretär" oluyor, "The
/// İYİ Party provincial president" ili yitiriyor; açık yazılınca doğru.
fn party_offices(english: &str, party: &str) -> String {
    let office = re!(
        r"\b([Tt]he) İYİ Party (provincial )?([Ss]ecretary[- ][Gg]eneral|[Gg]eneral [Ss]ecretary|[Cc]hairman|[Ll]eader|[Vv]ice[- ][Pp]resident|[Pp]resident|[Hh]ead)(['’]s| \p{Lu}\p{L}*)?"
    );
    office
        .replace_all(english, |c: &Captures| {
            // "the İYİ Party Chairman Ayşe ...", "chairman's remarks" kalır.
            if c.get(4).is_some() {
                return c[0].to_string();
            }
            match c.get(2) {
                Some(_) => format!("{} head of the {party}'s provincial branch", &c[1]),
                None => format!("{} {} of the {party}", &c[1], lower(&c[3], "")),
            }
        })
        .into_owned()
}

/// Modellerin tanımadan ya da başka ülkenin makamıyla çevirdiği unvanlar.
fn titles(mut english: String, source: &str) -> String {
    let out = &mut english;
    fn swap(out: &mut String, pattern: &Regex, to: &str) {
        if pattern.is_match(out) {
            *out = pattern.replace_all(out, to).into_owned();
        }
    }
    let said = lower(source, "tr");
    if re!(r"\bgrup başkan ?vekil").is_match(&said) && !said.contains("cumhurbaşkanı yardımcı")
    {
        swap(out, re!(r"\bvice[- ]presidents\b"), "deputy chairmen");
        swap(out, re!(r"\bVice[- ][Pp]residents\b"), "Deputy Chairmen");
        swap(out, re!(r"\bvice[- ]president\b"), "deputy chairman");
        swap(out, re!(r"\bVice[- ][Pp]resident\b"), "Deputy Chairman");
    }
    // ABD'de "Attorney General" adalet bakanıdır; Türkiye'de savcıdır.
    let abroad = re!(
        r"\babd\b|amerik|ingil|iskoç|israil|kanada|avustralya|eyalet|adalet bakan|cumhuriyeti başsavcı"
    );
    if said.contains("başsavcı") && !abroad.is_match(&said) {
        swap(
            out,
            re!(r"\bAttorney General(?: of the Republic)?\b"),
            "Chief Public Prosecutor",
        );
        swap(
            out,
            re!(r"\battorney general(?: of the Republic)?\b"),
            "chief public prosecutor",
        );
    }
    if said.contains("yargıtay") && !said.contains("anayasa mahkemesi") {
        swap(
            out,
            re!(r"\bSupreme Court(?: of Appeals| of Cassation)?\b"),
            "Court of Cassation",
        );
    }
    // "Council of State Chief Public Prosecutor" Almancada ve Rusçada bozulur.
    swap(
        out,
        re!(
            r"\b([Tt])he (Court of Cassation|Council of State)(?:['’]s)? Chief Public Prosecutor( [a-z]|[.,])"
        ),
        "${1}he Chief Public Prosecutor of the $2$3",
    );
    if said.contains("milletvekil") && !abroad.is_match(&said) {
        swap(out, re!(r"\ba [Cc]ongress(?:wo)?man\b"), "an MP");
        swap(out, re!(r"\bA [Cc]ongress(?:wo)?man\b"), "An MP");
        swap(out, re!(r"\b[Cc]ongress(?:wo)?man\b"), "MP");
        swap(out, re!(r"\b[Cc]ongress(?:wo)?men\b"), "MPs");
    }
    if re!(r"\bözel kalem\b").is_match(&said) {
        swap(out, re!(r"\b[Ss]pecial [Bb]ureau\b"), "private office");
    }
    if re!(r"\bgenelkurmay\b").is_match(&said)
        && !abroad.is_match(&said)
        && !out.contains("General Staff")
    {
        swap(
            out,
            re!(r"\b([Cc]hief) of [Ss]taff\b"),
            "$1 of the General Staff",
        );
    }
    if re!(r"\b(?:kadın|gençlik) kolları").is_match(&said) {
        swap(out, re!(r"\b(Women['’]?s?|Youth) Arms?\b"), "$1 Branch");
    }
    if re!(r"\bmit (?:başkan|müsteşar)").is_match(&said) {
        swap(
            out,
            re!(r"\bNational Intelligence (?:Agency|Service)\b"),
            "National Intelligence Organization",
        );
    }
    // Refah Partisi başka bir partidir.
    if said.contains("yeniden refah partisi") && said.matches("refah partisi").count() == 1 {
        swap(
            out,
            re!(r"\b(?:New |Re-)?Welfare Party\b"),
            "New Welfare Party",
        );
    }
    if said.contains("maslahatgüzar") {
        swap(
            out,
            re!(r"^(?:The )?[Mm]aslahatg[üu]zar(?:a|ı|i)?\b"),
            "The chargé d'affaires",
        );
        swap(
            out,
            re!(r"(['’]s )[Mm]aslahatg[üu]zar(?:a|ı|i)?\b"),
            "${1}chargé d'affaires",
        );
        swap(
            out,
            re!(r"\b(?:the )?[Mm]aslahatg[üu]zar(?:a|ı|i)?\b"),
            "the chargé d'affaires",
        );
    }
    if said.contains("kaymakam") {
        swap(out, re!(r"\bcounty governor"), "district governor");
        swap(out, re!(r"\bCounty [Gg]overnor"), "District Governor");
        // "Governorate" Rusçada ve Almancada bozulur.
        swap(
            out,
            re!(r"\bdistrict governor(?:ate|ship)\b"),
            "district governor's office",
        );
        swap(
            out,
            re!(r"\bDistrict [Gg]overnor(?:ate|ship)\b"),
            "District Governor's Office",
        );
        // Tanımlıksız "Bodrum District Governor" Rusçada bozuluyor; tanımlıklı
        // "The Bodrum District Governor's Office" ise Almancada.
        swap(
            out,
            re!(r"^(\p{Lu}\p{Ll}+ District Governor [a-z])"),
            "The $1",
        );
        // "Mr. District Governor" Almancaya İngilizce geçiyor; seslenişte kalır.
        swap(
            out,
            re!(r"^Mr\. District Governor( [a-z])"),
            "The district governor$1",
        );
        swap(
            out,
            re!(r"\bMr\. District Governor( [a-z]|\.)"),
            "the district governor$1",
        );
    }
    if re!(r"\bbaşkonsoloslu[kğ]").is_match(&said)
        && !re!(r"\bbaşkonsolos(?:[^l]|$)").is_match(&said)
    {
        swap(out, re!(r"\bConsuls? General\b"), "Consulate General");
    }
    if said.contains("müftü") && !said.contains("müfettiş") {
        swap(out, re!(r"\binspector\b"), "mufti");
    }
    if re!(r"\bil müdür").is_match(&said) && !said.contains("ilçe") {
        swap(
            out,
            re!(r"\b(?:provincial principal|county manager|county director)\b"),
            "provincial director",
        );
    }
    if said.contains("muhtar") && !said.contains("belediye") {
        swap(out, re!(r"\bmayor\b"), "mukhtar");
    }
    if said.contains("sözcü") && !re!(r"meclis başkan|tbmm başkan|konuşmacı").is_match(&said)
    {
        swap(out, re!(r"\bSpeaker\b"), "Spokesman");
    }
    english
}

/// Hızlı modele verilen İngilizce: Rusça, Arapça ve Farsçada "İYİ Party group
/// deputy chairman"ın grubu düşüp partinin genel başkan yardımcısı oluyor.
pub fn for_fast_model<'a>(english: &'a str, target: &str) -> Cow<'a, str> {
    if !matches!(target, "ru" | "ar" | "fa") {
        return Cow::Borrowed(english);
    }
    re!(r"\b([Tt]he) İYİ Party [Gg]roup(?:['’]s)? [Dd]eputy [Cc]hairman(['’]s)?\b").replace_all(
        english,
        |c: &Captures| match c.get(2) {
            Some(_) => c[0].to_string(),
            None => format!("{} deputy chairman of the İYİ Party's group", &c[1]),
        },
    )
}

/// Hızlı modelin İngilizceden çevirirken bozduğu parti adları: "CHP"yi
/// Almancada ve Rusçada bir santral türünün kısaltması sanıyor.
pub fn party_names(translation: String, target: &str, english: &str) -> String {
    let swap = |t: String, pattern: &Regex, to: &str| match pattern.is_match(&t) {
        true => pattern.replace_all(&t, to).into_owned(),
        false => t,
    };
    let mut out = translation;
    if english.contains("CHP") {
        out = match target {
            "de" => swap(out, re!(r"\bBHKW?\b"), "CHP"),
            "ru" => swap(out, re!(r"\b(?:ТЭЦ|ЧЭП|ТЭС)\b"), "НРП"),
            _ => out,
        };
    }
    if english.contains("İYİ Party") {
        out = match target {
            "de" => swap(
                out,
                re!(r"\bİYİ[- ]Partei(?:-?[Gg]ruppe|-Fraktion)\b"),
                "İYİ-Fraktion",
            )
            .replace("Gruppe der İYİ-Partei", "Fraktion der İYİ-Partei"),
            "ru" => {
                let t = swap(out, re!(r"^İYİ Party\b"), "Партия İYİ");
                swap(t, re!(r"\bİYİ Party\b"), "партии İYİ")
            }
            "ar" => swap(out, re!(r"\b[İI]Y[İI]\b"), "الجيد"),
            "fa" => swap(out, re!(r"\b[İI]Y[İI]\b"), "خوب"),
            _ => out,
        };
    }
    // "Chief Public Prosecutor" Almancada düz savcı oluyor.
    let chiefs = english.matches("Chief Public Prosecutor").count();
    if target == "de" && chiefs > 0 && chiefs == english.matches("rosecutor").count() {
        out = swap(
            out,
            re!(r"\bStaatsanw(alt(?:e?s)?|älten?)\b"),
            "Generalstaatsanw$1",
        );
    }
    if target == "de" && lower(english, "").contains("district governor") {
        out = swap(out, re!(r"\bBezirksgouverneureis\b"), "Bezirksgouverneurs");
        out = swap(out, re!(r"\bBezirksgouverneurei\b"), "Bezirksgouverneur");
        out = swap(out, re!(r"\bBezirkshauptmanne\b"), "Bezirkshauptleute");
    }
    if target == "de" {
        out = out
            .replace("Mr. District Governor", "Herr Bezirksgouverneur")
            .replace("Mr. Generalkonsul", "Herr Generalkonsul");
    }
    if target == "ru" && english.contains("General Staff") {
        out = swap(out, re!(r"\bГеншта(?:усон|ут)\p{L}*"), "Генштаба");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_offices_become_ones_the_translators_know() {
        for (from, to) in [
            (
                "ABC grup başkanvekili geldi",
                "ABC grup başkan yardımcısı geldi",
            ),
            (
                "Grup Başkanvekilinin sözü",
                "Grup Başkan Yardımcısının sözü",
            ),
            ("grup başkanvekilleriyle", "grup başkan yardımcılarıyla"),
            ("grup başkanvekilimize", "grup başkan yardımcımıza"),
            ("Meclis başkan vekiline", "Meclis başkan yardımcısına"),
            ("Belediye başkan vekili", "Belediye başkan vekili"),
            ("Grup, başkan vekilini seçti", "Grup, başkan vekilini seçti"),
            (
                "Cumhuriyet Başsavcıvekili",
                "Cumhuriyet Başsavcı Yardımcısı",
            ),
            ("özel kalem müdürünün", "özel büro şefinin"),
            ("TBMM idare amiri", "Parlamento idari amiri"),
            ("Meclis kâtip üyesine", "Parlamento kâtibine"),
            ("il defterdarının", "il maliye müdürünün"),
            ("Kamu Başdenetçisine", "Baş Ombudsmana"),
            ("MİT Başkanı", "Millî İstihbarat Teşkilatı Başkanı"),
            ("MİT binası", "MİT binası"),
        ] {
            assert_eq!(offices(from), to);
        }
    }

    #[test]
    fn a_kaymakam_is_a_district_governor() {
        for (from, to) in [
            ("Kaymakamımız geldi", "İlçe valimiz geldi"),
            ("Kaymakam geldi", "İlçe valisi geldi"),
            ("Kaymakam Kaya geldi", "İlçe Valisi Kaya geldi"),
            ("Dün Bodrum Kaymakamı geldi", "Dün Bodrum İlçe Valisi geldi"),
            ("Bodrum Kaymakamı'nın eşi", "Bodrum İlçe Valisinin eşi"),
            ("Dün kaymakamı aradık", "Dün ilçe valisini aradık"),
            ("Dün Bakan kaymakamı aradı", "Dün Bakan ilçe valisini aradı"),
            ("Bodrum kaymakamı geldi", "Bodrum ilçe valisi geldi"),
            ("ilçenin kaymakamı geldi", "ilçenin ilçe valisi geldi"),
            ("Sayın Kaymakamım, buyurun", "Sayın İlçe Valim, buyurun"),
            ("kaymakamlarımızın", "ilçe valilerimizin"),
            ("vali ve kaymakamlarla", "vali ve ilçe valileriyle"),
            ("Kaymakamlık binası", "İlçe valiliği binası"),
            ("Bodrum Kaymakamlığına", "Bodrum İlçe Valiliğine"),
            ("dün kaymakamlıktan", "dün ilçe valiliğinden"),
            ("kaymakamlığımız", "ilçe valiliğimiz"),
            ("ilçe kaymakamı geldi", "ilçe valisi geldi"),
            ("kaymak tabağı", "kaymak tabağı"),
        ] {
            assert_eq!(offices(from), to);
        }
        let en = |e: &str, tr: &str| titles(e.to_string(), tr);
        assert_eq!(
            en("Our county governor came", "Kaymakamımız geldi"),
            "Our district governor came"
        );
        assert_eq!(
            en("Mr. District Governor is here", "Sayın Kaymakamımız burada"),
            "The district governor is here"
        );
        assert_eq!(
            en("Bodrum County Governor came", "Bodrum Kaymakamı geldi"),
            "The Bodrum District Governor came"
        );
        assert_eq!(
            en("the Bodrum County Governorate", "Bodrum Kaymakamlığı"),
            "the Bodrum District Governor's Office"
        );
        let office = "Bodrum District Governor's Office came";
        assert_eq!(en(office, "Bodrum Kaymakamlığı geldi"), office);
        let call = "Mr. District Governor, welcome";
        assert_eq!(en(call, "Sayın Kaymakam, hoş geldiniz"), call);
        assert_eq!(
            en("The Consul General is closed", "Başkonsolosluk kapalı"),
            "The Consulate General is closed"
        );
        let both = "Başkonsolos konsolosluğu gezdi";
        assert_eq!(
            en("The Consul General came", both),
            "The Consul General came"
        );
    }

    #[test]
    fn a_party_travels_as_another_party() {
        let said = "İYİ Parti'nin grup başkanvekili ve İYİ Partililer";
        let s = prepare(said);
        assert_eq!(s.text, "CHP'nin grup başkan yardımcısı ve CHP üyeleri");
        assert_eq!(
            s.restore("CHP's group vice president and a CHP member", said)
                .as_deref(),
            Some("The İYİ Party's group deputy chairman and an İYİ Party member")
        );
        assert_eq!(s.restore("The party", said), None);
        let office = |t: &str| party_offices(t, "İYİ Party");
        assert_eq!(
            office("The İYİ Party secretary general and the İYİ Party provincial president"),
            "The secretary general of the İYİ Party and the head of the İYİ Party's provincial branch"
        );
        for kept in [
            "the İYİ Party Chairman Ayşe",
            "The İYİ Party leader's words",
        ] {
            assert_eq!(office(kept), kept);
        }
        assert_eq!(prepare("Seçmen İYİ Partiye").text, "Seçmen CHP'ye");
        // Cümlede o parti de varsa başkası konur.
        assert_eq!(prepare("CHP ile İYİ Parti").text, "CHP ile SHP");
        for text in ["Bu iyi parti oldu", "İyi parti verdiler"] {
            assert_eq!(prepare(text).text, text);
        }
    }

    #[test]
    fn a_surname_is_carried_only_when_a_person_is_named_and_it_was_lost() {
        let coded = |t: &str, en: &str| without_lost_surnames(&prepare(t), en).map(|s| s.text);
        assert_eq!(
            coded("Sayın Çiçek'e sorduk", "We asked Mr. Flower").as_deref(),
            Some("Sayın Erkmen'e sorduk")
        );
        assert_eq!(
            coded("Bakan Ayşe Sarı'ya", "To Minister Yellow").as_deref(),
            Some("Bakan Ayşe Erkmen'a")
        );
        for (text, en) in [
            ("Sayın Çiçek geldi", "Mr. Cicek came"),
            ("Bakan Güneş Enerjisi Santrali'ni açtı", "The solar plant"),
            ("Zengin ülkeler", "Rich countries"),
            ("Sayın zengin iş insanları", "Rich people"),
            ("Yamaçtan Kaya düştü", "A rock fell"),
            ("Ahmet Usta geldi", "Master Ahmet came"),
            ("Koca bina, kocası, Ali koca evde", "Whole, husband"),
            ("Bakan Karadağ'a gitti", "went to Montenegro"),
            ("Bakan Mart ayında geldi", "came in March"),
            ("Cemal Kaşıkçı cinayeti", "Khashoggi murder"),
        ] {
            assert_eq!(coded(text, en), None, "{text}");
        }
        let s = without_lost_surnames(&prepare("Vali Taş geldi"), "Governor Stone").unwrap();
        assert_eq!(
            s.restore("Governor Erkmen came", "Vali Taş geldi")
                .as_deref(),
            Some("Governor Taş came")
        );
    }

    #[test]
    fn titles_are_named_after_the_turkish_office() {
        for (source, en, want) in [
            (
                "Başsavcılık açıkladı",
                "The Attorney General's Office said",
                "The Chief Public Prosecutor's Office said",
            ),
            (
                "ABD başsavcısı",
                "The US Attorney General",
                "The US Attorney General",
            ),
            (
                "Genelkurmay Başkanı",
                "The Chief of Staff",
                "The Chief of the General Staff",
            ),
            ("Kadın Kolları", "The Women's Arms", "The Women's Branch"),
            (
                "Maslahatgüzar geldi",
                "Maslahatgüzar came",
                "The chargé d'affaires came",
            ),
            ("Meclis Başkanı", "The Speaker", "The Speaker"),
            (
                "Yargıtay Başsavcısı geldi",
                "The Supreme Court's Attorney General came",
                "The Chief Public Prosecutor of the Court of Cassation came",
            ),
            ("Milletvekili sordu", "A Congressman asked", "An MP asked"),
            ("ABD milletvekilleri", "US congressmen", "US congressmen"),
            (
                "ABD Genelkurmay Başkanı",
                "The US Chief of Staff",
                "The US Chief of Staff",
            ),
        ] {
            assert_eq!(titles(en.into(), source), want);
        }
    }

    #[test]
    fn a_party_is_not_a_power_plant() {
        let say = |t: &str, lang: &str, en: &str| party_names(t.into(), lang, en);
        assert_eq!(say("Die BHKW", "de", "The CHP"), "Die CHP");
        assert_eq!(say("Депутат ТЭЦ", "ru", "A CHP MP"), "Депутат НРП");
        assert_eq!(say("Die BHKW", "de", "The plant"), "Die BHKW");
        assert_eq!(say("حزب İYİ", "ar", "The İYİ Party"), "حزب الجيد");
        assert_eq!(
            say("der İYİ-Parteigruppe", "de", "the İYİ Party group"),
            "der İYİ-Fraktion"
        );
    }

    #[test]
    fn a_housing_company_and_housing_prices() {
        for (text, ordinary) in [
            ("Emlak Konut fiyatları arttı", true),
            ("TOKİ ve Emlak Konut projeleri", false),
            ("Emlak Konut ihale açtı", false),
        ] {
            let kept = prepare(text).text.contains("Emlak Konut");
            assert_eq!(!kept, ordinary, "{text}");
        }
    }

    #[test]
    fn a_chief_prosecutor_stays_chief() {
        let de = |t: &str, en: &str| party_names(t.to_string(), "de", en);
        let chief = "The Chief Public Prosecutor came";
        assert_eq!(
            de("Der Staatsanwalt kam", chief),
            "Der Generalstaatsanwalt kam"
        );
        for kept in [
            "Der Oberstaatsanwalt kam",
            "Die Staatsanwaltschaft kam",
            "Der Generalstaatsanwalt kam",
        ] {
            assert_eq!(de(kept, chief), kept);
        }
        let both = "The Chief Public Prosecutor and a prosecutor";
        assert_eq!(de("Ein Staatsanwalt", both), "Ein Staatsanwalt");
        assert_eq!(
            party_names(
                "Начальник Генштаусона".into(),
                "ru",
                "The Chief of the General Staff"
            ),
            "Начальник Генштаба"
        );
    }
}
